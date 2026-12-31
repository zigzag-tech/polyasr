part of '../asr_client.dart';

/// Mid-stream socket loss. Owns the transport once `start` has been acked;
/// before that the opening handshake (`_connectAndHandshakeWithFailover`) does.
extension _WsFailover on AsrService {
  /// The socket dropped. Swap to the next-best endpoint, re-open, and replay
  /// everything captured so far from the spool so the new server produces
  /// coherent partials.
  ///
  /// A drop AFTER stop is the interesting case: the session keeps its
  /// `sessionId`, `stopId` and frozen `finalCapturedSeq`, and reconnect
  /// REISSUES that same stop so the server resumes one finalization rather than
  /// starting a second decode. It does not clean up and it does not promote a
  /// partial — the previous code's exhausted-failover path did exactly that.
  Future<void> _handleWsDisconnect({
    String reason = 'unknown',
    Object? error,
  }) async {
    final session = _session;
    _telemetry('warn', 'asr.capture', 'ws_disconnect_observed', {
      'reason': reason,
      if (error != null) 'error': error.toString(),
      'is_recording': _isRecording,
      'awaiting_final': _awaitingFinal,
      'got_final': _gotFinal,
      'has_partial': _lastPartialText.isNotEmpty,
      'partial_chars': _lastPartialText.length,
      'buffered_bytes': _bufferedBytes,
      'buffered_audio_ms': _bufferedAudioDurationMs,
      'ep': _currentEndpoint?.toString(),
      'attempts_used': _failoverCount,
      'session_id': _protocolSessionId,
      'stop_id': session?.stopId,
      'final_captured_seq': session?.finalCapturedSeq,
      'ack_seq': _ackedAudioSeq,
    });
    if (session != null && session.isFinalized) {
      await _cleanup(notifyDone: false);
      return;
    }
    if (session != null && session.owner == FinalizationOwner.batch) {
      return;
    }
    // Until `start` is acked the opening handshake owns the socket. Failing
    // over from here too gave it two owners: the handshake's ack timer later
    // closed the healthy replacement and quarantined its engine (log
    // 1790558114611). Fail the pending ack so it rolls over now.
    if (session?.transport == TransportState.connecting && !_protocolReady) {
      final ack = _protocolStartAck;
      if (ack != null && !ack.isCompleted) ack.completeError('ws_$reason');
      return;
    }
    // Not recording and nothing owed: an ordinary teardown.
    if (!_isRecording && (session == null || !session.frontierFrozen)) {
      await _cleanup(notifyDone: false);
      return;
    }
    if (session != null) {
      session.transport = TransportState.recovering;
    }

    final failedEp = _currentEndpoint;
    // The service answered on this socket (`warming`, or `unavailable`): the
    // endpoint is reachable, so it is not quarantined, no failover attempt is
    // spent, and the same best route is retried after the service's own
    // delay while capture keeps spooling (src/yakgrid_answer.dart).
    final answered = _yakgrid.socketAnswered;
    final serviceRetry = _yakgridRetryAfterDrop(failedEp);
    if (failedEp != null) {
      if (!answered) _recordAsrPathFailure(failedEp, 'ws_drop_midstream:$reason');
      _telemetry('warn', 'asr.failover', 'ws_drop', {
        'ep': failedEp.toString(),
        'buffered_bytes': _bufferedBytes,
        'attempts_used': _failoverCount,
        'service_answered': answered,
      });
    }
    // That answer is spent; a connect failure from here is a path failure.
    _yakgrid.newSocket();

    if (serviceRetry == null) {
      if (_failoverCount >= AsrService._maxFailoverAttempts) {
        _telemetry('error', 'asr.failover', 'exhausted', {
          'attempts': _failoverCount,
        });
        _enterBatchRecovery('failover_exhausted');
        return;
      }
      _failoverCount++;
    }

    final oldSub = _wsSub, oldChannel = _wsChannel;
    _wsSub = null;
    _wsChannel = null;
    await _closeSocketBounded(oldSub, oldChannel);
    _protocolReady = false;
    if (session != null && session.frontierFrozen && !session.isFinalized) {
      // Replace the dead socket's stop timer with one deadline that spans this
      // reconnect's breather, connect and resume. Handshake grace applies once
      // we re-arm after a resumed stop below.
      _armRecoveryDeadline(session,
          delay: (serviceRetry ?? const Duration(milliseconds: 500)) +
              AsrService._stopReissueDeadline +
              AsrService._stopHandshakeGrace);
    }

    // Short breather so a network flap doesn't get hammered; the service's
    // own delay when it said it could not serve yet.
    await Future.delayed(serviceRetry ?? const Duration(milliseconds: 500));
    if (!identical(_session, session)) return;
    if (session != null &&
        (session.isFinalized || session.owner == FinalizationOwner.batch)) {
      return;
    }
    if (!_isRecording && (session == null || !session.frontierFrozen)) return;

    // Never fail over onto a quarantined/cooling route from the picker's tail
    // or back onto the route that just dropped. A service answer on this socket
    // still permits retrying this route (which is excluded only if it is now
    // quarantined/cooling on its own).
    final picked = serviceRetry != null
        ? _eligibleRanked().firstOrNull
        : _eligibleRanked(excludeKey: failedEp?.id).firstOrNull;
    if (picked == null) {
      _telemetry('error', 'asr.failover', 'no_alternative');
      _enterBatchRecovery('no_alternative');
      return;
    }

    var nextEp = picked;
    try {
      nextEp = await _openNodeAware(nextEp);
    } catch (e) {
      _recordProbeFailure(nextEp, 'failover_connect: $e');
      _telemetry('warn', 'asr.failover', 'connect_failed', {
        'ep': nextEp.toString(),
        'error': e.toString(),
      });
      // Recurse — _handleWsDisconnect will try the next alternative or
      // give up once _failoverCount exhausts.
      return _handleWsDisconnect(reason: 'failover_connect_failed', error: e);
    }
    if (session != null &&
        (session.isFinalized || session.owner == FinalizationOwner.batch)) {
      await _closeWebSocketQuietly();
      return;
    }

    _currentEndpoint = nextEp;
    _wsSub = _wsChannel!.messages.listen(
      _onWsMessage,
      onError: (Object error) =>
          _handleWsDisconnect(reason: 'stream_error', error: error),
      onDone: () => _handleWsDisconnect(reason: 'stream_done'),
    );

    if (!await _openProtocolSession(resume: true)) {
      _telemetry('error', 'asr.failover', 'protocol_resume_failed', {
        'ep': nextEp.toString(),
        'session_id': _protocolSessionId,
      });
      return _handleWsDisconnect(reason: 'protocol_resume_failed');
    }

    // _openProtocolSession resets _nextAudioSeqToSend from the server ACK;
    // _pumpPendingAudio then replays through the same bounded window used
    // during live capture so failover cannot flood audio before resume/start.
    _pumpPendingAudio();
    if (session != null) {
      session.transport = TransportState.streaming;
    }
    _telemetry('info', 'asr.failover', 'resumed', {
      'ep': nextEp.toString(),
      'pending_chunks': _capturedChunkCount - _nextAudioSeqToSend,
      'attempts_used': _failoverCount,
      'session_id': _protocolSessionId,
      'ack_seq': _ackedAudioSeq,
      'reissuing_stop': session?.stopRequested ?? false,
    });
    if (session != null && session.stopRequested && session.frontierFrozen) {
      // Resume the SAME finalization: same stop id, same frozen frontier.
      await _drainPendingAudioBeforeStop(const Duration(seconds: 4));
      _maybeSendStop(session);
      _armRecoveryDeadline(session);
    } else {
      _scheduleNoPartialFailoverWatchdog(force: true);
    }
  }

  /// How long to wait for the server's `started`/`resumed` ack. The old fixed
  /// 1.2s was too tight on two fronts, both observed in production phone+relay
  /// logs: (a) the server sends the ack *after* an inline `init_native_stream`
  /// that, under keepwarm/decode-lock contention, can take >1.2s even on a fast
  /// link (relay saw `upstream_to_client=0` for 1220ms at 158ms RTT); and (b) a
  /// cross-border regional-relay round trip alone can approach 1s. So floor at
  /// 2s (covers server-side init/contention) and scale up by the endpoint's
  /// measured probe RTT for slow links, capped at 6s so a genuinely dead
  /// endpoint still fails over promptly. The timeout is a *max* wait — a healthy
  /// server that acks instantly never pays it.
  Duration _startAckTimeout() {
    final ep = _currentEndpoint;
    return AsrService.startAckTimeoutFor(ep, ep == null ? null : _picker.rttMs(ep.id));
  }
}
