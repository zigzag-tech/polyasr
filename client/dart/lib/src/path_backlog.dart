part of '../asr_client.dart';

/// A route that cannot keep up with the microphone. See [kPathBacklogLimit].
///
/// Both decisions need somewhere better to go: with one route, the slow path
/// is still the only one, and re-sending just the tail over it is cheaper than
/// re-uploading everything over it.
extension _PathBacklog on AsrService {
  int _unackedAudioMs(int capturedChunks) => unackedAudioMs(
        ackedSeq: _ackedAudioSeq,
        capturedChunks: capturedChunks,
        capturedBytes: _bufferedBytes,
        bytesPerSecond: AsrService._pcmBytesPerSecond,
      );

  /// Record server ack progress. [reset] marks a fresh socket's `started`/
  /// `resumed` ack, restarting the stall clock for that socket's session.
  void _noteAsrAckProgress({bool reset = false}) {
    final session = _session;
    if (session == null) return;
    final now = DateTime.now();
    session.lastAckProgressAt = now;
    if (reset) session.socketReadyAt = now;
  }

  /// While recording: leave a route whose backlog passed the limit AND whose
  /// ack progress stalled past [kPathBacklogAckStall], once per dictation,
  /// through ordinary mid-stream failover (which replays from the spool).
  ///
  /// Ack stall is measured separately from unacked audio ms: unacked audio
  /// counts spooled chunks behind the 2 s send window and crosses 4 s after
  /// ~2 s of stall. Recent `warming` heartbeats excuse cold/re-placement loads
  /// even after a partial; 8 s of silence exceeds the router's own 5 s warm
  /// failover so we let the router replace a stalled engine before leaving it.
  void _maybeLeaveBackloggedPath(DictationSession session) {
    if (!identical(_session, session) ||
        session.backlogFailoverSpent ||
        !_isRecording) {
      return;
    }
    final ep = _currentEndpoint;
    if (ep == null) return;
    final backlogMs = _unackedAudioMs(_capturedChunkCount);
    if (backlogMs < kPathBacklogLimit.inMilliseconds) return;

    final now = DateTime.now();
    final lastWarming = _harmony.lastWarmingAt;
    final warmingRemainingMs = lastWarming != null &&
            now.difference(lastWarming) < kPathBacklogWarmingGrace
        ? kPathBacklogWarmingGrace.inMilliseconds -
            now.difference(lastWarming).inMilliseconds
        : 0;
    final lastAck = session.lastAckProgressAt ?? session.socketReadyAt;
    final stallMs = lastAck == null
        ? kPathBacklogAckStall.inMilliseconds
        : now.difference(lastAck).inMilliseconds;
    final int stallRemainingMs = (kPathBacklogAckStall.inMilliseconds - stallMs)
        .clamp(0, kPathBacklogAckStall.inMilliseconds);
    final readyTransport =
        session.transport == TransportState.streaming && _protocolReady;
    final alternatives = _eligibleRanked(excludeKey: ep.id);

    if (warmingRemainingMs > 0 || !readyTransport || stallRemainingMs > 0) {
      // Bounded recheck chain for a burst of captured audio: wakes when both
      // the 8 s ack stall and warming grace have elapsed, and re-arms at >=1 s
      // spacing if it fires during a later warming frame, non-streaming
      // transport or handshake. Never spins while no eligible alternative
      // exists, and stops on session end, dispose or backlogFailoverSpent.
      if (alternatives.isNotEmpty) {
        final maxMs = [warmingRemainingMs, stallRemainingMs]
            .reduce((a, b) => a > b ? a : b);
        if (session.backlogRecheckTimer == null) {
          final wait = Duration(milliseconds: maxMs + 50);
          session.backlogRecheckTimer = Timer(
              wait < const Duration(seconds: 1) ? const Duration(seconds: 1) : wait,
              () {
            session.backlogRecheckTimer = null;
            _maybeLeaveBackloggedPath(session);
          });
        }
      }
      return;
    }
    if (alternatives.isEmpty) return;
    session.backlogRecheckTimer?.cancel();
    session.backlogRecheckTimer = null;
    session.backlogFailoverSpent = true;
    _telemetry('warn', 'asr.failover', 'backlog_failover', {
      'ep': ep.toString(),
      'backlog_ms': backlogMs,
      'ack_stall_ms': stallMs,
      'ack_seq': _ackedAudioSeq,
      'captured_chunks': _capturedChunkCount,
      'session_id': session.sessionId,
    });
    // The engine answering `warming` earlier on this socket would make the
    // failover retry this same route as a service delay. The route is the
    // problem here, not the service: forget that answer so it is excluded.
    _harmony.newSocket();
    unawaited(_handleWsDisconnect(reason: 'path_backlog'));
  }

  /// After the flush: an uncovered final with this much audio still unsent
  /// skips the reissue ONLY when an eligible alternative exists. A reissue goes
  /// back to the route holding the stop, which is the route that could not
  /// deliver the audio; batch goes to an eligible route instead. With every
  /// alternative quarantined or cooling, run the bounded reissue instead.
  bool _skipReissueForBacklog(DictationSession session) {
    final missingMs = _unackedAudioMs(session.finalCapturedSeq);
    if (missingMs < kPathBacklogLimit.inMilliseconds) return false;
    final ep = _currentEndpoint;
    if (ep == null || _eligibleRanked(excludeKey: ep.id).isEmpty) return false;
    _stopReissueAttempted = true;
    _stopReissueOutcome = 'skipped_path_backlog';
    _telemetry('warn', 'asr.capture', 'stop_reissue_skipped', {
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'reason': 'path_backlog',
      'missing_audio_ms': missingMs,
      'ep': ep.toString(),
    });
    return true;
  }
}
