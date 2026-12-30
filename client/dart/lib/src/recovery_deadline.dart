part of '../asr_client.dart';

extension AsrRecoveryDeadlineTesting on AsrService {
  /// Fire a test's deadline without waiting out the real one.
  @visibleForTesting
  void debugExpireRecoveryDeadlineForTest() {
    final session = _session;
    if (session == null) return;
    _recoveryDeadlineTimer?.cancel();
    _onRecoveryDeadline(session, _streamGeneration, Duration.zero);
  }
}

extension _RecoveryDeadline on AsrService {
  /// A deadline that may escalate but may NOT commit.
  ///
  /// This timer only transfers finalization ownership to batch recovery or the
  /// bounded stop reissue — it never promotes a partial. Re-armed by load
  /// progress (`warming`) and the first partial after stop.
  void _armRecoveryDeadline(DictationSession session, {Duration? delay}) {
    _recoveryDeadlineTimer?.cancel();
    var effective =
        delay ??
        (_lastPartialText.isEmpty
            ? AsrService._noPartialRecoveryDeadline
            : AsrService._coverageRecoveryDeadline);
    if (delay == null && !_protocolReady) {
      // Stop landed while the handshake was still in flight. The clock should
      // start when the server can actually hear us, not when the user tapped.
      effective += AsrService._stopHandshakeGrace;
    }
    final generation = _streamGeneration;
    _recoveryDeadlineTimer = Timer(
      effective,
      () => _onRecoveryDeadline(session, generation, effective),
    );
  }

  void _onRecoveryDeadline(
    DictationSession session,
    int generation,
    Duration delay,
  ) {
    _recoveryDeadlineTimer = null;
    if (generation != _streamGeneration) return;
    if (!identical(_session, session)) return;
    if (session.isFinalized) return;
    if (session.owner == FinalizationOwner.batch ||
        _stopReissueOutcome == 'pending') {
      return;
    }
    final answered = _harmony.socketAnswered;
    _telemetry('warn', 'asr.capture', 'coverage_deadline_expired', {
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'waited_ms': delay.inMilliseconds,
      'had_partial': _lastPartialText.isNotEmpty,
      'service_answered': answered,
      'ack_seq': _ackedAudioSeq,
      'final_captured_seq': session.finalCapturedSeq,
    });
    final failedEp = _currentEndpoint;
    // An answer (`warming`/`unavailable`) or a partial proves the route carries
    // service traffic. Only an unanswered, unproductive path is a path failure.
    if (failedEp != null && !answered && _lastPartialText.isEmpty) {
      _recordAsrPathFailure(failedEp, 'ws_final_timeout');
    }
    if (session.transport == TransportState.recovering) {
      // Disconnect handling already owns reconnecting this session: hand off to
      // atomic batch ownership instead of opening a competing socket mid-retry.
      _enterBatchRecovery('coverage_deadline_reconnecting');
      return;
    }
    // Try the CHEAP recovery first: reissue the same stop so the engine can
    // replay its cached finalization before we re-upload audio.
    unawaited(_reissueStopThenRecover(session, 'coverage_deadline'));
  }
}
