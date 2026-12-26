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

  /// While recording: leave a route whose backlog passed the limit, once per
  /// dictation, through the ordinary mid-stream failover (which replays the
  /// spool to the next route). Waiting until the flush had already decided the
  /// outcome in the field case. A route still warming up before its first
  /// partial is excused: a cold engine falls behind and then catches up.
  void _maybeLeaveBackloggedPath(DictationSession session) {
    if (session.backlogFailoverSpent || !_isRecording) return;
    if (session.transport != TransportState.streaming || !_protocolReady) return;
    if (_harmony.socketWarmingAt != null && _lastPartialText.isEmpty) return;
    final ep = _currentEndpoint;
    if (ep == null) return;
    final backlogMs = _unackedAudioMs(_capturedChunkCount);
    if (backlogMs < kPathBacklogLimit.inMilliseconds) return;
    if (pickBest(exclude: ep) == null) return;
    session.backlogFailoverSpent = true;
    _telemetry('warn', 'asr.failover', 'backlog_failover', {
      'ep': ep.toString(),
      'backlog_ms': backlogMs,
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
  /// skips the reissue. A reissue goes back to the route holding the stop,
  /// which is the route that could not deliver the audio; batch goes to the
  /// best route instead (field: a 5 s timeout, then batch anyway).
  bool _skipReissueForBacklog(DictationSession session) {
    final missingMs = _unackedAudioMs(session.finalCapturedSeq);
    if (missingMs < kPathBacklogLimit.inMilliseconds) return false;
    final ep = _currentEndpoint;
    if (ep == null || pickBest(exclude: ep) == null) return false;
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
