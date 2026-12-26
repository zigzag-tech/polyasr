part of '../asr_client.dart';

/// A live dictation whose microphone stops delivering PCM.
///
/// Field log 1790557762802 (2026-09-27 20:48): the user held record for 12 s
/// and the spool got 1.28 s — the platform stream went quiet after 16 frames.
/// The listener had no `onDone`/`onError` and no gap check, so nothing noticed;
/// the empty transcript was the only symptom. The recorder emits a frame every
/// ~80 ms even in silence, so a gap of [_pcmStallThreshold] after the first
/// frame is a dead stream, not a pause. Arming latency before the first frame
/// is not judged here (`first_pcm_chunk` measures it).
///
/// Remedy: re-open the recorder into the SAME session and spool (bounded by
/// [_maxPcmRearms]); if that fails, say so through [AsrService.onCaptureStalled]
/// rather than let the user talk into a dead mic.
const Duration _pcmStallThreshold = Duration(seconds: 2);
const int _maxPcmRearms = 2;

extension _CaptureWatchdog on AsrService {
  void _subscribeCapture(
    Stream<Uint8List> stream,
    DictationSession session,
    void Function(Uint8List) onData, {
    bool armNow = false,
  }) {
    _audioSub = stream.listen(
      (data) {
        _armPcmStallTimer(session, onData);
        onData(data);
      },
      onError: (Object e) =>
          _onCaptureStall(session, onData, 'stream_error: $e'),
      // stopStreaming replaces this handler before it stops the recorder, so a
      // `done` that reaches here ended a capture nobody asked to end.
      onDone: () => _onCaptureStall(session, onData, 'stream_done'),
    );
    // A re-opened recorder is judged at once: it has already shown it arms.
    if (armNow) _armPcmStallTimer(session, onData);
  }

  void _armPcmStallTimer(
    DictationSession session,
    void Function(Uint8List) onData,
  ) {
    _pcmStallTimer?.cancel();
    _pcmStallTimer = Timer(
      _pcmStallThreshold,
      () => _onCaptureStall(session, onData, 'no_pcm'),
    );
  }

  bool _captureStillWanted(DictationSession session) =>
      identical(_session, session) && _isRecording && !session.stopRequested;

  Future<void> _onCaptureStall(
    DictationSession session,
    void Function(Uint8List) onData,
    String reason,
  ) async {
    _pcmStallTimer?.cancel();
    _pcmStallTimer = null;
    if (!_captureStillWanted(session)) return;
    _telemetry('error', 'asr.capture', 'pcm_stalled', {
      'session_id': session.sessionId,
      'reason': reason,
      'captured_chunks': session.capturedSeq,
      'rearms_used': _pcmRearms,
    });
    if (_pcmRearms >= _maxPcmRearms) {
      _telemetry('error', 'asr.capture', 'pcm_stall_unrecovered', {
        'session_id': session.sessionId,
        'captured_chunks': session.capturedSeq,
      });
      onCaptureStalled?.call();
      return;
    }
    _pcmRearms++;
    await _audioSub?.cancel();
    _audioSub = null;
    await _recorder.stop();
    if (!_captureStillWanted(session)) return;
    try {
      _subscribeCapture(await _recorder.startStream(), session, onData,
          armNow: true);
      _telemetry('warn', 'asr.capture', 'pcm_rearmed', {
        'session_id': session.sessionId,
        'rearms_used': _pcmRearms,
      });
    } catch (e) {
      _telemetry('error', 'asr.capture', 'pcm_rearm_failed', {
        'session_id': session.sessionId,
        'error': e.toString(),
      });
      onCaptureStalled?.call();
    }
  }
}
