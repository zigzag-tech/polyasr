part of '../asr_client.dart';

/// A dead or half-open socket can hold `close()` open forever (observed on voice-host:
/// a failed failover's `IOWebSocketChannel` after `.ready` timed out). Teardown stops
/// waiting after this bound and goes on to batch recovery / the next state.
const Duration kSocketTeardownTimeout = Duration(seconds: 2);

Future<void> _closeSocketBounded(StreamSubscription? sub, AsrTransportChannel? channel) async {
  final pending = <Future<void>>[
    if (sub != null) sub.cancel(),
    if (channel != null) channel.close(),
  ];
  try {
    await Future.wait(pending).timeout(kSocketTeardownTimeout);
  } catch (e) {
    developer.log('socket teardown did not finish cleanly: $e', name: 'AsrService');
  }
}

/// Ending a recording without touching the next one, which may start before the end is done:
/// the server's `done` follows the final words, and sockets take their time to close.
extension _Teardown on AsrService {
  Future<void> _closeWebSocketQuietly() async {
    final sub = _wsSub, channel = _wsChannel;
    _wsSub = null;
    _wsChannel = null;
    await _closeSocketBounded(sub, channel);
  }

  /// Everything that belongs to this recording is let go before the first wait. After that a
  /// new recording may own the fields.
  Future<void> _cleanup({bool notifyDone = true}) async {
    _isRecording = false;
    _streamGeneration++;
    _awaitingFinal = false;
    _session?.disposeTimers();
    _session = null;
    _recoveryDeadlineTimer?.cancel();
    _recoveryDeadlineTimer = null;
    _cancelNoPartialFailoverWatchdog();
    _pcmStallTimer?.cancel();
    _lastPartialText = '';
    _gotFinal = false;
    _firstPcmAt = null;
    _recordedFirstPartialLatency = false;
    _resetProtocolSession();
    _context = null;
    _savePath = null;
    _failoverCount = 0;
    _resetHarmonyForDictation();
    _currentEndpoint = null;
    final audio = _audioSub, messages = _wsSub, socket = _wsChannel;
    _audioSub = null;
    _wsSub = null;
    _wsChannel = null;

    await (_closingCapture = () async {
      await _disposeSpool();
      await audio?.cancel();
      await _recorder.stop();
    }());
    await _closeSocketBounded(messages, socket);

    // NOTE: `_cleanup` deliberately has no partial-promotion branch any more.
    // It used to call `onFinal(_lastPartialText)` whenever teardown found a
    // partial and no final — a guess presented to the caller as the utterance.
    // Producing a transcript is now the arbitration gate's job alone.
    if (notifyDone) onDone?.call();
  }

  /// Before a recording takes over the fields: hear nothing more from the last one's server,
  /// and wait for its microphone, but not for its socket.
  Future<void> _leaveLastRecording() async {
    final messages = _wsSub, socket = _wsChannel;
    _wsSub = null;
    _wsChannel = null;
    unawaited(messages?.cancel());
    unawaited(socket?.close());
    try {
      await _closingCapture;
    } catch (_) {
      // Reported by the cleanup that owns it.
    }
  }
}
