part of '../asr_client.dart';

/// What the speech service said about the engine behind an endpoint it
/// answered from.
///
/// Field log 1796354767682 (2026-12-04): both relays were reachable the whole
/// time, and YakGrid answered every dictation, first with `warming` while a
/// cold unit loaded, then with `{"type":"error","error":"unavailable"}` when no
/// unit could serve. The client read each answer as a dead path: it
/// quarantined both relays for five minutes, the route line said "no engine
/// reachable", failover "exhausted" after two attempts and the dictation ended
/// `recognition_blocked`. An answer is not an outage. Only a failure to reach
/// the endpoint (connect, TLS, a socket that never says anything) is.
enum AsrEngineAnswer {
  /// Nothing to report: an engine is serving, or no answer has come yet.
  ready,

  /// The service is reachable and loading an engine for this dictation.
  warming,

  /// The service is reachable and said no engine can serve right now. The
  /// audio is held and the request is retried at [AsrEngineState.retryAt].
  unavailable,
}

/// Whether a `warming` frame from a socket whose first `warming` arrived
/// [warmingAge] ago still extends a post-stop recovery wait. Pure so the 45 s
/// ceiling boundary can be tested without a 45 s real-time sleep.
@visibleForTesting
bool warmingExtendsPostStopDeadline(Duration warmingAge) =>
    warmingAge < AsrService._maxWarmingRecoveryWindow;

@immutable
class AsrEngineState {
  final AsrEngineAnswer answer;

  /// When the next automatic attempt runs ([AsrEngineAnswer.unavailable]).
  final DateTime? retryAt;

  const AsrEngineState(this.answer, {this.retryAt});

  static const ready = AsrEngineState(AsrEngineAnswer.ready);

  @override
  bool operator ==(Object other) =>
      other is AsrEngineState &&
      other.answer == answer &&
      other.retryAt == retryAt;

  @override
  int get hashCode => Object.hash(answer, retryAt);
}

/// Wait before retrying after an `unavailable` answer. The service's own
/// `retryAfterS` is honoured but capped: the person is still talking, the
/// audio is spooled, and a fresh attempt is cheap (the router re-places it),
/// so waiting the router's default 30 s would only delay the first word.
@visibleForTesting
Duration yakgridRetryDelay(int? retryAfterS, int attempt) {
  final backoff = 1 << attempt.clamp(0, 3); // 1, 2, 4, 8 s
  final asked = retryAfterS ?? backoff;
  return Duration(seconds: asked.clamp(1, 8));
}

/// Between-pass sleep after a service-unavailable batch pass: the service's
/// `yakgridRetryDelay` floor, raised (never lowered) to the EARLIEST remaining
/// endpoint cooldown plus a 50 ms margin. Waking at the earliest cooldown gives
/// a fresh pass with `ready` non-empty; `orderBatchPassEndpoints` skips every
/// endpoint still cooling at that instant. Never sleeps below any single
/// endpoint's retry delay when only that endpoint is retrying, and never
/// re-POSTs a still-cooling endpoint while another is ready.
@visibleForTesting
Duration batchServiceRetrySleep({
  required int refusal,
  required int attempt,
  required Map<String, DateTime> unavailableUntil,
  required DateTime now,
}) {
  var delay = yakgridRetryDelay(refusal > 0 ? refusal : null, attempt);
  final coolingMs = unavailableUntil.values
      .map((until) => until.difference(now).inMilliseconds)
      .where((ms) => ms > 0)
      .toList()
    ..sort();
  if (coolingMs.isNotEmpty && coolingMs.first + 50 > delay.inMilliseconds) {
    delay = Duration(milliseconds: coolingMs.first + 50);
  }
  return delay;
}

/// Whether [delay] fits strictly inside `deadline - 500 ms` so the sleep never
/// reaches or crosses `_batchDeadline`.
@visibleForTesting
bool batchRetrySleepFitsBudget(Duration delay, DateTime? deadline, DateTime now) =>
    deadline == null ||
    now.add(delay).isBefore(deadline.subtract(const Duration(milliseconds: 500)));

/// Per-socket and per-dictation record of what YakGrid answered.
class _YakGridTrack {
  /// The current socket carried a `warming` frame (reset per socket).
  DateTime? socketWarmingAt;

  /// The LAST `warming` frame on the current socket (every frame, not first).
  /// Reset in [newSocket] so an old socket's warmer never exempts its replacement.
  DateTime? lastWarmingAt;

  /// The current socket carried an `unavailable` error; its `retryAfterS`
  /// (or 0 when it named none). Reset per socket.
  int? socketRefusal;

  /// Automatic retries after an `unavailable` answer this dictation.
  int retries = 0;

  /// Bounded: 8 attempts at <= 8 s apart is about a minute of a person
  /// talking before the stream gives up to batch recovery at stop.
  static const int maxRetries = 8;

  /// Batch-path answers: the last `unavailable` this batch pass saw.
  int? batchRefusal;

  /// Bounded the same way for the held capture after stop (rule 10).
  static const int maxBatchRetries = 4;

  AsrEngineState state = AsrEngineState.ready;
  void Function(AsrEngineState state)? listener;

  bool get socketAnswered => socketWarmingAt != null || socketRefusal != null;

  void newSocket() {
    socketWarmingAt = null;
    lastWarmingAt = null;
    socketRefusal = null;
  }
}

extension _YakGridAnswers on AsrService {
  void _setEngineState(AsrEngineState next) {
    if (_yakgrid.state == next) return;
    _yakgrid.state = next;
    try {
      _yakgrid.listener?.call(next);
    } catch (_) {
      // Diagnostics must never affect recording.
    }
  }

  void _resetYakGridForDictation() {
    _yakgrid
      ..newSocket()
      ..retries = 0
      ..batchRefusal = null;
    _setEngineState(AsrEngineState.ready);
  }

  /// YakGrid's own frames. Returns true when [type] was one of them.
  /// A partial or final is proof an engine serves: the state returns to ready.
  bool _onYakGridFrame(String? type, Map<String, dynamic> data) {
    if (type == 'partial' || type == 'final') {
      _setEngineState(AsrEngineState.ready);
      return false;
    }
    if ((type == 'started' || type == 'resumed') &&
        _yakgrid.state.answer == AsrEngineAnswer.unavailable) {
      // The retry reached the service again; what it says next is the state.
      _setEngineState(AsrEngineState.ready);
      return false;
    }
    if (type == 'warming') {
      final warmingNow = DateTime.now();
      _yakgrid.socketWarmingAt ??= warmingNow;
      _yakgrid.lastWarmingAt = warmingNow;
      _setEngineState(const AsrEngineState(AsrEngineAnswer.warming));
      _telemetry('info', 'asr.protocol', 'warming', {
        'ep': _currentEndpoint?.toString(),
        'elapsed_ms': _intField(data, 'elapsedMs'),
        'expected_ms': _intField(data, 'expectedMs'),
      });
      // A load in progress is progress: the no-partial watchdog must not read
      // it as a stalled path and fail over (which re-places and loads again).
      _scheduleNoPartialFailoverWatchdog(force: true);
      // Post-stop cold load: heartbeats are progress on the same finalization.
      // Re-arm the silence window while within the bounded warming horizon.
      final postStopSession = _session;
      final firstWarmingAt = _yakgrid.socketWarmingAt;
      if (_awaitingFinal &&
          postStopSession != null &&
          !postStopSession.isFinalized &&
          firstWarmingAt != null &&
          warmingExtendsPostStopDeadline(
              DateTime.now().difference(firstWarmingAt))) {
        _armRecoveryDeadline(postStopSession);
      }
      return true;
    }
    if (type == 'error') {
      final retryS = _intField(data, 'retryAfterS');
      _yakgrid.socketRefusal = retryS ?? 0;
      _telemetry('warn', 'asr.protocol', 'service_refused', {
        'ep': _currentEndpoint?.toString(),
        'error': data['error']?.toString(),
        'retry_after_s': retryS,
      });
      return true;
    }
    return false;
  }

  /// A socket closed after YakGrid answered on it: the endpoint is reachable
  /// and must not be quarantined. Returns the delay before the next attempt,
  /// or null once the bounded retries are spent (the caller then takes its
  /// ordinary failover path, which ends in batch recovery with audio kept).
  Duration? _yakgridRetryAfterDrop(AsrEndpoint? ep) {
    if (!_yakgrid.socketAnswered) return null;
    if (_yakgrid.retries >= _YakGridTrack.maxRetries) {
      _telemetry('warn', 'asr.failover', 'service_retries_spent', {
        'ep': ep?.toString(),
        'retries': _yakgrid.retries,
      });
      return null;
    }
    final delay = yakgridRetryDelay(
        (_yakgrid.socketRefusal ?? 0) > 0 ? _yakgrid.socketRefusal : null,
        _yakgrid.retries);
    _yakgrid.retries++;
    _setEngineState(AsrEngineState(AsrEngineAnswer.unavailable,
        retryAt: DateTime.now().add(delay)));
    _telemetry('info', 'asr.failover', 'service_retry_scheduled', {
      'ep': ep?.toString(),
      'warming': _yakgrid.socketWarmingAt != null,
      'refused': _yakgrid.socketRefusal != null,
      'delay_ms': delay.inMilliseconds,
      'retry': _yakgrid.retries,
      'attempt': _yakgrid.retries,
      'buffered_audio_ms': _bufferedAudioDurationMs,
    });
    return delay;
  }

  /// Batch recovery of the held capture, retried while the service answers
  /// `unavailable` (reachable, no engine yet) instead of ending the dictation
  /// `recognition_blocked` with audio nobody resends. Bounded by
  /// [_YakGridTrack.maxBatchRetries]; all passes share the dictation's one
  /// batch deadline and never sleep past it. Any other failure ends it as
  /// before, with the spool kept.
  Future<String?> _batchWithServiceRetries(
      DictationSession session, AsrEndpoint? failedEp) async {
    final deadline = _batchDeadline;
    for (var attempt = 0;; attempt++) {
      _yakgrid.batchRefusal = null;
      final text = await _httpFallbackTranscribe(deprioritize: failedEp);
      if (text != null && text.trim().isNotEmpty) {
        _setEngineState(AsrEngineState.ready);
        return text;
      }
      final refusal = _yakgrid.batchRefusal;
      if (refusal == null || !identical(_session, session)) return text;
      if (attempt >= _YakGridTrack.maxBatchRetries) {
        _telemetry('warn', 'asr.batch', 'service_retries_spent', {
          'session_id': session.sessionId,
          'retries': attempt,
        });
        return text;
      }
      final now = DateTime.now();
      final delay = batchServiceRetrySleep(
        refusal: refusal,
        attempt: attempt,
        unavailableUntil: session.batchUnavailableUntil,
        now: now,
      );
      // Never sleep to or past _batchDeadline: stop retrying now so
      // _runBatchRecovery reports its explicit blocked outcome early. Never
      // substitute a shorter sleep that would re-POST still-cooling endpoints.
      if (!batchRetrySleepFitsBudget(delay, deadline, now)) {
        _telemetry('warn', 'asr.batch', 'service_retries_spent', {
          'session_id': session.sessionId,
          'retries': attempt,
          'reason': 'deadline_would_be_exceeded',
        });
        return text;
      }
      _setEngineState(AsrEngineState(AsrEngineAnswer.unavailable,
          retryAt: now.add(delay)));
      _telemetry('info', 'asr.batch', 'service_retry_scheduled', {
        'session_id': session.sessionId,
        'delay_ms': delay.inMilliseconds,
        'retry': attempt + 1,
        'attempt': attempt + 1,
        'audio_ms': _bufferedAudioDurationMs,
      });
      await Future<void>.delayed(delay);
      if (!identical(_session, session)) return null;
    }
  }

  /// Moved here from asr_client.dart. A `warming` answer re-arms it, so a cold
  /// load is not mistaken for a stall. Bounded: a load that has warmed for
  /// over a minute is treated as a stall like any other silence.
  void _scheduleNoPartialFailoverWatchdog({bool force = false, Duration? delay}) {
    if (!_isRecording || _awaitingFinal || _gotFinal) return;
    if (_lastPartialText.isNotEmpty) return;
    if (!force && _noPartialFailoverTimer != null) return;
    _noPartialFailoverTimer?.cancel();
    final generation = _streamGeneration;
    final ep = _currentEndpoint;
    if (ep == null) return;
    // With an alternative, silence fails over; with none, only YakGrid's own
    // answer (warming) gives the watchdog something to wait for.
    if (pickBest(exclude: ep) == null && _yakgrid.socketWarmingAt == null) return;
    _noPartialFailoverTimer = Timer(delay ?? AsrService._noPartialFailoverDelay, () {
      _noPartialFailoverTimer = null;
      final remaining = noPartialWatchdogRemaining(speechOnsetAt: _onset.at,
          now: DateTime.now(), delay: AsrService._noPartialFailoverDelay);
      if (remaining != null && generation == _streamGeneration) {
        return _scheduleNoPartialFailoverWatchdog(delay: remaining);
      }
      final warmingAt = _yakgrid.socketWarmingAt;
      if (warmingAt != null &&
          generation == _streamGeneration &&
          DateTime.now().difference(warmingAt) < const Duration(seconds: 60)) {
        return _scheduleNoPartialFailoverWatchdog(force: true);
      }
      if (generation != _streamGeneration ||
          !_isRecording ||
          _awaitingFinal ||
          _gotFinal ||
          _lastPartialText.isNotEmpty ||
          _bufferedBytes < AsrService._noPartialFailoverMinBytes ||
          _currentEndpoint != ep) {
        return;
      }
      _telemetry('warn', 'asr.failover', 'no_partial_timeout', {
        'ep': ep.toString(),
        'buffered_bytes': _bufferedBytes,
        'buffered_audio_ms': _bufferedAudioDurationMs,
        'timeout_ms': AsrService._noPartialFailoverDelay.inMilliseconds,
      });
      unawaited(_handleWsDisconnect(reason: 'no_partial_timeout'));
    });
  }

  void _cancelNoPartialFailoverWatchdog() {
    _noPartialFailoverTimer?.cancel();
    _noPartialFailoverTimer = null;
  }
}
