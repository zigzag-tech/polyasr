/// Pure helpers for desktop voice failure copy and content-free diagnostics.
/// Kept free of Flutter and Rust imports so `dart compile exe` on `tool/voice_host.dart`
/// stays pure Dart AOT and tests can load them without initializing `RustLib`.
library;

import '../asr_client.dart';

/// PCM16 peak at or below this (full scale 32767, about -72 dBFS) is mute/noise floor:
/// a muted Windows capture endpoint delivered peak 1 on zz-lion.
const int kSilentMicPeakThreshold = 8;

const _recoveryCodes = {
  'done_without_covered_final',
  'uncovered_final',
  'stop_result_expired',
  'engine_acked_nothing',
};

const _connectionCodes = {
  'reissue_unanswered',
  'reissue_failed',
  'reissue_resume_failed',
  'failover_exhausted',
  'no_alternative',
  'handshake_failed',
};

String _clip(String text, int max) => text.length <= max ? text : '${text.substring(0, max - 1)}…';

bool _looksLikeCode(String why) => RegExp(r'^[a-z0-9]+(_[a-z0-9]+)+$').hasMatch(why);

/// What the floating panel shows after `✕`. Never returns an internal code; full detail
/// stays in `log.txt` and the hub outcome's `error`/`batchError`.
String voiceFailureText(String why, {int? inputPeak, BatchRecoveryDiagnosis? batch}) {
  if (why.startsWith('microphone:')) {
    final detail = why.substring('microphone:'.length).trim();
    return detail.isEmpty ? 'Microphone could not start' : _clip('Microphone could not start: $detail', 110);
  }
  if (why == 'the microphone did not start') return 'Microphone could not start';
  if (why.startsWith('speech servers are still loading')) return 'Speech servers are still loading';

  final peak = batch?.peak ?? inputPeak;
  final afterCapture = batch != null ||
      why == 'no speech heard' ||
      _recoveryCodes.contains(why) ||
      _connectionCodes.contains(why);
  if (afterCapture && peak != null && peak <= kSilentMicPeakThreshold) {
    return 'Microphone is muted or silent';
  }

  if (why == 'no speech heard' || batch?.kind == 'empty') return 'No speech heard';
  if (_connectionCodes.contains(why)) return 'Speech server connection failed — try again';
  if (_recoveryCodes.contains(why)) return 'Speech server did not finish — try again';
  if (_looksLikeCode(why)) return 'Dictation failed — try again';
  return _clip(why, 110);
}

/// The subset of `AsrService` telemetry ctx that never holds transcript words.
Map<String, Object?> asrTelemetryLogFields(Map<String, Object?> ctx) => {
  for (final key in const ['ep', 'reason', 'rejection', 'batchKind', 'inputPeak', 'inputRms', 'status'])
    key: ?ctx[key],
};

/// A stage string in the hub's `VALID_STAGES` set (`hub/src/asr-outcomes.ts`).
String voiceOutcomeStage(String why, {required bool hadBatchRecovery, required int partials}) {
  if (hadBatchRecovery) return 'batch_fallback';
  if (why.startsWith('speech servers') || why == 'the hub offered no speech server') return 'no_route';
  if (why.startsWith('microphone') || why == 'the microphone did not start') return 'start_error';
  if (why == 'no speech heard') return partials == 0 ? 'no_partials' : 'no_final';
  final lower = why.toLowerCase();
  if (lower.contains('handshake')) return 'handshake';
  if (_recoveryCodes.contains(why)) return 'no_final';
  if (_connectionCodes.contains(why)) return 'stream_ended';
  return 'unknown';
}

/// One `/v1/asr/outcomes` event. Only operational fields: no transcript, audio or path.
Map<String, Object?> voiceOutcomeEvent({
  required bool ok,
  required String why,
  required String? route,
  required String? endpoint,
  required int partials,
  required int durationMs,
  required int inputPeak,
  required int inputRms,
  String? finalSource,
  int? finalizeMs,
  int? firstPartialMs,
  int? transportReadyMs,
  int? speechOnsetMs,
  int? chunkBytes,
  String? stopReissue,
  String? requestId,
  BatchRecoveryDiagnosis? batch,
}) {
  final redactedWhy = redactBatchFailure(why);
  final error = redactedWhy.length > 200 ? redactedWhy.substring(0, 200) : redactedWhy;
  final batchError = batch?.failure == null ? null : redactBatchFailure(batch!.failure!);
  return {
    'outcome': ok ? 'ok' : 'failed',
    'stage': ok ? 'ok' : voiceOutcomeStage(why, hadBatchRecovery: batch != null, partials: partials),
    'route': ?route,
    'endpoint': ?endpoint,
    if (!ok) 'error': error,
    'partials': partials,
    'durationMs': durationMs,
    'finalSource': ?finalSource,
    'finalizeMs': ?finalizeMs,
    'firstPartialMs': ?firstPartialMs,
    'transportReadyMs': ?transportReadyMs,
    'speechOnsetMs': ?speechOnsetMs,
    'chunkBytes': ?chunkBytes,
    'stopReissue': ?stopReissue,
    'requestId': ?requestId,
    'inputPeak': inputPeak,
    'inputRms': inputRms,
    ...?batch?.toReport(),
    'batchError': ?batchError,
  };
}
