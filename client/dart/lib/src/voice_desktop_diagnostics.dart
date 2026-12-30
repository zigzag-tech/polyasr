/// Pure helpers for desktop voice failure copy and content-free diagnostics.
/// Kept free of Flutter and Rust imports so `dart compile exe` on `tool/voice_host.dart`
/// stays pure Dart AOT and tests can load them without initializing `RustLib`.
library;

import '../asr_client.dart';

/// PCM16 peak at or below this (full scale 32767, about -72 dBFS) is mute/noise floor:
/// a muted Windows capture endpoint delivered peak 1 on zz-lion.
const int kSilentMicPeakThreshold = 8;

String get kVoiceNoNetwork => voiceText('No network. Connect to Wi-Fi and try again.', '没有网络。请连接 Wi-Fi 后重试。');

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

/// A tap, by someone who expects press-once-and-talk: the key was let go before the microphone
/// had delivered enough sound to hold a word. [listeningAtMs] is when its first audio came, null
/// when none had. A longer hold without audio is a microphone problem, which has its own words.
bool voiceKeyTapped({required int heldMs, int? listeningAtMs}) =>
    heldMs < 1000 && (listeningAtMs == null || heldMs - listeningAtMs < 250);

String _clip(String text, int max) => text.length <= max ? text : '${text.substring(0, max - 1)}…';

bool _looksLikeCode(String why) => RegExp(r'^[a-z0-9]+(_[a-z0-9]+)+$').hasMatch(why);

/// What the floating panel shows after `✕`. Never returns an internal code; full detail
/// stays in `log.txt` and the hub outcome's `error`/`batchError`. [offline]: no network is up.
String voiceFailureText(String why, {int? inputPeak, BatchRecoveryDiagnosis? batch, bool offline = false}) {
  if (why.startsWith('microphone:')) {
    final detail = why.substring('microphone:'.length).trim();
    final failed = voiceText('Microphone could not start', '麦克风无法启动');
    return detail.isEmpty ? failed : _clip('$failed${voiceText(': ', '：')}$detail', 110);
  }
  if (why == 'the microphone did not start') return voiceText('Microphone could not start', '麦克风无法启动');
  if (why.startsWith('speech servers are still loading')) {
    return voiceText('Speech servers are still loading', '语音服务器仍在加载');
  }
  if (why == 'the hub offered no speech server') return voiceText(why, '没有可用的语音服务器');
  if (why == 'speech servers did not finish') return voiceText(why, '语音服务器没有完成识别');

  final peak = batch?.peak ?? inputPeak;
  final afterCapture = batch != null ||
      why == 'no speech heard' ||
      _recoveryCodes.contains(why) ||
      _connectionCodes.contains(why);
  if (afterCapture && peak != null && peak <= kSilentMicPeakThreshold) {
    return voiceText('Microphone is muted or silent', '麦克风已静音或没有声音');
  }

  // An empty batch is a server's answer, so that recording did get through.
  if (offline && batch?.kind != 'empty' && (afterCapture || _looksLikeCode(why))) return kVoiceNoNetwork;

  if (why == 'no speech heard' || batch?.kind == 'empty') return voiceText('No speech heard', '没有听到说话');
  if (_connectionCodes.contains(why)) {
    return voiceText('Speech server connection failed — try again', '语音服务器连接失败，请重试');
  }
  if (_recoveryCodes.contains(why)) {
    return voiceText('Speech server did not finish — try again', '语音服务器没有完成识别，请重试');
  }
  if (_looksLikeCode(why)) return voiceText('Dictation failed — try again', '听写失败，请重试');
  return _clip(why, 110);
}

/// The subset of `AsrService` telemetry ctx that never holds transcript words.
Map<String, Object?> asrTelemetryLogFields(Map<String, Object?> ctx) => {
  for (final key in const ['ep', 'reason', 'rejection', 'batchKind', 'inputPeak', 'inputRms', 'status'])
    key: ?ctx[key],
};

const _voiceInfoTelemetryEvents = {
  'http_batch_begin',
  'http_batch_ok',
  'service_retry_scheduled',
};

const _voiceInfoTelemetryKeys = [
  'ep', 'status', 'attempt', 'retry', 'delay_ms', 'ms', 'chars',
  'bytes', 'has_context', 'warming', 'refused', 'audio_ms', 'buffered_audio_ms', 'reason',
];

/// One content-free `asr` log entry, or null when this telemetry is not logged.
///
/// Non-info events keep the existing whitelist. Only whitelisted batch/retry
/// progress info events pass, and those are filtered through a strict key list
/// so a future context field (`text`, `partial`, `preview`, `context`) cannot
/// leak words into `log.txt`. Matches `_logTelemetry` in `tool/voice_host.dart`.
Map<String, Object?>? voiceAsrTelemetryLogEntry(
    String level, String msg, Map<String, Object?> ctx) {
  final infoWhitelisted = _voiceInfoTelemetryEvents.contains(msg);
  if (level == 'info' && !infoWhitelisted) return null;
  final fields = level == 'info'
      ? {for (final k in _voiceInfoTelemetryKeys) k: ?ctx[k]}
      : asrTelemetryLogFields(ctx);
  return {'level': level, 'msg': msg, ...fields};
}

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
