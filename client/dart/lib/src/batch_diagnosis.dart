/// Why batch recovery ended without covered text, as a content-free record.
///
/// `done_without_covered_final` with zero partials could mean the capture was
/// silent, the engine returned nothing, or the batch call itself failed; the
/// outcome row could not tell them apart. This carries the three discriminators
/// to `asr_outcomes`: what the batch call returned, how much audio it was given,
/// and how loud that audio was. INSTRUMENTATION ONLY: nothing here gates
/// capture, sending or the failed/empty classification.
library;

import 'dart:typed_data';

import 'batch_failure_note.dart';

/// Peak and RMS of the PCM16LE mono stream, accumulated chunk by chunk.
///
/// Every sample is read (16k/s at the 32 KB/s capture rate — trivial against
/// the spool write beside it), because a subsampled peak could miss a short
/// word and make a real capture look silent. Observational: never gates audio.
class InputLevel {
  int _peak = 0;
  double _sumSquares = 0;
  int _samples = 0;

  void reset() {
    _peak = 0;
    _sumSquares = 0;
    _samples = 0;
  }

  void note(Uint8List chunk) {
    final view = ByteData.sublistView(chunk);
    for (var i = 0; i + 1 < chunk.length; i += 2) {
      final s = view.getInt16(i, Endian.little);
      final a = s < 0 ? -s : s;
      if (a > _peak) _peak = a;
      _sumSquares += s * s;
      _samples++;
    }
  }

  /// Largest absolute sample, 0..32768; 0 when nothing was captured.
  int get peak => _peak;

  /// Root-mean-square sample value; 0 when nothing was captured.
  int get rms => _samples == 0 ? 0 : _sqrt(_sumSquares / _samples).round();

  static double _sqrt(double v) {
    if (v <= 0) return 0;
    var x = v;
    for (var i = 0; i < 40; i++) {
      x = (x + v / x) / 2;
    }
    return x;
  }
}

/// What the batch recovery attempt looked like. Values are a closed set the hub
/// whitelists (`VALID_BATCH_KINDS` in hub/src/asr-outcomes.ts).
class BatchRecoveryDiagnosis {
  /// `no_audio` (nothing spooled), `no_attempt` (no endpoint was tried: budget
  /// spent or the WAV could not be assembled), `error` (every attempt threw or
  /// got a non-200), `empty` (200, no text), `non_covering_text` (text the
  /// arbitration gate did not accept).
  final String kind;
  final int audioMs;
  final int bytes;
  final int peak;
  final int rms;

  /// Bounded, redacted failure line (endpoint + exception class/message or
  /// status); null when no attempt failed.
  final String? failure;

  const BatchRecoveryDiagnosis({
    required this.kind,
    required this.audioMs,
    required this.bytes,
    required this.peak,
    required this.rms,
    this.failure,
  });

  /// [text] is what batch returned (null: no endpoint produced a response);
  /// [attemptFailed] is whether any attempt got an error or a non-200.
  factory BatchRecoveryDiagnosis.from({
    required String? text,
    required bool attemptFailed,
    required int audioBytes,
    required int audioMs,
    required InputLevel level,
    String? failure,
  }) {
    final kind = audioBytes == 0
        ? 'no_audio'
        : text == null
            ? (attemptFailed ? 'error' : 'no_attempt')
            : text.trim().isEmpty
                ? 'empty'
                : 'non_covering_text';
    return BatchRecoveryDiagnosis(
      kind: kind,
      audioMs: audioMs,
      bytes: audioBytes,
      peak: level.peak,
      rms: level.rms,
      failure: failure == null ? null : redactBatchFailure(failure),
    );
  }

  /// The `asr_outcomes` report fields.
  Map<String, Object> toReport() => {
        'batchKind': kind,
        'batchAudioMs': audioMs,
        'batchBytes': bytes,
        'inputPeak': peak,
        'inputRms': rms,
        'batchError': ?failure,
      };
}
