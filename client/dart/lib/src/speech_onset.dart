/// Speech-onset detection over the capture stream, moved out of
/// `asr_client.dart` verbatim (size ratchet) apart from its field names.
library;

import 'dart:typed_data';

class SpeechOnsetDetector {
  /// When the first chunk containing speech arrived; null until then.
  DateTime? at;
  double? _floor;
  int _samples = 0;

  void reset() {
    at = null;
    _floor = null;
    _samples = 0;
  }

  /// Timestamp the first chunk that actually contains speech.
  ///
  /// PURELY OBSERVATIONAL — it must never gate capture or sending. Audio is
  /// spooled and streamed identically whether or not this fires; a wrong guess
  /// costs one telemetry field, never a word of the user's speech. It also
  /// paces the no-partial failover watchdog (`noPartialWatchdogRemaining`):
  /// an onset that never fires only postpones a failover, and the stop's
  /// recovery deadline still bounds the dictation.
  ///
  /// WHY: `first_partial_ms` is measured from the first PCM chunk, i.e. from the
  /// moment the microphone opens. The pause between tapping and actually
  /// speaking therefore lands INSIDE the latency number. Measured against the
  /// live server, leading silence passes through one-for-one — 0s/1s/2s of
  /// silence produced 711ms/1698ms/2764ms — while latency from speech onset
  /// stayed ~700ms throughout. Without this field the metric reads as multi-
  /// second system latency when the system was never slow.
  void note(Uint8List chunk) {
    if (at != null || chunk.length < 2) return;
    // Mean absolute amplitude over PCM16LE mono, subsampled — this runs on the
    // capture hot path, and only until onset is found.
    var sum = 0;
    var count = 0;
    for (var i = 0; i + 1 < chunk.length; i += 64) {
      final sample = (chunk[i + 1] << 8) | chunk[i];
      final signed = sample >= 0x8000 ? sample - 0x10000 : sample;
      sum += signed.abs();
      count++;
    }
    if (count == 0) return;
    final level = sum / count;
    const minSpeechLevel = 220.0; // ~0.7% of full scale

    // Speech must be detectable in the FIRST chunk. An earlier version spent the
    // opening 3 chunks building a noise floor before it would report anything,
    // which put a hard ~300 ms floor under the metric — and the field promptly
    // showed it: every observed onset landed in 299-400 ms, i.e. pinned at the
    // detector's own warmup, for a user who was in fact speaking immediately.
    // A metric that cannot return a small number will invent a pause that isn't
    // there, which is precisely the error it exists to prevent.
    //
    // So the absolute threshold decides on its own, and the noise floor is only
    // an ADDITIONAL guard once quiet chunks have actually established one.
    final floor = _floor;
    if (level > minSpeechLevel && (floor == null || level > floor * 3)) {
      at = DateTime.now();
      return;
    }
    // Not speech — fold it into the floor, so a noisy room raises the bar.
    _floor = floor == null
        ? level
        : (floor * _samples + level) / (_samples + 1);
    _samples++;
  }
}
