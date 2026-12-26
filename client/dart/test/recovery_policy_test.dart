// Pure decisions, kept as unit tests: no lane holds a microphone open in
// silence past the watchdog delay against a second engine.
import 'package:asr_client/src/recovery_policy.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  const delay = Duration(seconds: 10);
  final t0 = DateTime(2026, 9, 23, 12);

  test('silence before speaking never fires the no-partial watchdog', () {
    // Counting from transport-up failed a user over — replaying every chunk to
    // another engine — for tapping the mic and pausing to think.
    expect(
      noPartialWatchdogRemaining(
        speechOnsetAt: null,
        now: t0.add(const Duration(minutes: 1)),
        delay: delay,
      ),
      delay,
    );
  });

  test('the delay is measured from speech onset', () {
    expect(
      noPartialWatchdogRemaining(
        speechOnsetAt: t0,
        now: t0.add(const Duration(seconds: 4)),
        delay: delay,
      ),
      const Duration(seconds: 6),
    );
    expect(
      noPartialWatchdogRemaining(
        speechOnsetAt: t0,
        now: t0.add(delay),
        delay: delay,
      ),
      isNull,
    );
  });

  test('an engine short of the frontier lacked audio; one at it did not', () {
    // ackedSeq is an inclusive index, finalCapturedSeq a count.
    expect(engineLackedAudio(1, 3), isTrue);
    expect(engineLackedAudio(2, 3), isFalse);
  });
}
