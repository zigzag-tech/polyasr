// A microphone that stops delivering PCM mid-dictation is re-opened into the
// same session, and one that cannot be re-opened is reported — never silently
// recorded as a short, empty utterance (field log 1790557762802: 12 s held,
// 1.28 s captured). See lib/src/capture_watchdog.dart.

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;
  late int stalls;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-stall-');
    recorder = FakeRecorder();
    transports = FakeTransportFactory();
    service = AsrService(recorder: recorder, transportFactory: transports.call)
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot)
      ..endpoints = [AsrEndpoint('127.0.0.1', 65030)];
    stalls = 0;
    service.onCaptureStalled = () => stalls++;
  });

  tearDown(() async {
    service.dispose();
    if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
  });

  test(
      'a stream the platform ends mid-dictation is re-opened into the same '
      'session', () async {
    expect(await service.startStreaming(), isTrue);
    recorder.emit(pcm(2560, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    final session = service.session!;

    await recorder.endStreamUnprompted();
    await pumpUntil(() => recorder.startCount == 2,
        label: 'recorder re-opened');
    recorder.emit(pcm(2560, 2));
    await pumpUntil(() => session.capturedSeq == 2,
        label: 'audio after the re-open lands in the same spool');
    expect(identical(service.session, session), isTrue);
    expect(stalls, 0);
  });

  test('a stream that goes quiet is re-opened, and a dead mic is reported',
      () async {
    expect(await service.startStreaming(), isTrue);
    recorder.emit(pcm(2560, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    // No frames at all — not even silence frames — for longer than the
    // threshold, through every re-open.
    await pumpUntil(() => stalls == 1,
        timeout: const Duration(seconds: 10), label: 'stall reported');
    expect(recorder.startCount, 3, reason: 'original + two bounded re-opens');
    expect(service.isRecording, isTrue,
        reason:
            'the dictation is the user\'s to end; we only say the mic died');
  }, timeout: const Timeout(Duration(seconds: 20)));
}
