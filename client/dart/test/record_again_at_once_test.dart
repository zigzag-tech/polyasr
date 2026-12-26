// Dictating again the moment the last words arrive. The server's `done` for the first
// recording, and the cleanup it starts, came after the second one had begun and tore that down:
// its microphone stayed open with nobody listening and every later start was refused
// (found on the Mac build, 2026-12-11).

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/lane_fake_asr_engine.dart';
import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;

  // Each delay lands the second start at another point of the first one's teardown.
  for (final delay in const [null, 0, 1, 5, 20]) {
    test('started ${delay == null ? 'inside the final' : '$delay ms after the final'}', () async {
      final dir = await Directory.systemTemp.createTemp('asr-again-');
      final server = await LaneFakeAsrEngine.start();
      final recorder = FakeRecorder();
      final service = AsrService(recorder: recorder)
        ..debugDisableProbingForTest()
        ..debugConfigureSpoolForTest(root: dir)
        ..endpoints = [AsrEndpoint('127.0.0.1', server.port)];
      addTearDown(() async {
        service.dispose();
        await server.close();
        await dir.delete(recursive: true);
      });
      final finals = <String>[];
      Future<bool>? again;
      service.onFinal = (text) {
        finals.add(text);
        if (delay == null) again ??= service.startStreaming();
      };

      Future<void> speak() async {
        await pumpUntil(() => service.session?.transport == TransportState.streaming, label: 'streaming');
        for (var i = 0; i < 5; i++) {
          recorder.emit(pcm(640, i + 1));
        }
        await pumpUntil(() => service.capturedChunkCount == 5, label: 'captured');
      }

      expect(await service.startStreaming(), isTrue);
      await speak();
      await service.stopStreaming();
      await pumpUntil(() => finals.length == 1, label: 'first final');
      if (delay != null && delay > 0) await Future<void>.delayed(Duration(milliseconds: delay));
      expect(await (again ?? service.startStreaming()), isTrue);

      await Future<void>.delayed(const Duration(milliseconds: 100));
      expect(service.isRecording, isTrue, reason: 'the first one ending must not end this one');
      await speak();
      await service.stopStreaming();
      await pumpUntil(() => finals.length == 2, label: 'second final');
    });
  }
}
