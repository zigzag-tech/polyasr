// When batch recovery ends without covered text, the outcome must say what the
// batch call returned and how loud the captured audio was, so a silent capture
// is distinguishable from an engine miss (build 3583, done_without_covered_final).
// INSTRUMENTATION ONLY: none of this may change what is blocked or delivered.

import 'dart:io';
import 'dart:typed_data';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/batch_failure_note.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

Uint8List _samples(List<int> values) {
  final data = ByteData(values.length * 2);
  for (var i = 0; i < values.length; i++) {
    data.setInt16(i * 2, values[i], Endian.little);
  }
  return data.buffer.asUint8List();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;

  group('InputLevel', () {
    test('silence reads zero and a loud sample sets the peak', () {
      final silent = InputLevel()..note(Uint8List(3200));
      expect([silent.peak, silent.rms], [0, 0]);
      final level = InputLevel()..note(_samples([0, 0, -1000, 0]));
      expect(level.peak, 1000, reason: 'a lone short word must not read as silence');
      expect(level.rms, 500, reason: 'sqrt(1000^2 / 4)');
    });

    test('an empty capture reads zero rather than dividing by zero', () {
      expect(InputLevel().rms, 0);
    });
  });

  group('BatchRecoveryDiagnosis.from', () {
    final level = InputLevel();
    BatchRecoveryDiagnosis kind(String? text, {bool failed = false, int bytes = 64}) =>
        BatchRecoveryDiagnosis.from(
            text: text, attemptFailed: failed, audioBytes: bytes, audioMs: 2, level: level);

    test('names each way batch can end without covered text', () {
      expect(kind('', bytes: 0).kind, 'no_audio');
      expect(kind(null, failed: true).kind, 'error');
      expect(kind(null).kind, 'no_attempt');
      expect(kind('  ').kind, 'empty');
      expect(kind('hello').kind, 'non_covering_text');
    });
  });

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;
  late List<String> finals;
  late List<String> blocked;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-diagnosis-');
    recorder = FakeRecorder();
    transports = FakeTransportFactory();
    service = AsrService(recorder: recorder, transportFactory: transports.call)
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot);
    finals = [];
    blocked = [];
    service.onFinal = finals.add;
    service.onBlocked = blocked.add;
  });

  tearDown(() async {
    service.dispose();
    if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
  });

  /// Batch answers 200 with [batchText], or 500 when null.
  Future<HttpServer> host(String? batchText) async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.listen((request) async {
      if (request.uri.path.contains('health')) {
        request.response.statusCode = 200;
        await request.response.close();
        return;
      }
      await request.drain<void>();
      if (batchText == null) {
        request.response.statusCode = 500;
      } else {
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"text":"$batchText"}');
      }
      await request.response.close();
    });
    addTearDown(() => server.close(force: true));
    return server;
  }

  /// Dictate [audio] twice, then deliver an uncovered final so batch recovery runs.
  Future<void> dictate(String? batchText, Uint8List audio) async {
    final server = await host(batchText);
    service.endpoints = [AsrEndpoint('127.0.0.1', server.port)];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    transport.deliver({
      'type': 'started',
      'sessionId': transport.controlOfType('start')!['sessionId'],
      'ackSeq': -1,
      'control': kAsrProtocolV2,
    });
    recorder.emit(audio);
    recorder.emit(audio);
    await pumpUntil(() => service.session!.capturedSeq == 2);
    await service.stopStreaming();
    final session = service.session!;
    transport.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': session.stopId,
      'recognizedThroughSeq': 1, // short of the frontier: batch takes over
      'final': 'partial words',
    });
  }

  test('a batch that errors on silent audio reports error, zero level and the audio given',
      () async {
    await dictate(null, Uint8List(3200));
    await pumpUntil(() => blocked.isNotEmpty, label: 'recovery blocked');
    final d = service.batchDiagnosis!;
    expect([d.kind, d.bytes, d.audioMs, d.peak, d.rms], ['error', 6400, 200, 0, 0]);
    expect(d.toReport().keys,
        ['batchKind', 'batchAudioMs', 'batchBytes', 'inputPeak', 'inputRms', 'batchError']);
    // The 500 names the endpoint and the status, so the row explains the failure.
    expect(d.failure, matches(r'^127\.0\.0\.1.*: status 500'));
  });

  test('a batch that answers empty on audible audio reports empty and a non-zero level',
      () async {
    await dictate('', _samples(List<int>.filled(1600, 4000)));
    await pumpUntil(() => blocked.isNotEmpty, label: 'recovery blocked');
    final d = service.batchDiagnosis!;
    expect([d.kind, d.peak, d.rms], ['empty', 4000, 4000]);
    expect(finals, isEmpty, reason: 'instrumentation never changes the outcome');
  });

  test('control: a recovery that produces covered text records no diagnosis', () async {
    await dictate('recovered', _samples(List<int>.filled(1600, 4000)));
    await pumpUntil(() => finals.isNotEmpty, label: 'batch recovery result');
    expect(finals, ['recovered']);
    expect(service.batchDiagnosis, isNull);
  });

  group('BatchFailureNote', () {
    test('redacts URLs, auth headers and token-like text, and is bounded', () {
      final note = BatchFailureNote()
        ..add('ep1',
            'SocketException: GET https://h.example/asr?token=abc123 failed; '
            'Authorization: Bearer eyJhbGciOiJIUzI1NiJ9abcdefghijklmnop')
        ..add('ep2', 'x' * 500);
      final t = note.text!;
      expect(t.length, lessThanOrEqualTo(200));
      expect(t, startsWith('ep1: SocketException'));
      for (final leak in ['https://', 'abc123', 'eyJhbGci', 'Bearer ']) {
        expect(t, isNot(contains(leak)));
      }
    });

    test('control: no failed attempt leaves the note null', () {
      expect(BatchFailureNote().text, isNull);
    });
  });
}
