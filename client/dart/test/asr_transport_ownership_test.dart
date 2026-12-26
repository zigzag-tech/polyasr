// One owner per phase of the transport, and no recovery while the mic is live.
//
// Field log 1790558114611 (2026-09-27 21:13): the first engine closed its
// socket before acking `start`. The disconnect handler failed over and resumed
// on a healthy engine; the opening handshake loop, still waiting for its own
// ack, timed out 2 s later, called the healthy socket "stalled", closed it and
// quarantined the engine. Twice. Failover then "exhausted" while the user was
// still talking, batch recovery ran against an unfrozen frontier, its correct
// text was rejected (`frontierNotFrozen`), the dictation was blocked — and the
// recorder was left running with no owner, so every later tap was refused
// `already_recording` ("Voice input unavailable").

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;
  late List<String> finals;
  late List<String> blocked;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-ownership-');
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

  void ack(FakeTransport transport) {
    final open =
        transport.controlOfType('start') ?? transport.controlOfType('resume')!;
    transport.deliver({
      'type': open['type'] == 'resume' ? 'resumed' : 'started',
      'sessionId': open['sessionId'],
      'ackSeq': -1,
      'control': kAsrProtocolV2,
    });
  }

  Future<HttpServer> fakeBatchHost(String text) async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.listen((request) async {
      await request.drain<void>();
      if (request.uri.path.contains('health')) {
        request.response.statusCode = 200;
      } else {
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"text":"$text"}');
      }
      await request.response.close();
    });
    addTearDown(() => server.close(force: true));
    return server;
  }

  test(
      'a drop during the opening handshake does not kill the socket that '
      'replaced it', () async {
    service.endpoints = [
      AsrEndpoint('127.0.0.1', 65020),
      AsrEndpoint('127.0.0.1', 65021),
      AsrEndpoint('127.0.0.1', 65022),
    ];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final first = transports.latest;
    await pumpUntil(() => first.controlOfType('start') != null);

    // The first engine closes before acking `start`.
    await first.drop();
    await pumpUntil(() => transports.created.length > 1,
        label: 'next engine tried');
    final second = transports.latest;
    await pumpUntil(() =>
        second.controlOfType('start') != null ||
        second.controlOfType('resume') != null);
    ack(second);
    await pumpUntil(
        () => service.session!.transport == TransportState.streaming,
        label: 'streaming on the second engine');

    // Outlive every handshake/ack timeout the first attempt could have armed.
    await Future<void>.delayed(const Duration(milliseconds: 6500));

    expect(second.closed, isFalse,
        reason: 'a stale handshake timer must not close the healthy socket');
    expect(transports.created, hasLength(2),
        reason: 'no further failover once one engine is streaming');
    expect(service.session!.transport, TransportState.streaming);
  }, timeout: const Timeout(Duration(seconds: 20)));

  test(
      'losing every engine mid-dictation keeps recording and recovers the '
      'whole utterance at stop', () async {
    final host = await fakeBatchHost('the whole utterance');
    service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    ack(transport);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    // The only engine goes away while the user is still talking.
    await transport.drop();
    await pumpUntil(
        () => service.session!.transport == TransportState.unavailable,
        label: 'streaming given up, capture kept');
    expect(service.isRecording, isTrue);
    expect(blocked, isEmpty, reason: 'nothing may block while the mic is live');
    expect(finals, isEmpty);

    // The user keeps talking; nothing is lost.
    recorder.emit(pcm(3200, 2));
    await pumpUntil(() => service.session!.capturedSeq == 2);

    await service.stopStreaming();
    await pumpUntil(() => finals.isNotEmpty || blocked.isNotEmpty,
        label: 'recovered at stop');
    expect(finals, ['the whole utterance']);
    expect(service.session?.finalCapturedSeq ?? 2, 2);

    // And the next tap is not refused.
    expect(service.isRecording, isFalse);
  }, timeout: const Timeout(Duration(seconds: 20)));
}
