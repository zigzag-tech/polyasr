// A hold-to-talk key makes this ordinary: tap it, and the dictation is cancelled
// while its socket is still opening. Before 2026-12-10 that threw a null check, and
// the unanswered `start` was charged to the server: the near node was quarantined and
// the next dictation went to the far one.

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mesh_route/mesh_route.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-cancel-');
    recorder = FakeRecorder();
    transports = FakeTransportFactory();
    service = AsrService(recorder: recorder, transportFactory: transports.call)
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot)
      ..endpoints = [AsrEndpoint('127.0.0.1', 65041), AsrEndpoint('127.0.0.1', 65042)];
  });

  tearDown(() async {
    service.dispose();
    if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
  });

  bool anyPenalized() => service.routeSnapshot.routes.any((r) => r.state != MeshRouteState.eligible);

  test('cancelled right after the tap, before the socket is ready', () async {
    expect(await service.startStreaming(), isTrue);
    await service.cancelStreaming();
    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(anyPenalized(), isFalse);
    expect(transports.created.length, lessThan(2), reason: 'no second server is tried for nobody');
  });

  test('cancelled after `start` was sent and before the server answered', () async {
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty && transports.latest.controlOfType('start') != null);
    final first = transports.latest.uri;
    await service.cancelStreaming();
    await Future<void>.delayed(const Duration(milliseconds: 300));
    expect(anyPenalized(), isFalse);

    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.length == 2);
    expect(transports.latest.uri, first, reason: 'the next dictation keeps the same server');
  });
}
