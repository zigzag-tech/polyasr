// An answer from the speech service is not an outage.
//
// Field log 1796354767682 (2026-12-04): both relays were reachable, and the
// service answered every dictation (`warming`, then `{"type":"error",
// "error":"unavailable"}` and a close). The client quarantined both relays,
// the route line said "no engine reachable", failover "exhausted" after two
// attempts, the batch got 503 `unavailable` and the dictation ended blocked.
// These tests drive the service through the same frames with a fake socket and
// a real HTTP batch host.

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
  late List<String> finals;
  late List<String> blocked;
  late List<AsrEngineState> states;
  late List<String> pathFailures;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-answer-');
    recorder = FakeRecorder();
    transports = FakeTransportFactory();
    service = AsrService(recorder: recorder, transportFactory: transports.call)
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot);
    finals = [];
    blocked = [];
    states = [];
    service.onFinal = finals.add;
    service.onBlocked = blocked.add;
    service.onEngineState = states.add;
    pathFailures = [];
    service.onTelemetry = (level, source, msg, ctx) {
      if (msg == 'quarantined' && ctx['signal'] == 'asr_path') {
        pathFailures.add('${ctx['reason']}');
      }
    };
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

  // Penalized = cooling or quarantined: anything that demotes the route.
  bool quarantined() => service.routeSnapshot.routes
      .any((r) => r.state != MeshRouteState.eligible);

  test(
      'warming then unavailable keeps the route, retries it, and serves the '
      'held audio', () async {
    service.endpoints = [AsrEndpoint('127.0.0.1', 65031)];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final first = transports.latest;
    await pumpUntil(() => first.controlOfType('start') != null);
    ack(first);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    first.deliver({'type': 'warming', 'elapsedMs': 400});
    await pumpUntil(() => service.engineState.answer == AsrEngineAnswer.warming,
        label: 'warming shown');
    first.deliver({
      'type': 'error',
      'error': 'unavailable',
      'requestId': 'r1',
      'retryAfterS': 1,
    });
    await first.drop();
    await pumpUntil(
        () => service.engineState.answer == AsrEngineAnswer.unavailable,
        label: 'unavailable shown with a retry time');
    expect(service.engineState.retryAt, isNotNull);
    expect(quarantined(), isFalse,
        reason: 'the service answered: the route is reachable');

    // The person keeps talking while the service is asked again.
    recorder.emit(pcm(3200, 2));
    await pumpUntil(() => transports.created.length == 2,
        timeout: const Duration(seconds: 4), label: 'retried after retryAfterS');
    final second = transports.latest;
    expect(second.uri, first.uri, reason: 'the same reachable route');
    await pumpUntil(() => second.controlOfType('resume') != null);
    ack(second);
    await pumpUntil(() => second.audioSeqs.toSet().containsAll([0, 1]),
        label: 'held audio, including the words spoken while waiting, replayed');
    second.deliver({'type': 'partial', 'partial': 'hello'});
    await pumpUntil(() => service.engineState == AsrEngineState.ready);

    expect(blocked, isEmpty);
    expect(quarantined(), isFalse);
    expect(pathFailures, isEmpty, reason: 'an answer is not a path failure');
    expect(service.isRecording, isTrue);
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('a drop with no answer from the service still quarantines (control)',
      () async {
    service.endpoints = [
      AsrEndpoint('127.0.0.1', 65032),
      AsrEndpoint('127.0.0.1', 65033),
    ];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final first = transports.latest;
    await pumpUntil(() => first.controlOfType('start') != null);
    ack(first);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await first.drop();
    await pumpUntil(() => pathFailures.isNotEmpty,
        label: 'a silent drop is a path failure');
    expect(states.where((s) => s.answer != AsrEngineAnswer.ready), isEmpty,
        reason: 'no service answer was invented');
  }, timeout: const Timeout(Duration(seconds: 20)));

  test(
      'batch recovery retries an unavailable answer and delivers the held '
      'capture', () async {
    var calls = 0;
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.listen((request) async {
      await request.drain<void>();
      if (request.uri.path.contains('health')) {
        request.response.statusCode = 200;
      } else if (calls++ == 0) {
        request.response.statusCode = 503;
        request.response.headers.set(HttpHeaders.retryAfterHeader, '1');
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"error":"unavailable"}');
      } else {
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"text":"held words"}');
      }
      await request.response.close();
    });
    addTearDown(() => server.close(force: true));

    service.endpoints = [AsrEndpoint('127.0.0.1', server.port)];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    ack(transport);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    // The engine goes away without a word (a path failure), so the
    // utterance is owed to batch recovery at stop.
    await transport.drop();
    await pumpUntil(
        () => service.session!.transport == TransportState.unavailable);

    await service.stopStreaming();
    await pumpUntil(() => finals.isNotEmpty || blocked.isNotEmpty,
        timeout: const Duration(seconds: 10), label: 'recovered');
    expect(finals, ['held words']);
    expect(blocked, isEmpty);
    expect(calls, greaterThanOrEqualTo(2));
    expect(states.any((s) => s.answer == AsrEngineAnswer.unavailable), isTrue,
        reason: 'the wait was named, not silent');
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('post-stop warming heartbeats re-arm the recovery deadline and the '
      'cold final arrives from streaming', () async {
    final deadlineEvents = <String>[];
    service.endpoints = [AsrEndpoint('127.0.0.1', 65041)];
    final baseTelemetry = service.onTelemetry;
    service.onTelemetry = (level, source, msg, ctx) {
      baseTelemetry?.call(level, source, msg, ctx);
      if (msg == 'coverage_deadline_expired') deadlineEvents.add(msg);
    };

    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    ack(transport);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    await service.stopStreaming();
    final session = service.session!;
    expect(transport.controlOfType('stop'), isNotNull);

    // 5 heartbeats at ~1.1 s intervals: the last lands at ~5.5 s, past the old
    // fixed 5 s no-partial timer armed at stop. Each is load progress.
    for (var i = 0; i < 5; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 1100));
      transport.deliver({'type': 'warming', 'elapsedMs': (i + 1) * 1100});
    }
    transport.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': session.stopId,
      'recognizedThroughSeq': session.finalCapturedSeq,
      'final': 'cold load served',
    });
    await pumpUntil(() => finals.isNotEmpty, label: 'cold streaming final');

    expect(finals, ['cold load served']);
    expect(
      deadlineEvents,
      isEmpty,
      reason: 'heartbeats within the warming horizon kept the timer re-armed',
    );
    expect(pathFailures, isEmpty);
    expect(quarantined(), isFalse);
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('router unavailable refusal + close during post-stop warming neither '
      'quarantines ws_final_timeout nor races a second recovery timer', () async {
    service.endpoints = [AsrEndpoint('127.0.0.1', 65042)];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final first = transports.latest;
    await pumpUntil(() => first.controlOfType('start') != null);
    ack(first);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    first.deliver({'type': 'warming', 'elapsedMs': 900});
    await pumpUntil(
      () => service.engineState.answer == AsrEngineAnswer.warming,
    );

    await service.stopStreaming();
    // Router's old cold stop cutoff: explicit answer then close, retryAfterS 30
    // (client honours 8 s). The old 5 s post-stop timer fired at t=5 s inside
    // that 8 s wait and quarantined the relay as ws_final_timeout.
    first.deliver({
      'type': 'error',
      'error': 'unavailable',
      'requestId': 'r-warm-stop',
      'retryAfterS': 30,
    });
    await first.drop();

    await Future<void>.delayed(const Duration(milliseconds: 5500));
    expect(
      pathFailures,
      isEmpty,
      reason:
          'a service that answered must never be quarantined as a dead path',
    );
    expect(quarantined(), isFalse);
    expect(
      transports.created.length,
      1,
      reason: 'no reissue socket opened underneath the scheduled service retry',
    );

    await service.cancelStreaming();
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('first partial after stop upgrades the leftover no-partial timer to '
      'the full coverage budget', () async {
    final deadlineEvents = <String>[];
    service.endpoints = [AsrEndpoint('127.0.0.1', 65043)];
    final baseTelemetry = service.onTelemetry;
    service.onTelemetry = (level, source, msg, ctx) {
      baseTelemetry?.call(level, source, msg, ctx);
      if (msg == 'coverage_deadline_expired') deadlineEvents.add(msg);
    };

    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    ack(transport);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();
    final session = service.session!;

    // Land the first partial at ~4.2 s after stop, inside the 5 s no-partial
    // timer but close enough that only a re-arm saves it from the 5.0 s firing.
    await Future<void>.delayed(const Duration(milliseconds: 4200));
    transport.deliver({'type': 'partial', 'partial': 'part one'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);
    await Future<void>.delayed(const Duration(milliseconds: 1400));

    expect(deadlineEvents, isEmpty);
    expect(pathFailures, isEmpty);
    expect(
      transports.created.length,
      1,
      reason: 'no reissue started on a stream that is producing partials',
    );

    transport.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': session.stopId,
      'recognizedThroughSeq': session.finalCapturedSeq,
      'final': 'part one and two',
    });
    await pumpUntil(() => finals.isNotEmpty);
    expect(finals, ['part one and two']);
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('control: a completely unanswered silent route at the deadline still '
      'records ws_final_timeout', () async {
    service.endpoints = [AsrEndpoint('127.0.0.1', 65044)];
    expect(await service.startStreaming(), isTrue);
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null);
    ack(transport);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    transport.deliver({'type': 'ack', 'ackSeq': 0});
    await service.stopStreaming();

    service.debugExpireRecoveryDeadlineForTest();
    await pumpUntil(
      () => pathFailures.isNotEmpty,
      label: 'silent unanswered route penalized',
    );
    expect(pathFailures, contains('ws_final_timeout'));
    await service.cancelStreaming();
  }, timeout: const Timeout(Duration(seconds: 20)));

  test('warming horizon boundary is bounded at 45 s', () {
    // Integration tests above prove heartbeat re-arming on the wire; the 45 s
    // ceiling boundary itself is asserted here to avoid a 45 s sleep.
    expect(warmingExtendsPostStopDeadline(const Duration(seconds: 40)), isTrue);
    expect(
      warmingExtendsPostStopDeadline(const Duration(seconds: 45)),
      isFalse,
    );
    expect(
      warmingExtendsPostStopDeadline(const Duration(seconds: 60)),
      isFalse,
    );
  });

  test('retry delay honours retryAfterS within bounds', () {
    expect(yakgridRetryDelay(30, 0), const Duration(seconds: 8));
    expect(yakgridRetryDelay(null, 0), const Duration(seconds: 1));
    expect(yakgridRetryDelay(null, 5), const Duration(seconds: 8));
    expect(yakgridRetryDelay(2, 3), const Duration(seconds: 2));
  });
}
