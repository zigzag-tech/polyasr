import 'dart:io';
import 'dart:typed_data';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/batch_post.dart';
import 'package:mesh_route/testing.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;
  installFakeRouteCoreBackend();

  group('orderBatchPassEndpoints', () {
    final a = AsrEndpoint('127.0.0.1', 65201);
    final b = AsrEndpoint('127.0.0.1', 65202);
    final c = AsrEndpoint('127.0.0.1', 65203);

    test('dedupes per pass, omits cooling endpoints when ready ones exist, puts deprioritize last', () {
      final now = DateTime.now();
      final order = orderBatchPassEndpoints(
        [a, b, a, c],
        {a.id: now.add(const Duration(seconds: 20))},
        deprioritize: b,
        now: now,
      );
      expect(order.map((e) => e.id), [c.id, b.id],
          reason: 'cooling a omitted while c is ready; b deprioritized last; a not duplicated');
    });

    test('falls back to all deduped endpoints when every candidate is cooling', () {
      final now = DateTime.now();
      final until = {
        for (final e in [a, b]) e.id: now.add(const Duration(seconds: 5)),
      };
      final order = orderBatchPassEndpoints([a, b, a], until, now: now);
      expect(order, [a, b]);
    });

    test('never re-inserts a cooling or filtered-out deprioritize', () {
      final now = DateTime.now();
      final order = orderBatchPassEndpoints(
        [a, b],
        {a.id: now.add(const Duration(seconds: 30))},
        deprioritize: a,
        now: now,
      );
      expect(order, [b],
          reason: 'cooling deprioritize A must not be appended after ready B');

      final omitted = orderBatchPassEndpoints(
        [b],
        const {},
        deprioritize: a,
        now: now,
      );
      expect(omitted, [b],
          reason: 'deprioritize not present in ranked/ready is never introduced');
    });

    test('matches deprioritize by id so a stale bearerToken instance never duplicates an id', () async {
      AsrEndpoint withToken(String token) => AsrEndpoint.urls(
            id: a.id,
            label: a.label,
            route: a.route,
            priority: a.priority,
            bearerToken: token,
            healthUri: Uri.parse('http://127.0.0.1:65201/health'),
            wsUri: a.wsUri,
            batchUri: a.batchUri,
          );
      final real = withToken('real-token');
      final stale = withToken('stale-token');
      expect(real, isNot(equals(stale)),
          reason: 'operator== differs on bearerToken while id is identical');
      expect(real.id, stale.id);

      final order = orderBatchPassEndpoints(
        [b, real, withToken('third-token')],
        const {},
        deprioritize: stale,
      );
      expect(order, [b, real]);
      expect(order.last.bearerToken, 'real-token');

      // Through postWavAcrossEndpoints: at most one POST per id in one pass.
      final root = await Directory.systemTemp.createTemp('asr-dedupe-token-');
      final spool = await AudioSpool.open('s-dedupe', root: root);
      addTearDown(() async {
        await spool.dispose();
        try {
          if (await root.exists()) await root.delete(recursive: true);
        } catch (_) {}
      });
      spool.append(Uint8List(1024));
      final postedIds = <String>[];
      final postedTokens = <String?>[];
      await postWavAcrossEndpoints(
        spool: spool,
        ranked: [b, real],
        deprioritize: stale,
        post: (ep, wav, timeout) async {
          postedIds.add(ep.id);
          postedTokens.add(ep.bearerToken);
          return null;
        },
      );
      expect(postedIds, [b.id, real.id]);
      expect(postedTokens, [null, 'real-token']);
    });
  });

  group('batchServiceRetrySleep and batchRetrySleepFitsBudget', () {
    final a = AsrEndpoint('127.0.0.1', 65221);
    final b = AsrEndpoint('127.0.0.1', 65222);

    test('default 10s cooldowns (no Retry-After) schedule sleep >=10s and respect deadline guard', () {
      final now = DateTime(2026, 12, 28, 21, 0, 0);
      final until = {
        a.id: now.add(const Duration(seconds: 10)),
        b.id: now.add(const Duration(seconds: 10)),
      };
      final sleep = batchServiceRetrySleep(
          refusal: 10, attempt: 0, unavailableUntil: until, now: now);
      expect(sleep.inMilliseconds, greaterThanOrEqualTo(10000),
          reason: 'never shortened to harmonyRetryDelay 8s when cooldown is 10s');
      expect(batchRetrySleepFitsBudget(sleep, now.add(const Duration(seconds: 45)), now),
          isTrue);
      expect(batchRetrySleepFitsBudget(sleep, now.add(const Duration(seconds: 9)), now),
          isFalse,
          reason: 'if budget cannot fit sleep+margin, refuse sleep rather than shorten it');
      // At wake-up at least one cooldown has expired so ready is non-empty.
      final orderAtWake = orderBatchPassEndpoints([a, b], until, now: now.add(sleep));
      expect(orderAtWake, isNotEmpty);
    });

    test('earliest 30s cooldown with short harmonyRetryDelay raises sleep to >=30s', () {
      final now = DateTime(2026, 12, 28, 21, 0, 0);
      final until = {
        a.id: now.add(const Duration(seconds: 30)),
        b.id: now.add(const Duration(seconds: 30)),
      };
      final sleep = batchServiceRetrySleep(
          refusal: 1, attempt: 0, unavailableUntil: until, now: now);
      expect(sleep.inMilliseconds, greaterThanOrEqualTo(30000),
          reason: 'harmonyRetryDelay 1s floor is raised to 30s cooldown expiry');
      expect(batchRetrySleepFitsBudget(sleep, now.add(const Duration(seconds: 20)), now),
          isFalse);
      expect(batchRetrySleepFitsBudget(sleep, now.add(const Duration(seconds: 45)), now),
          isTrue);
    });

    test('mixed 1s and 30s cooldowns never sleep then POST both endpoints', () {
      final now = DateTime(2026, 12, 28, 21, 0, 0);
      final until = {
        a.id: now.add(const Duration(seconds: 1)),
        b.id: now.add(const Duration(seconds: 30)),
      };
      final sleep = batchServiceRetrySleep(
          refusal: 30, attempt: 0, unavailableUntil: until, now: now);
      // Floor at harmonyRetryDelay(30) = 8s, never lowered to 1s.
      expect(sleep, harmonyRetryDelay(30, 0));
      final wakeAt = now.add(sleep);
      // Even with b as deprioritize, still-cooling b is NOT in pass output alongside a.
      final orderAtWake = orderBatchPassEndpoints(
        [a, b],
        until,
        deprioritize: b,
        now: wakeAt,
      );
      expect(orderAtWake, [a],
          reason: 'b (30s cooldown) still cooling at wake must never be POSTed with a');
      // If a shorter 1s sleep were used, b would ALSO still be excluded while cooling;
      // verify that too (never POSTs both even after a 1s sleep).
      expect(
          orderBatchPassEndpoints([a, b], until, deprioritize: b, now: now.add(const Duration(seconds: 1))),
          [a]);
    });
  });

  test('postWavAcrossEndpoints caps per-attempt post budget at remaining batch budget and default cap',
      () async {
    final root = await Directory.systemTemp.createTemp('asr-budget-cap-');
    addTearDown(() async {
      if (await root.exists()) await root.delete(recursive: true);
    });
    final spool = await AudioSpool.open('s1', root: root);
    addTearDown(spool.dispose);
    spool.append(Uint8List(4096));
    final ep = AsrEndpoint('127.0.0.1', 65209);

    final noDeadline = <Duration?>[];
    await postWavAcrossEndpoints(
      spool: spool,
      ranked: [ep],
      post: (ep, wav, timeout) async {
        noDeadline.add(timeout);
        return null;
      },
    );
    expect(noDeadline.single, const Duration(seconds: 60));

    final budgets = <Duration?>[];
    final deadline = DateTime.now().add(const Duration(milliseconds: 1200));
    await postWavAcrossEndpoints(
      spool: spool,
      ranked: [ep, AsrEndpoint('127.0.0.1', 65210)],
      deadline: deadline,
      post: (ep, wav, timeout) async {
        budgets.add(timeout);
        await Future<void>.delayed(const Duration(milliseconds: 100));
        return null;
      },
    );
    expect(budgets, hasLength(2));
    for (final b in budgets) {
      expect(b, isNotNull);
      expect(b!.inMilliseconds, inInclusiveRange(1, 1200));
    }
    expect(budgets.last!.inMilliseconds, lessThan(budgets.first!.inMilliseconds));
  });

  group('AsrService batch 503 cooldowns within one budget', () {
    late Directory spoolRoot;
    late FakeRecorder recorder;
    late FakeTransportFactory transports;
    late AsrService service;
    late List<String> finals;
    late List<String> blocked;
    late List<Map<String, Object?>> telemetry;

    setUp(() async {
      spoolRoot = await Directory.systemTemp.createTemp('asr-503-');
      recorder = FakeRecorder();
      transports = FakeTransportFactory();
      service = AsrService(recorder: recorder, transportFactory: transports.call)
        ..debugDisableProbingForTest()
        ..debugConfigureSpoolForTest(root: spoolRoot);
      finals = [];
      blocked = [];
      telemetry = [];
      service.onFinal = finals.add;
      service.onBlocked = blocked.add;
      service.onTelemetry = (_, _, msg, ctx) => telemetry.add({'msg': msg, ...ctx});
    });

    tearDown(() async {
      service.dispose();
      try {
        await Future<void>.delayed(const Duration(milliseconds: 50));
        if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
      } catch (_) {
        // Scratch dir under system temp; Windows file handle release lag.
      }
    });

    Future<HttpServer> serveBatch(Future<void> Function(HttpRequest) handler) async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((req) async {
        await req.drain<void>();
        await handler(req);
      });
      return server;
    }

    Future<void> sendJson(HttpRequest req, int status, Object body, {String? retryAfter}) async {
      req.response.statusCode = status;
      req.response.headers.contentType = ContentType.json;
      if (retryAfter != null) req.response.headers.set(HttpHeaders.retryAfterHeader, retryAfter);
      req.response.write(body);
      await req.response.close();
    }

    test(
      'fast 503 Retry-After 30 on A falls through immediately to B returning 200 after 2s',
      () async {
        var hitsA = 0, hitsB = 0;
        Duration? cooldownSeenWhenBServed;
        late HttpServer serverA;
        serverA = await serveBatch((req) async {
          hitsA++;
          await sendJson(req, 503, '{"error":"unavailable","request_id":"r-a"}', retryAfter: '30');
        });
        final serverB = await serveBatch((req) async {
          hitsB++;
          cooldownSeenWhenBServed = service.session?.batchUnavailableUntil
              [AsrEndpoint('127.0.0.1', serverA.port).id]?.difference(DateTime.now());
          await Future<void>.delayed(const Duration(seconds: 2));
          await sendJson(req, 200, '{"text":"words from second endpoint"}');
        });
        addTearDown(() async {
          await serverA.close(force: true);
          await serverB.close(force: true);
        });

        final epA = AsrEndpoint('127.0.0.1', serverA.port);
        final epB = AsrEndpoint('127.0.0.1', serverB.port);
        service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 20);
        // Connect WS to B so failedEp=B is deprioritized last in batch pass 1,
        // making pass-1 POST order exactly [A, B].
        service.endpoints = [epB, epA];
        expect(service.pickBest()?.id, epB.id, reason: 'positive control: WS starts on B');
        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final t = transports.latest;
        await pumpUntil(() => t.controlOfType('start') != null);
        t.deliver({
          'type': 'started',
          'sessionId': t.controlOfType('start')!['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        await pumpUntil(() => service.session?.transport == TransportState.streaming);
        recorder.emit(pcm(3200, 1));
        await pumpUntil(() => service.session?.capturedSeq == 1);
        await service.stopStreaming();
        final session = service.session!;
        final clock = Stopwatch()..start();
        t.deliver({'type': 'stopExpired', 'sessionId': session.sessionId, 'stopId': session.stopId});

        await pumpUntil(() => finals.isNotEmpty,
            timeout: const Duration(seconds: 10), label: 'batch final from B');
        expect(finals.single, 'words from second endpoint');
        expect(service.finalSource, 'batch');
        expect(clock.elapsed, lessThan(const Duration(seconds: 4)),
            reason: 'B must be POSTed in pass 1 without sleeping on A Retry-After 30');
        expect(hitsA, 1, reason: 'A tried once, never re-hammered');
        expect(hitsB, 1);
        expect(cooldownSeenWhenBServed, isNotNull);
        expect(cooldownSeenWhenBServed!.inSeconds, inInclusiveRange(25, 30));
        expect(blocked, isEmpty);
      },
      timeout: const Timeout(Duration(seconds: 20)),
    );

    test(
      'later pass skips an endpoint still in 30s cooldown and retries only the recovered one',
      () async {
        var hitsA = 0, hitsB = 0;
        final serverA = await serveBatch((req) async {
          hitsA++;
          await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '30');
        });
        final serverB = await serveBatch((req) async {
          hitsB++;
          if (hitsB == 1) {
            await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '1');
          } else {
            await sendJson(req, 200, '{"text":"second pass succeeded"}');
          }
        });
        addTearDown(() async {
          await serverA.close(force: true);
          await serverB.close(force: true);
        });

        final epA = AsrEndpoint('127.0.0.1', serverA.port);
        final epB = AsrEndpoint('127.0.0.1', serverB.port);
        service.endpoints = [epA, epB];
        expect(service.pickBest()?.id, epA.id, reason: 'A leads WS so B is deprioritized last in batch');
        service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 20);
        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final t = transports.latest;
        await pumpUntil(() => t.controlOfType('start') != null);
        t.deliver({
          'type': 'started',
          'sessionId': t.controlOfType('start')!['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        await pumpUntil(() => service.session?.transport == TransportState.streaming);
        recorder.emit(pcm(3200, 1));
        await pumpUntil(() => service.session?.capturedSeq == 1);
        await service.stopStreaming();
        final session = service.session!;
        final clock = Stopwatch()..start();
        t.deliver({'type': 'stopExpired', 'sessionId': session.sessionId, 'stopId': session.stopId});

        await pumpUntil(() => finals.isNotEmpty,
            timeout: const Duration(seconds: 15), label: 'final on pass 2');
        expect(finals.single, 'second pass succeeded');
        expect(hitsA, 1, reason: 'pass 2 must not re-walk A while A cooldown (30s) still holds');
        expect(hitsB, 2, reason: 'pass 1 tried B once; pass 2 retried B after its cooldown');
        expect(clock.elapsed, lessThan(const Duration(seconds: 12)));
        expect(blocked, isEmpty);
        final scheduled = telemetry.where((e) => e['msg'] == 'service_retry_scheduled').toList();
        expect(scheduled, isNotEmpty);
        expect(scheduled.first['attempt'], isNotNull);
        expect(scheduled.first['delay_ms'], greaterThanOrEqualTo(8000),
            reason: 'harmonyRetryDelay(30) 8s floor is never shortened below it');
      },
      timeout: const Timeout(Duration(seconds: 25)),
    );

    test(
      'deprioritize A cooling 30s is never re-POSTed on pass 2 even when B also 503s again',
      () async {
        var hitsA = 0, hitsB = 0;
        bool? aStillCoolingOnPass2;
        final serverA = await serveBatch((req) async {
          hitsA++;
          await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '30');
        });
        late HttpServer serverB;
        serverB = await serveBatch((req) async {
          hitsB++;
          if (hitsB <= 2) {
            if (hitsB == 2) {
              aStillCoolingOnPass2 = service.session?.batchUnavailableUntil
                  [AsrEndpoint('127.0.0.1', serverA.port).id]
                  ?.isAfter(DateTime.now());
            }
            await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '1');
          } else {
            await sendJson(req, 200, '{"text":"recovered on pass 3"}');
          }
        });
        addTearDown(() async {
          await serverA.close(force: true);
          await serverB.close(force: true);
        });

        final epA = AsrEndpoint('127.0.0.1', serverA.port);
        final epB = AsrEndpoint('127.0.0.1', serverB.port);
        // WS connects on A so failedEp (deprioritize) is A. Pass 1 order is [B, A].
        service.endpoints = [epA, epB];
        expect(service.pickBest()?.id, epA.id);
        service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 30);
        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final t = transports.latest;
        await pumpUntil(() => t.controlOfType('start') != null);
        t.deliver({
          'type': 'started',
          'sessionId': t.controlOfType('start')!['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        await pumpUntil(() => service.session?.transport == TransportState.streaming);
        recorder.emit(pcm(3200, 1));
        await pumpUntil(() => service.session?.capturedSeq == 1);
        await service.stopStreaming();
        final session = service.session!;
        t.deliver({'type': 'stopExpired', 'sessionId': session.sessionId, 'stopId': session.stopId});

        await pumpUntil(() => finals.isNotEmpty,
            timeout: const Duration(seconds: 18), label: 'final after pass 3');
        expect(finals.single, 'recovered on pass 3');
        expect(aStillCoolingOnPass2, isTrue,
            reason: 'pass 2 ran while A 30s cooldown was still active');
        expect(hitsA, 1,
            reason: 'cooling deprioritize A must never be re-inserted and POSTed in pass 2 or 3');
        expect(hitsB, 3);
        expect(blocked, isEmpty);
      },
      timeout: const Timeout(Duration(seconds: 25)),
    );

    test(
      'all endpoints 503 with long Retry-After never sleep or explode passes past deadline',
      () async {
        var hitsA = 0, hitsB = 0;
        final serverA = await serveBatch((req) async {
          hitsA++;
          await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '30');
        });
        final serverB = await serveBatch((req) async {
          hitsB++;
          await sendJson(req, 503, '{"error":"unavailable"}', retryAfter: '30');
        });
        addTearDown(() async {
          await serverA.close(force: true);
          await serverB.close(force: true);
        });

        final epA = AsrEndpoint('127.0.0.1', serverA.port);
        final epB = AsrEndpoint('127.0.0.1', serverB.port);
        service.endpoints = [epB, epA];
        service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 3);
        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final t = transports.latest;
        await pumpUntil(() => t.controlOfType('start') != null);
        t.deliver({
          'type': 'started',
          'sessionId': t.controlOfType('start')!['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        await pumpUntil(() => service.session?.transport == TransportState.streaming);
        recorder.emit(pcm(3200, 1));
        await pumpUntil(() => service.session?.capturedSeq == 1);
        await service.stopStreaming();
        final session = service.session!;
        final clock = Stopwatch()..start();
        t.deliver({'type': 'stopExpired', 'sessionId': session.sessionId, 'stopId': session.stopId});

        await pumpUntil(() => blocked.isNotEmpty,
            timeout: const Duration(seconds: 8), label: 'explicit blocked outcome');
        expect(clock.elapsed, lessThan(const Duration(milliseconds: 1800)),
            reason: 'an 8s backoff sleep must be refused before the 3s budget, not taken');
        expect(hitsA, 1);
        expect(hitsB, 1);
        await Future<void>.delayed(const Duration(milliseconds: 800));
        expect(hitsA, 1, reason: 'no retry pass started after budget decision');
        expect(hitsB, 1);
        expect(finals, isEmpty);
        expect(blocked, hasLength(1));
        final spent = telemetry.where((e) => e['msg'] == 'service_retries_spent').toList();
        expect(spent, isNotEmpty);
        expect(spent.last['reason'], 'deadline_would_be_exceeded');
      },
      timeout: const Timeout(Duration(seconds: 15)),
    );
  });
}
