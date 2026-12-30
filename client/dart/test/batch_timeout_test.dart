import 'dart:async';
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

  group('postWavToBatchEndpoint timeouts', () {
    late Directory tempDir;

    setUp(() async {
      tempDir = await Directory.systemTemp.createTemp('asr-batch-timeout-');
    });

    tearDown(() async {
      if (await tempDir.exists()) await tempDir.delete(recursive: true);
    });

    Future<File> writeWav(int pcmBytes) async {
      final file = File('${tempDir.path}/capture-$pcmBytes.wav');
      final sink = file.openWrite();
      sink.add(AsrWireProtocol.wavHeader(pcmBytes));
      final block = Uint8List(1024 * 1024);
      var left = pcmBytes;
      while (left > 0) {
        final n = left > block.length ? block.length : left;
        sink.add(
          n == block.length ? block : Uint8List.sublistView(block, 0, n),
        );
        left -= n;
      }
      await sink.close();
      return file;
    }

    test(
      '200 headers followed by a stalled body time out and close client',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        final release = Completer<void>();
        addTearDown(() async {
          if (!release.isCompleted) release.complete();
          await server.close(force: true);
        });
        server.listen((request) async {
          await request.drain<void>();
          request.response.statusCode = 200;
          request.response.headers.contentType = ContentType.json;
          request.response.write('{"text":"partial json');
          await request.response.flush();
          await release.future;
        });

        final wav = await writeWav(64 * 1024);
        final clock = Stopwatch()..start();
        final result = await postWavToBatchEndpoint(
          AsrEndpoint('127.0.0.1', server.port),
          wav,
          timeout: const Duration(milliseconds: 700),
        );
        expect(clock.elapsed, lessThan(const Duration(seconds: 4)));
        expect(result.text, isNull);
        expect(result.error, isNotNull);
      },
    );

    test('503 headers followed by a stalled refusal body time out', () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      final release = Completer<void>();
      addTearDown(() async {
        if (!release.isCompleted) release.complete();
        await server.close(force: true);
      });
      server.listen((request) async {
        await request.drain<void>();
        request.response.statusCode = 503;
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"error":');
        await request.response.flush();
        await release.future;
      });

      final wav = await writeWav(64 * 1024);
      final clock = Stopwatch()..start();
      final result = await postWavToBatchEndpoint(
        AsrEndpoint('127.0.0.1', server.port),
        wav,
        timeout: const Duration(milliseconds: 700),
      );
      expect(clock.elapsed, lessThan(const Duration(seconds: 4)));
      expect(result.text, isNull);
      expect(result.error, isNotNull);
    });

    test(
      'an endpoint that stops reading a 32 MiB upload body times out',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        final release = Completer<void>();
        addTearDown(() async {
          if (!release.isCompleted) release.complete();
          await server.close(force: true);
        });
        // Never listen to request's stream and never write a response: the TCP
        // receive window fills and addStream stalls on backpressure.
        server.listen((request) async {
          await release.future;
        });

        final wav = await writeWav(32 * 1024 * 1024);
        final clock = Stopwatch()..start();
        final result = await postWavToBatchEndpoint(
          AsrEndpoint('127.0.0.1', server.port),
          wav,
          timeout: const Duration(seconds: 2),
        );
        expect(clock.elapsed, lessThan(const Duration(seconds: 6)));
        expect(result.text, isNull);
        expect(result.error, isNotNull);
      },
      timeout: const Timeout(Duration(seconds: 30)),
    );

    test(
      'a non-positive budget issues no connection and names the failure',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        var hits = 0;
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          hits++;
          await request.drain<void>();
          request.response.statusCode = 200;
          request.response.write('{"text":"nope"}');
          await request.response.close();
        });
        final wav = await writeWav(1024);
        final ep = AsrEndpoint('127.0.0.1', server.port);

        final zero = await postWavToBatchEndpoint(
          ep,
          wav,
          timeout: Duration.zero,
        );
        final negative = await postWavToBatchEndpoint(
          ep,
          wav,
          timeout: const Duration(milliseconds: -20),
        );
        expect(zero.error, isNotNull);
        expect(zero.text, isNull);
        expect(negative.error, isNotNull);
        expect(hits, 0);
      },
    );

    test(
      'postWavAcrossEndpoints bounds a post callback that ignores timeout',
      () async {
        final root = await Directory.systemTemp.createTemp(
          'asr-spool-timeout-',
        );
        addTearDown(() async {
          if (await root.exists()) await root.delete(recursive: true);
        });
        final spool = await AudioSpool.open('s1', root: root);
        addTearDown(spool.dispose);
        spool.append(Uint8List(4096));

        final never = Completer<String?>();
        final budgetSpent = <String>[];
        final clock = Stopwatch()..start();
        final text = await postWavAcrossEndpoints(
          spool: spool,
          ranked: [AsrEndpoint('127.0.0.1', 1)],
          deadline: DateTime.now().add(const Duration(milliseconds: 500)),
          post: (ep, wav, timeout) => never.future,
          onBudgetSpent: (ep) => budgetSpent.add(ep.id),
        );
        expect(text, isNull);
        expect(clock.elapsed, lessThan(const Duration(seconds: 8)));
        expect(budgetSpent, hasLength(1));
      },
      timeout: const Timeout(Duration(seconds: 20)),
    );
  });

  group('AsrService batch recovery wall-clock bounds', () {
    late Directory spoolRoot;
    late FakeRecorder recorder;
    late FakeTransportFactory transports;
    late AsrService service;
    late List<String> finals;
    late List<String> blocked;
    late List<String> telemetry;

    setUp(() async {
      spoolRoot = await Directory.systemTemp.createTemp('asr-timeout-rec-');
      recorder = FakeRecorder();
      transports = FakeTransportFactory();
      service =
          AsrService(recorder: recorder, transportFactory: transports.call)
            ..debugDisableProbingForTest()
            ..debugConfigureSpoolForTest(root: spoolRoot);
      finals = [];
      blocked = [];
      telemetry = [];
      service.onFinal = finals.add;
      service.onBlocked = blocked.add;
      service.onTelemetry = (level, source, msg, ctx) => telemetry.add(msg);
    });

    tearDown(() async {
      service.dispose();
      if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
    });

    Future<FakeTransport> completeHandshake(FakeTransport transport) async {
      await pumpUntil(
        () =>
            transport.controlOfType('start') != null ||
            transport.controlOfType('resume') != null,
      );
      final open =
          transport.controlOfType('start') ??
          transport.controlOfType('resume')!;
      transport.deliver({
        'type': open['type'] == 'resume' ? 'resumed' : 'started',
        'sessionId': open['sessionId'],
        'ackSeq': -1,
        'control': kAsrProtocolV2,
      });
      return transport;
    }

    Future<Stopwatch> startAndStopIntoStopExpired() async {
      service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 3);
      await service.startStreaming();
      await pumpUntil(() => transports.created.isNotEmpty);
      final transport = await completeHandshake(transports.latest);
      recorder.emit(pcm(3200, 1));
      await pumpUntil(() => service.session!.capturedSeq == 1);
      transport.deliver({'type': 'partial', 'partial': 'must not leak'});
      await pumpUntil(() => service.session!.livePartialText.isNotEmpty);
      await service.stopStreaming();
      final session = service.session!;
      final clock = Stopwatch()..start();
      transport.deliver({
        'type': 'stopExpired',
        'sessionId': session.sessionId,
        'stopId': session.stopId,
      });
      return clock;
    }

    test(
      'stalled batch response body blocks once and never promotes partial',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        final release = Completer<void>();
        addTearDown(() async {
          if (!release.isCompleted) release.complete();
          await server.close(force: true);
        });
        server.listen((request) async {
          if (request.uri.path.contains('health')) {
            request.response.statusCode = 200;
            await request.response.close();
            return;
          }
          await request.drain<void>();
          request.response.statusCode = 200;
          request.response.headers.contentType = ContentType.json;
          request.response.write('{"text":"unfinished');
          await request.response.flush();
          await release.future;
        });
        service.endpoints = [AsrEndpoint('127.0.0.1', server.port)];

        final clock = await startAndStopIntoStopExpired();
        await pumpUntil(
          () => blocked.isNotEmpty,
          timeout: const Duration(seconds: 15),
          label: 'blocked callback',
        );

        expect(clock.elapsed, lessThan(const Duration(seconds: 8)));
        expect(blocked, hasLength(1));
        expect(finals, isEmpty);
        expect(service.batchDiagnosis, isNotNull);
        expect(service.batchDiagnosis!.failure, isNotNull);
        expect(service.batchDiagnosis!.bytes, greaterThan(0));
        expect(telemetry, contains('http_batch_failed'));
        expect(telemetry, contains('recovery_blocked'));
      },
      timeout: const Timeout(Duration(seconds: 30)),
    );

    test(
      'service-unavailable backoff sleeps never cross the batch budget',
      () async {
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        var batchPosts = 0;
        addTearDown(() => server.close(force: true));
        server.listen((request) async {
          if (request.uri.path.contains('health')) {
            request.response.statusCode = 200;
            await request.response.close();
            return;
          }
          batchPosts++;
          await request.drain<void>();
          request.response.statusCode = 503;
          request.response.headers.contentType = ContentType.json;
          request.response.headers.set(HttpHeaders.retryAfterHeader, '5');
          request.response.write('{"error":"unavailable","request_id":"r-1"}');
          await request.response.close();
        });
        service.endpoints = [AsrEndpoint('127.0.0.1', server.port)];

        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final transport = await completeHandshake(transports.latest);
        recorder.emit(pcm(3200, 1));
        await pumpUntil(() => service.session!.capturedSeq == 1);
        await service.stopStreaming();
        service.debugBatchRecoveryBudgetForTest = const Duration(seconds: 2);
        final session = service.session!;
        final clock = Stopwatch()..start();
        transport.deliver({
          'type': 'stopExpired',
          'sessionId': session.sessionId,
          'stopId': session.stopId,
        });

        await pumpUntil(
          () => blocked.isNotEmpty,
          timeout: const Duration(seconds: 10),
          label: 'blocked after 503',
        );
        expect(clock.elapsed, lessThan(const Duration(milliseconds: 1500)));
        expect(batchPosts, 1);
        expect(blocked, hasLength(1));
        expect(finals, isEmpty);
        expect(telemetry, contains('service_retries_spent'));
      },
      timeout: const Timeout(Duration(seconds: 20)),
    );
  });
}
