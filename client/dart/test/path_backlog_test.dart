import 'dart:async';
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/recovery_policy.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mesh_route/testing.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;
  installFakeRouteCoreBackend();

  group('path backlog policy constants', () {
    test('ack stall budget exceeds the router 5s warm pre-partial failover', () {
      expect(kPathBacklogLimit, const Duration(seconds: 4));
      expect(kPathBacklogAckStall, const Duration(seconds: 8));
      expect(kPathBacklogAckStall.inSeconds, greaterThan(5));
      expect(kPathBacklogWarmingGrace, const Duration(seconds: 10));
    });
  });

  group('AsrService path backlog and eligible alternatives', () {
    late Directory spoolRoot;
    late FakeRecorder recorder;
    late FakeTransportFactory transports;
    late AsrService service;
    late List<String> messages;
    late List<String> blocked;

    final ep1 = AsrEndpoint('127.0.0.1', 65111);
    final ep2 = AsrEndpoint('127.0.0.1', 65112);

    setUp(() async {
      spoolRoot = await Directory.systemTemp.createTemp('asr-backlog-');
      recorder = FakeRecorder();
      transports = FakeTransportFactory();
      messages = [];
      blocked = [];
      service = AsrService(recorder: recorder, transportFactory: transports.call)
        ..debugDisableProbingForTest()
        ..debugConfigureSpoolForTest(root: spoolRoot)
        ..endpoints = [ep1, ep2];
      service.onTelemetry = (_, _, msg, _) => messages.add(msg);
      service.onBlocked = blocked.add;
    });

    tearDown(() async {
      service.dispose();
      // Windows releases async spool file handles slightly after dispose.
      try {
        await Future<void>.delayed(const Duration(milliseconds: 50));
        if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
      } catch (_) {
        // Scratch dir under system temp; a lingering handle must not fail a test.
      }
    });

    Future<FakeTransport> connectAndAck({int ackSeq = -1}) async {
      expect(await service.startStreaming(), isTrue);
      await pumpUntil(() => transports.created.isNotEmpty);
      final t = transports.latest;
      await pumpUntil(() => t.controlOfType('start') != null);
      t.deliver({
        'type': 'started',
        'sessionId': t.controlOfType('start')!['sessionId'],
        'ackSeq': ackSeq,
        'control': kAsrProtocolV2,
      });
      await pumpUntil(() => service.session?.transport == TransportState.streaming);
      return t;
    }

    // 50 x 100 ms chunks = 5 s of captured audio with ackSeq -1, so unacked
    // audio exceeds kPathBacklogLimit (4 s) immediately even though the 2 s
    // send window leaves most chunks spooled on the client.
    Future<void> emitFiveSecondsUnacked() async {
      for (var i = 0; i < 50; i++) {
        recorder.emit(pcm(3200, i + 1));
      }
      await pumpUntil(() => service.session?.capturedSeq == 50);
    }

    Future<void> deliverPartial(FakeTransport t) async {
      t.deliver({'type': 'partial', 'partial': 'already heard words'});
      await pumpUntil(() => service.session?.livePartialText.isNotEmpty == true);
    }

    test(
      'recent warming heartbeats exempt an 8s+ ack stall even after a partial',
      () async {
        final t = await connectAndAck(ackSeq: -1);
        final startingEp = service.currentEndpoint?.id;
        await emitFiveSecondsUnacked();
        await deliverPartial(t);
        expect(service.session?.livePartialText, isNotEmpty);

        void warm() => t.deliver({'type': 'warming', 'elapsedMs': 3000, 'expectedMs': 15000});
        warm();
        final hb = Timer.periodic(const Duration(seconds: 2), (_) => warm());
        addTearDown(hb.cancel);

        // Ack stall from `started` crosses 8 s while warming stays <2 s old.
        await Future<void>.delayed(const Duration(milliseconds: 9200));
        hb.cancel();

        expect(messages, isNot(contains('backlog_failover')));
        expect(service.session?.backlogFailoverSpent, isFalse);
        expect(service.currentEndpoint?.id, startingEp);
        expect(service.isRecording, isTrue);
        expect(transports.created, hasLength(1));
      },
      timeout: const Timeout(Duration(seconds: 20)),
    );

    test(
      '4s backlog stays put before 8s ack stall, then recheck timer leaves once to eligible route',
      () async {
        final t = await connectAndAck(ackSeq: -1);
        final startingEp = service.currentEndpoint!.id;
        await emitFiveSecondsUnacked();
        await deliverPartial(t);

        // Past the 4 s unacked-audio mark but well before 8 s of ack silence.
        await Future<void>.delayed(const Duration(milliseconds: 4500));
        expect(messages, isNot(contains('backlog_failover')));
        expect(service.currentEndpoint?.id, startingEp);

        // All 50 chunks arrived in a burst, so only the one-shot recheck timer
        // can fire the 8 s decision when no new audio arrives.
        await pumpUntil(
          () => messages.contains('backlog_failover'),
          timeout: const Duration(seconds: 7),
          label: 'backlog failover after 8s ack stall',
        );
        await pumpUntil(() => transports.created.length >= 2,
            timeout: const Duration(seconds: 4), label: 'replacement socket');
        final t2 = transports.latest;
        await pumpUntil(() => t2.controlOfType('resume') != null);
        t2.deliver({
          'type': 'resumed',
          'sessionId': t2.controlOfType('resume')!['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        await pumpUntil(() => service.session?.transport == TransportState.streaming);
        expect(service.currentEndpoint?.id, isNot(startingEp));
        expect(service.currentEndpoint?.id, ep2.id);
        await Future<void>.delayed(const Duration(milliseconds: 400));
        expect(messages.where((m) => m == 'backlog_failover'), hasLength(1));
      },
      timeout: const Timeout(Duration(seconds: 25)),
    );

    test(
      'path backlog never leaves onto a quarantined-only alternative',
      () async {
        await connectAndAck(ackSeq: -1);
        final current = service.currentEndpoint!;
        final other = current.id == ep1.id ? ep2 : ep1;

        // FakeRouteCoreHandle maps recordPathFailure -> recordUnreachable and
        // marks failures >= 3 as state=quarantined (its ranked() also keeps
        // quarantined keys at the tail just like mesh-route-core route.rs).
        for (var i = 0; i < 3; i++) {
          service.debugRecordPathFailureForTest(other);
        }
        expect(service.debugIsQuarantined(other.id), isTrue);
        // Positive control: the raw picker still offers the quarantined tail.
        expect(service.pickBest(exclude: current)?.id, other.id);

        await emitFiveSecondsUnacked();
        await deliverPartial(transports.latest);
        await Future<void>.delayed(const Duration(milliseconds: 8600));

        expect(messages, isNot(contains('backlog_failover')));
        expect(service.session?.backlogFailoverSpent, isFalse);
        expect(service.currentEndpoint?.id, current.id);
        expect(transports.created, hasLength(1));
      },
      timeout: const Timeout(Duration(seconds: 20)),
    );

    test('newSocket clears last warming so an old socket warmer cannot exempt replacement', () async {
      final t = await connectAndAck(ackSeq: -1);
      t.deliver({'type': 'warming', 'elapsedMs': 500, 'expectedMs': 10000});
      await pumpUntil(() => service.debugSocketHasWarmingForTest);
      expect(service.debugSocketHasWarmingForTest, isTrue);

      service.debugNewYakGridSocketForTest();
      expect(service.debugSocketHasWarmingForTest, isFalse,
          reason: 'newSocket() resets both socketWarmingAt and lastWarmingAt');
    });

    test(
      'mid-stream failover refuses a quarantined alternative and keeps capturing',
      () async {
        final t = await connectAndAck(ackSeq: -1);
        final current = service.currentEndpoint!;
        final other = current.id == ep1.id ? ep2 : ep1;
        for (var i = 0; i < 3; i++) {
          service.debugRecordPathFailureForTest(other);
        }
        expect(service.debugIsQuarantined(other.id), isTrue);
        expect(service.pickBest(exclude: current)?.id, other.id,
            reason: 'positive control: raw picker tail would pick quarantined other');

        await t.drop();
        await pumpUntil(() => messages.contains('no_alternative'),
            timeout: const Duration(seconds: 5), label: 'no_alternative failover');
        expect(messages, contains('streaming_lost_capture_continues'));
        expect(messages, isNot(contains('resumed')));
        expect(transports.created, hasLength(1),
            reason: 'never opened a socket to the quarantined route');
        expect(service.isRecording, isTrue);
        expect(service.session?.transport, TransportState.unavailable);
        expect(blocked, isEmpty);
      },
      timeout: const Timeout(Duration(seconds: 10)),
    );
  });
}
