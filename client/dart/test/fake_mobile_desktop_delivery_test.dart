import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mesh_route/mesh_route.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;

  for (final deviceKind in ['fake-mobile', 'fake-desktop']) {
    group('$deviceKind device', () {
      late Directory spoolRoot;
      late FakeRecorder recorder;
      late FakeTransportFactory transports;
      late AsrService service;
      late List<String> finals;
      late int stalls;

      setUp(() async {
        spoolRoot = await Directory.systemTemp.createTemp('asr-fake-device-');
        recorder = FakeRecorder();
        transports = FakeTransportFactory();
        service = AsrService(recorder: recorder, transportFactory: transports.call)
          ..debugDisableProbingForTest()
          ..debugConfigureSpoolForTest(root: spoolRoot)
          ..endpoints = [
            AsrEndpoint('127.0.0.1', 65030),
            AsrEndpoint('127.0.0.1', 65031),
          ];
        finals = [];
        stalls = 0;
        service.onFinal = finals.add;
        service.onCaptureStalled = () => stalls++;
      });

      tearDown(() async {
        service.dispose();
        if (await spoolRoot.exists()) await spoolRoot.delete(recursive: true);
      });

      bool anyPenalized() =>
          service.routeSnapshot.routes.any((r) => r.state != MeshRouteState.eligible);

      Future<FakeTransport> completeHandshake(FakeTransport transport) async {
        await pumpUntil(() => transport.controlOfType('start') != null ||
            transport.controlOfType('resume') != null);
        final open = transport.controlOfType('start') ??
            transport.controlOfType('resume')!;
        transport.deliver({
          'type': open['type'] == 'resume' ? 'resumed' : 'started',
          'sessionId': open['sessionId'],
          'ackSeq': -1,
          'control': kAsrProtocolV2,
        });
        return transport;
      }

      test('capture interruption re-opens the mic into the SAME session', () async {
        expect(await service.startStreaming(), isTrue);
        recorder.emit(pcm(2560, 1));
        await pumpUntil(() => service.session!.capturedSeq == 1);
        final session = service.session!;

        await recorder.endStreamUnprompted();
        await pumpUntil(() => recorder.startCount == 2, label: 'mic re-opened');
        recorder.emit(pcm(2560, 2));
        await pumpUntil(() => session.capturedSeq == 2, label: 'post-interrupt audio');
        expect(identical(service.session, session), isTrue);
        expect(stalls, 0);
      });

      test('backlog captured while socket handshake is held is retained once and delivers one final', () async {
        transports.autoOpen = false;
        expect(await service.startStreaming(), isTrue);
        await pumpUntil(() => transports.created.isNotEmpty);
        recorder.emit(pcm(3200, 1));
        recorder.emit(pcm(3200, 2));
        recorder.emit(pcm(3200, 3));
        await pumpUntil(() => service.session!.capturedSeq == 3, label: 'backlog captured locally');
        final session = service.session!;

        transports.latest.open();
        final t = await completeHandshake(transports.latest);
        await service.stopStreaming();
        expect(session.capturedSeq, 3, reason: 'backlog is not double-counted');
        t.deliver({
          'type': 'final',
          'sessionId': session.sessionId,
          'stopId': session.stopId,
          'recognizedThroughSeq': session.finalCapturedSeq,
          'final': 'all three frames recognized',
        });
        await pumpUntil(() => finals.isNotEmpty, label: 'final delivered');
        await Future<void>.delayed(const Duration(milliseconds: 100));
        expect(finals, ['all three frames recognized']);
      });

      test('socket drop after stop retries on a new route with one finalization and ignores straggler', () async {
        await service.startStreaming();
        await pumpUntil(() => transports.created.isNotEmpty);
        final first = await completeHandshake(transports.latest);
        recorder.emit(pcm(3200, 1));
        recorder.emit(pcm(3200, 2));
        await pumpUntil(() => service.session!.capturedSeq == 2);

        await service.stopStreaming();
        final session = service.session!;
        final stopId = session.stopId;
        final frozen = session.finalCapturedSeq;
        await first.drop();
        await pumpUntil(() => transports.created.length > 1, label: 'failover socket opened');
        final second = await completeHandshake(transports.latest);
        await pumpUntil(() => second.controlOfType('stop') != null, label: 'stop reissued');
        expect(second.controlOfType('stop')!['stopId'], stopId);
        expect(second.controlOfType('stop')!['finalCapturedSeq'], frozen);

        second.deliver({
          'type': 'final',
          'sessionId': session.sessionId,
          'stopId': stopId,
          'recognizedThroughSeq': frozen,
          'final': 'single recovered sentence',
        });
        await pumpUntil(() => finals.isNotEmpty);
        final straggler = session.offerFinal(
          sessionId: session.sessionId,
          stopId: stopId,
          text: 'late duplicate',
          source: FinalizationOwner.streaming,
          recognizedThroughSeq: frozen,
        );
        expect(straggler.rejection, FinalRejection.alreadyAccepted);
        await Future<void>.delayed(const Duration(milliseconds: 100));
        expect(finals, ['single recovered sentence']);
      });

      test('cancellation during retry/connect stops retries and delivers no final', () async {
        expect(await service.startStreaming(), isTrue);
        await pumpUntil(() => transports.created.isNotEmpty &&
            transports.latest.controlOfType('start') != null);
        await service.cancelStreaming();
        await Future<void>.delayed(const Duration(milliseconds: 300));
        expect(finals, isEmpty);
        expect(anyPenalized(), isFalse);
        await service.cancelStreaming();
        await Future<void>.delayed(const Duration(milliseconds: 100));
        expect(finals, isEmpty);
      });
    });
  }
}
