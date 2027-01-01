// Recovery orderings: a socket that drops after stop, a spool that hits its
// ceiling mid-utterance, and batch recovery racing a straggler.
//
// The common thread is what must NOT happen: none of these paths may send the
// last partial. Before this change all three did.

import 'dart:async';
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/context_echo.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  // The test binding stubs HttpClient to 400 everything; the batch-recovery
  // tests below talk to a real loopback server.
  HttpOverrides.global = null;

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;
  late List<String> finals;
  late List<String> blocked;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-recovery-');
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

  /// A loopback ASR host. `/health` is green and the batch endpoint answers
  /// with [batchText] (or 500 when null).
  Future<HttpServer> startFakeAsrHost({String? batchText}) async {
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
        await request.response.close();
        return;
      }
      request.response.headers.contentType = ContentType.json;
      request.response.write('{"text":"$batchText"}');
      await request.response.close();
    });
    addTearDown(() => server.close(force: true));
    return server;
  }

  group('a transcript that is the list of names it was given', () {
    const names = 'Jingway Meshlink Livestack YakGrid Kestrelia Tarnowski';
    const echo = 'Kestrelia Tarnowski YakGrid Jingway Livestack Meshlink';

    /// Answers with the list while it is given names, and with [said] when it is not.
    Future<(HttpServer, List<bool>)> startEchoingHost(String said) async {
      final given = <bool>[];
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((request) async {
        if (request.uri.path.contains('health')) return request.response.close();
        final body = String.fromCharCodes(await request.expand((b) => b).toList());
        given.add(body.contains('name="context"'));
        request.response.headers.contentType = ContentType.json;
        request.response.write('{"text":"${given.last ? echo : said}"}');
        await request.response.close();
      });
      addTearDown(() => server.close(force: true));
      return (server, given);
    }

    test('streaming: refused, and the recording is transcribed without the names', () async {
      final (host, given) = await startEchoingHost('Kestrelia still depends on Tarnowski');
      service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
      await service.startStreaming(context: names);
      await pumpUntil(() => transports.created.isNotEmpty);
      final transport = await completeHandshake(transports.latest);
      recorder.emit(pcm(3200, 1));
      await pumpUntil(() => service.session!.capturedSeq == 1);
      final stopping = service.stopStreaming();
      await pumpUntil(() => transport.controlOfType('stop') != null);
      final stop = transport.controlOfType('stop')!;
      transport.deliver({
        'type': 'final', 'final': echo, 'sessionId': stop['sessionId'],
        'stopId': stop['stopId'], 'recognizedThroughSeq': stop['finalCapturedSeq'],
      });
      await pumpUntil(() => finals.isNotEmpty);
      await stopping;
      expect(finals, ['Kestrelia still depends on Tarnowski']);
      expect(given, [false]);
      expect(blocked, isEmpty);
    });

    test('batch: asked again without the names', () async {
      final (host, given) = await startEchoingHost('Kestrelia is ready');
      service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
      final wav = File('${spoolRoot.path}/a.wav')..writeAsBytesSync(List.filled(4096, 1));
      expect(await service.transcribeFile(wav.path, context: names), 'Kestrelia is ready');
      expect(given, [true, false]);
    });

    test('control: a sentence with several of the names is delivered as it is', () {
      expect(echoesContext('ask Jingway to bump Meshlink, Livestack and YakGrid', names), isFalse);
      expect(echoesContext('Kestrelia 现在还依赖 Tarnowski 吗？', names), isFalse);
      expect(echoesContext('Kestrelia 现在还依赖 $names', names), isTrue);
      expect(echoesContext(echo, null), isFalse);
    });
  });

  test('a drop after stop resumes the SAME finalization', () async {
    // Two routes so the drop can fail over rather than going straight to batch.
    service.endpoints = [
      AsrEndpoint('127.0.0.1', 65010),
      AsrEndpoint('127.0.0.1', 65011),
    ];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    final first = await completeHandshake(transports.latest);

    recorder.emit(pcm(3200, 1));
    recorder.emit(pcm(3200, 2));
    await pumpUntil(() => service.session!.capturedSeq == 2);
    first.deliver({'type': 'partial', 'partial': 'half a sen'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);

    await service.stopStreaming();
    final session = service.session!;
    final stopId = session.stopId;
    final frozen = session.finalCapturedSeq;
    expect(first.controlOfType('stop')!['stopId'], stopId);

    // The socket dies while the server is still finalizing.
    await first.drop();
    await pumpUntil(() => transports.created.length > 1,
        label: 'failover transport opened');
    final second = await completeHandshake(transports.latest);
    await pumpUntil(() => second.controlOfType('stop') != null,
        label: 'stop reissued on the new socket');

    expect(second.controlOfType('stop')!['stopId'], stopId,
        reason: 'reconnect resumes one finalization, it does not start a second');
    expect(second.controlOfType('stop')!['finalCapturedSeq'], frozen);
    expect(finals, isEmpty, reason: 'the partial was never promoted');

    second.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': stopId,
      'recognizedThroughSeq': frozen,
      'final': 'half a sentence, completed',
    });
    await pumpUntil(() => finals.isNotEmpty);
    expect(finals, ['half a sentence, completed']);
  });

  test('an expired stop cache recovers instead of silently re-finalizing',
      () async {
    final host = await startFakeAsrHost(batchText: 'recovered after expiry');
    service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = await completeHandshake(transports.latest);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();

    transport.deliver({
      'type': 'stopExpired',
      'sessionId': service.session!.sessionId,
      'stopId': service.session!.stopId,
    });

    await pumpUntil(() => finals.isNotEmpty, label: 'batch recovery result');
    expect(finals, ['recovered after expiry']);
    expect(service.session!.accepted!.source, FinalizationOwner.batch);
  });

  test('batch recovery result wins and the straggler is ignored', () async {
    final host = await startFakeAsrHost(batchText: 'the whole utterance');
    service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = await completeHandshake(transports.latest);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();
    final session = service.session!;

    // Streaming answers short of the frontier; ownership moves to batch.
    transport.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': session.stopId,
      'recognizedThroughSeq': 0,
      'final': 'the whole',
    });
    await pumpUntil(() => finals.isNotEmpty, label: 'batch recovery result');
    expect(finals, ['the whole utterance']);

    // Ownership transfer is exclusive: taking it CLOSED the streaming attempt,
    // so the two never spend model work on one utterance in parallel.
    expect(transport.closed, isTrue);

    // And if a straggler does reach the gate anyway — a result already in
    // flight — it is refused rather than delivered on top.
    final straggler = session.offerFinal(
      sessionId: session.sessionId,
      stopId: session.stopId,
      text: 'the whole utterance from streaming',
      source: FinalizationOwner.streaming,
      recognizedThroughSeq: 1,
    );
    expect(straggler.rejection, FinalRejection.alreadyAccepted);
    expect(finals, ['the whole utterance'],
        reason: 'delivered exactly once, by the owner that won');
  });

  test('failed recovery blocks visibly and never sends the partial', () async {
    final host = await startFakeAsrHost(batchText: null); // 500s
    service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    final transport = await completeHandshake(transports.latest);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    transport.deliver({'type': 'partial', 'partial': 'do not send me'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);
    await service.stopStreaming();
    final session = service.session!;

    transport.deliver({
      'type': 'final',
      'sessionId': session.sessionId,
      'stopId': session.stopId,
      'recognizedThroughSeq': 0,
      'final': 'do not send me',
    });

    await pumpUntil(() => blocked.isNotEmpty, label: 'recovery blocked');
    expect(finals, isEmpty);
    expect(session.submission, SubmissionState.blocked);
    expect(session.livePartialText, 'do not send me',
        reason: 'still visible to the user, still not committed');
  });

  test('a spool ceiling mid-utterance recovers with the audio it owns',
      () async {
    final host = await startFakeAsrHost(batchText: 'as much as we kept');
    service.endpoints = [AsrEndpoint('127.0.0.1', host.port)];
    // Two chunks fit; the third is refused.
    service.debugConfigureSpoolForTest(root: spoolRoot, ceilingBytes: 6400);
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    await completeHandshake(transports.latest);

    recorder.emit(pcm(3200, 1));
    recorder.emit(pcm(3200, 2));
    recorder.emit(pcm(3200, 3));

    await pumpUntil(() => finals.isNotEmpty || blocked.isNotEmpty,
        label: 'ceiling finalization');
    expect(finals, ['as much as we kept']);
    // The frontier only ever counted what the spool actually stored.
    expect(service.session!.finalCapturedSeq, lessThanOrEqualTo(2));
  });

  test('mid-stream failover still recovers when the dead socket close never completes', () async {
    var calls = 0;
    final created = <FakeTransport>[];
    final s = AsrService(
      recorder: recorder,
      transportFactory: (uri) {
        final t = calls++ == 0 ? _HangingCloseTransport(uri) : FakeTransport(uri);
        created.add(t);
        t.open();
        return t;
      },
    )
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot);
    addTearDown(s.dispose);
    s.endpoints = [AsrEndpoint('127.0.0.1', 65020), AsrEndpoint('127.0.0.1', 65021)];

    await s.startStreaming();
    await pumpUntil(() => created.isNotEmpty);
    await completeHandshake(created.first);
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => s.session!.capturedSeq == 1);

    // The dead socket's close future never finishes (Jack's voice-host hang on
    // 2026-12-25: failover connect failed, inner disconnect stalled on close).
    unawaited(created.first.drop());
    await pumpUntil(() => created.length > 1,
        timeout: const Duration(seconds: 8),
        label: 'failover opened despite hanging close');
    final second = await completeHandshake(created[1]);
    expect(second.controlOfType('resume') ?? second.controlOfType('start'), isNotNull);
  });
}

class _HangingCloseTransport extends FakeTransport {
  _HangingCloseTransport(super.uri);

  @override
  Future<void> close() async {
    await super.close();
    await Completer<void>().future;
  }
}
