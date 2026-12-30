// AsrService driven through the exact orderings that produced the shipped bugs.
//
// Each test names the journey it reproduces. Before this change none of them
// could be written at all: the mic and the socket were constructed inside the
// service, so "speak while the handshake is still open" was not expressible.

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory spoolRoot;
  late FakeRecorder recorder;
  late FakeTransportFactory transports;
  late AsrService service;
  late List<String> finals;
  late List<String> blocked;

  setUp(() async {
    spoolRoot = await Directory.systemTemp.createTemp('asr-lifecycle-');
    recorder = FakeRecorder();
    transports = FakeTransportFactory();
    service = AsrService(
      recorder: recorder,
      transportFactory: transports.call,
    )
      ..endpoints = [AsrEndpoint('127.0.0.1', 65010)]
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: spoolRoot);
    finals = [];
    blocked = [];
    service.onFinal = finals.add;
    service.onBlocked = blocked.add;
  });

  tearDown(() async {
    service.dispose();
    if (await spoolRoot.exists()) {
      await spoolRoot.delete(recursive: true);
    }
  });

  /// Let the handshake complete on the current transport, answering `started`
  /// with [control] as the negotiated control-protocol version.
  Future<FakeTransport> completeHandshake({int control = kAsrProtocolV2}) async {
    await pumpUntil(() => transports.created.isNotEmpty,
        label: 'transport created');
    final transport = transports.latest;
    await pumpUntil(() => transport.controlOfType('start') != null,
        label: 'start sent');
    transport.deliver({
      'type': 'started',
      'sessionId': transport.controlOfType('start')!['sessionId'],
      'ackSeq': -1,
      if (control >= kAsrProtocolV2) 'control': control,
    });
    return transport;
  }

  test('capture starts before any transport work exists', () async {
    transports.autoOpen = false; // the socket never opens
    expect(await service.startStreaming(), isTrue,
        reason: 'startStreaming reports CAPTURE, not connectivity');
    expect(recorder.started, isTrue);

    recorder.emit(pcm(3200));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    expect(service.session!.capture, CaptureState.capturing);
    expect(service.session!.transport, isNot(TransportState.streaming));
  });

  test('speech during the handshake is replayed in sequence, not lost',
      () async {
    // THE AMBER-INTERVAL BUG: the user starts talking while the route is still
    // being resolved. Hold the socket closed for the whole utterance.
    transports.autoOpen = false;
    await service.startStreaming();
    recorder.emit(pcm(3200, 1));
    recorder.emit(pcm(3200, 2));
    recorder.emit(pcm(3200, 3));
    await pumpUntil(() => service.session!.capturedSeq == 3);

    // Only now does the socket finish opening.
    await pumpUntil(() => transports.created.isNotEmpty);
    transports.latest.open();
    final transport = await completeHandshake();

    await pumpUntil(() => transport.audioSeqs.length == 3,
        label: 'captured prefix replayed');
    expect(transport.audioSeqs, [0, 1, 2],
        reason: 'the prefix replays from the spool, in order');
  });

  test('recorder tail frames land before the frontier freezes', () async {
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    // The platform pipeline was holding two more frames — the "last couple of
    // words" — and only releases them when told to stop.
    recorder.pendingTail
      ..add(pcm(3200, 2))
      ..add(pcm(3200, 3));

    await service.stopStreaming();

    expect(service.session!.finalCapturedSeq, 3,
        reason: 'drain completes BEFORE the frontier freezes');
    final stop = transport.controlOfType('stop');
    expect(stop, isNotNull);
    expect(stop!['finalCapturedSeq'], 3);
    expect(stop['stopId'], isNotNull);
  });

  test('an uncovered final is not delivered', () async {
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    recorder.emit(pcm(3200, 2));
    await pumpUntil(() => service.session!.capturedSeq == 2);
    await service.stopStreaming();

    final stop = transport.controlOfType('stop')!;
    transport.deliver({
      'type': 'final',
      'sessionId': stop['sessionId'],
      'stopId': stop['stopId'],
      'recognizedThroughSeq': 1, // one chunk short of the frozen frontier
      'final': 'open the pod bay',
    });
    await Future<void>.delayed(const Duration(milliseconds: 50));

    expect(finals, isEmpty,
        reason: 'text without coverage is not the utterance');
  });

  test('a covered final is delivered exactly once', () async {
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();

    final stop = transport.controlOfType('stop')!;
    Map<String, Object?> finalMessage() => {
          'type': 'final',
          'sessionId': stop['sessionId'],
          'stopId': stop['stopId'],
          'recognizedThroughSeq': 1,
          'final': 'open the pod bay doors',
        };
    transport.deliver(finalMessage());
    await pumpUntil(() => finals.isNotEmpty);
    // A duplicate from a server retry, or a resumed stop answering twice.
    transport.deliver(finalMessage());
    await Future<void>.delayed(const Duration(milliseconds: 50));

    expect(finals, ['open the pod bay doors']);
  });

  test('a slow final is never replaced by the latest partial', () async {
    // THE 12-SECOND BUG: partials arrived, the deadline expired, and the
    // partial went to the pane as if it were the whole utterance.
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    transport.deliver({'type': 'partial', 'partial': 'open the pod'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);

    await service.stopStreaming();
    // The server takes its time; nothing else arrives.
    await Future<void>.delayed(const Duration(milliseconds: 200));

    expect(finals, isEmpty);
    expect(service.session!.submission, SubmissionState.waitingTranscript,
        reason: 'the durable submit stays pending rather than guessing');
  });

  // The durable outcome record could not localize a latency regression: it
  // stamped only tap->outcome (speaking time and finalization fused) and threw
  // away the FinalizationOwner, so "was that final streamed or batched?" and
  // "how long was the flush wait?" had no answer outside a phone-local log.
  test('an accepted final stamps its source and the boundary latencies',
      () async {
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    expect(service.firstPartialMs, isNull, reason: 'no partial has arrived yet');
    transport.deliver({'type': 'partial', 'partial': 'open the pod'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);
    expect(service.firstPartialMs, isNotNull,
        reason: 'first PCM -> first partial is the capture-first cost');
    expect(service.firstPartialMs, greaterThanOrEqualTo(0));
    // The split that says WHICH half of first-partial is slow. Transport was up
    // before this PCM (handshake completed first here), so its share is 0 and
    // the whole first-partial cost is server decode.
    expect(service.transportReadyMs, isNotNull);
    expect(service.transportReadyMs, lessThanOrEqualTo(service.firstPartialMs!),
        reason: 'transport-up cannot exceed first-partial');

    await service.stopStreaming();
    final frozen = service.session!.finalCapturedSeq;
    transport.deliver({
      'type': 'final',
      'final': 'open the pod bay doors',
      'sessionId': service.session!.sessionId,
      'stopId': service.session!.stopId,
      'recognizedThroughSeq': frozen,
    });
    await pumpUntil(() => finals.isNotEmpty, label: 'covered final accepted');

    expect(service.finalSource, 'streaming',
        reason: 'a streaming final must not be reported as batch recovery');
    expect(service.finalizeMs, isNotNull,
        reason: 'stop -> final is the flush wait the user feels');
    expect(service.finalizeMs, greaterThanOrEqualTo(0));
  });

  // first_partial_ms is measured from the first PCM chunk — from when the MIC
  // OPENS, not from when the user speaks. Measured against the live server,
  // leading silence passes through one-for-one (0s/1s/2s of silence produced
  // 711ms/1698ms/2764ms first-partial) while latency from speech onset stayed
  // ~700ms throughout. Without this field the metric reports the user's own
  // pause as multi-second system latency, and sends people hunting a phantom.
  test('the pause before speaking is measured, not billed as latency',
      () async {
    await service.startStreaming();
    await completeHandshake();

    // Quiet room: near-silent chunks establish the noise floor.
    for (var i = 0; i < 6; i++) {
      recorder.emit(pcm(3200, 0));
    }
    await pumpUntil(() => service.session!.capturedSeq == 6);
    expect(service.speechOnsetMs, isNull,
        reason: 'silence must not be mistaken for speech');

    // The user starts talking.
    recorder.emit(pcm(3200, 90));
    await pumpUntil(() => service.speechOnsetMs != null,
        label: 'speech onset detected');
    expect(service.speechOnsetMs, greaterThanOrEqualTo(0));
  });

  // The field caught this: every observed onset landed in 299-400ms, pinned at
  // the detector's own 3-chunk warmup, for a user who was speaking immediately.
  // A metric that cannot return a small number invents a pause that isn't there.
  test('speech in the very first chunk reports an immediate onset', () async {
    await service.startStreaming();
    await completeHandshake();

    recorder.emit(pcm(3200, 90)); // talking from the first frame
    await pumpUntil(() => service.speechOnsetMs != null,
        label: 'onset detected on the first chunk');
    expect(service.speechOnsetMs, lessThan(300),
        reason: 'no warmup floor may be added to the user\'s pause');
  });

  test('onset detection never gates capture', () async {
    await service.startStreaming();
    await completeHandshake();
    // Pure silence for the whole session: onset never fires, and every chunk is
    // still captured and owned. A wrong guess costs a telemetry field, never a
    // word of speech.
    for (var i = 0; i < 5; i++) {
      recorder.emit(pcm(3200, 0));
    }
    await pumpUntil(() => service.session!.capturedSeq == 5);
    expect(service.speechOnsetMs, isNull);
    expect(service.session!.capturedSeq, 5,
        reason: 'silent audio is captured exactly like speech');
  });

  test('a fresh dictation does not inherit the previous one\'s latencies',
      () async {
    await service.startStreaming();
    final transport = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    transport.deliver({'type': 'partial', 'partial': 'first'});
    await pumpUntil(() => service.session!.livePartialText.isNotEmpty);
    expect(service.firstPartialMs, isNotNull);

    // Finish the first dictation, or the second start is refused as
    // already_recording and never reaches the reset this asserts.
    await service.stopStreaming();
    await service.startStreaming();
    expect(service.firstPartialMs, isNull);
    expect(service.finalizeMs, isNull);
    expect(service.transportReadyMs, isNull);
    expect(service.finalSource, isNull,
        reason: 'a stale source would misattribute the next dictation');
  });

  // Backpressure used to be a flat count of 16 frames, so the audio actually
  // allowed in flight depended on whatever buffer size the platform recorder
  // chose — and RecordConfig requests none. Measured against the live server,
  // varying ONLY chunk size moved first-partial from 623ms (160ms frames) to
  // 1126ms (20ms frames): a ~500ms swing from a flow-control knob. Bounding
  // BYTES makes the budget mean the same thing on every device.
  test('small frames are not throttled harder than large ones', () async {
    await service.startStreaming();
    final transport = await completeHandshake();

    // 20ms frames (640 bytes). Under the old 16-FRAME cap only 16 could fly
    // before an ack; the byte budget allows far more of these small frames.
    for (var i = 0; i < 40; i++) {
      recorder.emit(pcm(640, 7));
    }
    await pumpUntil(() => service.session!.capturedSeq == 40);
    await pumpUntil(() => transport.audioSeqs.length > 16,
        label: 'more than 16 small frames in flight without an ack');

    expect(transport.audioSeqs.length, greaterThan(16),
        reason: 'a 16-FRAME cap would have stalled here at exactly 16');
    expect(service.observedChunkBytes, closeTo(640, 64),
        reason: 'the device frame size is learned, not assumed');
  });

  test('stop during connect keeps one identity and does not restart capture',
      () async {
    transports.autoOpen = false;
    await service.startStreaming();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    // Flush while the handshake is still in flight.
    await service.stopStreaming();
    final session = service.session!;
    expect(session.stopRequested, isTrue);
    expect(session.capture, CaptureState.stopped);
    final stopId = session.stopId;

    // The handshake finally completes. It must reissue THIS stop, not reopen
    // the mic.
    await pumpUntil(() => transports.created.isNotEmpty);
    transports.latest.open();
    final transport = await completeHandshake();
    await pumpUntil(() => transport.controlOfType('stop') != null,
        label: 'stop reissued after late handshake');

    expect(session.capture, CaptureState.stopped);
    expect(session.stopId, stopId, reason: 'one utterance, one stop identity');
    expect(transport.controlOfType('stop')!['finalCapturedSeq'],
        session.finalCapturedSeq);
  });

  test('a v1 uncovered final is refused, not assumed complete', () async {
    await service.startStreaming();
    final transport = await completeHandshake(control: kAsrProtocolV1);
    expect(service.session!.protocolVersion, kAsrProtocolV1);

    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();

    final stop = transport.controlOfType('stop')!;
    transport.deliver({
      'type': 'final',
      'sessionId': stop['sessionId'],
      'stopId': stop['stopId'],
      'final': 'legacy path',
    });
    // Wait for the gate to have SEEN it, rather than for a delivery that must
    // never come.
    await pumpUntil(
      () => service.session!.rejections.contains(FinalRejection.coverageMissing),
      label: 'v1 final refused',
    );

    // A v1 final with no coverage field is no longer delivered: it is refused
    // and recovery owns the utterance.
    expect(finals, isEmpty);
    expect(service.session!.accepted, isNull);
  });

  // --- recovery reissues before it re-uploads ------------------------------
  //
  // Field case: the engine emitted a covered final at +13s, the frame never
  // reached the phone, and the pane got the text at +54s — 20s of deadline plus
  // 20s re-uploading audio the engine still held in its stop cache. The
  // mechanism to ask for it again already existed and was wired only to socket
  // failover.

  test('a lost final frame is recovered by reissuing the same stop', () async {
    await service.startStreaming();
    final first = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    // The engine is alive: it acknowledged the chunk. Only such an engine can
    // hold a stop result worth replaying.
    first.deliver({'type': 'ack', 'ackSeq': 0});
    await service.stopStreaming();
    final stop = first.controlOfType('stop')!;

    // The engine answered; the answer was lost on the way back. Nothing on this
    // socket says so, which is exactly why the deadline exists.
    service.debugExpireRecoveryDeadlineForTest();

    await pumpUntil(() => transports.created.length == 2,
        label: 'a reissue connects again');
    final again = transports.latest;
    // The SAME endpoint, not the next-best one: it is the only one that can
    // replay this stop.
    expect(again.uri, first.uri);
    await pumpUntil(() => again.controlOfType('resume') != null,
        label: 'resume, not start');
    again.deliver({
      'type': 'resumed',
      'sessionId': stop['sessionId'],
      'ackSeq': 0,
      'control': kAsrProtocolV2,
    });
    await pumpUntil(() => again.controlOfType('stop') != null,
        label: 'the same stop is reissued');
    expect(again.controlOfType('stop')!['stopId'], stop['stopId']);

    again.deliver({
      'type': 'final',
      'sessionId': stop['sessionId'],
      'stopId': stop['stopId'],
      'final': 'the cached answer',
      'recognizedThroughSeq': service.session!.finalCapturedSeq,
    });
    await pumpUntil(() => finals.isNotEmpty, label: 'the replayed final lands');
    expect(finals, ['the cached answer']);
    // Counted, not inferred from a latency histogram.
    expect(service.stopReissueOutcome, 'answered');
  });

  test('an unanswered reissue falls through to batch, and is not retried',
      () async {
    await service.startStreaming();
    final first = await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    first.deliver({'type': 'ack', 'ackSeq': 0});
    await service.stopStreaming();

    service.debugExpireRecoveryDeadlineForTest();
    await pumpUntil(() => transports.created.length == 2,
        label: 'the one reissue');
    // A second expiry must not open a third socket: one attempt per dictation,
    // then the expensive path owns it.
    service.debugExpireRecoveryDeadlineForTest();
    await Future<void>.delayed(const Duration(milliseconds: 50));
    expect(transports.created.length, 2);
    void _ = first.uri;
  });

  test('an engine that acked nothing is not asked to replay a stop', () async {
    // Phone log 1793666295712: the relay accepted the socket and `start`, but
    // the engine behind it (cold) never acknowledged one chunk. The reissue
    // reconnected to that same engine and waited 5 s for a cached answer it
    // could not have.
    await service.startStreaming();
    await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);
    await service.stopStreaming();

    service.debugExpireRecoveryDeadlineForTest();
    await pumpUntil(() => service.stopReissueOutcome == 'engine_acked_nothing',
        label: 'the reissue is skipped, with its reason counted');
    expect(transports.created.length, 1,
        reason: 'no second socket to the engine that holds nothing');
  });

  test('the reissue budget is per dictation, not per app launch', () async {
    // The flag lives on the service, so without a reset at capture start only
    // the FIRST dictation after launch would ever get the cheap recovery.
    for (final round in ['first', 'second']) {
      transports.created.clear();
      await service.startStreaming();
      final live = await completeHandshake();
      recorder.emit(pcm(3200, 1));
      await pumpUntil(() => service.session!.capturedSeq == 1);
      live.deliver({'type': 'ack', 'ackSeq': 0});
      await service.stopStreaming();
      service.debugExpireRecoveryDeadlineForTest();
      await pumpUntil(() => transports.created.length == 2,
          label: 'a reissue on the $round dictation');
      await service.cancelStreaming();
    }
  });

  test('the recording is materialized when the frontier freezes', () async {
    // `intent-queue` is built on the flushed intent's audio being durable on
    // device, and the hub handoff opens exactly this path — but the WAV used to
    // be written only on local-capture stop, recovery-blocked and cancel. An
    // ordinary streaming dictation never wrote one, so the tier that exists to
    // rescue a slow recognition retired itself with `audio file missing` on the
    // one path where recognition is slow.
    final savePath = '${spoolRoot.path}/flushed.wav';
    await service.startStreaming(savePath: savePath);
    await completeHandshake();
    recorder.emit(pcm(3200, 1));
    await pumpUntil(() => service.session!.capturedSeq == 1);

    expect(File(savePath).existsSync(), isFalse,
        reason: 'nothing is claimed while capture is still open');

    await service.stopStreaming();
    // Written concurrently with the stop, not before it: the stop must not
    // queue behind a disk write. Still before any final, and whether or not
    // one ever arrives.
    await service.recordingSettled;

    final wav = File(savePath);
    expect(wav.existsSync(), isTrue);
    expect(wav.lengthSync(), greaterThan(44),
        reason: 'a header-only WAV is refused downstream as empty_audio');
    // The rename is what makes "exists" and "complete" the same fact.
    expect(File('$savePath.part').existsSync(), isFalse);
  });

  test('start requires microphone permission', () async {
    recorder.permissionGranted = false;
    expect(await service.startStreaming(), isFalse);
    expect(recorder.started, isFalse);
  });

  test('a recorder that will not open fails the dictation, not silently',
      () async {
    recorder.startThrows = true;
    expect(await service.startStreaming(), isFalse);
    expect(finals, isEmpty);
  });
}
