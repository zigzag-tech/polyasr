// The app's remote engine and the voice process's server, on a real Unix socket, with the
// real AsrService behind it and a real WebSocket engine. Only the microphone is a fake: what
// is under test is that one process can dictate for several callers without mixing them up.
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/speech_routes.dart';
import 'package:asr_client/voice_link.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/lane_fake_asr_engine.dart';
import 'fixtures/dictation_fixtures.dart';

void main() {
  late Directory dir, sockets;
  late LaneFakeAsrEngine speech;
  late SharedMicrophone mic;
  late VoiceLinkServer server;
  late List<FakeRecorder> recorders;
  late String path;

  Future<VoiceLinkServer> serve() async {
    final s = VoiceLinkServer(newEngine: (app) {
      final recorder = FakeRecorder();
      recorders.add(recorder);
      return AsrService(recorder: mic.port(recorder, holder: app))
        ..debugDisableProbingForTest()
        ..debugConfigureSpoolForTest(root: dir);
    })
      ..updateEndpoints([AsrEndpoint('127.0.0.1', speech.port)]);
    await s.listen(path);
    return s;
  }

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('vl');
    // A Unix socket's path has a limit of 108 bytes, and the checker's temp directory is longer.
    sockets = await Directory('/tmp').createTemp('vl');
    path = '${sockets.path}/voice.sock';
    speech = await LaneFakeAsrEngine.start();
    mic = SharedMicrophone();
    recorders = [];
    server = await serve();
  });

  tearDown(() async {
    await server.close();
    await speech.close();
    await Future<void>.delayed(const Duration(milliseconds: 50));
    await dir.delete(recursive: true);
    await sockets.delete(recursive: true);
  });

  RemoteVoiceEngine app(String name) {
    final e = RemoteVoiceEngine(app: name, connect: () => greetVoiceProcess(path, app: name));
    addTearDown(e.dispose);
    return e;
  }

  /// Speaks until the app sees the connection up: what it knows arrives with the audio.
  Future<void> up(RemoteVoiceEngine e, FakeRecorder r) => pumpUntil(() {
        r.emit(pcm(640));
        return e.session?.transport == TransportState.streaming;
      }, label: 'streaming');

  void speak(FakeRecorder r) {
    for (var i = 0; i < 5; i++) {
      r.emit(pcm(640, i + 1));
    }
  }

  test('a dictation comes back with its words, its identity and its recording', () async {
    final e = app('Benchday');
    final order = <String>[];
    String? words;
    e
      ..onCaptureReady = (() => order.add('ready'))
      ..onFinal = ((t) => words = t);
    final wav = '${dir.path}/a.wav';
    expect(await e.startStreaming(context: 'tmux', savePath: wav).then((ok) {
      order.add('started');
      return ok;
    }), isTrue);
    await up(e, recorders.single);
    expect(order, ['started', 'ready']);
    await e.stopStreaming();
    expect(e.session!.frontierFrozen, isTrue);
    expect(e.session!.stopId, isNotNull);
    await pumpUntil(() => words != null, label: 'final');
    expect(words, speech.transcript);
    expect(e.finalSource, isNotNull);
    expect(speech.received.firstWhere((m) => m['type'] == 'start')['context'], 'tmux');
    await e.recordingSettled;
    expect(File(wav).lengthSync(), greaterThan(44));
    expect(mic.holder, isNull);
  });

  test('one microphone: the second app is refused by name, then may start', () async {
    final a = app('Benchday'), b = app('Notes');
    expect(await a.startStreaming(), isTrue);
    expect(await b.startStreaming(), isFalse);
    expect(b.startRefusal, 'The microphone is in use by Benchday');
    await a.cancelStreaming();
    expect(await b.startStreaming(), isTrue);
    expect(b.startRefusal, isNull);
  });

  test('one app can record again while its last words are still being finished', () async {
    final first = app('Benchday'), second = app('Benchday');
    speech.neverAnswer = true;
    expect(await first.startStreaming(), isTrue);
    speak(recorders[0]);
    await up(first, recorders[0]);
    await first.stopStreaming();
    expect(await second.startLocalCapture(savePath: '${dir.path}/b.wav'), isTrue);
    speak(recorders[1]);
    await pumpUntil(() => second.capturedChunkCount == 5, label: 'second audio');
    expect(await second.stopLocalCapture(), '${dir.path}/b.wav');
    expect(File('${dir.path}/b.wav').lengthSync(), greaterThan(44));
  });

  test('the voice process dies while recording: reported, audio kept, next one works', () async {
    final e = app('Benchday');
    String? blocked;
    e.onBlocked = (r) => blocked = r;
    final wav = '${dir.path}/c.wav';
    await e.startStreaming(savePath: wav);
    speak(recorders.single);
    await pumpUntil(() => e.capturedChunkCount == 5, label: 'audio');
    final spool = Directory('${dir.path}/asr_spool').listSync().whereType<File>().single;
    await pumpUntil(() => spool.lengthSync() == 5 * 640, label: 'spool on disk');
    await server.close();
    await pumpUntil(() => blocked != null, label: 'blocked');
    expect(blocked, 'voice_service_stopped');
    expect(e.isRecording, isFalse);
    expect(File(wav).lengthSync(), 5 * 640 + 44);

    expect(await e.startStreaming(), isFalse);
    expect(e.startRefusal, startsWith('The voice service is not running'));
    await pumpUntil(() => mic.holder == null, label: 'microphone free');
    server = await serve();
    expect(await e.startStreaming(), isTrue);
  });

  test('the app leaves while recording: the microphone closes and the recording is written', () async {
    final e = app('Benchday');
    final wav = '${dir.path}/d.wav';
    await e.startStreaming(savePath: wav);
    speak(recorders.single);
    await pumpUntil(() => e.capturedChunkCount == 5, label: 'audio');
    e.dispose();
    await pumpUntil(() => mic.holder == null && File(wav).existsSync(), label: 'finished without the app');
    expect(File(wav).lengthSync(), greaterThan(44));
  });

  test('the key goes to the app whose composer has focus, and only while it has', () async {
    final keys = <VoiceKey>[];
    final link = VoiceTargetLink(connect: () => greetVoiceProcess(path, app: 'Benchday'), onKey: keys.add);
    addTearDown(link.dispose);
    expect(server.focused, isNull);
    link.focused = true;
    await pumpUntil(() => server.focused != null, label: 'focus');
    expect(server.focused!.app, 'Benchday');
    server.focused!
      ..keyDown()
      ..keyUp();
    await pumpUntil(() => keys.length == 2, label: 'keys');
    expect(keys, [VoiceKey.down, VoiceKey.up]);
    link.focused = false;
    await pumpUntil(() => server.focused == null, label: 'focus gone');
  });

  /// What the voice process does for the key over another window: its own engine, and whatever
  /// the app with the focused text box says to expect.
  Future<AsrService> press({void Function(VoiceContext? c)? heard}) async {
    final own = AsrService(recorder: mic.port(FakeRecorder(), holder: 'the key'))
      ..debugDisableProbingForTest()
      ..debugConfigureSpoolForTest(root: dir)
      ..updateEndpointsIfChanged([AsrEndpoint('127.0.0.1', speech.port)]);
    addTearDown(own.dispose);
    final ok = await own.startStreaming(
        contextSoon: server.askContext().then((c) {
      heard?.call(c);
      return c?.terms.join(' ');
    }));
    expect(ok, isTrue);
    await pumpUntil(() => speech.received.any((m) => m['type'] == 'start'), label: 'speech server asked');
    return own;
  }

  Object? sentContext() => speech.received.lastWhere((m) => m['type'] == 'start')['context'];

  VoiceTargetLink offering(VoiceContext Function() give) {
    final link = VoiceTargetLink(connect: () => greetVoiceProcess(path, app: 'Notes'), onContext: give);
    addTearDown(link.dispose);
    return link..offersContext = true;
  }

  test('an app gives context for the key without dictating itself', () async {
    var asked = 0;
    final link = offering(() {
      asked++;
      return const VoiceContext(terms: ['Jingway', 'polyasr'], text: 'near the box');
    });
    await pumpUntil(() => server.offersContext, label: 'offered');
    expect(asked, 0, reason: 'nothing is shared until the key is pressed');
    expect(server.focused, isNull, reason: 'the key still types into the window');
    VoiceContext? got;
    final own = await press(heard: (c) => got = c);
    expect(sentContext(), 'Jingway polyasr');
    expect(got!.text, 'near the box');
    expect(asked, 1);
    await own.cancelStreaming();

    link.offersContext = false;
    await pumpUntil(() => !server.offersContext, label: 'focus gone');
    speech.received.clear();
    await press();
    expect(sentContext(), isNull);
    expect(asked, 1);
  });

  test('an app that does not answer costs the dictation nothing but its context', () async {
    final socket = await greetVoiceProcess(path, app: 'Stuck');
    addTearDown(socket.close);
    socket.send({'op': 'focus', 'on': false, 'context': true});
    await pumpUntil(() => server.offersContext, label: 'offered');
    final own = await press();
    expect(sentContext(), isNull);
    expect(own.isRecording, isTrue);

    // Its late answer belongs to the press that is over.
    socket.send({'op': 'context', 'ask': 1, 'terms': ['stale']});
    await own.cancelStreaming();
    speech.received.clear();
    await press();
    expect(sentContext(), isNull);
  });

  test('an app that leaves while asked does not hold the dictation up', () async {
    final socket = await greetVoiceProcess(path, app: 'Gone');
    socket.send({'op': 'focus', 'on': false, 'context': true});
    await pumpUntil(() => server.offersContext, label: 'offered');
    socket.onEvent = (_) => socket.close();
    expect(await server.askContext(timeout: const Duration(seconds: 30)), isNull);
  });

  test('whatever another program sends is cut to what can be used', () {
    final c = VoiceContext.decode({
      'terms': [1, null, ' ok ', '', 'x' * 61, for (var i = 0; i < 200; i++) 't$i'],
      'text': '${'a' * 30000}end',
    });
    expect(c.terms.first, 'ok');
    expect(c.terms.length, lessThanOrEqualTo(VoiceContext.maxTerms));
    expect(c.text.length, VoiceContext.maxText);
    expect(c.text, endsWith('end'));
    expect(VoiceContext.decode({'terms': 'no', 'text': 3}).terms, isEmpty);
  });

  // Names only: this package's in-memory route core reports every route as direct.
  test('the route is named the same on both sides, and follows the recording to another server', () async {
    AsrEndpoint named(String id, String node, int port, int priority) => AsrEndpoint.urls(
          id: id,
          label: 'engine on relay-7',
          route: 'regional_relay',
          priority: priority,
          nodeName: node,
          healthUri: Uri.parse('http://127.0.0.1:$port/health'),
          wsUri: Uri.parse('ws://127.0.0.1:$port/ws/transcribe'),
          batchUri: Uri.parse('http://127.0.0.1:$port/v1/audio/transcriptions'),
        );
    final first = await LaneFakeAsrEngine.start();
    addTearDown(first.close);
    server.updateEndpoints([named('a', 'Willow', first.port, 1), named('b', 'Harbor', speech.port, 2)]);
    final e = app('Benchday');
    final seen = <String>[];
    e.onRouteSnapshot = (_) {
      final words = SpeechRouteWords.of(e, internals: false);
      if (words != null) seen.add('$words');
    };
    e.startProbing();
    await pumpUntil(() => seen.isNotEmpty, label: 'the route before any recording');
    expect(seen.last, startsWith('Willow · '));
    expect(await e.startStreaming(), isTrue);
    await up(e, recorders.single);
    final host = server.engines.single;
    expect('${SpeechRouteWords.of(host, internals: false)}', startsWith('Willow · '));
    expect('${SpeechRouteWords.of(host, internals: true)}', startsWith('engine on relay-7 · '));

    await first.die();
    await pumpUntil(() {
      recorders.single.emit(pcm(640));
      return seen.last.startsWith('Harbor · ');
    }, label: 'the route after the first server died');
    expect('${SpeechRouteWords.of(host, internals: false)}', startsWith('Harbor · '));
    expect(seen.join(), isNot(contains('relay-7')));
    await e.cancelStreaming();
  });

  test('only this user can open the socket', () {
    expect(FileStat.statSync(path).modeString(), 'rw-------');
  });

  test('draining refuses app recording starts and tracks active app work', () async {
    final e = app('Benchday');
    server.draining = true;
    final startedWhileDraining = await e.startStreaming(context: 'tmux', savePath: '\${dir.path}/drain.wav');
    expect(startedWhileDraining, isFalse);
    expect(server.hasActiveWork, isFalse);

    server.draining = false;
    final ok = await e.startStreaming(context: 'tmux', savePath: '\${dir.path}/ok.wav');
    expect(ok, isTrue);
    expect(server.hasActiveWork, isTrue);
    await e.cancelStreaming();
    server.draining = true;
    expect(server.hasActiveWork, isFalse);
  });

}
