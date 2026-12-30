import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/voice_link.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

Future<void> until(bool Function() test, {Duration timeout = const Duration(seconds: 5)}) async {
  final end = DateTime.now().add(timeout);
  while (!test()) {
    if (DateTime.now().isAfter(end)) throw StateError('timed out');
    await Future<void>.delayed(const Duration(milliseconds: 15));
  }
}

void main() {
  late Directory dir;
  late String tokenFile;
  late VoiceLinkServer server;
  late List<String> logEvents;
  late int enginesBuilt;

  setUp(() async {
    dir = await Directory.systemTemp.createTemp('voice-tcp-');
    tokenFile = '${dir.path}/link.json';
    logEvents = [];
    enginesBuilt = 0;
    server = VoiceLinkServer(
      newEngine: (_) {
        enginesBuilt++;
        return AsrService(recorder: FakeRecorder())..debugDisableProbingForTest();
      },
      log: (event, fields) => logEvents.add(event),
    )..holdKey = 'Alt_R';
  });

  tearDown(() async {
    await server.close();
    await Future<void>.delayed(const Duration(milliseconds: 50));
    if (await dir.exists()) await dir.delete(recursive: true);
  });

  Future<(int port, String token)> startServer() async {
    await server.listenLoopbackTcp(tokenFile: tokenFile);
    final info = (jsonDecode(await File(tokenFile).readAsString()) as Map).cast<String, Object?>();
    return (info['port'] as int, info['token'] as String);
  }

  test('token file is written owner-only and listener binds loopback only', () async {
    final (port, token) = await startServer();
    expect(port, greaterThan(0));
    expect(token.length, greaterThanOrEqualTo(40));
    expect(await File('$tokenFile.tmp').exists(), isFalse, reason: 'temp file is renamed, not copied');
    if (!Platform.isWindows) {
      final mode = await Process.run('stat', ['-c', '%a', tokenFile]);
      expect('${mode.stdout}'.trim(), '600');
    }
    final interfaces = await NetworkInterface.list(type: InternetAddressType.IPv4);
    for (final iface in interfaces) {
      for (final addr in iface.addresses) {
        if (addr.isLoopback) continue;
        await expectLater(
          Socket.connect(addr, port, timeout: const Duration(milliseconds: 800)),
          throwsA(anyOf(isA<SocketException>(), isA<TimeoutException>())),
        );
      }
    }
  });

  test('VoiceTargetLink with token gets keys and context over loopback TCP', () async {
    final (port, token) = await startServer();
    final keys = <VoiceKey>[];
    final link = VoiceTargetLink(
      connect: () => greetVoiceProcessTcp(port: port, token: token, app: 'Benchday'),
      onKey: keys.add,
      onContext: () => const VoiceContext(terms: ['benchday', 'willow']),
    );
    link.focused = true;
    link.offersContext = true;
    addTearDown(link.dispose);

    await until(() => server.focused != null && server.offersContext);
    expect(server.focused!.app, 'Benchday');

    server.focused!.keyDown();
    server.focused!.keyUp();
    await until(() => keys.length == 2);
    expect(keys, [VoiceKey.down, VoiceKey.up]);

    final context = await server.askContext();
    expect(context?.terms, containsAll(['benchday', 'willow']));
    expect(enginesBuilt, 0);

    final raw = await greetVoiceProcessTcp(port: port, token: token, app: 'Probe');
    await raw.call('watch');
    expect(enginesBuilt, 1);
    raw.close();

    link.focused = false;
    await until(() => server.focused == null);
    await server.close();
    expect(await File(tokenFile).exists(), isFalse);
  });

  test('wrong token and pre-hello ops are closed without engines or focus', () async {
    final (port, _) = await startServer();

    await expectLater(
      greetVoiceProcessTcp(port: port, token: 'wrong-token', app: 'Evil'),
      throwsA(isA<VoiceLinkDown>()),
    );

    final raw = Socket.connect(InternetAddress.loopbackIPv4, port);
    final sock = VoiceSocket.accepted(await raw);
    final closed = Completer<void>();
    sock.closed.then((_) => closed.complete());
    sock.send({'op': 'focus', 'on': true});
    await closed.future.timeout(const Duration(seconds: 3));

    expect(server.focused, isNull);
    expect(enginesBuilt, 0);
    expect(logEvents, contains('link_auth_failed'));

    await Future<void>.delayed(const Duration(milliseconds: 50));
    expect(server.engines, isEmpty);
  });

  test('close only removes its own token file; path builder matches state directory', () async {
    await startServer();
    final content = await File(tokenFile).readAsString();
    await File(tokenFile).writeAsString(jsonEncode({...jsonDecode(content) as Map, 'token': 'newer-token'}));
    await server.close();
    expect(await File(tokenFile).exists(), isTrue);

    final winPath = voiceLinkTcpInfoPath(environment: {'USERPROFILE': r'C:\Users\setti'}, windows: true);
    expect(winPath, r'C:\Users\setti/.local/state/benchday-voice/link.json');
    final posixPath = voiceLinkTcpInfoPath(environment: {'HOME': '/home/u'}, windows: false);
    expect(posixPath, '/home/u/.local/state/benchday-voice/link.json');
    final xdg = voiceLinkTcpInfoPath(environment: {'XDG_STATE_HOME': '/custom'}, windows: true);
    expect(xdg, '/custom/benchday-voice/link.json');
  });
}
