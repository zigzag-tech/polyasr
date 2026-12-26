// A background health probe must never carry an expired node token: Dart timers
// do not run while the app is suspended, so the stored token may have lapsed.
// The probe goes through the fresh-credential path first (reason `scheduled`),
// instead of being refused with capability_expired and refreshing as node_401.

import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/record_recorder.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

AsrEndpoint _ep(int port, String token, DateTime expires) => AsrEndpoint.urls(
      id: 'node:a',
      label: 'a',
      route: 'regional_relay',
      priority: 0,
      bearerToken: token,
      tokenExpiresAt: expires,
      healthUri: Uri.parse('http://127.0.0.1:$port/health'),
      wsUri: Uri.parse('ws://127.0.0.1:$port/ws'),
      batchUri: Uri.parse('http://127.0.0.1:$port/batch'),
    );

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  HttpOverrides.global = null;
  const recordChannel = MethodChannel('com.llfbandit.record/messages');
  setUpAll(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(recordChannel, (call) async => call.method == 'hasPermission' ? true : null);
  });

  late HttpServer server;
  late AsrService svc;
  final seen = <String?>[];
  final reasons = <SpeechRefreshReason>[];

  setUp(() async {
    seen.clear();
    reasons.clear();
    server = await HttpServer.bind('127.0.0.1', 0);
    server.listen((req) async {
      final auth = req.headers.value(HttpHeaders.authorizationHeader);
      seen.add(auth);
      req.response.statusCode = auth == 'Bearer fresh' ? 200 : 401;
      await req.response.close();
    });
    svc = AsrService(recorder: RecordPackageRecorder());
    svc.localEndpoints = const [];
    svc.onCapabilityRejected = (why) async {
      reasons.add(why);
      svc.updateEndpointsIfChanged([
        _ep(server.port, 'fresh', DateTime.now().toUtc().add(const Duration(minutes: 10))),
      ]);
    };
  });

  tearDown(() async {
    svc.stopProbing();
    await server.close(force: true);
  });

  test('expired token is refreshed before the probe; the stale token is never sent', () async {
    svc.endpoints = [
      _ep(server.port, 'stale', DateTime.now().toUtc().subtract(const Duration(minutes: 5))),
    ];
    await svc.debugProbeAllForTest();
    expect(reasons, [SpeechRefreshReason.scheduled], reason: 'not node_401');
    expect(seen, isNotEmpty);
    expect(seen.toSet(), {'Bearer fresh'}, reason: 'the stale token never went out');
  });

  test('fresh token is probed as is, with no refresh', () async {
    svc.endpoints = [
      _ep(server.port, 'fresh', DateTime.now().toUtc().add(const Duration(minutes: 10))),
    ];
    await svc.debugProbeAllForTest();
    expect(reasons, isEmpty);
    expect(seen, ['Bearer fresh']);
  });
}
