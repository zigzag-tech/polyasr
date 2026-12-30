// A node route fronts Harmony, whose `start` ack waits for a resident engine;
// the 2 s floor read a cold engine as a stall and quarantined the node
// (build 3582 evidence, 2026-11-12). Non-node routes keep the tight floor.
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

AsrEndpoint _ep({String? token}) => AsrEndpoint.urls(
      id: token == null ? 'v1:relay' : 'node:a',
      label: 'x',
      route: 'regional_relay',
      priority: 0,
      bearerToken: token,
      healthUri: Uri.parse('https://x/h'),
      wsUri: Uri.parse('wss://x/ws'),
      batchUri: Uri.parse('https://x/b'),
    );

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test('node route: ack floor covers a cold engine load', () {
    expect(AsrService.startAckTimeoutFor(_ep(token: 't'), null), const Duration(seconds: 6));
    expect(AsrService.startAckTimeoutFor(_ep(token: 't'), 200), const Duration(seconds: 6));
  });
  test('non-node route keeps the 2 s floor and the rtt*3 scaling up to 6 s', () {
    expect(AsrService.startAckTimeoutFor(_ep(), null), const Duration(seconds: 2));
    expect(AsrService.startAckTimeoutFor(_ep(), 500), const Duration(milliseconds: 2000));
    expect(AsrService.startAckTimeoutFor(_ep(), 1500), const Duration(milliseconds: 4500));
    expect(AsrService.startAckTimeoutFor(_ep(), 9000), const Duration(seconds: 6));
  });

  test('WS .ready budget gives node routes 6 s and keeps 3 s on direct routes', () {
    expect(wsReadyTimeoutFor(_ep(token: 't'), null), const Duration(seconds: 6));
    expect(wsReadyTimeoutFor(_ep(token: 't'), 200), const Duration(seconds: 6));
    expect(wsReadyTimeoutFor(_ep(), null), const Duration(seconds: 3));
    expect(wsReadyTimeoutFor(_ep(), 1500), const Duration(milliseconds: 4500));
  });

  test('a 3.5 s node WS upgrade completes instead of timing out at 3 s', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    server.listen((req) async {
      await Future<void>.delayed(const Duration(milliseconds: 3500));
      try {
        await WebSocketTransformer.upgrade(req);
      } catch (_) {
        // Client closed early: expected only on a failing timeout.
      }
    });
    final wsUri = Uri.parse('ws://127.0.0.1:${server.port}/ws');
    final httpBase = 'http://127.0.0.1:${server.port}';
    final node = AsrEndpoint.urls(
      id: 'node:slow',
      label: 'slow node',
      route: 'regional_relay',
      priority: 0,
      bearerToken: 't',
      healthUri: Uri.parse('$httpBase/h'),
      wsUri: wsUri,
      batchUri: Uri.parse('$httpBase/b'),
    );
    final service = AsrService(recorder: FakeRecorder());
    addTearDown(service.dispose);
    service.endpoints = [node];

    final opened = await debugOpenNodeAwareForTest(service, node)
        .timeout(const Duration(seconds: 10));
    expect(opened.id, 'node:slow');
  });
}
