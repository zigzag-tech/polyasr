// A node route fronts Harmony, whose `start` ack waits for a resident engine;
// the 2 s floor read a cold engine as a stall and quarantined the node
// (build 3582 evidence, 2026-11-12). Non-node routes keep the tight floor.
import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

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
}
