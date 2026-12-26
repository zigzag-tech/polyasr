// The relay names a refused stream with an opaque request id; the client must
// carry it to asr_outcomes.request_id (the join key for the server-side cause).
import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/batch_post.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('an error frame from the relay supplies the request id', () async {
    final recorder = FakeRecorder();
    final transports = FakeTransportFactory();
    final service = AsrService(recorder: recorder, transportFactory: transports.call)
      ..debugDisableProbingForTest();
    addTearDown(service.dispose);
    service.endpoints = [AsrEndpoint('127.0.0.1', 65010)];
    await service.startStreaming();
    await pumpUntil(() => transports.created.isNotEmpty);
    expect(service.requestId, isNull, reason: 'healthy session: nothing to join');
    transports.latest.deliver(
        {'type': 'error', 'error': 'unavailable', 'requestId': 'a1b2c3d4e5f6'});
    await pumpUntil(() => service.requestId != null);
    expect(service.requestId, 'a1b2c3d4e5f6');
  });

  test('a refused batch body yields its request_id, anything else yields null', () {
    expect(requestIdFromRefusal('{"error":"unavailable","retry_after":3,"request_id":"a1b2c3d4e5f6"}'),
        'a1b2c3d4e5f6');
    expect(requestIdFromRefusal('{"request_id":"has space"}'), isNull);
    expect(requestIdFromRefusal('<html>502</html>'), isNull);
    expect(requestIdFromRefusal(''), isNull);
  });
}
