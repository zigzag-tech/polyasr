import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  final now = DateTime.utc(2026, 12, 24, 12);
  final t = now.millisecondsSinceEpoch ~/ 1000;

  Map<String, dynamic> node(String host, String region, int order) => {
        'hostname': host,
        'region': region,
        'state': 'up',
        'capabilities': ['speech/transcribe'],
        'tokens': {'speech/transcribe': 'tok-$host'},
        'token_expires_at': t + 600,
        'order': {'speech/transcribe': order},
      };

  test('Benchday Voice ASR endpoints never use diarize and include cross-region nodes', () {
    final parsed = parseNodeManifestV2({
      'v': 2,
      'issued_at': t,
      'expires_at': t + 600,
      'nodes': [
        node('asia-willow.benchday.app', 'asia', 0),
        node('na-harbor.benchday.app', 'na', 1),
      ],
    }, nowUtc: now);

    expect(parsed.manifest, isNotNull);
    final eps = asrEndpointsFromNodes(parsed.manifest!, nowUtc: now);
    expect(eps.map((e) => e.id).toSet(), {'node:asia-willow', 'node:na-harbor'});
    for (final ep in eps) {
      expect(ep.batchUri.path, '/v1/transcribe');
      expect(ep.wsUri.path, '/v1/transcribe/ws');
      expect(ep.batchUri.toString().toLowerCase(), isNot(contains('diarize')));
      expect(ep.wsUri.toString().toLowerCase(), isNot(contains('diarize')));
    }
  });
}
