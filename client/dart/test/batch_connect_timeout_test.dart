// A batch fallback walks every endpoint in turn, so how long it waits to
// CONNECT to each is the price of every dead one. Phone log 1793666295712: three
// unreachable `direct` engines cost 10 s each (30 s of one dictation).
import 'package:asr_client/asr_client.dart';
import 'package:asr_client/src/batch_post.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('a direct route gives up connecting in 3 s, not 10 s', () {
    final direct = AsrEndpoint('192.168.31.183', 8766);
    expect(direct.route, 'direct');
    expect(batchConnectTimeout(direct, const Duration(seconds: 45)),
        const Duration(seconds: 3));
  });

  test('what is left of the budget still wins over the cap', () {
    final direct = AsrEndpoint('192.168.31.183', 8766);
    expect(batchConnectTimeout(direct, const Duration(seconds: 1)),
        const Duration(seconds: 1));
  });
}
