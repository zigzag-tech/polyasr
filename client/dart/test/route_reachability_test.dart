// Which ASR endpoints the network can reach. Pure decisions, so unit tests are
// the place to state them; test/connectivity/dictation_lane_test.dart shows the
// ordering taking effect on a real socket.
import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('RFC 1918 and link-local literals are private; mesh and names are not',
      () {
    for (final h in ['10.0.0.94', '10.8.0.28', '172.16.0.1', '172.31.9.9',
      '192.168.31.183', '169.254.1.1']) {
      expect(isPrivateIPv4Host(h), isTrue, reason: h);
    }
    for (final h in ['100.64.0.3', '172.32.0.1', '8.8.8.8', 'tower2.zztech.cc',
      '192.168.1', '999.1.1.1', '::1']) {
      expect(isPrivateIPv4Host(h), isFalse, reason: h);
    }
  });

  test('only cellular with nothing else up makes private hosts unroutable', () {
    expect(privateHostsRoutable(mobile: true, wifi: false, ethernet: false,
        vpn: false), isFalse);
    expect(privateHostsRoutable(mobile: true, wifi: false, ethernet: false,
        vpn: true), isTrue, reason: 'a VPN may carry a private range');
    expect(privateHostsRoutable(mobile: true, wifi: true, ethernet: false,
        vpn: false), isTrue);
    expect(privateHostsRoutable(mobile: false, wifi: false, ethernet: false,
        vpn: false), isTrue, reason: 'unknown is not evidence');
  });

  test('unroutable private endpoints go last, order otherwise kept', () {
    final lan1 = AsrEndpoint('192.168.31.183', 8766);
    final mesh = AsrEndpoint('100.64.0.3', 8765);
    final lan2 = AsrEndpoint('10.0.0.94', 8766);
    final relay = AsrEndpoint('tower2.zztech.cc', 3389);
    final ranked = [lan1, mesh, lan2, relay];
    expect(orderForReachability(ranked, privateHostsRoutable: true), ranked);
    expect(orderForReachability(ranked, privateHostsRoutable: false),
        [mesh, relay, lan1, lan2],
        reason: 'demoted, never dropped');
  });
}
