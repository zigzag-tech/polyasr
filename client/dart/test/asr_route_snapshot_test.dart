// The routing read model that a live topology indicator renders: which engine
// would serve right now, the ranked order, and the evidence behind each
// position. Everything here is already-held picker state, so observing it must
// cost nothing and must not perturb selection.

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mesh_route/mesh_route.dart';

import 'fixtures/dictation_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late AsrService service;

  setUp(() {
    // Fakes for the capture/transport ports: this suite only exercises the
    // routing read model, and the real recorder needs a platform plugin.
    service = AsrService(
      recorder: FakeRecorder(),
      transportFactory: FakeTransportFactory().call,
    );
    service.endpoints = [
      AsrEndpoint('100.64.0.3', 8766),
      AsrEndpoint('100.64.0.2', 8765),
    ];
  });

  test('routeSnapshot lists every endpoint with its payload attached', () {
    final snap = service.routeSnapshot;
    expect(snap.routes, hasLength(2));
    for (final r in snap.routes) {
      // The payload is what lets a UI label the node ("zz-tower0", "regional
      // relay cn-1") without re-parsing the picker key.
      expect(r.payload, isA<AsrEndpoint>());
      expect(r.state, MeshRouteState.eligible);
    }
    expect(
      snap.routes.map((r) => r.key).toSet(),
      service.endpoints.map((e) => e.id).toSet(),
    );
  });

  test('routeSnapshot does not perturb selection', () {
    final before = service.pickBest();
    for (var i = 0; i < 20; i++) {
      service.routeSnapshot;
    }
    expect(service.pickBest()?.id, before?.id);
    expect(service.routeSnapshot.pickCount, 2, reason: 'only the two pickBest');
  });

  test('onRouteSnapshot fires when the route manifest is replaced', () {
    final seen = <MeshRouteSnapshot>[];
    service.onRouteSnapshot = seen.add;

    service.endpoints = [AsrEndpoint('100.64.0.3', 8766)];

    expect(seen, hasLength(1));
    expect(seen.single.routes, hasLength(1));
    expect(seen.single.selected, isNotNull);
  });

  test('a throwing observer cannot break recording', () {
    service.onRouteSnapshot = (_) => throw StateError('bad observer');
    // Must not propagate — diagnostics never affect the audio path.
    expect(() => service.endpoints = [AsrEndpoint('100.64.0.3', 8766)],
        returnsNormally);
  });

  test('no observer wired is not an error', () {
    service.onRouteSnapshot = null;
    expect(() => service.endpoints = [AsrEndpoint('100.64.0.3', 8766)],
        returnsNormally);
  });

  // Kept as a unit test because it asserts a negative no integration test can
  // show: `machine` is display metadata and must NOT enter picker candidate
  // identity. A regression here splits failover bookkeeping — the same engine
  // would hold two quarantine/EWMA records under two keys.
  test('machine is absent from picker candidate identity', () {
    AsrEndpoint named(String? machine) => AsrEndpoint.urls(
          id: 'engine:asr:direct',
          label: 'asr',
          route: 'direct',
          priority: 1,
          machine: machine,
          healthUri: Uri.parse('http://100.64.0.3:8766/health'),
          wsUri: Uri.parse('ws://100.64.0.3:8766/ws/transcribe'),
          batchUri: Uri.parse('http://100.64.0.3:8766/v1/audio/transcriptions'),
        );

    service.endpoints = [named(null)];
    final anonymousKeys = service.routeSnapshot.routes.map((r) => r.key);
    service.endpoints = [named('xc-tower-ubuntu')];
    final namedKeys = service.routeSnapshot.routes.map((r) => r.key);

    expect(namedKeys, anonymousKeys,
        reason: 'disclosing a machine name must not re-key the candidate');
    for (final key in namedKeys) {
      expect(key.contains('xc-tower-ubuntu'), isFalse);
    }
    // …but the disclosure still REPUBLISHES the read model (equality carries
    // machine), so the route line can lead with it without a route change.
    expect(named(null) == named('xc-tower-ubuntu'), isFalse);
  });
}
