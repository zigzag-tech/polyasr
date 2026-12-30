// The library ships nobody's servers.
//
// `AsrService` held one deployment's private ASR hosts as a hardcoded default
// pair, so every build that depended on this package carried them — the public
// APK, and the web bundle the hub serves at /app/ to anyone who opens it. It was
// found by grepping the LIVE bundle, which is a long way from where the string
// was written.
//
// A unit test, deliberately (project rule 10): the property is "the package's
// own default is empty", which is a statement about this library in isolation.
// An integration test runs inside an embedder that has already installed its
// floor, so it can only ever observe the embedder's choice — the exact thing
// this must not depend on.
import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fixtures/dictation_fixtures.dart';

/// A service with its platform ports faked, so this file can ask about
/// ENDPOINTS without a real microphone. Nothing here records.
AsrService _service() => AsrService(
      recorder: FakeRecorder(),
      transportFactory: FakeTransportFactory().call,
    )..debugDisableProbingForTest();

void main() {
  _mergeTests();

  test('the package default endpoint list is empty', () {
    expect(AsrService.fallbackEndpoints, isEmpty,
        reason: 'a library cannot know whose ASR servers a build should reach; '
            'the embedder installs the floor behind its build profile');
  });

  test('a service built with no floor installed reaches nothing', () {
    final s = _service();
    expect(s.endpoints, isEmpty);
    // An empty list is a safe floor, not a broken one: no endpoint is picked,
    // and dictation degrades to local capture + batch recovery rather than
    // dialling somewhere it was never told about.
    expect(s.pickBest(), isNull);
    // The back-compat accessors must not invent a host either — one of them
    // used to carry a deployment's address as its own fallback.
    expect(s.serverHost, isEmpty);
    s.serverPort = 9999;
    expect(s.endpoints, isEmpty,
        reason: 're-porting nothing must not conjure an endpoint');
  });

  test('an installed floor is what a new service starts with', () {
    final saved = AsrService.fallbackEndpoints;
    addTearDown(() => AsrService.fallbackEndpoints = saved);

    AsrService.fallbackEndpoints = [AsrEndpoint('example.invalid', 8765)];
    expect(_service().endpoints.single.host, 'example.invalid');
    // Copied at construction — which is why the embedder must install it before
    // anything builds a service, and why this is stated in `installDefault…`.
    final built = _service();
    AsrService.fallbackEndpoints = const [];
    expect(built.endpoints, isNotEmpty);
  });
}

// A manifest is a fact about a shared service; a local engine is a fact about
// this build and this network. Neither may erase the other.
//
// This is why the hub used to hand out our private mesh addresses at all: a
// manifest arrival REPLACED the endpoint list, so a client on the mesh lost its
// direct path unless the hub named it — to that client, and to every other
// account asking the same public endpoint. Merging is what lets the hub stop.
void _mergeTests() {
  test('a manifest is merged with the locally-known engines, not swapped for them', () {
    AsrService.fallbackEndpoints = [AsrEndpoint('192.0.2.10', 8766)];
    addTearDown(() => AsrService.fallbackEndpoints = const []);
    final s = _service();
    expect(s.endpoints.map((e) => e.id), ['192.0.2.10:8766']);

    s.updateEndpointsIfChanged([
      AsrEndpoint.urls(
        id: 'asr:regional_relay:na',
        label: 'engine via relay',
        route: 'regional_relay',
        priority: 20,
        healthUri: Uri.parse('https://relay.example/health'),
        wsUri: Uri.parse('wss://relay.example/ws/transcribe'),
        batchUri: Uri.parse('https://relay.example/v1/audio/transcriptions'),
      ),
    ]);

    expect(
      s.endpoints.map((e) => e.id),
      ['192.0.2.10:8766', 'asr:regional_relay:na'],
      reason: 'the local engine survives the manifest, and the relay is added',
    );
  });

  test('an empty manifest says nothing, so it wipes nothing', () {
    AsrService.fallbackEndpoints = [AsrEndpoint('192.0.2.10', 8766)];
    addTearDown(() => AsrService.fallbackEndpoints = const []);
    final s = _service();
    s.updateEndpointsIfChanged(const []);
    expect(s.endpoints.map((e) => e.id), ['192.0.2.10:8766']);
  });

  test('the same engine named twice is kept once', () {
    AsrService.fallbackEndpoints = [AsrEndpoint('192.0.2.10', 8766)];
    addTearDown(() => AsrService.fallbackEndpoints = const []);
    final s = _service();
    s.updateEndpointsIfChanged([
      AsrEndpoint.urls(
        id: 'a-different-id',
        label: 'same engine, manifest name',
        route: 'direct',
        priority: 10,
        healthUri: Uri.parse('http://192.0.2.10:8766/health'),
        wsUri: Uri.parse('ws://192.0.2.10:8766/ws/transcribe'),
        batchUri: Uri.parse('http://192.0.2.10:8766/v1/audio/transcriptions'),
      ),
    ]);
    expect(s.endpoints.length, 1, reason: 'deduped by websocket target');
  });
}
