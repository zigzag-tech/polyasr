/// Manifest v2 parsing and the node endpoints built from it
/// (openspec/changes/benchday-nodes, B.8). Pure; the wire behaviour against a
/// real server is in test/services/asr/speech_route_resolver_test.dart.
library;

import 'dart:convert';
import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

final _now = DateTime.utc(2026, 11, 9, 12);
int get _t => _now.millisecondsSinceEpoch ~/ 1000;

Map<String, dynamic> _node({
  String hostname = 'asia-willow.benchday.app',
  int? port = 3389,
  String state = 'up',
  int order = 0,
  int? tokenExpiresAt,
  Map<String, dynamic>? tokens,
}) =>
    {
      'hostname': hostname,
      'port': ?port,
      'region': 'asia',
      'state': state,
      'capabilities': ['speech/transcribe'],
      'tokens': tokens ?? {'speech/transcribe': 'tok-$hostname'},
      'token_expires_at': tokenExpiresAt ?? _t + 600,
      'order': {'speech/transcribe': order},
    };

Map<String, dynamic> _manifest(List<Map<String, dynamic>> nodes, {int? expiresAt}) => {
      'v': 2,
      'issued_at': _t,
      'expires_at': expiresAt ?? _t + 600,
      'nodes': nodes,
    };

/// Deep copy so a test can mutate one field.
Map<String, dynamic> _copy(Map<String, dynamic> m) => jsonDecode(jsonEncode(m)) as Map<String, dynamic>;

String? _degradation(Object? json) =>
    parseNodeManifestV2(json, nowUtc: _now).degradation?.name;

void main() {
  group('parseNodeManifestV2', () {
    test('accepts the live shape; port only when not 443', () {
      final parsed = parseNodeManifestV2(
        _manifest([_node(), _node(hostname: 'na-harbor.benchday.app', port: null, order: 1)]),
        nowUtc: _now,
      );
      final m = parsed.manifest!;
      expect(m.nodes.map((n) => n.hostname), ['asia-willow.benchday.app', 'na-harbor.benchday.app']);
      expect(m.nodes[0].port, 3389);
      expect(m.nodes[1].port, isNull);
      expect(m.nodes[0].baseUri.toString(), 'https://asia-willow.benchday.app:3389');
      expect(m.nodes[1].baseUri.toString(), 'https://na-harbor.benchday.app');
      expect(m.nodes[0].displayName, 'Willow');
      final endpoints = asrEndpointsFromNodes(m, nowUtc: _now);
      expect(endpoints.map((e) => e.wsUri.port), [3389, 443],
          reason: 'wss default port must never read back as Dart sentinel 0');
      expect(endpoints[1].wsUri.host, 'na-harbor.benchday.app');
    });

    test('a missing required field is named, not skipped', () {
      for (final field in ['hostname', 'region', 'state', 'capabilities', 'tokens', 'token_expires_at', 'order']) {
        final json = _copy(_manifest([_node()]));
        (json['nodes'] as List).first.remove(field);
        expect(_degradation(json), 'node_manifest_missing_field:nodes[0].$field');
      }
      final top = _copy(_manifest([_node()]))..remove('nodes');
      expect(_degradation(top), 'node_manifest_missing_field:nodes');
    });

    test('an unknown field is a degradation at the node and at the top', () {
      final node = _copy(_manifest([_node()]));
      (node['nodes'] as List).first['relay_id'] = 'x';
      expect(_degradation(node), 'node_manifest_unknown_field:nodes[0].relay_id');
      final top = _copy(_manifest([_node()]))..['machine'] = 'x';
      expect(_degradation(top), 'node_manifest_unknown_field:machine');
    });

    test('a bad port, hostname, region, state, capability or token is refused', () {
      Map<String, dynamic> with_(void Function(Map<String, dynamic> n) edit) {
        final json = _copy(_manifest([_node()]));
        edit((json['nodes'] as List).first as Map<String, dynamic>);
        return json;
      }

      expect(_degradation(with_((n) => n['port'] = 0)), 'node_manifest_bad_field:nodes[0].port');
      expect(_degradation(with_((n) => n['port'] = 70000)), 'node_manifest_bad_field:nodes[0].port');
      expect(_degradation(with_((n) => n['port'] = '3389')), 'node_manifest_bad_field:nodes[0].port');
      expect(_degradation(with_((n) => n['hostname'] = 'https://a.benchday.app')), 'node_manifest_bad_field:nodes[0].hostname');
      expect(_degradation(with_((n) => n['hostname'] = '100.64.0.3')), 'node_manifest_bad_field:nodes[0].hostname');
      expect(_degradation(with_((n) => n['region'] = 'mars')), 'node_manifest_bad_field:nodes[0].region');
      expect(_degradation(with_((n) => n['state'] = 'busy')), 'node_manifest_bad_field:nodes[0].state');
      expect(_degradation(with_((n) => n['capabilities'] = ['speech-asr'])), 'node_manifest_bad_field:nodes[0].capabilities');
      expect(_degradation(with_((n) => n['tokens'] = {'speech/transcribe': ''})), 'node_manifest_bad_field:nodes[0].tokens');
      expect(_degradation(with_((n) => n['tokens'] = {'files/transfer': 'x'})), 'node_manifest_bad_field:nodes[0].tokens');
      expect(_degradation(with_((n) => n['order'] = <String, dynamic>{})), 'node_manifest_missing_field:nodes[0].order');
    });

    test('an expired, wrong-version or non-object manifest is a named degradation', () {
      expect(_degradation(_manifest([_node()], expiresAt: _t - 1)), 'node_manifest_expired:expires_at');
      expect(_degradation(_copy(_manifest([_node()]))..['v'] = 3), 'node_manifest_wrong_version:v');
      expect(_degradation([]), 'node_manifest_not_an_object:');
    });

    test('a degradation names the field path, never a token or hostname', () {
      final json = _copy(_manifest([_node()]));
      (json['nodes'] as List).first['relay_id'] = 'SECRET-VALUE';
      final name = _degradation(json)!;
      expect(name, isNot(contains('SECRET-VALUE')));
      expect(name, isNot(contains('benchday.app')));
    });

    test('a hub with v2 off answers v1 with no `v`', () {
      expect(isNodeManifestV2({'asr_targets': []}), isFalse);
      expect(isNodeManifestV2(_manifest([])), isTrue);
    });
  });

  group('asrEndpointsFromNodes', () {
    test('capability-first node URLs, bearer token, hub order', () {
      final m = parseNodeManifestV2(
        _manifest([
          _node(hostname: 'na-harbor.benchday.app', port: null, order: 1),
          _node(order: 0),
        ]),
        nowUtc: _now,
      ).manifest!;
      final eps = asrEndpointsFromNodes(m, nowUtc: _now);
      expect(eps.map((e) => e.id), ['node:asia-willow', 'node:na-harbor']);
      expect(eps.map((e) => e.priority), [0, 1]);
      expect(eps[0].healthUrl, 'https://asia-willow.benchday.app:3389/v1/transcribe/health');
      expect(eps[0].wsUri.toString(), 'wss://asia-willow.benchday.app:3389/v1/transcribe/ws');
      expect(eps[0].batchUri.toString(), 'https://asia-willow.benchday.app:3389/v1/transcribe');
      expect(eps[1].healthUrl, 'https://na-harbor.benchday.app/v1/transcribe/health');
      expect(eps[0].bearerToken, 'tok-asia-willow.benchday.app');
      expect(eps[0].route, 'regional_relay');
      expect(eps[0].nodeName, 'Willow');
    });

    test('down nodes, tokenless nodes and expired tokens are not endpoints', () {
      final m = parseNodeManifestV2(
        _manifest([
          _node(state: 'down', tokens: <String, dynamic>{}),
          _node(hostname: 'na-harbor.benchday.app', port: null, tokenExpiresAt: _t + 5, order: 1),
        ]),
        nowUtc: _now,
      ).manifest!;
      expect(asrEndpointsFromNodes(m, nowUtc: _now).map((e) => e.id), ['node:na-harbor']);
      expect(asrEndpointsFromNodes(m, nowUtc: _now.add(const Duration(seconds: 6))), isEmpty);
    });

    test('the token is never in telemetry text, and a refresh changes equality', () {
      NodeManifestV2 parse(String tok) => parseNodeManifestV2(
            _manifest([_node(tokens: {'speech/transcribe': tok})]),
            nowUtc: _now,
          ).manifest!;
      final a = asrEndpointsFromNodes(parse('tok-A'), nowUtc: _now).single;
      final b = asrEndpointsFromNodes(parse('tok-B'), nowUtc: _now).single;
      expect(a.toString(), isNot(contains('tok-A')));
      expect(a.toString(), isNot(contains('benchday.app')));
      expect(a == b, isFalse, reason: 'a refreshed token must republish the route');
      expect(a.id, b.id, reason: 'but the picker identity (latency history) is unchanged');
    });
  });

  test('synthesize routes: capability-first paths, own token, hub order', () {
    final json = _manifest([
      {
        ..._node(),
        'capabilities': ['speech/transcribe', 'speech/synthesize'],
        'tokens': {'speech/transcribe': 'asr-tok', 'speech/synthesize': 'tts-tok'},
        'order': {'speech/transcribe': 0, 'speech/synthesize': 2},
      },
      {..._node(hostname: 'na-harbor.benchday.app', port: null), 'capabilities': ['speech/transcribe']},
    ]);
    final m = parseNodeManifestV2(json, nowUtc: _now).manifest!;
    final r = synthesizeRoutesFromNodes(m, nowUtc: _now).single;
    expect(r.id, 'node:asia-willow');
    expect(r.streamUri.toString(), 'https://asia-willow.benchday.app:3389/v1/synthesize/stream');
    expect(r.healthUri.toString(), 'https://asia-willow.benchday.app:3389/v1/synthesize/health');
    expect(r.bearerToken, 'tts-tok');
    expect(r.priority, 2);
  });

  test('nodeHealthProbeOutcome sends the bearer header and reports status', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    String? seen;
    server.listen((req) {
      seen = req.headers.value(HttpHeaders.authorizationHeader);
      req.response.statusCode = seen == 'Bearer good' ? 200 : 401;
      req.response.write(seen == 'Bearer good' ? '{"status":"ok"}' : '{"error":"unauthorized"}');
      req.response.close();
    });
    final uri = Uri.parse('http://127.0.0.1:${server.port}/v1/transcribe/health');
    expect((await nodeHealthProbeOutcome(uri, 'good')).ok, isTrue);
    expect(seen, 'Bearer good');
    final bad = await nodeHealthProbeOutcome(uri, 'stale');
    expect(bad.isAuthFailure, isTrue);
  });
}
