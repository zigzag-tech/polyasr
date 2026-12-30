/// Manifest v2: the public Benchday nodes (`GET /v1/speech/routes?v=2`).
///
/// openspec/changes/benchday-nodes (task B.8). A client learns, dials and shows
/// only a node: a public hostname (plus a port when it is not 443), a region, a
/// coarse state, public capability classes, one short-lived bearer token per
/// capability, and the hub's per-capability `order`. Nothing in this file knows
/// an engine, machine or relay.
///
/// The parse is STRICT on purpose (rule 13). A missing, unknown or malformed
/// field makes the WHOLE v2 manifest unusable and names why through
/// [NodeManifestDegradation]; the caller then keeps using the v1 routes. A
/// lenient parse would drop a node (or a field) silently, and a manifest the
/// hub meant as authoritative would look the same as an empty one.
///
/// A degradation carries a field PATH (`nodes[0].tokens`), never a value, so
/// logging it cannot print a token or a hostname.
library;

import 'dart:io';

import 'package:mesh_route/http_health_probe.dart' show HttpHealthProbeOutcome;

import 'asr_endpoint.dart';

/// Why a v2 manifest was not used.
/// Why the client is fetching the manifest: sent as `refresh_reason` on
/// `GET /v1/speech/routes?v=2` so the hub's mint log can tell a proactive
/// refresh from a 401-driven one. Closed on purpose: only these four wire
/// values are ever sent, never free text (the hub maps anything else to
/// `unknown`). A fetch with no reason omits the parameter.
enum SpeechRefreshReason {
  startup('startup'),
  scheduled('scheduled'),
  resume('resume'),
  node401('node_401'),
  /// A dictation is starting (or about to: pointer-down on the mic). An older
  /// hub maps it to `unknown`; an older client never sends it.
  dictationStart('dictation_start');

  final String wire;
  const SpeechRefreshReason(this.wire);
}

enum NodeManifestFailure {
  notAnObject,
  wrongVersion,
  unknownField,
  missingField,
  badField,
  expired,
}

class NodeManifestDegradation {
  final NodeManifestFailure failure;

  /// Field path only, e.g. `nodes[1].port`. Never a value.
  final String path;
  const NodeManifestDegradation(this.failure, this.path);

  /// Stable, loggable name: `node_manifest_missing_field:nodes[0].order`.
  String get name => 'node_manifest_${_snake(failure.name)}:$path';

  @override
  String toString() => name;

  static String _snake(String s) => s.replaceAllMapped(
        RegExp('[A-Z]'),
        (m) => '_${m[0]!.toLowerCase()}',
      );
}

const String kNodeTranscribe = 'speech/transcribe';

/// The closed public class set (hub `node_registry.ts`), plus the reserved
/// `agent/converse`, which is accepted so a P1 node does not break the parse
/// but is never used for speech.
const Set<String> kPublicCapabilityClasses = {
  'speech/transcribe',
  'speech/synthesize',
  'relay/session',
  'files/transfer',
  'agent/converse',
  // OpenSpec hub-session-through-node: the hub session as TLS passthrough; read
  // by the app's HubRoute, never by speech.
  'hub/session',
};

const Set<String> _regions = {'asia', 'na', 'eu', 'oce', 'sa'};
const Set<String> _states = {'up', 'degraded', 'down'};

// A DNS name whose last label starts with a letter: an IP literal is not a node.
final RegExp _hostnamePattern = RegExp(
    r'^([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z]([a-z0-9-]*[a-z0-9])?$');
final RegExp _nodeLabelPattern =
    RegExp(r'^(asia|na|eu|oce|sa)-([a-z][a-z0-9]*)$');

/// One public node, as the manifest states it.
class PublicNode {
  /// Bare FQDN; also the token audience.
  final String hostname;

  /// Null when the node serves on 443.
  final int? port;
  final String region;
  final String state;
  final Set<String> capabilities;
  final Map<String, String> tokens;
  final DateTime tokenExpiresAt;
  final Map<String, int> order;

  const PublicNode({
    required this.hostname,
    required this.port,
    required this.region,
    required this.state,
    required this.capabilities,
    required this.tokens,
    required this.tokenExpiresAt,
    required this.order,
  });

  /// `region-nickname`: the node's public name, the first label of [hostname].
  String get nodeId => hostname.split('.').first;

  /// The one name a UI may show ("Willow"), derived as the hub derives it from
  /// the nickname; null when the label is not `<region>-<nickname>`.
  String? get displayName {
    final m = _nodeLabelPattern.firstMatch(nodeId);
    if (m == null) return null;
    final nick = m[2]!;
    return nick[0].toUpperCase() + nick.substring(1);
  }

  /// `https://<hostname>[:<port>]`, built from the manifest alone.
  Uri get baseUri => Uri(scheme: 'https', host: hostname, port: port);
}

class NodeManifestV2 {
  final DateTime issuedAt;
  final DateTime expiresAt;
  final List<PublicNode> nodes;
  const NodeManifestV2({
    required this.issuedAt,
    required this.expiresAt,
    required this.nodes,
  });
}

/// Exactly one of [manifest] and [degradation] is set.
class NodeManifestParse {
  final NodeManifestV2? manifest;
  final NodeManifestDegradation? degradation;
  const NodeManifestParse.ok(NodeManifestV2 this.manifest) : degradation = null;
  const NodeManifestParse.degraded(NodeManifestDegradation this.degradation)
      : manifest = null;
}

class _Bad implements Exception {
  final NodeManifestDegradation d;
  _Bad(NodeManifestFailure f, String path) : d = NodeManifestDegradation(f, path);
}

/// Whether [json] announces itself as a v2 manifest (`"v": 2`). A hub with v2
/// off answers `?v=2` with the v1 manifest, which has no `v`.
bool isNodeManifestV2(Object? json) => json is Map && json['v'] == 2;

/// Parse a decoded manifest strictly. [nowUtc] is injectable for the expiry check.
NodeManifestParse parseNodeManifestV2(Object? json, {DateTime? nowUtc}) {
  try {
    return NodeManifestParse.ok(_parse(json, (nowUtc ?? DateTime.now()).toUtc()));
  } on _Bad catch (e) {
    return NodeManifestParse.degraded(e.d);
  }
}

Map<String, dynamic> _object(Object? v, String path, Set<String> required,
    {Set<String> optional = const {}}) {
  if (v is! Map) throw _Bad(NodeManifestFailure.notAnObject, path);
  final m = <String, dynamic>{};
  for (final e in v.entries) {
    if (e.key is! String) throw _Bad(NodeManifestFailure.badField, path);
    m[e.key as String] = e.value;
  }
  String at(String k) => path.isEmpty ? k : '$path.$k';
  for (final k in required) {
    if (!m.containsKey(k)) throw _Bad(NodeManifestFailure.missingField, at(k));
  }
  for (final k in m.keys) {
    if (!required.contains(k) && !optional.contains(k)) {
      throw _Bad(NodeManifestFailure.unknownField, at(k));
    }
  }
  return m;
}

DateTime _seconds(Object? v, String path) {
  if (v is! num || v.isNaN || v.isInfinite || v <= 0) {
    throw _Bad(NodeManifestFailure.badField, path);
  }
  return DateTime.fromMillisecondsSinceEpoch((v * 1000).round(), isUtc: true);
}

NodeManifestV2 _parse(Object? json, DateTime now) {
  final top = _object(json, '', {'v', 'issued_at', 'expires_at', 'nodes'});
  if (top['v'] != 2) throw _Bad(NodeManifestFailure.wrongVersion, 'v');
  final issuedAt = _seconds(top['issued_at'], 'issued_at');
  final expiresAt = _seconds(top['expires_at'], 'expires_at');
  if (!expiresAt.isAfter(now)) {
    throw _Bad(NodeManifestFailure.expired, 'expires_at');
  }
  final rawNodes = top['nodes'];
  if (rawNodes is! List) throw _Bad(NodeManifestFailure.badField, 'nodes');
  final seen = <String>{};
  final nodes = <PublicNode>[];
  for (var i = 0; i < rawNodes.length; i++) {
    final node = _node(rawNodes[i], 'nodes[$i]');
    if (!seen.add(node.hostname)) {
      throw _Bad(NodeManifestFailure.badField, 'nodes[$i].hostname');
    }
    nodes.add(node);
  }
  return NodeManifestV2(issuedAt: issuedAt, expiresAt: expiresAt, nodes: nodes);
}

PublicNode _node(Object? raw, String p) {
  final m = _object(
    raw,
    p,
    {'hostname', 'region', 'state', 'capabilities', 'tokens', 'token_expires_at', 'order'},
    optional: {'port'},
  );
  final hostname = m['hostname'];
  if (hostname is! String || !_hostnamePattern.hasMatch(hostname)) {
    throw _Bad(NodeManifestFailure.badField, '$p.hostname');
  }
  final region = m['region'];
  if (region is! String || !_regions.contains(region)) {
    throw _Bad(NodeManifestFailure.badField, '$p.region');
  }
  final state = m['state'];
  if (state is! String || !_states.contains(state)) {
    throw _Bad(NodeManifestFailure.badField, '$p.state');
  }
  int? port;
  if (m.containsKey('port')) {
    final v = m['port'];
    if (v is! int || v < 1 || v > 65535) {
      throw _Bad(NodeManifestFailure.badField, '$p.port');
    }
    port = v;
  }
  final caps = m['capabilities'];
  if (caps is! List ||
      caps.any((c) => c is! String || !kPublicCapabilityClasses.contains(c))) {
    throw _Bad(NodeManifestFailure.badField, '$p.capabilities');
  }
  final capabilities = caps.cast<String>().toSet();
  final tokensRaw = m['tokens'];
  if (tokensRaw is! Map) throw _Bad(NodeManifestFailure.badField, '$p.tokens');
  final tokens = <String, String>{};
  for (final e in tokensRaw.entries) {
    final k = e.key;
    final v = e.value;
    if (k is! String || !capabilities.contains(k) || v is! String || v.isEmpty) {
      throw _Bad(NodeManifestFailure.badField, '$p.tokens');
    }
    tokens[k] = v;
  }
  final orderRaw = m['order'];
  if (orderRaw is! Map) throw _Bad(NodeManifestFailure.badField, '$p.order');
  final order = <String, int>{};
  for (final e in orderRaw.entries) {
    final k = e.key;
    final v = e.value;
    if (k is! String || !capabilities.contains(k) || v is! int || v < 0) {
      throw _Bad(NodeManifestFailure.badField, '$p.order');
    }
    order[k] = v;
  }
  for (final c in capabilities) {
    if (!order.containsKey(c)) {
      throw _Bad(NodeManifestFailure.missingField, '$p.order');
    }
  }
  return PublicNode(
    hostname: hostname,
    port: port,
    region: region,
    state: state,
    capabilities: capabilities,
    tokens: tokens,
    tokenExpiresAt: _seconds(m['token_expires_at'], '$p.token_expires_at'),
    order: order,
  );
}

/// Capability-first ASR paths on a node front (hub `relay_capability_routes.ts`).
const String kNodeTranscribeHealthPath = '/v1/transcribe/health';
const String kNodeTranscribeWsPath = '/v1/transcribe/ws';
const String kNodeTranscribeBatchPath = '/v1/transcribe';

/// Nodes offering [capability] that a client may use now: not `down`, holding
/// an unexpired token for it, best `order` first.
List<PublicNode> usableNodes(NodeManifestV2 manifest, String capability, {DateTime? nowUtc}) {
  final now = (nowUtc ?? DateTime.now()).toUtc();
  return [
    for (final n in manifest.nodes)
      if (n.capabilities.contains(capability) &&
          n.state != 'down' &&
          n.tokens[capability] != null &&
          n.tokenExpiresAt.isAfter(now))
        n,
  ]..sort((a, b) => a.order[capability]!.compareTo(b.order[capability]!));
}

/// One TTS route on a node (`speech/synthesize`).
class NodeSynthesizeRoute {
  final String id;
  final String label;
  final int priority;
  final Uri healthUri;
  final Uri streamUri;
  final String bearerToken;
  const NodeSynthesizeRoute({
    required this.id,
    required this.label,
    required this.priority,
    required this.healthUri,
    required this.streamUri,
    required this.bearerToken,
  });
}

const String kNodeSynthesize = 'speech/synthesize';
const String kNodeSynthesizeHealthPath = '/v1/synthesize/health';
const String kNodeSynthesizeStreamPath = '/v1/synthesize/stream';

List<NodeSynthesizeRoute> synthesizeRoutesFromNodes(NodeManifestV2 manifest, {DateTime? nowUtc}) => [
      for (final n in usableNodes(manifest, kNodeSynthesize, nowUtc: nowUtc))
        NodeSynthesizeRoute(
          id: 'node:${n.nodeId}',
          label: n.displayName ?? 'Benchday node',
          priority: n.order[kNodeSynthesize]!,
          healthUri: n.baseUri.replace(path: kNodeSynthesizeHealthPath),
          streamUri: n.baseUri.replace(path: kNodeSynthesizeStreamPath),
          bearerToken: n.tokens[kNodeSynthesize]!,
        ),
    ];

/// The ASR endpoints a v2 manifest offers: nodes that list `speech/transcribe`,
/// are not `down`, hold an unexpired token for it, ordered by the hub's
/// `order`. The route is `regional_relay` because a node is the public relay
/// front: the picker, probe and token-refresh paths treat it as one.
List<AsrEndpoint> asrEndpointsFromNodes(NodeManifestV2 manifest, {DateTime? nowUtc}) {
  return [
    for (final n in usableNodes(manifest, kNodeTranscribe, nowUtc: nowUtc))
      AsrEndpoint.urls(
        id: 'node:${n.nodeId}',
        label: n.displayName ?? 'Benchday node',
        route: 'regional_relay',
        priority: n.order[kNodeTranscribe]!,
        nodeName: n.displayName,
        bearerToken: n.tokens[kNodeTranscribe],
        tokenExpiresAt: n.tokenExpiresAt,
        healthUri: n.baseUri.replace(path: kNodeTranscribeHealthPath),
        wsUri: n.baseUri.replace(scheme: 'wss', port: n.port ?? 443, path: kNodeTranscribeWsPath),
        batchUri: n.baseUri.replace(path: kNodeTranscribeBatchPath),
      ),
  ];
}

/// GET [healthUri] with the node's bearer token. Never throws: a connection
/// failure or timeout is a null status, as for the shared probe.
Future<HttpHealthProbeOutcome> nodeHealthProbeOutcome(
  Uri healthUri,
  String bearer, {
  Duration connectTimeout = const Duration(seconds: 3),
  Duration requestTimeout = const Duration(seconds: 4),
}) async {
  final client = HttpClient()..connectionTimeout = connectTimeout;
  final sw = Stopwatch()..start();
  try {
    final res = await client.getUrl(healthUri).then((r) {
      r.headers.set(HttpHeaders.authorizationHeader, 'Bearer $bearer');
      return r.close();
    }).timeout(requestTimeout);
    await res.drain<void>();
    sw.stop();
    return HttpHealthProbeOutcome(sw.elapsedMilliseconds, res.statusCode);
  } catch (_) {
    return const HttpHealthProbeOutcome(null, null);
  } finally {
    client.close(force: true);
  }
}
