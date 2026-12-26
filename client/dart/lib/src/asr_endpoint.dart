/// A single ASR server address. Endpoints are addressed separately because
/// a CUDA server and an MLX server commonly run on different ports (a gateway
/// on :8765 can force the CUDA daemon to :8766), so a route carries its own.
class AsrEndpoint {
  final String host;
  final int port;
  final String id;
  final String label;
  final String route;
  final int priority;

  /// Name of the machine whose daemon runs this engine, when the hub's speech
  /// manifest disclosed it (ownership-gated; omitted for strangers, local
  /// engines, and older hubs). Display metadata ONLY — it must never enter
  /// candidate identity/keys or any selection/quarantine/failover decision.
  /// It IS part of equality so a manifest refresh that only changes this
  /// disclosure still republishes the route line instead of being deduped
  /// away by `updateEndpointsIfChanged`.
  final String? machine;

  /// The hub's single public display name for the node serving this route
  /// (`public_node.display_name`). The only infrastructure name a UI may
  /// render for an ordinary account; opaque to the client, never parsed.
  final String? nodeName;

  /// Bearer credential for a benchday node route (`benchday-nodes` B.8), sent as
  /// an `Authorization` header and never in a URL. Null for every other route.
  /// Deliberately absent from [toString] so telemetry cannot print it; part of
  /// equality so a token refresh republishes the route.
  final String? bearerToken;

  /// Second tier: a v1 route kept behind the benchday nodes of a v2 manifest.
  /// [AsrService] ranks and probes it only while no primary-tier route is
  /// usable (see `src/endpoint_tiers.dart`). Part of equality so a manifest
  /// refresh that only moves a route between tiers republishes it.
  final bool fallbackTier;

  /// When [bearerToken] lapses (node routes); null when unknown or none.
  final DateTime? tokenExpiresAt;

  final Uri _healthUri;
  final Uri _wsUri;
  final Uri _batchUri;

  AsrEndpoint(this.host, this.port)
      : id = '$host:$port',
        label = '$host:$port',
        route = 'direct',
        priority = 100,
        machine = null,
        nodeName = null,
        bearerToken = null,
        fallbackTier = false,
        tokenExpiresAt = null,
        _healthUri = Uri.parse('http://$host:$port/health'),
        _wsUri = Uri.parse('ws://$host:$port/ws/transcribe'),
        _batchUri = Uri.parse('http://$host:$port/v1/audio/transcriptions');

  const AsrEndpoint.urls({
    required this.id,
    required this.label,
    required this.route,
    required this.priority,
    this.machine,
    this.nodeName,
    this.bearerToken,
    this.fallbackTier = false,
    this.tokenExpiresAt,
    required Uri healthUri,
    required Uri wsUri,
    required Uri batchUri,
  })  : host = '',
        port = 0,
        _healthUri = healthUri,
        _wsUri = wsUri,
        _batchUri = batchUri;

  /// This route moved to the fallback tier, with [offset] added to its priority
  /// (the bootstrap order before any measurement). Identity is unchanged.
  AsrEndpoint asFallbackTier(int offset) => AsrEndpoint.urls(
        id: id,
        label: label,
        route: route,
        priority: priority + offset,
        machine: machine,
        nodeName: nodeName,
        bearerToken: bearerToken,
        fallbackTier: true,
        tokenExpiresAt: tokenExpiresAt,
        healthUri: _healthUri,
        wsUri: _wsUri,
        batchUri: _batchUri,
      );

  /// The machine display field of a picker's opaque observation payload — the
  /// typed half of the route line's dynamic-accessor pattern, for call sites
  /// whose payloads are endpoints. Null when the payload names no machine.
  static String? machineOf(Object? payload) {
    if (payload is! AsrEndpoint) return null;
    final m = payload.machine;
    return m != null && m.isNotEmpty ? m : null;
  }

  String get healthUrl => _healthUri.toString();
  Uri get wsUri => _wsUri;
  Uri get batchUri => _batchUri;

  /// Telemetry spelling. The hub labels every engine "Dictation engine", so
  /// the label alone left phone logs unable to say which host a dictation hit
  /// (2026-09-27); the id names it (`xc-mac-studio-asr:direct`).
  @override
  String toString() => label == id ? label : '$label [$id]';

  @override
  bool operator ==(Object other) =>
      other is AsrEndpoint &&
      other.id == id &&
      other.healthUrl == healthUrl &&
      other.wsUri == wsUri &&
      other.batchUri == batchUri &&
      other.machine == machine &&
      other.nodeName == nodeName &&
      other.bearerToken == bearerToken &&
      other.fallbackTier == fallbackTier;

  @override
  int get hashCode => Object.hash(id, healthUrl, wsUri, batchUri, machine, nodeName, bearerToken, fallbackTier);
}

/// Whether [host] is a private (RFC 1918) or link-local IPv4 literal — an
/// address the public internet cannot route to.
///
/// A hostname is never private here: it may resolve anywhere. `100.64/10`
/// (CGNAT, the mesh overlay) is deliberately NOT private: on a phone with the
/// mesh VPN up it routes over cellular, and the VPN flag says so separately.
bool isPrivateIPv4Host(String host) {
  final parts = host.split('.');
  if (parts.length != 4) return false;
  final b = parts.map(int.tryParse).toList();
  if (b.any((o) => o == null || o < 0 || o > 255)) return false;
  return b[0] == 10 ||
      (b[0] == 172 && b[1]! >= 16 && b[1]! <= 31) ||
      (b[0] == 192 && b[1] == 168) ||
      (b[0] == 169 && b[1] == 254);
}

/// Whether private addresses can be routed from the network the device is on:
/// false only on cellular with no Wi-Fi, Ethernet or VPN interface up. A VPN
/// may carry a private range (a WireGuard `10.8.0.x`), and a LAN may be up
/// beside cellular, so either keeps them routable.
bool privateHostsRoutable({
  required bool mobile,
  required bool wifi,
  required bool ethernet,
  required bool vpn,
}) => !mobile || wifi || ethernet || vpn;

/// [ranked] with endpoints on unroutable private addresses moved to the tail,
/// order otherwise kept.
///
/// Demoted, not dropped: if the classification is ever wrong the endpoint is
/// still tried, only later. Why it exists: a network change clears the picker's
/// quarantines (so a route that failed on the OLD network is re-challenged),
/// which on a Wi-Fi -> cellular switch made every LAN address eligible again
/// and ranked it FIRST. Phone log 1790366282124: an 18 s dictation's whole 45 s
/// recovery budget went to 10 s connect timeouts against 192.168.x and 10.x
/// before any relay was tried, and the words were lost.
List<AsrEndpoint> orderForReachability(
  List<AsrEndpoint> ranked, {
  required bool privateHostsRoutable,
}) {
  if (privateHostsRoutable) return ranked;
  return [
    ...ranked.where((e) => !isPrivateIPv4Host(e.host)),
    ...ranked.where((e) => isPrivateIPv4Host(e.host)),
  ];
}
