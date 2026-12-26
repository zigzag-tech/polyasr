/// Resolve the speech routes: Benchday nodes (manifest v2); v1 serves TTS and a hub with nodes off.
/// Shared by ASR ([resolveAsrRoutes]) and TTS ([resolveSpeechManifest]).
///
/// openspec/changes/benchday-nodes B.8. The hub answers `?v=2` with the public
/// node list when v2 is on and with the ordinary v1 manifest when it is off, so
/// one request tells the client which world it is in. Whatever the outcome the
/// client keeps working:
///
/// - v2 usable: node routes first, the v1 manifest (a second, plain request)
///   behind them as the fallback. If that second request fails the node routes
///   stand alone.
/// - v2 refused (non-200), malformed or expired: a NAMED degradation is
///   reported and the plain v1 manifest is used exactly as before.
/// - hub answers v1 to `?v=2` (v2 off): that body is the v1 manifest.
///
/// The result is one manifest map (v1 body plus the verbatim v2 body under
/// [kNodeManifestKey]) so the existing single-blob persistence and refresh
/// scheduling keep working. Its `expires_at` is the earlier of the two, which
/// is the node token lifetime, so tokens refresh before they lapse.
library;

import 'dart:convert';

import '../asr_client.dart';

import 'speech_route_refresh.dart';

/// The fetched speech manifest, v1 plus the verbatim v2 node manifest when usable.
class ResolvedSpeechManifest {
  /// v1 body (empty when only the nodes answered) plus [kNodeManifestKey].
  final Map<String, dynamic> manifest;

  /// Whether a usable v2 node manifest is inside [manifest].
  final bool hasNodes;

  /// Whether the v1 body is inside [manifest].
  final bool hasV1;

  /// Why v2 was not used, when the hub offered it and the client refused it.
  final String? degradation;

  const ResolvedSpeechManifest({
    required this.manifest,
    required this.hasNodes,
    required this.hasV1,
    this.degradation,
  });
}

Map<String, dynamic>? _decodeObject(String? body) {
  if (body == null) return null;
  final decoded = jsonDecode(body);
  return decoded is Map<String, dynamic> ? decoded : null;
}

/// [fetch] returns a body for 200 and null for anything else, like
/// [fetchSpeechRouteManifest]; it throws on a transport failure.
/// Returns null when neither a v1 nor a v2 manifest came back.
Future<ResolvedSpeechManifest?> resolveSpeechManifest({
  required String httpBase,
  required Future<String?> Function(Uri uri) fetch,
  DateTime? nowUtc,
  SpeechRefreshReason? reason,
}) async {
  // `asr=nodes` declares this client dials only public nodes for ASR, so the hub
  // (with v2 on) leaves engine-named ASR targets out of the v1 body (B.10).
  final plain = Uri.parse('$httpBase/v1/speech/routes').replace(queryParameters: {'asr': 'nodes'});
  final first = _decodeObject(await fetch(plain.replace(
      // `hub_session=1`: this build reads `hub/session` (the app's HubRoute takes
      // its doors from this same manifest; OpenSpec hub-session-through-node).
      queryParameters: {'asr': 'nodes', 'v': '2', 'hub_session': '1', if (reason != null) 'refresh_reason': reason.wire})));

  Map<String, dynamic>? v1;
  Map<String, dynamic>? v2;
  String? degradation;
  if (first != null && !isNodeManifestV2(first)) {
    v1 = first;
  } else {
    if (first != null) {
      final parsed = parseNodeManifestV2(first, nowUtc: nowUtc);
      if (parsed.manifest != null) {
        v2 = first;
      } else {
        degradation = parsed.degradation!.name;
      }
    }
    try {
      v1 = _decodeObject(await fetch(plain));
    } catch (_) {
      // Node routes stand alone when the fallback is unreachable; with no v2
      // either, the failure is the caller's to report.
      if (v2 == null) rethrow;
    }
  }
  if (v1 == null && v2 == null) return null;

  final manifest = <String, dynamic>{...?v1};
  if (v2 != null) {
    manifest[kNodeManifestKey] = v2;
    final v1Expiry = manifest['expires_at'];
    final v2Expiry = v2['expires_at'] as num;
    manifest['expires_at'] =
        v1Expiry is num && v1Expiry < v2Expiry ? v1Expiry : v2Expiry;
  }
  return ResolvedSpeechManifest(
    manifest: manifest,
    hasNodes: v2 != null,
    hasV1: v1 != null,
    degradation: degradation,
  );
}

class ResolvedAsrRoutes {
  final List<AsrEndpoint> endpoints;

  /// The manifest map to schedule a refresh from and persist.
  final Map<String, dynamic> manifest;

  /// `nodes+v1`, `nodes` or `v1`.
  final String source;

  /// Why v2 was not used, when the hub offered it and the client refused it.
  final String? degradation;

  const ResolvedAsrRoutes({
    required this.endpoints,
    required this.manifest,
    required this.source,
    this.degradation,
  });
}

/// Returns null when no usable endpoint came back (callers keep what they have).
Future<ResolvedAsrRoutes?> resolveAsrRoutes({
  required String httpBase,
  required Future<String?> Function(Uri uri) fetch,
  DateTime? nowUtc,
  SpeechRefreshReason? reason,
  void Function(String degradation)? onDegraded,
}) async {
  final r = await resolveSpeechManifest(httpBase: httpBase, fetch: fetch, nowUtc: nowUtc, reason: reason);
  if (r == null) return null;
  // A refused/malformed/expired v2 manifest is a named failure, not a cue to dial v1 routes.
  if (r.degradation != null) {
    onDegraded?.call(r.degradation!);
    return null;
  }
  final endpoints = asrEndpointsFromSpeechRoutes(r.manifest, nowUtc: nowUtc);
  if (endpoints.isEmpty) return null;
  return ResolvedAsrRoutes(
    endpoints: endpoints,
    manifest: r.manifest,
    source: endpoints.any((e) => e.bearerToken != null)
        ? (r.hasV1 ? 'nodes+v1' : 'nodes')
        : 'v1',
    degradation: r.degradation,
  );
}
