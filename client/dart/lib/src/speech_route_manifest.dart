/// The hub's `/v1/speech/routes` manifest, flattened.
///
/// This lived in `mesh_route` because both speech call sites — ASR
/// (`asr_targets`) and TTS (`tts_targets`) — needed the same picker key scheme,
/// and `mesh_route` was where the picker was. But parsing a speech manifest is
/// not route selection: it is one domain's wire format, and `mesh_route` is a
/// connectivity kernel that is about to become a package shared with an app that
/// has no speech at all. So it comes here, to its only consumers, and the kernel
/// is left with nothing that knows what a speech target is.
library;

// The kernel keeps the route-kind vocabulary — direct, relay, hub — because that
// is route selection. What comes here is only the speech manifest that names one.
import 'package:mesh_route/mesh_route.dart' show MeshRouteKind, parseMeshRouteKind;

/// One route to one speech target, parsed from the hub `/v1/speech/routes`
/// manifest. Shared by the ASR (`asr_targets`) and TTS (`tts_targets`) call
/// sites so the picker [key] scheme, kind parsing, and id fallbacks can't drift.
class SpeechRouteEntry {
  /// Stable picker key: `targetId:route[:relayId]` — **relay-aware** so two
  /// relays to the same target keep distinct picker stats (TTS previously keyed
  /// `target:route` and let them collide).
  final String key;
  final String targetId;
  final String label;

  /// Raw hub route string (`direct`, `regional_relay`, …).
  final String route;
  final MeshRouteKind kind;
  final int priority;
  final String? relayId;

  /// Raw per-route URL fields present in the manifest (`health_url`, `ws_url`,
  /// `batch_url`, `stream_url`). Each call site reads the fields it needs.
  final Map<String, String> urls;

  /// Name of the machine whose daemon runs this target, when the hub disclosed
  /// it (ownership-gated; absent for strangers, older hubs, and when the
  /// direct-route feature is off). Display metadata for route indicators —
  /// never a routing input; the client must not derive it from target ids.
  final String? machine;

  /// `public_node.display_name`: the one node name a UI may show.
  final String? nodeName;

  const SpeechRouteEntry({
    required this.key,
    required this.targetId,
    required this.label,
    required this.route,
    required this.kind,
    required this.priority,
    required this.relayId,
    required this.urls,
    this.machine,
    this.nodeName,
  });

  String? url(String field) => urls[field];
}

const _speechRouteUrlFields = ['health_url', 'ws_url', 'batch_url', 'stream_url'];

/// Parse the [targetsKey] (`asr_targets` or `tts_targets`) array of a speech
/// routes manifest into flat per-route [SpeechRouteEntry]s, sorted by priority.
/// [defaultTargetId] is the id used when a target omits `target_id` (ASR passes
/// `'asr'`; TTS passes `''`, falling back to the stream/ws URL for the key).
List<SpeechRouteEntry> parseSpeechRouteManifest(
  Map<String, dynamic> manifest, {
  required String targetsKey,
  String defaultTargetId = '',
}) {
  final targets = manifest[targetsKey];
  if (targets is! List) return const [];
  final out = <SpeechRouteEntry>[];
  for (final t in targets) {
    if (t is! Map) continue;
    final rawTargetId = t['target_id']?.toString().trim() ?? '';
    final targetId = rawTargetId.isEmpty ? defaultTargetId : rawTargetId;
    // Never fall back to the target id: it is a routing/engine name.
    final label = t['label']?.toString() ?? 'speech';
    final pn = t['public_node'];
    final nodeName = pn is Map ? pn['display_name']?.toString() : null;
    final machine = t['machine']?.toString();
    final routes = t['routes'];
    if (routes is! List) continue;
    for (final r in routes) {
      if (r is! Map) continue;
      final route = r['route']?.toString() ?? 'unknown';
      final relayId = r['relay_id']?.toString();
      final priority = (r['priority'] as num?)?.toInt() ?? 100;
      final urls = <String, String>{};
      for (final field in _speechRouteUrlFields) {
        final v = r[field]?.toString();
        if (v != null && v.isNotEmpty) urls[field] = v;
      }
      // Empty target id ⇒ fall back to a URL so the key is still stable+unique.
      final baseId = targetId.isNotEmpty
          ? targetId
          : (urls['stream_url'] ?? urls['ws_url'] ?? route);
      out.add(SpeechRouteEntry(
        key: [
          baseId,
          route,
          if (relayId != null && relayId.isNotEmpty) relayId,
        ].join(':'),
        targetId: targetId,
        label: label,
        route: route,
        kind: parseMeshRouteKind(route),
        priority: priority,
        relayId: relayId,
        urls: urls,
        machine: machine == null || machine.isEmpty ? null : machine,
        nodeName: nodeName == null || nodeName.isEmpty ? null : nodeName,
      ));
    }
  }
  out.sort((a, b) => a.priority.compareTo(b.priority));
  return out;
}
