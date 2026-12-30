import 'package:mesh_route/mesh_route.dart';

import 'asr_endpoint.dart';
import 'voice_engine.dart';
import 'voice_language.dart';

/// The one node name an ordinary account sees when the hub gave none.
const String publicNodeName = 'Benchday node';

/// How a speech route is named to a person, `{name} · {route word} · {latency}`: the same
/// words in the app's route line and the desktop voice process (openspec: speech-route-indicator).
///
/// [internals] is true only for an account the hub reports as admin or owner. Without it no
/// engine, relay or hub is named, only the node and a machine disclosed to its owner. It is
/// required so that a new caller has to decide.
class SpeechRouteWords {
  SpeechRouteWords(MeshRouteObservation o, {required bool internals})
      : name = _name(o, internals),
        word = _word(o.kind, internals),
        // Learned time to the first words is what the person feels and what the picker ranks
        // on. The probe's round trip stands in until there is one.
        latencyMs = o.taskEwmaMs?.round() ?? o.rttMs;

  /// The server this engine's recording is on, else the one the next would use. Null when
  /// there is none to use.
  static SpeechRouteWords? of(VoiceEngine engine, {required bool internals}) {
    final routes = engine.routeSnapshot, serving = engine.currentEndpoint?.id;
    for (final r in routes.routes) {
      if (r.key == serving) return SpeechRouteWords(r, internals: internals);
    }
    final next = routes.selectedRoute;
    if (next == null || next.state == MeshRouteState.quarantined) return null;
    return SpeechRouteWords(next, internals: internals);
  }

  final String name;
  final String word;
  final int? latencyMs;

  /// Changes only when a person would see a difference: latency moves in steps of 10 ms.
  String get signature => '$name|$word|${latencyMs == null ? '-' : latencyMs! ~/ 10}';

  @override
  String toString() => [name, word, if (latencyMs != null) '${latencyMs}ms'].join(' · ');

  static String _name(MeshRouteObservation o, bool internals) {
    final e = o.payload;
    if (e is AsrEndpoint) {
      // A disclosed machine leads, and replaces the generic label.
      final machine = AsrEndpoint.machineOf(e);
      if (machine != null) return machine;
      if (!internals) return e.nodeName ?? publicNodeName;
      if (e.label.isNotEmpty) return e.label;
    }
    if (!internals) return publicNodeName;
    return o.probeHost.isNotEmpty ? o.probeHost : o.key;
  }

  static String _word(MeshRouteKind kind, bool internals) => switch (kind) {
        MeshRouteKind.direct => voiceText('direct', '直连'),
        MeshRouteKind.webRtcP2p => internals ? 'p2p' : voiceText('direct', '直连'),
        MeshRouteKind.regionalRelay => internals ? 'via relay' : voiceText('via node', '经节点'),
        MeshRouteKind.hubProxy => internals ? 'via hub' : voiceText('via node', '经节点'),
      };
}
