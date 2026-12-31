part of '../asr_client.dart';

/// Two-tier routing (`benchday-nodes` B.8): while any primary-tier route (a
/// benchday node, or a local engine) is usable, fallback-tier routes (the v1
/// routes behind a v2 manifest) are neither ranked, picked nor probed; when
/// none is, they are. The meshlink picker has no tier notion (opaque Rust core
/// ranking by latency), so the rule wraps it here. Usable = not quarantined and
/// not cooling; a never-measured route is usable.
///
/// With no fallback-tier route (v1-only, or no v2) every function below is the
/// identity, so that path is unchanged.
extension _EndpointTiers on AsrService {
  bool _primaryUsable(Iterable<MeshRouteCandidate> cs) => cs.any((c) {
        final ep = c.payload as AsrEndpoint;
        return !ep.fallbackTier &&
            !_picker.isQuarantined(c.key) &&
            !_picker.isCooling(c.key);
      });

  /// [ranked] (already best-first, exclusions applied) cut to the live tier.
  List<MeshRouteCandidate> _tiered(List<MeshRouteCandidate> ranked) =>
      _primaryUsable(ranked)
          ? ranked.where((c) => !(c.payload as AsrEndpoint).fallbackTier).toList()
          : ranked;

  AsrEndpoint? _tieredPick(MeshRouteCandidate? best, Set<String> exclude) {
    if (best == null || !(best.payload as AsrEndpoint).fallbackTier) {
      return best?.payload as AsrEndpoint?;
    }
    final ranked = _tiered(_picker.ranked(exclude: exclude));
    return (ranked.firstOrNull ?? best).payload as AsrEndpoint;
  }

  /// Best-first eligible routes only: never quarantined, never cooling.
  /// The picker's `ranked` appends quarantined/cooling candidates at the tail
  /// and `pickBest` just takes the head of that list — without this filter a
  /// failover or backlog reissue reconnects onto a route we already demoted.
  List<AsrEndpoint> _eligibleRanked({String? excludeKey}) {
    final ex = excludeKey == null ? const <String>{} : {excludeKey};
    final eligible = _picker.ranked(exclude: ex).where((c) =>
        !_picker.isQuarantined(c.key) && !_picker.isCooling(c.key)).toList();
    return orderForReachability(
      _tiered(eligible).map((c) => c.payload as AsrEndpoint).toList(),
      privateHostsRoutable: _privateHostsRoutable,
    );
  }

  /// What a probe cycle covers: the fallback tier only once no primary is usable.
  List<AsrEndpoint> _probeSet() {
    final all = _picker.candidates;
    return _primaryUsable(all)
        ? _endpoints.where((e) => !e.fallbackTier).toList()
        : List.of(_endpoints);
  }

  /// Fold this dictation's first-partial latency into the route's score.
  ///
  /// From speech onset, not mic open: the pause before a person speaks passes
  /// into first-partial one-for-one (speech_onset.dart), and it is not the
  /// route's. And not at all when the engine answered `warming`: every relay
  /// fronts the same engine, so a cold start is charged to whichever relay
  /// happened to wake it. Field, 2026-12-09: one 5 s cold start on the 70 ms
  /// relay made the 3.3 s relay look competitive for the next quarter hour.
  void _recordRouteLatency(AsrEndpoint ep) {
    final startedAt = _onset.at ?? _firstPcmAt;
    if (startedAt == null) return;
    _recordedFirstPartialLatency = true;
    final ms = DateTime.now().difference(startedAt).inMilliseconds;
    if (_yakgrid.socketWarmingAt != null) {
      _telemetry('info', 'asr.picker', 'latency_not_scored', {
        'ep': ep.toString(),
        'ms': ms,
        'reason': 'engine_warming',
      });
      return;
    }
    _picker.recordTaskLatency(ep.id, ms);
    _publishRouteSnapshot();
  }

  /// Every route's current score (ms, lower wins; null = unmeasured).
  Map<String, int?> _routeScores() => {
        for (final r in _picker.snapshot().routes)
          r.key: (r.score?.isFinite ?? false) ? r.score!.round() : null,
      };
}
