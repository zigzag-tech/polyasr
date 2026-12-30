part of '../asr_client.dart';

/// Node credentials go stale (`benchday-nodes`: tokens last ~10 min). A node
/// answers EVERY refusal (expired, wrong token, wrong Host) with an opaque
/// `{"error":"unauthorized"}`, so the client cannot tell expiry from anything
/// else and treats 401/403 from a node as "credential stale: refresh once":
///
///  - it is not an outage, so it never quarantines on its own;
///  - one forced manifest refresh, then the probe/connect is retried with the
///    new token; only a refusal of that fresh token takes the failure path;
///  - bounded: at most one refresh per node per [_credentialRefreshInterval],
///    so a truly bad credential cannot spin the hub.
///
/// Also proactive: the host prefetches when the user is about to dictate; an
/// expired token blocks the connect on the (shared, single-flight) refresh, a
/// merely near-expiry one refreshes in the background; app resume refreshes
/// anything inside [_resumeMargin].
const Duration _credentialRefreshInterval = Duration(seconds: 30);
const Duration _credentialMargin = Duration(seconds: 60);
// Below this a connect cannot finish its handshake on the token: wait for the refresh.
const Duration _credentialMustRefresh = Duration(seconds: 5);
// Tokens live ~10 min and Dart timers do not run while suspended: on resume
// refresh anything with less than this left, not only what already lapsed.
const Duration _resumeMargin = Duration(minutes: 3);

/// Node relay doors crossed 3 s on China TLS handshakes even when the server
/// completed the 101 upgrade (observed at ~6 s); direct routes keep 3 s.
@visibleForTesting
Duration wsReadyTimeoutFor(AsrEndpoint? ep, int? rttMs) {
  final floorMs = ep?.bearerToken != null ? 6000 : 3000;
  if (rttMs == null) return Duration(milliseconds: floorMs);
  return Duration(
      milliseconds: (rttMs * 3).clamp(floorMs, floorMs > 6000 ? floorMs : 6000));
}

/// A `dart:io` WebSocket upgrade refused with 401/403 (its message names the status).
bool _isAuthRefusal(Object e) =>
    RegExp(r'status code: (401|403)').hasMatch(e.toString());

bool _tokenLapsing(AsrEndpoint e) {
  final exp = e.tokenExpiresAt;
  return exp != null && exp.difference(DateTime.now().toUtc()) <= _credentialMargin;
}

extension _EndpointCredentials on AsrService {
  /// A relay endpoint rejected our capability token (401/403). The token
  /// expired between route fetch and use; the endpoint is NOT unhealthy, so do
  /// not quarantine it ([MeshRoutePicker.recordAuthFailure] is a deliberate
  /// no-op). Instead force a route refresh so the next probe/use carries a fresh
  /// token. Returns the in-flight refresh future (or null when no host
  /// callback is wired) so callers can await it before retrying.
  Future<void>? _handleCapabilityRejected(AsrEndpoint ep, String reason,
      [SpeechRefreshReason why = SpeechRefreshReason.node401]) {
    _picker.recordAuthFailure(ep.id);
    _telemetry('warn', 'asr.picker', 'capability_rejected', {
      'ep': ep.toString(),
      'reason': reason,
    });
    final cb = onCapabilityRejected;
    if (cb == null) return null;
    final existing = _capabilityRefresh;
    if (existing != null) return existing;
    final refresh = () async {
      try {
        await cb(why);
      } catch (_) {
        // A failed refresh just leaves the stale routes in place; the next
        // probe/use retries. Diagnostics must never break recording.
      } finally {
        _capabilityRefresh = null;
      }
    }();
    _capabilityRefresh = refresh;
    return refresh;
  }

  AsrEndpoint _currentOf(AsrEndpoint ep) =>
      _endpoints.firstWhere((e) => e.id == ep.id, orElse: () => ep);

  /// Force one manifest refresh for [ep]'s node. [fresh] is the endpoint now
  /// carrying a different token (null when the refresh produced none);
  /// [throttled] means one already ran within the interval, so the credential
  /// just presented is the fresh one.
  Future<({AsrEndpoint? fresh, bool throttled})> _refreshStaleCredential(
      AsrEndpoint ep, String reason,
      {SpeechRefreshReason why = SpeechRefreshReason.node401}) async {
    // Someone (a sibling probe, the scheduler) already refreshed since [ep] was read.
    final cur = _currentOf(ep);
    if (cur.bearerToken != ep.bearerToken) return (fresh: cur, throttled: false);
    final last = _credentialRefreshAt[ep.id];
    if (last != null &&
        DateTime.now().difference(last) < _credentialRefreshInterval) {
      return (fresh: null, throttled: true);
    }
    _credentialRefreshAt[ep.id] = DateTime.now();
    await _handleCapabilityRejected(ep, reason, why)
        ?.timeout(const Duration(seconds: 6), onTimeout: () {});
    final now = _currentOf(ep);
    return (
      fresh: now.bearerToken != ep.bearerToken ? now : null,
      throttled: false,
    );
  }

  /// [ep] (always its current successor), refreshed first only when it must be:
  ///  - expired or inside [_credentialMustRefresh]: block on a refresh (joins
  ///    any fetch already in flight, e.g. the mic tap's prefetch);
  ///  - merely near expiry but still valid: use it now and refresh in the
  ///    background, so the connect never waits on a hub round trip;
  ///  - [proactive] (app resume): block on anything inside [_resumeMargin].
  Future<AsrEndpoint> _withFreshCredential(AsrEndpoint ep,
      {SpeechRefreshReason why = SpeechRefreshReason.scheduled,
      bool proactive = false}) async {
    ep = _currentOf(ep);
    final exp = ep.tokenExpiresAt;
    if (exp == null) return ep;
    final left = exp.difference(DateTime.now().toUtc());
    if (proactive ? left > _resumeMargin : left > _credentialMargin) return ep;
    if (!proactive && left > _credentialMustRefresh) {
      unawaited(_refreshStaleCredential(ep, 'token_near_expiry', why: why));
      return ep;
    }
    return (await _refreshStaleCredential(ep, 'token_near_expiry', why: why)).fresh ??
        _currentOf(ep);
  }

  Future<void> _resumeCredentials() async {
    for (final ep in List.of(_endpoints)) {
      await _withFreshCredential(ep, why: SpeechRefreshReason.resume, proactive: true);
    }
    await _probeAll();
  }

  /// Open and await the socket for [ep], with the node-credential rules above.
  /// Returns the endpoint actually opened; throws the connect error otherwise.
  Future<AsrEndpoint> _openNodeAware(AsrEndpoint ep) async {
    final generation = _streamGeneration;
    Future<AsrEndpoint> open(AsrEndpoint e) async {
      // Cancelled while the credential was fetched: nobody would close this socket.
      if (generation != _streamGeneration) throw StateError('dictation cancelled');
      _currentEndpoint = e;
      // Whoever shows the route names the server this recording moved to.
      _publishRouteSnapshot();
      _wsChannel = _openTransport(e);
      try {
        await _wsChannel!.ready
            .timeout(wsReadyTimeoutFor(e, _picker.rttMs(e.id)));
      } catch (_) {
        final failed = _wsChannel;
        _wsChannel = null;
        unawaited(_closeSocketBounded(null, failed));
        rethrow;
      }
      return e;
    }

    ep = await _withFreshCredential(ep);
    try {
      return await open(ep);
    } catch (e) {
      if (ep.bearerToken == null || !_isAuthRefusal(e)) rethrow;
      final fresh = (await _refreshStaleCredential(ep, 'ws_connect_status')).fresh;
      if (fresh == null) rethrow;
      return open(fresh);
    }
  }

  /// A node refused its token on a health probe: refresh and re-probe once.
  Future<void> _probeAuthRefused(AsrEndpoint ep, int? status) async {
    final reason = 'health_probe_status:$status';
    if (ep.bearerToken == null) {
      _handleCapabilityRejected(ep, reason);
      return;
    }
    final r = await _refreshStaleCredential(ep, reason);
    if (r.throttled) return _recordProbeFailure(ep, 'health_probe_unauthorized');
    final fresh = r.fresh;
    if (fresh == null) {
      _picker.recordAuthFailure(ep.id);
      return;
    }
    final again = await _probeOutcome(fresh);
    if (again.ok) {
      _picker.recordReachable(fresh.id, again.rttMs ?? 0);
    } else {
      _recordProbeFailure(fresh, 'health_probe_unauthorized_after_refresh');
    }
  }

}

/// Test seam for the connect path (`_connectAndHandshakeWithFailover` needs a live session).
@visibleForTesting
Future<AsrEndpoint> debugOpenNodeAwareForTest(AsrService s, AsrEndpoint ep) =>
    s._openNodeAware(ep);
