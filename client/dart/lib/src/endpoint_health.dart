part of '../asr_client.dart';

/// Health probing.
///
/// `_probeOne` / `_probeLoad` live here to keep `asr_client.dart` from growing (file-size ratchet).
extension _EndpointHealth on AsrService {
  /// A node route authenticates with its bearer header; every other route is
  /// opened exactly as before.
  AsrTransportChannel _openTransport(AsrEndpoint ep) {
    final bearer = ep.bearerToken;
    return bearer == null
        ? _transportFactory(ep.wsUri)
        : _authedTransportFactory(
            ep.wsUri,
            {HttpHeaders.authorizationHeader: 'Bearer $bearer'},
          );
  }

  Future<HttpHealthProbeOutcome> _probeOutcome(AsrEndpoint ep) {
    // Shared primitive (same as TTS); ASR's tighter 1.5s budget is preserved
    // for direct routes only — see [_relayProbeTimeout].
    // We keep the status code (not just reachable-or-not) so a 401/403 — an
    // expired capability token, NOT an outage — refreshes routes instead of
    // quarantining the endpoint for 5 minutes (the China-cellular dictation
    // lockout: the only route a phone off the tailnet can use is the relay).
    final relay = ep.route == 'regional_relay';
    final healthUri = Uri.parse(ep.healthUrl);
    final connectTimeout =
        relay ? AsrService._relayProbeConnectTimeout : AsrService._probeTimeout;
    final requestTimeout =
        relay ? AsrService._relayProbeTimeout : AsrService._probeTimeout;
    final bearer = ep.bearerToken;
    return bearer == null
        ? httpHealthProbeOutcome(
            healthUri,
            connectTimeout: connectTimeout,
            requestTimeout: requestTimeout,
          )
        : nodeHealthProbeOutcome(
            healthUri,
            bearer,
            connectTimeout: connectTimeout,
            requestTimeout: requestTimeout,
          );
  }

  Future<void> _probeOne(AsrEndpoint ep) async {
    // Timers do not run while suspended, so the stored token may already have
    // lapsed: refresh it (reason `scheduled`) instead of letting the node
    // refuse it with capability_expired and refreshing as `node_401`.
    ep = await _withFreshCredential(ep);
    final outcome = await _probeOutcome(ep);
    if (outcome.ok) {
      // recordReachable also clears any stale (probe-armed) quarantine.
      _picker.recordReachable(ep.id, outcome.rttMs ?? 0);
      unawaited(_probeLoad(ep));
    } else if (outcome.isAuthFailure &&
        (ep.route == 'regional_relay' || ep.bearerToken != null)) {
      await _probeAuthRefused(ep, outcome.statusCode);
    } else {
      _recordProbeFailure(ep, 'health_probe_failed');
    }
  }

  Future<void> _probeLoad(AsrEndpoint ep) async {
    if (ep.route != 'direct' || ep.host.isEmpty) return;
    final doc = await httpJsonProbe(
      Uri.parse('http://${ep.host}:${ep.port}/livestack/capability'),
      connectTimeout: AsrService._probeTimeout,
      requestTimeout: AsrService._probeTimeout,
    );
    final report = parseMeshLoadReport(doc);
    _picker.recordLoad(
      ep.id,
      pressure: report?.pressure,
      inFlight: report?.inFlight,
    );
  }
}
