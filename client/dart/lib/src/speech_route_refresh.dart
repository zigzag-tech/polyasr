/// Refresh a speech manifest BEFORE its capability tokens expire.
///
/// Without this the client learns a token has expired by using an expired one:
/// the probe cycle 401s on every relay endpoint at once, and only then
/// refreshes. That is self-healing and it is not free. Measured on the LA relay,
/// 2026-09-05: 16 `capability_expired` refusals in two hours, in bursts of four
/// — one burst per token lifetime, four relay endpoints each presenting the same
/// dead token, up to 31 minutes past expiry. It also leaves a window between
/// expiry and the next probe in which a real dictation can present a dead token.
///
/// The manifest already says when it goes stale (`expires_at`). The client
/// should not have to discover it by failing.
///
/// This is the PROACTIVE half. The reactive 401 path
/// (`AsrService.onCapabilityRejected`) is unchanged and still the safety net —
/// it has to be, because a backgrounded app's timers do not fire, and a device
/// with a wrong clock will arm at the wrong moment however carefully this
/// computes.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import '../asr_client.dart';

/// How long before `expires_at` to refresh.
///
/// Comfortably longer than the 30 s probe interval, so the refresh lands before
/// the probe that would otherwise have found the token dead. A margin shorter
/// than the probe interval would let a probe slip into the gap, which is the
/// whole failure being fixed.
const Duration kSpeechRouteRefreshMargin = Duration(minutes: 2);

/// How long to wait before refreshing, or null to arm nothing.
///
/// Pure, so every branch is a case a test can state rather than a race a device
/// has to reproduce.
///
/// Null means "arm nothing", and it is the answer for anything unusable: a
/// missing `expires_at`, a non-numeric one, an implausibly distant one. Not
/// arming costs exactly the behaviour we already had, because the reactive path
/// remains — whereas guessing a deadline risks a refresh loop against the hub.
Duration? speechRouteRefreshDelay(
  Map<String, dynamic> manifest,
  DateTime nowUtc, {
  Duration margin = kSpeechRouteRefreshMargin,
}) {
  final raw = manifest['expires_at'];
  if (raw is! num) return null;
  if (raw.isNaN || raw.isInfinite || raw <= 0) return null;
  final expiresAt = DateTime.fromMillisecondsSinceEpoch(
    (raw * 1000).round(),
    isUtc: true,
  );
  final delay = expiresAt.difference(nowUtc) - margin;
  // A nonsense far-future value must not park a timer for a week — and it is
  // far more likely a bad clock or a bad field than a genuinely day-long token.
  if (delay > const Duration(hours: 1)) return null;
  // Already inside the margin (a restored cache, a slow fetch, a skewed clock):
  // refresh soon, but never instantly. An immediate fire on every apply would
  // turn one clock problem into a request loop against the hub.
  const floor = Duration(seconds: 5);
  return delay < floor ? floor : delay;
}

/// Owns the one pending refresh timer for the current manifest.
///
/// One timer, replaced on every apply: only the newest manifest's deadline
/// matters, and two timers would mean two refreshes.
class SpeechRouteRefreshScheduler {
  Timer? _timer;

  /// Arm a refresh for just before [manifest] expires. Cancels any pending one.
  /// Returns the delay armed, or null when nothing was armed — returned rather
  /// than voided so a caller can log or assert what it decided.
  Duration? schedule(
    Map<String, dynamic> manifest,
    void Function() onDue, {
    DateTime? nowUtc,
  }) {
    cancel();
    final delay =
        speechRouteRefreshDelay(manifest, nowUtc ?? DateTime.now().toUtc());
    if (delay == null) return null;
    _timer = Timer(delay, onDue);
    return delay;
  }

  bool get isArmed => _timer?.isActive ?? false;

  void cancel() {
    _timer?.cancel();
    _timer = null;
  }
}

/// One budget for the whole route fetch — connect, response AND body.
///
/// Generous, because nothing waits on it: the fetch runs alongside a microphone
/// that is already recording (`dictation-audio`: the recorder starts before any
/// route refresh is awaited). What it must not do is run forever, which the
/// body read previously could — it had no timeout of any kind.
const Duration kSpeechRoutesBudget = Duration(seconds: 12);

/// GET the speech-route manifest, bounded as an OPERATION.
///
/// The bound is enforced by closing the client, not by `.timeout()` on the
/// future: timing out an await completes the future and leaves the transfer
/// running, which is not a bound on anything. Returns the body, or null when
/// the fetch failed, was refused, or ran out its budget — every one of which
/// means "keep the routes we have".
Future<String?> fetchSpeechRouteManifest({
  required Uri uri,
  required String token,
  Duration budget = kSpeechRoutesBudget,
  void Function(int status)? onStatus,
}) async {
  final client = HttpClient()..connectionTimeout = const Duration(seconds: 4);
  final deadline = Timer(budget, () {
    try {
      client.close(force: true);
    } catch (_) {}
  });
  try {
    final request = await client.getUrl(uri);
    request.headers.set(HttpHeaders.authorizationHeader, 'Bearer $token');
    final response = await request.close();
    final body = await response.transform(utf8.decoder).join();
    if (response.statusCode != 200) {
      onStatus?.call(response.statusCode);
      return null;
    }
    return body;
  } finally {
    deadline.cancel();
    client.close(force: true);
  }
}

/// Build the ASR endpoint list from a speech-route manifest.
///
/// Moved here from `AsrNotifier._asrEndpointsFromSpeechRoutes` unchanged apart
/// from its name: it reads no provider state, and it belongs beside the
/// `parseSpeechRouteManifest` it wraps. (asr_provider.dart is on the rule-12
/// size ratchet, which is what prompted looking at where this actually lives.)
///
/// `benchday-nodes` B.8/B.10: a manifest may carry a verbatim v2 node manifest
/// under [kNodeManifestKey] (see `speech_route_resolver.dart`). When it does,
/// the ASR endpoints are its nodes ONLY, by the hub's `order`: no v1 engine-named
/// route is ever returned beside them, so none can be dialed for dictation.
/// An unusable v2 manifest is reported through [onDegraded] and yields NO
/// endpoints (a named failure the caller surfaces, never a quiet v1 fallback).
/// A manifest with no v2 part at all (a hub with nodes off) is the v1 manifest.
List<AsrEndpoint> asrEndpointsFromSpeechRoutes(
  Map<String, dynamic> json, {
  DateTime? nowUtc,
  void Function(String degradation)? onDegraded,
}) {
  final rawNodes = json[kNodeManifestKey];
  if (rawNodes == null) return _v1AsrEndpoints(json);
  final parsed = parseNodeManifestV2(rawNodes, nowUtc: nowUtc);
  final manifest = parsed.manifest;
  if (manifest == null) {
    onDegraded?.call(parsed.degradation!.name);
    return const [];
  }
  return asrEndpointsFromNodes(manifest, nowUtc: nowUtc);
}

/// Key under which the verbatim v2 manifest rides inside the stored/applied
/// manifest map. v1 parsing ignores it.
const String kNodeManifestKey = 'node_manifest';

List<AsrEndpoint> _v1AsrEndpoints(Map<String, dynamic> json) {
  final entries = parseSpeechRouteManifest(
    json,
    targetsKey: 'asr_targets',
    defaultTargetId: 'asr',
  );
  final endpoints = <AsrEndpoint>[];
  for (final e in entries) {
    final healthUrl = e.url('health_url');
    final wsUrl = e.url('ws_url');
    final batchUrl = e.url('batch_url');
    if (healthUrl == null || wsUrl == null || batchUrl == null) continue;
    endpoints.add(
      AsrEndpoint.urls(
        id: e.key,
        label: e.label, machine: e.machine, nodeName: e.nodeName,
        route: e.route,
        priority: e.priority,
        healthUri: Uri.parse(healthUrl),
        wsUri: Uri.parse(wsUrl),
        batchUri: Uri.parse(batchUrl),
      ),
    );
  }
  // parseSpeechRouteManifest already returns entries sorted by priority.
  return endpoints;
}
