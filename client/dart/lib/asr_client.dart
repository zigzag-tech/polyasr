// `AsrService` implements all of `VoiceEngine`: forty annotations would say nothing.
// ignore_for_file: annotate_overrides
import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io';

import 'package:mesh_route/mesh_route.dart';
import 'package:mesh_route/http_health_probe.dart';

import 'src/asr_endpoint.dart';
import 'src/audio_spool.dart';
import 'src/batch_diagnosis.dart';
import 'src/batch_failure_note.dart';
import 'src/batch_post.dart';
import 'src/dictation_session.dart';
import 'src/node_manifest.dart';
import 'src/platform_free.dart';
import 'src/ports.dart';
import 'src/recording_file.dart';
import 'src/recovery_policy.dart';
import 'src/speech_onset.dart';
import 'src/voice_engine.dart';
import 'src/wire_protocol.dart';

export 'src/asr_endpoint.dart';
export 'src/audio_spool.dart' show AudioSpool;
export 'src/batch_diagnosis.dart' show BatchRecoveryDiagnosis, InputLevel;
export 'src/batch_failure_note.dart' show redactBatchFailure;
export 'src/dictation_session.dart';
export 'src/node_manifest.dart';
export 'src/speech_route_manifest.dart';
export 'src/ports.dart'
    show
        AsrAuthedTransportFactory,
        AsrTransportChannel,
        AsrTransportFactory,
        MicrophoneBusy,
        RecorderPort;
export 'src/voice_desktop_diagnostics.dart';
export 'src/voice_engine.dart';
export 'src/voice_outcome_reporter.dart';
export 'src/wire_protocol.dart';

part 'src/batch_transcription.dart';
part 'src/capture_watchdog.dart';
part 'src/endpoint_credentials.dart';
part 'src/endpoint_health.dart';
part 'src/endpoint_tiers.dart';
part 'src/owner_callbacks.dart';
part 'src/teardown.dart';
part 'src/harmony_answer.dart';
part 'src/ws_failover.dart';
part 'src/path_backlog.dart';

/// Optional telemetry sink — the host app wires this to its logger so ASR
/// picker/failover decisions are observable without coupling this package
/// to any specific telemetry stack.
typedef AsrTelemetrySink = void Function(
  String level, // 'info' | 'warn' | 'error'
  String source, // e.g. 'asr.picker'
  String msg, // e.g. 'endpoint_chosen'
  Map<String, Object?> ctx,
);

/// Streaming ASR service.
///
/// Opens a WebSocket to the best-reachable ASR server, streams PCM audio
/// from the mic, and receives partial/final transcriptions in real-time.
/// Picks among [endpoints] by last-known RTT and quarantine state. On a
/// mid-session WS drop it swaps to the next-best endpoint and replays the
/// locally-buffered audio so no speech is lost.
class AsrService implements VoiceEngine {
  /// Endpoints a newly-constructed service starts with, before the hub's
  /// `/v1/speech/routes` manifest (or its persisted copy) arrives.
  ///
  /// **Empty, and it has to be.** This held one deployment's private ASR
  /// servers as a hardcoded pair — so every build shipped them, including the
  /// public APK and the web bundle served from the hub to anyone. A library
  /// cannot know whose servers a build should reach; that is the embedder's
  /// fact, and the embedder is the only thing that knows its build profile.
  ///
  /// An empty list is a safe floor, not a broken one: `pickBest()` returns null,
  /// the transport reports `unavailable`, and dictation continues as local
  /// capture finalized through batch recovery — the same path a fully
  /// unreachable mesh already takes. A deployment that HAS ASR servers
  /// advertises them through the hub, which is where routes belong.
  ///
  /// Set once at startup, before any [AsrService] is constructed.
  ///
  /// These are also the endpoints the hub manifest is MERGED with rather than
  /// replaced by — see [updateEndpointsIfChanged]. A locally-known engine is a
  /// fact about this build and this network; a manifest is a fact about a
  /// shared service. Neither is entitled to erase the other.
  static List<AsrEndpoint> fallbackEndpoints = const [];

  static const int _maxFailoverAttempts = 2;
  // Endpoints to try during the initial `start` handshake before falling back
  // to local capture. A silent handshake stall (WS opens but the server never
  // acks `start` within the ack timeout — the first data frame is lost on a
  // degraded cross-border path) used to kill the whole attempt with no
  // failover; we now roll to the next-best route (direct↔relay↔other node).
  // Bounded so a fully-broken mesh still returns quickly.
  static const int _maxHandshakeAttempts = 3;
  static const Duration _probeInterval = Duration(seconds: 30);
  static const Duration _probeTimeout = Duration(milliseconds: 1500);
  // A relay probe is a COLD HTTPS request (fresh client per probe: DNS + TCP +
  // TLS + the relay's own hop to the engine). Measured 2026-09-25 against the
  // CN relay: 0.94-1.43s from a wired host in Canada, so a phone on cellular
  // at ~1s RTT could never pass 1.5s and quarantined every relay route — the
  // only routes it had off the tailnet ("no engine reachable · 8 offline").
  // Same budget as the shared probe's defaults (and TTS). Direct routes keep
  // the tight budget: a LAN/mesh engine is either fast or not there.
  static const Duration _relayProbeConnectTimeout = Duration(seconds: 3);
  static const Duration _relayProbeTimeout = Duration(seconds: 4);
  static const Duration _quarantineDuration = Duration(minutes: 5);
  static const Duration _noPartialFailoverDelay = Duration(seconds: 10);

  /// How long a stopped, healthy-looking streaming session may stay in
  /// `finalizing` before finalization ownership transfers to full-audio batch
  /// recovery.
  ///
  /// This is a RECOVERY deadline, not a commit deadline. It cannot promote a
  /// partial and it cannot end the submission — the durable submit stays
  /// pending either way. That is why it can be generous: the old 12s wait was
  /// short because a widget was holding the user hostage behind it, and
  /// observed server finalization already ran 1.6–10.2s with stopped sessions
  /// queued behind the global model lock.
  static const Duration _coverageRecoveryDeadline = Duration(seconds: 20);

  /// How long the one stop-reissue attempt may take. Short on purpose: a CACHE
  /// REPLAY, not a rendezvous with a decode still running.
  static const Duration _stopReissueDeadline = Duration(seconds: 5);

  /// One budget for the WHOLE of batch recovery — every endpoint attempt, its
  /// upload and its body — where only single requests were bounded before.
  /// Measured worst case without it: a 65.5 s finalize.
  static const Duration _batchRecoveryBudget = Duration(seconds: 45);

  /// Shorter when the stream produced no partial at all by stop time: a healthy
  /// server streams partials, so silence means the streaming path is stalled
  /// and there is nothing to wait for.
  static const Duration _noPartialRecoveryDeadline = Duration(seconds: 5);

  static const int _pcmBytesPerSecond = 16000 * 2;
  static const int _noPartialFailoverMinBytes = _pcmBytesPerSecond * 3;
  static const int _protocolVersion = AsrWireProtocol.protocolVersion;
  /// Audio in flight is bounded by bytes, independent of recorder chunk size.
  /// Measurement and rationale: docs/dictation-loss-and-latency.md.
  static const int _maxUnackedAudioBytes = _pcmBytesPerSecond * 2; // ~2s

  /// Retained as the floor so a device with unusually large buffers still gets
  /// a few frames in flight rather than being pinned to one.
  static const int _minUnackedAudioChunks = 4;

  /// How long stop waits for a transport that is still connecting before
  /// declaring the streaming attempt failed and entering batch recovery. The
  /// audio is already captured and spooled by then, so this only decides which
  /// server path transcribes it.
  static const Duration _stopHandshakeGrace = Duration(seconds: 3);

  static int _sessionSerial = 0;

  final RecorderPort _recorder;
  final AsrTransportFactory _transportFactory;
  final AsrAuthedTransportFactory _authedTransportFactory;

  AsrService({
    required RecorderPort recorder,
    AsrTransportFactory? transportFactory,
    AsrAuthedTransportFactory? authedTransportFactory,
  })  : _recorder = recorder,
        _transportFactory = transportFactory ?? defaultAsrTransportFactory,
        _authedTransportFactory =
            authedTransportFactory ?? defaultAsrAuthedTransportFactory {
    _picker.setCandidates(_endpoints.map(_candidateFor));
  }

  /// The authoritative dictation object for the current tap, or null when idle.
  /// Every axis below is a projection of it.
  bool get managesOwnRoutes => false;
  String? startRefusal;

  DictationSession? _session;
  DictationSession? get session => _session;

  /// Local audio spool — every PCM chunk of the current session is appended to
  /// a bounded per-session file so we can (a) POST the whole recording via HTTP
  /// fallback, and (b) replay it to a different endpoint on failover. Only a
  /// bounded hot tail stays in RAM; older chunks are read back by offset.
  AudioSpool? _spool;
  final RecordingWriter _recording = RecordingWriter();

  /// Completes once the recording's WAV write(s) have settled.
  Future<void> get recordingSettled => _recording.idle;

  /// Where spools live. Overridden in tests; production uses the system temp
  /// dir via [AudioSpool.spoolDir].
  Directory? _spoolRoot;
  int _spoolCeilingBytes = AudioSpool.defaultCeilingBytes;
  int _spoolHotTailBytes = AudioSpool.defaultHotTailBytes;
  bool _sweptSpoolOrphans = false;
  bool _finalizingAtCeiling = false;

  StreamSubscription<Uint8List>? _audioSub;
  Timer? _pcmStallTimer; // src/capture_watchdog.dart
  int _pcmRearms = 0;
  AsrTransportChannel? _wsChannel;
  final _HarmonyTrack _harmony = _HarmonyTrack(); // src/harmony_answer.dart
  StreamSubscription? _wsSub;

  bool _isRecording = false;
  bool get isRecording => _isRecording;

  String _lastPartialText = '';
  bool _gotFinal = false;
  bool _awaitingFinal = false;
  /// One reissue per dictation. See [_reissueStopThenRecover].
  bool _stopReissueAttempted = false;

  /// What the one stop reissue did, for `asr_outcomes`: null when it was never
  /// needed (the healthy majority), then `answered` when the cache replayed the
  /// final, or why it did not. Without this, "the cheap attempt fired and
  /// worked" is inferred from a finalize_ms histogram rather than counted.
  String? _stopReissueOutcome;
  String? get stopReissueOutcome => _stopReissueOutcome;

  /// The opaque request id the relay handed us for this dictation (an `error`
  /// frame's `requestId`, or a refused batch's `request_id`). It names the
  /// stream in the router's operator log, so `asr_outcomes.request_id` is the
  /// join key that lets the hub attach the server-side refusal cause. Carries
  /// no backend identity; null on a healthy session (the relay says nothing).
  String? _requestId;
  String? get requestId => _requestId;
  void _noteRequestId(Object? id) {
    if (id is String && id.isNotEmpty) _requestId = id;
  }
  /// When the current batch recovery must be over, whatever it has managed.
  DateTime? _batchDeadline;
  int _streamGeneration = 0;
  Timer? _recoveryDeadlineTimer;
  String? _protocolSessionId;
  String? _protocolStopId;
  int _nextAudioSeqToSend = 0;
  int _ackedAudioSeq = -1;
  // Serializes spool-backed replay sends; see [_pumpPendingAudio].
  bool _coldPumpInFlight = false;
  bool _coldPumpAgain = false;
  bool _protocolReady = false;
  Completer<int>? _protocolStartAck;
  DateTime? _lastBackpressureTelemetryAt;
  Timer? _noPartialFailoverTimer;

  /// When live audio first flowed this session, and whether we've already fed
  /// the mic→first-partial latency into the picker EWMA. Recorded once per
  /// session and only pre-failover (replayed audio would pollute the metric).
  DateTime? _firstPcmAt;
  bool _recordedFirstPartialLatency = false;

  /// Boundary latencies for the DURABLE outcome record.
  ///
  /// The durable record previously stamped only tap→outcome, which conflates
  /// speaking time with finalization, and it discarded the finalization source
  /// entirely — so "how often does batch recovery fire?" and "how long is the
  /// flush wait?" were both unanswerable from anything but a phone-local log.
  /// These three fields are what a latency regression can actually be argued
  /// from.
  DateTime? _stopRequestedAt;
  int? _firstPartialMs;
  int? _finalizeMs;
  String? _finalSource;
  DateTime? _transportReadyAt;
  final SpeechOnsetDetector _onset = SpeechOnsetDetector();
  final InputLevel _level = InputLevel();
  bool _batchAttemptFailed = false;
  final BatchFailureNote _batchFailure = BatchFailureNote();
  /// Set only when batch recovery ended without covered text (asr_outcomes).
  BatchRecoveryDiagnosis? batchDiagnosis;

  /// Peak and RMS of this capture's PCM16 samples (0..32767), including audio that
  /// did not end in batch recovery. 0 before any chunk arrives.
  int get inputPeak => _level.peak;
  int get inputRms => _level.rms;

  /// Bytes per PCM chunk as this device's recorder actually delivers them —
  /// unknown until audio flows, because `RecordConfig` requests no buffer size.
  /// Drives [_unackedChunkBudget] and is reported so the device's regime is a
  /// fact rather than an assumption.
  int? _observedChunkBytes;

  /// Median-ish chunk size seen this session, in bytes.
  int? get observedChunkBytes => _observedChunkBytes;

  /// First PCM → first chunk containing speech, ms. The user's own pause before
  /// talking, which [firstPartialMs] would otherwise report as system latency.
  /// Subtract it to get latency measured from speech onset — the only version
  /// of the number that reflects what the user waits for.
  int? get speechOnsetMs {
    final pcm = _firstPcmAt;
    final onset = _onset.at;
    if (pcm == null || onset == null) return null;
    final ms = onset.difference(pcm).inMilliseconds;
    return ms < 0 ? 0 : ms;
  }

  /// First PCM → first partial, ms. Isolates the capture-first cost: speech
  /// captured before the handshake cannot be recognized until transport is up.
  int? get firstPartialMs => _firstPartialMs;

  /// First PCM → transport ready (the `started`/`resumed` ack), ms. SPLITS
  /// [firstPartialMs] into the two halves it conflates: the wait for the socket
  /// and handshake to come up (client/route), versus the server warming its
  /// decoder and producing the first transcript (`firstPartialMs` minus this).
  /// Without the split, "first partial is slow" cannot say WHICH lever to pull.
  /// 0 when transport was already up before the first audio (audio waited on
  /// nothing); null when no partial arrived.
  int? get transportReadyMs {
    final pcm = _firstPcmAt;
    final ready = _transportReadyAt;
    if (pcm == null || ready == null) return null;
    final ms = ready.difference(pcm).inMilliseconds;
    return ms < 0 ? 0 : ms;
  }

  /// Stop → accepted covered final, ms. The flush wait the user actually feels,
  /// with speaking time excluded.
  int? get finalizeMs => _finalizeMs;

  /// Which source produced the accepted final: `streaming` or `batch`.
  String? get finalSource => _finalSource;

  /// Failover attempts consumed in the current streaming session.
  int _failoverCount = 0;

  /// Endpoints and their rolling health. Defaults can be overridden; the
  /// back-compat `serverHost`/`serverPort` setters also rewrite this list.
  ///
  /// Selection (health, quarantine, RTT ranking, failover) is delegated to the
  /// shared [MeshRoutePicker]; this class only adapts `AsrEndpoint`↔candidate
  /// and keeps the ASR-specific telemetry. `exploreEvery: 0` because ASR commits
  /// to one endpoint per recording session — periodic runner-up exploration
  /// would route a session to the slower node. See `docs/mesh-route.md`.
  List<AsrEndpoint> _endpoints = List.of(AsrService.fallbackEndpoints);

  /// Engines this build or user knows about locally — the mesh floor of a
  /// developer build, or an engine the user configured.
  ///
  /// Held separately because a manifest arrival used to REPLACE the endpoint
  /// list wholesale, which made the hub the only thing that could name a
  /// reachable engine. That is why the hub was handing out our private mesh
  /// addresses at all: without it, a client on the mesh lost its direct path.
  /// Keeping the local list means the hub never has to name a private address
  /// to anyone.
  List<AsrEndpoint> _localEndpoints = List.of(AsrService.fallbackEndpoints);
  // `exploreEvery: 0` means this picker never re-challenges its leader on a
  // schedule, so with two healthy equal-latency engines the second one receives
  // NOTHING — measured 200/0 in
  // packages/mesh_route/test/load_distribution_test.dart. That is why the two
  // knobs below are on here specifically:
  //
  //   loadAware       — the only signal that can move traffic when there is no
  //                     exploration. Breaks near-ties on the engine's own
  //                     reported pressure, fed by _probeLoad below.
  //   remeasureAfter  — without exploration nothing ever refreshes a demoted
  //                     candidate's score, so one burst exiled a healthy idle
  //                     engine until the 15-minute EWMA half-life expired.
  //
  // Both are opt-in at the picker; the daemon transport plane keeps the old
  // latency-only behavior. See openspec/changes/a-fast-engine-is-not-an-idle-one.
  final MeshRoutePicker _picker = MeshRoutePicker(
    quarantine: _quarantineDuration,
    exploreEvery: 0,
    loadAware: true,
  );
  AsrEndpoint? _currentEndpoint;
  Timer? _probeTimer;

  static MeshRouteCandidate _candidateFor(AsrEndpoint ep) => MeshRouteCandidate(
        key: ep.id,
        kind: ep.route == 'regional_relay'
            ? MeshRouteKind.regionalRelay
            : MeshRouteKind.direct,
        priority: ep.priority,
        probeUri: Uri.parse(ep.healthUrl),
        payload: ep,
      );

  AsrTelemetrySink? onTelemetry;

  /// Invoked when a `regional_relay` endpoint rejects the embedded capability
  /// token (HTTP 401/403) — i.e. the token expired between route fetch and use.
  /// The host should force-refresh `/v1/speech/routes` to mint a fresh token.
  /// Fire-and-forget; the service dedupes concurrent 401s into one refresh and
  /// exposes the in-flight future via [_capabilityRefresh] so the batch path can
  /// await it and retry. The picker is deliberately NOT quarantined for an auth
  /// failure (see [MeshRoutePicker.recordAuthFailure]).
  Future<void> Function(SpeechRefreshReason why)? onCapabilityRejected;

  /// The single in-flight capability refresh, or null. Guards against a storm of
  /// 401s (multiple endpoints × probe/batch) kicking off redundant refreshes.
  Future<void>? _capabilityRefresh;

  /// Last forced credential refresh per node (`src/endpoint_credentials.dart`).
  final _credentialRefreshAt = <String, DateTime>{};

  void _telemetry(
    String level,
    String source,
    String msg, [
    Map<String, Object?> ctx = const {},
  ]) {
    try {
      onTelemetry?.call(level, source, msg, ctx);
    } catch (_) {
      // Diagnostics must never affect recording.
    }
  }

  @visibleForTesting
  Duration get debugNoPartialFailoverDelay => _noPartialFailoverDelay;

  /// Point spools at a scratch dir and shrink the bounds so tests can drive
  /// the ceiling and hot-tail eviction without writing megabytes.
  @visibleForTesting
  void debugConfigureSpoolForTest({
    Directory? root,
    int? ceilingBytes,
    int? hotTailBytes,
  }) {
    _spoolRoot = root;
    if (ceilingBytes != null) _spoolCeilingBytes = ceilingBytes;
    if (hotTailBytes != null) _spoolHotTailBytes = hotTailBytes;
  }

  @visibleForTesting
  AudioSpool? get debugSpool => _spool;
  String? get spoolPath => _spool?.file.path;

  @visibleForTesting
  Future<void> debugOpenSpoolForTest(String sessionId) => _openSpool(sessionId);

  @visibleForTesting
  int? debugAppendChunkForTest(Uint8List chunk) => _appendLocalAudioChunk(chunk);

  @visibleForTesting
  Future<void> debugDisposeSpoolForTest() => _disposeSpool();

  @visibleForTesting
  void debugSetRecordingForTest(bool value) {
    _isRecording = value;
  }

  @visibleForTesting
  Future<void> debugCleanupForTest({bool notifyDone = false}) {
    return _cleanup(notifyDone: notifyDone);
  }

  @visibleForTesting
  void debugSetCurrentEndpointForTest(AsrEndpoint? endpoint) {
    _currentEndpoint = endpoint;
  }

  @visibleForTesting
  Future<void> debugProbeAllForTest() => _probeAll();

  @visibleForTesting
  bool debugIsQuarantined(String id) => _picker.isQuarantined(id);

  AsrEngineState get engineState => _harmony.state;
  set onEngineState(void Function(AsrEngineState state)? listener) => _harmony.listener = listener;

  /// A node token is expired or inside the refresh margin (dictation prefetch).
  bool get credentialsNeedRefresh => _endpoints.any(_tokenLapsing);

  List<AsrEndpoint> get endpoints => List.unmodifiable(_endpoints);
  AsrEndpoint? get currentEndpoint => _currentEndpoint;

  /// The live routing read model: which endpoint would serve right now, the
  /// ranked order, and the evidence behind each position (state, score, RTT,
  /// learned latency, quarantine deadlines). Each observation's `payload` is the
  /// [AsrEndpoint], so a UI can label a node without re-parsing its key.
  ///
  /// Pull whenever you like — this is observation only and cannot perturb
  /// selection. For push, set [onRouteSnapshot].
  MeshRouteSnapshot get routeSnapshot => _picker.snapshot();

  /// Fired whenever routing state changes — a probe cycle, a failure, a
  /// recovery, a task-latency sample, or a route-manifest refresh. This is what
  /// drives a live topology indicator; without it a UI has to poll.
  ///
  /// Never throws into the caller: like [onTelemetry], a broken observer must
  /// not affect recording.
  void Function(MeshRouteSnapshot snapshot)? onRouteSnapshot;

  void _publishRouteSnapshot() {
    final cb = onRouteSnapshot;
    if (cb == null) return;
    try {
      cb(_picker.snapshot());
    } catch (_) {
      // Diagnostics must never affect recording.
    }
  }

  set endpoints(List<AsrEndpoint> value) {
    _endpoints = List.of(value);
    // setCandidates preserves stats for endpoints whose id persists and drops
    // departed ones, so a route refresh doesn't reset health for live nodes.
    _picker.setCandidates(_endpoints.map(_candidateFor));
    _publishRouteSnapshot();
  }

  /// Replace the locally-known engines (build profile or user setting).
  set localEndpoints(List<AsrEndpoint> value) {
    _localEndpoints = List.of(value);
    final merged = _mergeWithLocal(_endpoints);
    if (!const ListEquality<AsrEndpoint>().equals(merged, _endpoints)) endpoints = merged;
  }

  /// Local engines first, then everything the manifest offered, deduped.
  ///
  /// Local first is not a preference — the picker ranks by measured latency and
  /// treats priority as a tie-break — it just keeps a reachable local engine
  /// from sitting behind a relay in the bootstrap order before any measurement
  /// exists.
  List<AsrEndpoint> _mergeWithLocal(List<AsrEndpoint> fromManifest) {
    final out = <AsrEndpoint>[];
    final seenIds = <String>{};
    final seenWs = <String>{};
    for (final ep in [..._localEndpoints, ...fromManifest]) {
      if (!seenIds.add(ep.id)) continue;
      if (!seenWs.add(ep.wsUri.toString())) continue;
      out.add(ep);
    }
    return out;
  }

  void updateEndpointsIfChanged(List<AsrEndpoint> value) {
    // An empty manifest says nothing about the engines this client already
    // knows; it must not wipe them.
    if (value.isEmpty) return;
    final next = _mergeWithLocal(value);
    if (const ListEquality<AsrEndpoint>().equals(next, _endpoints)) return;
    endpoints = next;
    _telemetry('info', 'asr.picker', 'routes_updated', {
      'endpoints': next
          .map(
            (e) => {
              'id': e.id,
              'label': e.label,
              'route': e.route,
              'priority': e.priority,
            },
          )
          .toList(),
    });
    unawaited(_probeAll());
  }

  /// Network changed: re-challenge routes quarantined on the old network (mesh
  /// before the VPN came up) and re-probe. [privateHostsRoutable] false
  /// (cellular alone) ranks private addresses last ([orderForReachability]).
  void onNetworkChanged({bool privateHostsRoutable = true}) {
    _privateHostsRoutable = privateHostsRoutable;
    _picker.resetQuarantines();
    _telemetry('info', 'asr.picker', 'network_changed_reset', {
      'endpoints': _endpoints.map((e) => e.id).toList(),
    });
    unawaited(_probeAll());
  }

  /// App back in the foreground: node tokens may have lapsed while suspended.
  void onAppResumed() => unawaited(_resumeCredentials());

  /// Back-compat accessor — returns the first endpoint's host.
  String get serverHost => _endpoints.isEmpty ? '' : _endpoints.first.host;
  set serverHost(String host) {
    final port = _endpoints.isEmpty ? 8765 : _endpoints.first.port;
    endpoints = [AsrEndpoint(host, port)];
  }

  int get serverPort => _endpoints.isEmpty ? 8765 : _endpoints.first.port;
  set serverPort(int port) {
    // No host yet means there is nothing to re-port. Naming a deployment's
    // machine here was the same leak as the defaults above, and it also
    // invented a route the caller never asked for.
    if (_endpoints.isEmpty) return;
    endpoints = [AsrEndpoint(_endpoints.first.host, port)];
  }

  /// Start periodic `/health` probing so [pickBest] has fresh data even
  /// when the app isn't actively recording. Idempotent. Probe results feed the
  /// shared picker, which sorts by non-quarantined + lowest RTT.
  void startProbing() {
    _probeTimer?.cancel();
    _probeTimer = Timer.periodic(_probeInterval, (_) => _probeAll());
    // Kick off the first cycle immediately so pickBest has data on the
    // user's very first mic tap, not 30s later.
    unawaited(_probeAll());
  }

  void stopProbing() {
    _probeTimer?.cancel();
    _probeTimer = null;
  }

  /// Health probing does real HTTP. Tests drive endpoint selection directly, so
  /// they turn it off rather than racing a 1.5s probe against the assertions.
  bool _probingDisabled = false;

  @visibleForTesting
  void debugDisableProbingForTest() => _probingDisabled = true;

  Future<void> _probeAll() async {
    if (_probingDisabled) return;
    final probed = _probeSet();
    await Future.wait(probed.map(_probeOne).toList());
    onTelemetry?.call('info', 'asr.picker', 'probe_cycle', {
      'endpoints': probed.map((e) {
        return {
          'ep': e.toString(),
          'rtt_ms': _picker.rttMs(e.id),
          'quarantined': _picker.isQuarantined(e.id),
        };
      }).toList(),
    });
    _publishRouteSnapshot();
  }

  /// A probe/connect miss. Two in a row quarantine the endpoint (handled by the
  /// picker); we only emit the `quarantined` telemetry on the transition.
  void _recordProbeFailure(AsrEndpoint ep, String reason) {
    final wasQuarantined = _picker.isQuarantined(ep.id);
    _picker.recordUnreachable(ep.id, reason: reason);
    if (!wasQuarantined && _picker.isQuarantined(ep.id)) {
      onTelemetry?.call('warn', 'asr.picker', 'quarantined', {
        'ep': ep.toString(),
        'reason': reason,
        'decay_s': _quarantineDuration.inSeconds,
      });
    }
    _publishRouteSnapshot();
  }

  void _recordEndpointSuccess(AsrEndpoint ep) {
    _picker.recordSuccess(ep.id);
    _publishRouteSnapshot();
  }

  /// A mid-use failure (stream drop, final timeout, batch error) — a stronger
  /// signal than a probe miss, so it quarantines immediately.
  void _recordAsrPathFailure(AsrEndpoint ep, String reason) {
    _picker.recordPathFailure(ep.id, reason: reason);
    onTelemetry?.call('warn', 'asr.picker', 'quarantined', {
      'ep': ep.toString(),
      'reason': reason,
      'decay_s': _quarantineDuration.inSeconds,
      'signal': 'asr_path',
    });
    _publishRouteSnapshot();
  }

  /// Best-first per the picker, unroutable private last; [exclude] fails over.
  List<AsrEndpoint> _ranked({AsrEndpoint? exclude}) {
    final ex = exclude == null ? const <String>{} : {exclude.id};
    return orderForReachability(
      _tiered(_picker.ranked(exclude: ex)).map((c) => c.payload as AsrEndpoint).toList(),
      privateHostsRoutable: _privateHostsRoutable,
    );
  }
  bool _privateHostsRoutable = true;

  AsrEndpoint? pickBest({AsrEndpoint? exclude}) {
    if (!_privateHostsRoutable) {
      return _ranked(exclude: exclude).firstOrNull;
    }
    final ex = exclude == null ? const <String>{} : {exclude.id};
    return _tieredPick(_picker.pickBest(exclude: ex), ex);
  }

  /// Called with partial transcription text as the user speaks.
  void Function(String text)? onPartial;

  /// Called with a delta update and the full text when the server supports
  /// incremental partials. [delta] is null when the model self-corrected
  /// earlier text; the client should replace its accumulated text with
  /// [fullText]. When [delta] is non-null the client should append it.
  void Function(String? delta, String fullText)? onPartialDelta;

  /// Called after each captured PCM chunk is accepted into the local ASR
  /// buffer. This is observational metadata for UI/journal state; it must not
  /// participate in audio delivery or recognition decisions.
  void Function(int chunkBytes, int totalBytes, int chunkCount, int audioMs)?
      onAudioChunk;

  /// Called with the number of bytes actually transmitted to the ASR server on
  /// the wire — each streamed PCM audio frame and each WAV batch POST attempt.
  /// Wired by the app to data-usage accounting so dictation traffic (incl.
  /// retried batch uploads) is attributable rather than unattributed.
  void Function(int txBytes)? onBytesTransmitted;

  /// Called on the FIRST PCM chunk. This — not connectivity, not a UI flag —
  /// is when the product may claim it is capturing speech.
  void Function()? onCaptureReady;

  /// The mic stopped delivering audio mid-dictation and could not be re-opened.
  void Function()? onCaptureStalled;

  /// Called exactly once per dictation with a transcript that PROVED it covers
  /// the stopped capture frontier. Everything routes through the single
  /// arbitration gate ([DictationSession.offerFinal]), so streaming results,
  /// batch recovery results and stragglers cannot each deliver.
  void Function(String text)? onFinal;

  /// Called when no covered final could be produced. The utterance is still
  /// spooled and the submit stays recoverable; the host must NOT substitute the
  /// last partial. [reason] is content-free.
  void Function(String reason)? onBlocked;

  /// Called when the streaming session ends.
  void Function()? onDone;

  /// Optional context text (e.g. distilled terminal vocabulary) sent to the
  /// ASR server to bias recognition toward on-screen terms.
  String? _context;

  /// [_context] is still being asked for. The microphone does not wait for it; the first
  /// message to the speech server, which carries it, does.
  Future<void>? _contextSoon;

  /// Optional path to save the recorded audio as a WAV file.
  String? _savePath;

  /// The last recording's spool and microphone closing ([_cleanup]).
  Future<void>? _closingCapture;

  /// Start dictation, CAPTURE FIRST.
  ///
  /// Ordering is the whole fix. The shipped version awaited a speech-route
  /// refresh, endpoint selection, a WebSocket connect and the server's `started`
  /// ack, and only then opened the microphone — so every word spoken during the
  /// amber interval was never recorded by anything. (An earlier fix turned that
  /// interval red, which changed perception and not one byte of audio.)
  ///
  /// Now: permission → bounded spool → recorder. Route refresh, connection and
  /// the handshake all run CONCURRENTLY, and the already-captured prefix is
  /// replayed out of the spool from the sequence the server acknowledges.
  ///
  /// Returns true when CAPTURE started — not when the network did. A session
  /// that never connects keeps recording locally and finalizes through batch
  /// recovery; discarding an utterance because a socket failed is exactly the loss this removes.
  ///
  /// [context] is free-form text passed to the model as a soft hint. [contextSoon] is the
  /// same, not known yet: it must complete quickly and without an error, with null for none.
  /// [savePath] is an optional local file path where the captured audio
  /// will be written as a WAV after streaming ends.
  Future<bool> startStreaming({String? context, Future<String?>? contextSoon, String? savePath}) async {
    startRefusal = null;
    _telemetry('info', 'asr.capture', 'stream_start_requested', {
      'platform': Platform.operatingSystem,
      'already_recording': _isRecording,
      'has_context': context != null && context.isNotEmpty,
      'save_path': savePath == null ? null : _tail(savePath),
    });
    if (!_recorder.isSupported) {
      _telemetry('warn', 'asr.capture', 'stream_start_rejected', {'reason': 'unsupported_platform'});
      return false;
    }
    if (_isRecording) {
      _telemetry('warn', 'asr.capture', 'stream_start_rejected', {
        'reason': 'already_recording',
      });
      return false;
    }

    final hasPermission = await _recorder.hasPermission();
    _telemetry('info', 'asr.capture', 'mic_permission_checked', {
      'granted': hasPermission,
    });
    if (!hasPermission) {
      _telemetry('warn', 'asr.capture', 'stream_start_rejected', {
        'reason': 'mic_permission_denied',
      });
      return false;
    }

    await _leaveLastRecording();
    // Session-scoped state must exist before anything else touches it.
    _context = context;
    _savePath = savePath;
    _lastPartialText = '';
    _gotFinal = false;
    _firstPcmAt = null;
    _recordedFirstPartialLatency = false;
    _stopRequestedAt = null;
    _firstPartialMs = null;
    _finalizeMs = null;
    _finalSource = null;
    _transportReadyAt = null;
    _onset.reset();
    _level.reset();
    _batchAttemptFailed = false;
    _batchFailure.reset();
    batchDiagnosis = null;
    _observedChunkBytes = null;
    _awaitingFinal = false;
    // Per-DICTATION, not per-service: without these resets only the first
    // dictation after launch would get the cheap stop reissue, and a stale
    // budget from a previous recovery would cut the next one short.
    _stopReissueAttempted = false;
    _stopReissueOutcome = null;
    _requestId = null;
    _batchDeadline = null;
    _streamGeneration++;
    _recoveryDeadlineTimer?.cancel();
    _recoveryDeadlineTimer = null;
    _failoverCount = 0;
    _resetHarmonyForDictation();
    _startProtocolSession();
    final session = DictationSession(
      dictationId: _protocolSessionId!,
      sessionId: _protocolSessionId!,
    );
    _session = session;
    _contextSoon = contextSoon?.then((c) {
      if (identical(_session, session)) _context = c;
    });
    final tappedAt = DateTime.now();
    await _openSpool(_protocolSessionId!);

    // ---- capture, before any network work ---------------------------------
    final Stream<Uint8List> audioStream;
    try {
      audioStream = await _recorder.startStream();
    } catch (e) {
      _telemetry('error', 'asr.capture', 'mic_stream_start_failed', {
        'error': e.toString(),
      });
      startRefusal = e is MicrophoneBusy ? '$e' : null;
      session.markCaptureFailed();
      await _cleanup(notifyDone: false);
      return false;
    }

    var loggedFirstChunk = false;
    _pcmRearms = 0;
    _subscribeCapture(audioStream, session, (data) {
      if (!loggedFirstChunk) {
        loggedFirstChunk = true;
        _firstPcmAt = DateTime.now();
        session.markCapturing();
        _telemetry('info', 'asr.capture', 'first_pcm_chunk', {
          'bytes': data.length,
          'mode': 'streaming',
          // Capture readiness is defined by THIS event, not by connectivity —
          // hence the tap→first-PCM measurement independent of the route.
          'tap_to_first_pcm_ms':
              DateTime.now().difference(tappedAt).inMilliseconds,
          'transport': session.transport.name,
          'ep': _currentEndpoint?.toString(),
        });
        developer.log(
          'mic: first PCM chunk (${data.length} bytes)',
          name: 'AsrService',
        );
        onCaptureReady?.call();
      }
      // Local spool first, ALWAYS. Sending is a projection of what the spool
      // durably accepted, never the other way round: only an accepted chunk
      // gets a sequence number, so the frontier can never claim audio we do
      // not own.
      _onset.note(data);
      // Learn this device's frame size from the frames themselves. A running
      // mean is enough: the budget only needs the right order of magnitude, and
      // a wrong guess costs throughput, never audio.
      final observed = _observedChunkBytes;
      _observedChunkBytes =
          observed == null ? data.length : (observed * 3 + data.length) ~/ 4;
      final seq = _appendLocalAudioChunk(data);
      if (seq == null) {
        session.noteChunkRejected();
      } else {
        session.noteChunkAccepted();
      }
      if (_spoolAtCeiling) {
        _finalizeAtCeiling(stopStreaming);
        return;
      }
      _scheduleNoPartialFailoverWatchdog();
      onAudioChunk?.call(
        data.length,
        _bufferedBytes,
        _capturedChunkCount,
        _bufferedAudioDurationMs,
      );
      _pumpPendingAudio();
      _maybeLeaveBackloggedPath(session);
    });

    _isRecording = true;
    _telemetry('info', 'asr.capture', 'capture_started', {
      'session_id': session.sessionId,
    });

    // ---- transport, concurrently ------------------------------------------
    // Deliberately NOT awaited: route refresh, endpoint selection, connect and
    // the handshake all happen while the microphone is already recording. When
    // the server acks, the sequenced pump replays the captured prefix from the
    // spool.
    unawaited(_establishTransport(session));
    return true;
  }

  /// Bring transport up for an already-capturing session. Failure here is not
  /// failure of the dictation: capture continues, and stop finalizes through
  /// batch recovery with the audio we already have.
  Future<void> _establishTransport(DictationSession session) async {
    session.transport = TransportState.connecting;

    // Fresh probe cycle so we pick on *current* RTT, not a 30s-stale reading.
    unawaited(_probeAll());

    final ep = pickBest();
    if (ep == null) {
      _telemetry('error', 'asr.picker', 'no_endpoints');
      session.transport = TransportState.unavailable;
      return;
    }
    _telemetry('info', 'asr.picker', 'chosen', {
      'ep': ep.toString(),
      'rtt_ms': _picker.rttMs(ep.id),
      'scores': _routeScores(), // what the choice was ranked by
    });

    // Connect + complete the `start` handshake, rolling to the next-best
    // endpoint if the socket opens but the server never acks (a silent stall on
    // a degraded path).
    final connected = await _connectAndHandshakeWithFailover(ep);
    if (!identical(_session, session)) {
      // Another tap superseded this one while we were connecting.
      return;
    }
    if (!connected) {
      _telemetry('warn', 'asr.protocol', 'start_failed_capture_continues', {
        'ep': _currentEndpoint?.toString(),
        'session_id': session.sessionId,
        'stop_requested': session.stopRequested,
        'captured_chunks': session.capturedSeq,
      });
      session.transport = TransportState.unavailable;
      // Stop may already be waiting on this handshake; let it fall through to
      // recovery immediately rather than burning the grace window.
      if (session.stopRequested) _enterBatchRecovery('handshake_failed');
      return;
    }

    if (session.transport == TransportState.connecting) {
      session.transport = TransportState.streaming;
    }
    // STICKY STOP. If the user flushed while this handshake was in flight, the
    // late completion may finish the SAME session's finalization but must never
    // reopen the recorder or start a second live attempt. The recorder is not
    // touched here; `_maybeSendStop` reissues the already-minted stop id.
    if (session.stopRequested) {
      _telemetry('info', 'asr.protocol', 'handshake_after_stop', {
        'session_id': session.sessionId,
        'stop_id': session.stopId,
        'final_captured_seq': session.finalCapturedSeq,
      });
      await _drainPendingAudioBeforeStop(const Duration(seconds: 4));
      _maybeSendStop(session);
    }
  }

  Future<bool> canRecord() async {
    if (!_recorder.isSupported) {
      _telemetry('warn', 'asr.capture', 'can_record_checked', {
        'granted': false,
        'reason': 'unsupported_platform',
      });
      return false;
    }
    final granted = await _recorder.hasPermission();
    _telemetry('info', 'asr.capture', 'can_record_checked', {
      'granted': granted,
    });
    return granted;
  }

  /// Start local-only capture without an ASR WebSocket. Use this when the mic
  /// is available but no ASR endpoint can be reached; the resulting WAV can be
  /// transcribed later with [transcribeFile].
  Future<bool> startLocalCapture({String? savePath}) async {
    startRefusal = null;
    _telemetry('info', 'asr.capture', 'local_start_requested', {
      'platform': Platform.operatingSystem,
      'already_recording': _isRecording,
      'save_path': savePath == null ? null : _tail(savePath),
    });
    if (!_recorder.isSupported) {
      _telemetry('warn', 'asr.capture', 'local_start_rejected', {
        'reason': 'unsupported_platform',
      });
      return false;
    }
    if (_isRecording) {
      _telemetry('warn', 'asr.capture', 'local_start_rejected', {
        'reason': 'already_recording',
      });
      return false;
    }

    final hasPermission = await _recorder.hasPermission();
    _telemetry('info', 'asr.capture', 'local_mic_permission_checked', {
      'granted': hasPermission,
    });
    if (!hasPermission) {
      _telemetry('warn', 'asr.capture', 'local_start_rejected', {
        'reason': 'mic_permission_denied',
      });
      return false;
    }

    await _leaveLastRecording();
    _savePath = savePath;
    _lastPartialText = '';
    _gotFinal = false;
    _failoverCount = 0;
    _currentEndpoint = null;
    _context = null;
    _contextSoon = null;
    await _openSpool(
      'local-${DateTime.now().microsecondsSinceEpoch}-${_sessionSerial++}',
    );

    final Stream<Uint8List> audioStream;
    try {
      audioStream = await _recorder.startStream();
    } catch (e) {
      _telemetry('error', 'asr.capture', 'local_mic_stream_start_failed', {
        'error': e.toString(),
      });
      startRefusal = e is MicrophoneBusy ? '$e' : null;
      return false;
    }

    var loggedFirstChunk = false;
    _audioSub = audioStream.listen((data) {
      if (!loggedFirstChunk) {
        loggedFirstChunk = true;
        _telemetry('info', 'asr.capture', 'first_pcm_chunk', {
          'bytes': data.length,
          'mode': 'local',
        });
        developer.log(
          'local mic: first PCM chunk (${data.length} bytes)',
          name: 'AsrService',
        );
      }
      _appendLocalAudioChunk(data);
      if (_spoolAtCeiling) {
        _finalizeAtCeiling(stopLocalCapture);
        return;
      }
      onAudioChunk?.call(
        data.length,
        _bufferedBytes,
        _capturedChunkCount,
        _bufferedAudioDurationMs,
      );
    });

    _isRecording = true;
    _telemetry('info', 'asr.capture', 'local_started');
    return true;
  }

  /// Stop local-only capture, persist the WAV, and return its path.
  Future<String?> stopLocalCapture() async {
    final savedPath = _savePath;
    if (!_isRecording) return savedPath;
    _isRecording = false;
    _telemetry('info', 'asr.capture', 'local_stop_requested', {
      'chunks': _capturedChunkCount,
      'bytes': _bufferedBytes,
      'save_path': savedPath == null ? null : _tail(savedPath),
    });

    final drained = Completer<void>();
    _audioSub?.onDone(() {
      if (!drained.isCompleted) drained.complete();
    });
    try {
      await _recorder.stop();
    } catch (_) {}
    await drained.future
        .timeout(const Duration(milliseconds: 600), onTimeout: () {});
    await _audioSub?.cancel();
    _audioSub = null;

    await _saveAudio();
    _telemetry('info', 'asr.capture', 'local_stopped', {
      'saved_path': savedPath == null ? null : _tail(savedPath),
    });
    await _disposeSpool();
    _savePath = null;
    _lastPartialText = '';
    _gotFinal = false;
    return savedPath;
  }

  /// Stop capture and begin finalization.
  ///
  /// Valid from ANY point in the session — arming, capturing, connecting,
  /// streaming, recovering. Stop intent is sticky from here on: a route lookup
  /// or handshake that completes afterwards may continue THIS finalization but
  /// can never reopen the recorder.
  ///
  /// Notably, this method no longer decides anything about text. It freezes the
  /// capture frontier and hands finalization to the coverage gate; whether the
  /// transcript is ever delivered is the journal's business, on a deadline that
  /// cannot commit a guess.
  Future<void> stopStreaming() async {
    final session = _session;
    if (session == null) return;
    if (session.stopRequested && !_isRecording) return;

    final stopId = session.requestStop(
      mintStopId: () =>
          '${session.sessionId}-stop-${DateTime.now().microsecondsSinceEpoch}',
    );
    _protocolStopId = stopId;
    _isRecording = false;
    _cancelNoPartialFailoverWatchdog();
    _pcmStallTimer?.cancel();
    final stopRequestedAt = DateTime.now();
    _stopRequestedAt = stopRequestedAt;
    _telemetry('info', 'asr.capture', 'stream_stop_requested', {
      'chunks': _capturedChunkCount,
      'bytes': _bufferedBytes,
      'ep': _currentEndpoint?.toString(),
      'session_id': session.sessionId,
      'stop_id': stopId,
      'transport': session.transport.name,
      'ack_seq': _ackedAudioSeq,
    });

    // Stop the mic FIRST so the recorder flushes its final buffered chunks
    // through _audioSub. Cancelling the subscription before stopping the
    // recorder drops the last ~300-500ms of audio — the original "last couple
    // of words" bug — because the platform pipelines hold several frames
    // internally.
    final drained = Completer<void>();
    _audioSub?.onDone(() {
      if (!drained.isCompleted) drained.complete();
    });
    await _recorder.stop();
    await drained.future
        .timeout(const Duration(milliseconds: 600), onTimeout: () {});
    await _audioSub?.cancel();
    _audioSub = null;

    // Only now, with every drained chunk either accepted by the spool or
    // explicitly refused, does the frontier freeze.
    session.completeDrain();

    // Materialize the recording HERE, not on a failure path: `intent-queue`
    // opens the submit's `audioPath`. Started, not awaited — the stop must not
    // queue behind a disk write; see `RecordingWriter` in
    // `src/recording_file.dart`.
    unawaited(_saveAudio());
    _telemetry('info', 'asr.capture', 'capture_drained', {
      'session_id': session.sessionId,
      'stop_id': stopId,
      'final_captured_seq': session.finalCapturedSeq,
      'spool_rejected': session.spoolRejected,
      'stop_to_drained_ms':
          DateTime.now().difference(stopRequestedAt).inMilliseconds,
    });

    if (session.spoolRejected ||
        session.transport == TransportState.unavailable) {
      // Either we do not own the whole utterance (streaming cannot claim
      // coverage of it) or streaming was lost mid-capture. Batch reads the
      // complete spool.
      _enterBatchRecovery(session.spoolRejected
          ? 'spool_rejected'
          : 'transport_unavailable');
      return;
    }

    _awaitingFinal = true;
    await _drainPendingAudioBeforeStop(const Duration(seconds: 4));
    _maybeSendStop(session);
    _armRecoveryDeadline(session);
  }

  /// Send (or reissue) the stop for [session]. Idempotent by construction: the
  /// stop id is minted once and reused, so a reconnect resumes the SAME server
  /// finalization instead of starting a second decode of one utterance.
  void _maybeSendStop(DictationSession session) {
    final channel = _wsChannel;
    if (channel == null || !_protocolReady) return;
    if (!session.frontierFrozen) return;
    session.claimStreamingFinalization();
    try {
      channel.send(json.encode({
        'type': 'stop',
        'protocol': _protocolVersion,
        'control': session.protocolVersion,
        'sessionId': session.sessionId,
        'stopId': session.stopId,
        // v2 coverage proof. A v1 server ignores the extra field.
        'finalCapturedSeq': session.finalCapturedSeq,
      }));
      _telemetry('info', 'asr.protocol', 'stop_sent', {
        'session_id': session.sessionId,
        'stop_id': session.stopId,
        'final_captured_seq': session.finalCapturedSeq,
        'ack_seq': _ackedAudioSeq,
        'control_protocol': session.protocolVersion,
      });
    } catch (e) {
      _telemetry('warn', 'asr.protocol', 'stop_send_failed', {
        'session_id': session.sessionId,
        'error': e.toString(),
      });
    }
  }

  /// A deadline that may escalate but may NOT commit.
  ///
  /// The removed behavior is the point: the old timer, on expiry, called
  /// `onFinal` with `_lastPartialText`. That is how a dictation could arrive in
  /// the pane missing its final words while the server was still working on
  /// them. This timer only transfers finalization ownership to batch recovery —
  /// which then has to prove coverage like everyone else.
  void _armRecoveryDeadline(DictationSession session) {
    _recoveryDeadlineTimer?.cancel();
    var delay = _lastPartialText.isEmpty
        ? _noPartialRecoveryDeadline
        : _coverageRecoveryDeadline;
    if (!_protocolReady) {
      // Stop landed while the handshake was still in flight. The clock should
      // start when the server can actually hear us, not when the user tapped.
      delay += _stopHandshakeGrace;
    }
    final generation = _streamGeneration;
    _recoveryDeadlineTimer =
        Timer(delay, () => _onRecoveryDeadline(session, generation, delay));
  }

  /// Fire a test's deadline without waiting out the real one.
  @visibleForTesting
  void debugExpireRecoveryDeadlineForTest() {
    final session = _session;
    if (session == null) return;
    _recoveryDeadlineTimer?.cancel();
    _onRecoveryDeadline(session, _streamGeneration, Duration.zero);
  }

  void _onRecoveryDeadline(
    DictationSession session,
    int generation,
    Duration delay,
  ) {
    _recoveryDeadlineTimer = null;
    if (generation != _streamGeneration) return;
    if (!identical(_session, session)) return;
    if (session.isFinalized) return;
    _telemetry('warn', 'asr.capture', 'coverage_deadline_expired', {
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'waited_ms': delay.inMilliseconds,
      'had_partial': _lastPartialText.isNotEmpty,
      'ack_seq': _ackedAudioSeq,
      'final_captured_seq': session.finalCapturedSeq,
    });
    final failedEp = _currentEndpoint;
    if (failedEp != null) {
      _recordAsrPathFailure(failedEp, 'ws_final_timeout');
    }
    // Try the CHEAP recovery first. Nothing arrived and the socket showed no
    // error, which is the shape of a lost `final` frame — and the engine
    // caches its stop result, so reissuing the same stop id usually costs a
    // few hundred bytes instead of the whole recording.
    unawaited(_reissueStopThenRecover(session, 'coverage_deadline'));
  }

  /// One bounded attempt to resume the SAME finalization, then batch.
  ///
  /// The deadline path — nothing arrived, socket apparently fine — went
  /// straight to re-uploading the utterance: a final emitted at +13 s reached
  /// the pane at +54 s. NOT a retry loop and NOT a longer wait; a cached result
  /// still has to pass the coverage gate. See openspec
  /// `recovery-reissues-before-it-re-uploads`.
  Future<void> _reissueStopThenRecover(
    DictationSession session,
    String reason,
  ) async {
    if (_stopReissueAttempted || session.isFinalized) {
      if (!session.isFinalized) _enterBatchRecovery(reason);
      return;
    }
    _stopReissueAttempted = true;
    // A reissue replays an answer the engine HOLDS. An engine that acknowledged
    // none of the audio we sent holds nothing (cold or wedged behind a relay
    // that still accepts the socket): phone log 1793666295712 spent 1.3 s
    // reconnecting plus a 5 s wait on such an engine before batch started.
    if (_ackedAudioSeq < 0 && _nextAudioSeqToSend > 0) {
      _stopReissueOutcome = 'engine_acked_nothing';
      _telemetry('warn', 'asr.capture', 'stop_reissue_skipped', {
        'session_id': session.sessionId,
        'stop_id': session.stopId,
        'reason': 'engine_acked_nothing',
        'sent_chunks': _nextAudioSeqToSend,
        'ep': _currentEndpoint?.toString(),
      });
      _enterBatchRecovery('engine_acked_nothing');
      return;
    }
    // The endpoint that ACCEPTED the stop is the one holding the answer. This
    // is the one place that must not do what failover does — `pickBest(exclude:
    // failedEp)` is right when an endpoint failed, and wrong when it is the
    // only one that can replay this stop.
    final ep = _currentEndpoint;
    final generation = _streamGeneration;
    if (ep == null) {
      _stopReissueOutcome = 'no_endpoint';
      _enterBatchRecovery(reason);
      return;
    }
    _stopReissueOutcome = 'pending';
    _telemetry('info', 'asr.capture', 'stop_reissue_begin', {
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'reason': reason,
      'ep': ep.toString(),
    });
    try {
      await _closeWebSocketQuietly();
      _protocolReady = false;
      _wsChannel = _openTransport(ep);
      await _wsChannel!.ready.timeout(_stopReissueDeadline);
      if (generation != _streamGeneration || !identical(_session, session)) {
        return;
      }
      _wsSub = _wsChannel!.messages.listen(
        _onWsMessage,
        onError: (Object _) {},
        onDone: () {},
      );
      if (!await _openProtocolSession(resume: true)) {
        _stopReissueOutcome = 'resume_failed';
        _enterBatchRecovery('reissue_resume_failed');
        return;
      }
      _maybeSendStop(session);
      final until = DateTime.now().add(_stopReissueDeadline);
      while (DateTime.now().isBefore(until)) {
        if (session.isFinalized) {
          _telemetry('info', 'asr.capture', 'stop_reissue_answered', {
            'session_id': session.sessionId,
            'stop_id': session.stopId,
          });
          return;
        }
        if (generation != _streamGeneration) return;
        await Future<void>.delayed(const Duration(milliseconds: 50));
      }
      _stopReissueOutcome = 'unanswered';
      _telemetry('warn', 'asr.capture', 'stop_reissue_unanswered', {
        'session_id': session.sessionId,
        'stop_id': session.stopId,
      });
      _enterBatchRecovery('reissue_unanswered');
    } catch (e) {
      _stopReissueOutcome = 'failed';
      _telemetry('warn', 'asr.capture', 'stop_reissue_failed', {
        'session_id': session.sessionId,
        'error': e.toString(),
      });
      if (!session.isFinalized) _enterBatchRecovery('reissue_failed');
    }
  }

  /// An uncovered answer, or `done` without a covered one: reissue the stop
  /// only when the engine lacked audio ([engineLackedAudio]). An answer to a
  /// reissue already in flight has spent it, so it goes to batch.
  void _recoverUncovered(DictationSession session, String reason) {
    if (_stopReissueOutcome == 'pending') _stopReissueOutcome = 'uncovered';
    if (engineLackedAudio(_ackedAudioSeq, session.finalCapturedSeq) &&
        !_skipReissueForBacklog(session)) {
      unawaited(_reissueStopThenRecover(session, reason));
    } else {
      _enterBatchRecovery(reason);
    }
  }

  /// Atomic ownership transfer from streaming to full-audio batch recovery.
  ///
  /// Exclusive, never a race: the streaming attempt is closed as part of taking
  /// ownership, batch carries the same dictation/session/stop/frontier identity,
  /// and its result enters the same coverage gate. Both spending model work on
  /// one utterance — the old timer-vs-socket race — is what queued full-decodes
  /// behind the server's global model lock.
  void _enterBatchRecovery(String reason) {
    final session = _session;
    if (session == null) return;
    if (!session.frontierFrozen) {
      // The mic is still live, so no transcript can cover the utterance yet: a
      // batch here was rejected `frontierNotFrozen`, blocked the dictation and
      // orphaned the running recorder (every later tap: `already_recording`).
      // Keep capturing; stopStreaming recovers the whole spool.
      session.transport = TransportState.unavailable;
      _telemetry('warn', 'asr.capture', 'streaming_lost_capture_continues', {
        'reason': reason,
        'session_id': session.sessionId,
      });
      unawaited(_closeWebSocketQuietly());
      return;
    }
    if (!session.takeRecoveryOwnership()) return;
    _recoveryDeadlineTimer?.cancel();
    _recoveryDeadlineTimer = null;
    _awaitingFinal = false;
    final failedEp = _currentEndpoint;
    _batchDeadline = DateTime.now().add(_batchRecoveryBudget);
    _telemetry('warn', 'asr.capture', 'batch_recovery_owned', {
      'reason': reason,
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'final_captured_seq': session.finalCapturedSeq,
      'bytes': _bufferedBytes,
      'audio_ms': _bufferedAudioDurationMs,
      if (failedEp != null) 'failed_ep': failedEp.toString(),
    });
    unawaited(_runBatchRecovery(session, reason: reason, failedEp: failedEp));
  }

  Future<void> _runBatchRecovery(
    DictationSession session, {
    required String reason,
    AsrEndpoint? failedEp,
  }) async {
    session.transport = TransportState.closed;
    await _closeWebSocketQuietly();
    final startedAt = DateTime.now();
    String? text;
    try {
      text = await _batchWithServiceRetries(session, failedEp);
    } catch (e) {
      _batchAttemptFailed = true;
      _batchFailure.add(failedEp?.id, '${e.runtimeType}: $e');
      _telemetry('warn', 'asr.batch', 'recovery_failed', {
        'session_id': session.sessionId,
        'error': e.toString(),
      });
    }
    if (!identical(_session, session)) return;

    final arbitration = _offerFinal(
      session: session,
      sessionId: session.sessionId,
      stopId: session.stopId,
      text: text ?? '',
      source: FinalizationOwner.batch,
      // Batch reads the SAME spool the frontier was frozen from, so by
      // construction it covers every chunk the session owns.
      recognizedThroughSeq: session.finalCapturedSeq,
      durationMs: DateTime.now().difference(startedAt).inMilliseconds,
    );
    if (arbitration.isAccepted) return;

    // Nothing covered could be produced. The audio is still spooled and the
    // submit stays inspectable — we do not quietly send the last partial.
    session.markRecoveryBlocked();
    batchDiagnosis = BatchRecoveryDiagnosis.from(
        text: text,
        attemptFailed: _batchAttemptFailed,
        failure: _batchFailure.text,
        audioBytes: _bufferedBytes,
        audioMs: _bufferedAudioDurationMs,
        level: _level);
    _telemetry('error', 'asr.capture', 'recovery_blocked', {
      ...batchDiagnosis!.toReport(),
      'session_id': session.sessionId,
      'stop_id': session.stopId,
      'reason': reason,
      'rejection': arbitration.rejection?.name,
      'last_partial_chars': _lastPartialText.length,
      'audio_ms': _bufferedAudioDurationMs,
    });
    await _saveAudio();
    onBlocked?.call(reason);
  }

  /// THE gate. Every candidate final — streaming, resumed streaming, batch
  /// recovery, straggler — passes through here and nowhere else, which is what
  /// makes "at most one covered final, delivered exactly once" checkable rather
  /// than hoped for.
  FinalArbitration _offerFinal({
    required DictationSession session,
    required String sessionId,
    required String? stopId,
    required String text,
    required FinalizationOwner source,
    int? recognizedThroughSeq,
    bool synthetic = false,
    int? durationMs,
  }) {
    final arbitration = session.offerFinal(
      sessionId: sessionId,
      stopId: stopId,
      text: text,
      source: source,
      recognizedThroughSeq: recognizedThroughSeq,
      synthetic: synthetic,
    );
    if (!arbitration.isAccepted) {
      _telemetry('warn', 'asr.capture', 'final_rejected', {
        'session_id': sessionId,
        'stop_id': stopId,
        'source': source.name,
        'rejection': arbitration.rejection?.name,
        'chars': text.trim().length,
        'recognized_through_seq': recognizedThroughSeq,
        'final_captured_seq': session.finalCapturedSeq,
      });
      return arbitration;
    }

    final accepted = arbitration.accepted!;
    _gotFinal = true;
    _awaitingFinal = false;
    // Resolved HERE rather than in the reissue's poll loop: acceptance is the
    // event, and a loop tick that never comes (a dispose, a torn-down session)
    // would lose the one outcome this field exists to count.
    if (_stopReissueOutcome == 'pending') _stopReissueOutcome = 'answered';
    // Stamp the boundary latencies BEFORE onFinal fires — the provider reads
    // them synchronously from inside that callback to build the durable record.
    _finalSource = accepted.source.name;
    final stoppedAt = _stopRequestedAt;
    _finalizeMs = stoppedAt == null
        ? durationMs
        : DateTime.now().difference(stoppedAt).inMilliseconds;
    _recoveryDeadlineTimer?.cancel();
    _recoveryDeadlineTimer = null;
    _cancelNoPartialFailoverWatchdog();
    final ep = _currentEndpoint;
    if (ep != null && source == FinalizationOwner.streaming) {
      _recordEndpointSuccess(ep);
    }
    _telemetry('info', 'asr.capture', 'final_accepted', {
      'session_id': sessionId,
      'stop_id': stopId,
      'source': accepted.source.name,
      'chars': accepted.text.length,
      'recognized_through_seq': accepted.recognizedThroughSeq,
      'final_captured_seq': session.finalCapturedSeq,
      if (_finalizeMs != null) 'finalize_ms': _finalizeMs,
      if (_firstPartialMs != null) 'first_partial_ms': _firstPartialMs,
      if (transportReadyMs != null) 'transport_ready_ms': transportReadyMs,
      if (speechOnsetMs != null) 'speech_onset_ms': speechOnsetMs,
      if (_observedChunkBytes != null) 'chunk_bytes': _observedChunkBytes,
      'ep': ep?.toString(),
    });
    onFinal?.call(accepted.text);
    return arbitration;
  }

  /// Cancel without waiting for transcription.
  Future<void> cancelStreaming() async {
    _isRecording = false;
    _telemetry('warn', 'asr.capture', 'cancel_streaming', {
      'chunks': _capturedChunkCount,
      'bytes': _bufferedBytes,
      'ep': _currentEndpoint?.toString(),
    });
    await _saveAudio();
    await _disposeSpool();
    await _cleanup();
  }

  void _onWsMessage(dynamic message) {
    if (message is String) {
      final data = json.decode(message) as Map<String, dynamic>;
      final type = data['type'] as String?;
      _noteRequestId(data['requestId']);
      if (_onHarmonyFrame(type, data)) return;
      if (type == 'started' || type == 'resumed') {
        final ackSeq = _intField(data, 'ackSeq') ?? -1;
        _ackedAudioSeq = ackSeq;
        _nextAudioSeqToSend = ackSeq + 1;
        _protocolReady = true;
        // First transport-up only. A failover reconnect must not overwrite the
        // original first-partial timeline this splits.
        _transportReadyAt ??= DateTime.now();
        // Version negotiation: a v2 server echoes `control`; a v1 server has no
        // idea what we asked for and says nothing, which pins us to v1
        // semantics for THIS session.
        final negotiated = _intField(data, 'control') ?? kAsrProtocolV1;
        final session = _session;
        if (session != null) {
          session.protocolVersion =
              negotiated.clamp(kAsrProtocolV1, kAsrProtocolV2);
          session.ackedSeq = ackSeq;
        }
        final completer = _protocolStartAck;
        if (completer != null && !completer.isCompleted) {
          completer.complete(ackSeq);
        }
        _telemetry('info', 'asr.protocol', type!, {
          'ep': _currentEndpoint?.toString(),
          'session_id': data['sessionId'],
          'ack_seq': ackSeq,
          'control_protocol': session?.protocolVersion ?? kAsrProtocolV1,
        });
        _pumpPendingAudio();
      } else if (type == 'ack') {
        final ackSeq = _intField(data, 'ackSeq');
        if (ackSeq != null && ackSeq > _ackedAudioSeq) {
          _ackedAudioSeq = ackSeq;
          _session?.ackedSeq = ackSeq;
          _pumpPendingAudio();
        }
      } else if (type == 'stopExpired') {
        // The server's bounded stop-result retention lapsed before we could
        // reconnect. An EXPLICIT outcome, not permission to silently start a
        // second unidentified finalization — so we recover with the audio we
        // still own.
        _telemetry('warn', 'asr.protocol', 'stop_expired', {
          'session_id': data['sessionId'],
          'stop_id': data['stopId'],
        });
        _enterBatchRecovery('stop_result_expired');
      } else if (type == 'partial' || data.containsKey('partial')) {
        final text = data['partial'] as String;
        _lastPartialText = text;
        final partialSession = _session;
        if (partialSession != null) {
          partialSession.livePartialText = text;
          if (partialSession.recognition == RecognitionState.empty) {
            partialSession.recognition = RecognitionState.partial;
          }
        }
        _cancelNoPartialFailoverWatchdog();
        // First PCM → first partial. Recorded independently of the picker EWMA
        // below, which is deliberately skipped after a failover; for a latency
        // regression we want the number even when the route changed.
        if (_firstPartialMs == null) {
          final pcmAt = _firstPcmAt;
          if (pcmAt != null) {
            _firstPartialMs = DateTime.now().difference(pcmAt).inMilliseconds;
          }
        }
        final ep = _currentEndpoint;
        if (ep != null) {
          _recordEndpointSuccess(ep);
          // 3.4: fold mic→first-partial latency into the picker EWMA so ASR
          // ranks by real responsiveness, not just probe RTT. Once per session,
          // and only before any failover (replayed audio skews the timing).
          if (!_recordedFirstPartialLatency && _failoverCount == 0) {
            _recordRouteLatency(ep);
          }
        }
        _telemetry('info', 'asr.capture', 'ws_partial_received', {
          'chars': text.length,
          'delta_chars': (data['delta'] as String?)?.length,
          'ep': _currentEndpoint?.toString(),
        });
        if (onPartialDelta != null) {
          final delta = data['delta'] as String?;
          onPartialDelta!.call(delta, text);
        } else {
          onPartial?.call(text);
        }
      } else if (type == 'final' || data.containsKey('final')) {
        final text = (data['final'] ?? data['text']) as String;
        final session = _session;
        _telemetry('info', 'asr.capture', 'ws_final_received', {
          'chars': text.length,
          'ep': _currentEndpoint?.toString(),
          'session_id': data['sessionId'] ?? _protocolSessionId,
          'stop_id': data['stopId'] ?? _protocolStopId,
          'recognized_through_seq': _intField(data, 'recognizedThroughSeq'),
        });
        if (session == null) return;
        final arbitration = _offerFinal(
          session: session,
          sessionId: (data['sessionId'] as String?) ?? session.sessionId,
          stopId: (data['stopId'] as String?) ?? session.stopId,
          text: text,
          source: FinalizationOwner.streaming,
          recognizedThroughSeq: _intField(data, 'recognizedThroughSeq'),
        );
        // An UNCOVERED final means the server answered without the audio we
        // know we captured — the missing chunks are replayed and, failing that,
        // recovery owns it. It is never delivered as-is.
        if (!arbitration.isAccepted &&
            (arbitration.rejection == FinalRejection.uncovered ||
                arbitration.rejection == FinalRejection.coverageMissing)) {
          session.recognition = RecognitionState.finalizing;
          _recoverUncovered(session, 'uncovered_final');
        }
      } else if (type == 'done' || data['done'] == true) {
        _awaitingFinal = false;
        _cancelNoPartialFailoverWatchdog();
        final session = _session;
        _telemetry('info', 'asr.capture', 'ws_done_received', {
          'ep': _currentEndpoint?.toString(),
          'session_id': data['sessionId'] ?? _protocolSessionId,
          'stop_id': data['stopId'] ?? _protocolStopId,
          'finalized': session?.isFinalized ?? false,
        });
        // `done` without a covered final is not completion — the server closed
        // the session while we were still owed the utterance. Recover; never
        // let stream teardown become an excuse to send the last partial.
        if (session != null && session.frontierFrozen && !session.isFinalized) {
          // A reissue in flight owns the outcome; this is the old socket's.
          if (_stopReissueOutcome != 'pending') {
            _recoverUncovered(session, 'done_without_covered_final');
          }
          return;
        }
        _recoveryDeadlineTimer?.cancel();
        _recoveryDeadlineTimer = null;
        onDone?.call();
        unawaited(_cleanup(notifyDone: false));
      }
    }
  }

  /// Save the captured audio to disk if [_savePath] is set. Streams the PCM
  /// out of the spool rather than materializing the recording in memory.

  /// POST the full recording to the HTTP batch endpoint. Tries the current
  /// endpoint first, then each alternative in ranked order. The WAV is
  /// assembled on disk from the spool and streamed as the request body, so no
  /// whole-recording copy is held in memory.
  Future<void> _saveAudio() => _recording.write(_spool, _savePath,
      log: (m) => developer.log(m, name: 'AsrService'));

  Future<String?> _httpFallbackTranscribe({AsrEndpoint? deprioritize}) async {
    final spool = _spool;
    if (spool == null || spool.spooledBytes == 0) return null;
    return postWavAcrossEndpoints(
      spool: spool,
      ranked: _ranked(),
      deprioritize: deprioritize,
      deadline: _batchDeadline,
      post: (ep, wav, timeout) =>
          _httpBatchOn(ep, wav, context: _context, timeout: timeout),
      log: (m) => developer.log(m, name: 'AsrService'),
      onBudgetSpent: (ep) => _telemetry('warn', 'asr.batch',
          'recovery_budget_spent', {
        'ep': ep.toString(),
        'budget_ms': _batchRecoveryBudget.inMilliseconds,
      }),
    );
  }

  /// Transcribe a previously captured WAV file. This is the durable outbox
  /// path: live streaming stays fastest when reachable, but saved audio can
  /// be retried later without asking the user to dictate again.
  Future<String?> transcribeFile(String path, {String? context}) async {
    try {
      final file = File(path);
      if (!await file.exists()) {
        _telemetry('warn', 'asr.batch', 'file_missing', {
          'path': _tail(path),
        });
        return null;
      }
      final wavLen = await file.length();
      if (wavLen == 0) {
        _telemetry('warn', 'asr.batch', 'file_empty', {
          'path': _tail(path),
        });
        return null;
      }

      _telemetry('info', 'asr.batch', 'transcribe_file_begin', {
        'path': _tail(path),
        'bytes': wavLen,
        'has_context': context != null && context.isNotEmpty,
      });

      return await _transcribeWavFile(file, context: context);
    } catch (e) {
      _telemetry('error', 'asr.batch', 'transcribe_file_failed', {
        'error': e.toString(),
      });
      developer.log('Transcribe file failed: $e', name: 'AsrService');
    }
    return null;
  }

  /// Transcribe raw PCM16LE mono audio captured from an external source (e.g.
  /// smart-glasses microphones) via the batch endpoint. Wraps the PCM in a WAV
  /// with [AsrWireProtocol.wavFromPcm16leChunks] and reuses the same ranked-
  /// endpoint POST + capability-refresh retry as [transcribeFile].
  Future<String?> transcribePcm16le(
    Uint8List pcm, {
    String? context,
    int sampleRate = 16000,
  }) async {
    if (pcm.isEmpty) return null;
    File? tmp;
    try {
      final wavBytes = AsrWireProtocol.wavFromPcm16leChunks(
        [pcm],
        sampleRate: sampleRate,
        channels: 1,
      );
      _telemetry('info', 'asr.batch', 'transcribe_pcm_begin', {
        'pcm_bytes': pcm.length,
        'has_context': context != null && context.isNotEmpty,
      });
      // The batch POST streams from disk, so stage the caller-supplied PCM as
      // a WAV beside the spools; the orphan sweep covers a crash mid-post.
      final dir = AudioSpool.spoolDir(_spoolRoot);
      if (!await dir.exists()) await dir.create(recursive: true);
      tmp = File(
        '${dir.path}${Platform.pathSeparator}'
        'pcm-${DateTime.now().microsecondsSinceEpoch}.wav',
      );
      await tmp.writeAsBytes(wavBytes, flush: true);
      return await _transcribeWavFile(tmp, context: context);
    } catch (e) {
      _telemetry('error', 'asr.batch', 'transcribe_pcm_failed', {
        'error': e.toString(),
      });
      developer.log('Transcribe pcm failed: $e', name: 'AsrService');
      return null;
    } finally {
      try {
        if (tmp != null && await tmp.exists()) await tmp.delete();
      } catch (_) {
        // The spool-dir orphan sweep is the backstop.
      }
    }
  }

  /// Append [chunk] to the session spool. Returns its seq, or null when the
  /// spool refused it — which only happens at the ceiling, handled by the
  /// caller finalizing through its mode's user-stop path.
  int? _appendLocalAudioChunk(Uint8List chunk) {
    _level.note(chunk);
    return _spool?.append(chunk);
  }

  /// True once the spool has refused a chunk. The session must finalize; we
  /// never keep capturing while discarding audio.
  bool get _spoolAtCeiling => _spool?.atCeiling ?? false;

  /// The spool ceiling is a hard stop, so finalize exactly as if the user had
  /// tapped stop: everything already spoken is transcribed and saved.
  void _finalizeAtCeiling(Future<void> Function() stop) {
    if (_finalizingAtCeiling) return;
    _finalizingAtCeiling = true;
    _telemetry('warn', 'asr.capture', 'spool_ceiling_reached', {
      'bytes': _bufferedBytes,
      'audio_ms': _bufferedAudioDurationMs,
      'ceiling_bytes': _spoolCeilingBytes,
      'ep': _currentEndpoint?.toString(),
    });
    unawaited(stop());
  }

  /// Open a fresh spool for a new capture session, disposing any prior one.
  Future<void> _openSpool(String sessionId) async {
    await _disposeSpool();
    _finalizingAtCeiling = false;
    if (!_sweptSpoolOrphans) {
      _sweptSpoolOrphans = true;
      // Backstop for spools stranded by a crash. Never block capture on it.
      unawaited(AudioSpool.sweepOrphans(root: _spoolRoot).then((swept) {
        if (swept > 0) {
          _telemetry('info', 'asr.capture', 'spool_orphans_swept', {
            'files': swept,
          });
        }
      }).catchError((_) {}));
    }
    try {
      _spool = await AudioSpool.open(
        sessionId,
        root: _spoolRoot,
        ceilingBytes: _spoolCeilingBytes,
        hotTailBytes: _spoolHotTailBytes,
      );
    } catch (e) {
      _spool = null;
      _telemetry('error', 'asr.capture', 'spool_open_failed', {
        'error': e.toString(),
      });
    }
  }

  Future<void> _disposeSpool() async {
    await _recording.idle;
    final spool = _spool;
    _spool = null;
    if (spool != null) await spool.dispose();
  }

  void _startProtocolSession() {
    _protocolSessionId =
        'asr-${DateTime.now().microsecondsSinceEpoch}-${_sessionSerial++}';
    _protocolStopId = null;
    _nextAudioSeqToSend = 0;
    _ackedAudioSeq = -1;
    _protocolReady = false;
    _lastBackpressureTelemetryAt = null;
    _protocolStartAck = null;
  }

  void _resetProtocolSession() {
    _protocolSessionId = null;
    _protocolStopId = null;
    _nextAudioSeqToSend = 0;
    _ackedAudioSeq = -1;
    _protocolReady = false;
    _lastBackpressureTelemetryAt = null;
    final completer = _protocolStartAck;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(StateError('ASR protocol session reset'));
    }
    _protocolStartAck = null;
  }

  /// Node floor: a node fronts Harmony, which acks `start` only once an engine
  /// is resident. Measured 2026-11-12 on the asia node's router: 0.7 s warm,
  /// 1.4 s after 75 s idle, and above the old 2 s floor on the 12:19Z and
  /// 12:34Z dictations of build 3582 (engine evicted). The 2 s miss was read as
  /// a stall, quarantined the only usable node for 5 min and dropped the
  /// dictation to the v1 fallback tier (a machine-named engine). Audio is
  /// spooled while waiting, so a longer wait loses nothing.
  static const int _nodeStartAckFloorMs = 6000;

  @visibleForTesting
  static Duration startAckTimeoutFor(AsrEndpoint? ep, int? rttMs) {
    final floorMs = ep?.bearerToken != null ? _nodeStartAckFloorMs : 2000;
    if (rttMs == null) return Duration(milliseconds: floorMs);
    return Duration(milliseconds: (rttMs * 3).clamp(floorMs, floorMs > 6000 ? floorMs : 6000));
  }

  /// Connect and complete the initial `start` handshake, rolling to the
  /// next-best endpoint when the socket opens but the server never acks within
  /// the ack timeout (a silent stall — the WS upgrade succeeds but the first
  /// data frame is lost, seen on a degraded cross-border path). On success the
  /// live, protocol-ready WS + its listeners are left in place. Bounded by
  /// [_maxHandshakeAttempts] so a fully-broken mesh still returns quickly to the
  /// caller's local-capture fallback rather than hanging on the mic.
  Future<bool> _connectAndHandshakeWithFailover(AsrEndpoint firstEndpoint) async {
    // Best-first snapshot with firstEndpoint (already pickBest) leading; ranked()
    // keeps quarantined routes at the tail so a last-resort path is still tried.
    final ordered = <AsrEndpoint>[
      firstEndpoint,
      ..._ranked(exclude: firstEndpoint),
    ];
    final tried = <String>{};
    var attempt = 0;
    // A cancel mid-connect is the user's doing: it must not mark the server bad.
    final generation = _streamGeneration;
    for (var ep in ordered) {
      if (tried.contains(ep.id)) continue;
      if (attempt >= _maxHandshakeAttempts) break;
      tried.add(ep.id);
      attempt++;

      try {
        ep = await _openNodeAware(ep);
      } catch (e) {
        if (generation != _streamGeneration) return false;
        _telemetry('warn', 'asr.picker', 'connect_failed',
            {'ep': '$ep', 'error': '$e', 'attempt': attempt});
        _recordProbeFailure(ep, 'ws_connect: $e');
        _wsChannel = null;
        continue;
      }
      if (generation != _streamGeneration) return false;
      _wsSub = _wsChannel!.messages.listen(
        _onWsMessage,
        onError: (Object error) =>
            _handleWsDisconnect(reason: 'stream_error', error: error),
        onDone: () => _handleWsDisconnect(reason: 'stream_done'),
      );

      if (await _openProtocolSession(resume: false)) {
        if (attempt > 1) {
          _telemetry('info', 'asr.failover', 'handshake_recovered', {
            'ep': ep.toString(),
            'attempt': attempt,
            'session_id': _protocolSessionId,
          });
        }
        return true;
      }

      if (generation != _streamGeneration) return false;
      // Socket opened but `start` was never acked. Quarantine this path (so the
      // next tap skips it) unless the service answered on it (it is reachable;
      // src/harmony_answer.dart), and roll to the next-best endpoint. Cancel the sub
      // first so closing the channel doesn't re-enter _handleWsDisconnect.
      _telemetry('warn', 'asr.failover', 'handshake_stalled',
          {'ep': '$ep', 'attempt': attempt, 'session_id': _protocolSessionId});
      if (!_harmony.socketAnswered) _recordAsrPathFailure(ep, 'handshake_stall');
      await _wsSub?.cancel();
      _wsSub = null;
      await _wsChannel?.close();
      _wsChannel = null;
    }
    return false;
  }

  Future<bool> _openProtocolSession({required bool resume}) async {
    if (_contextSoon case final soon?) await soon;
    final sessionId = _protocolSessionId;
    final channel = _wsChannel;
    if (sessionId == null || channel == null) return false;

    _protocolReady = false;
    _harmony.newSocket();
    final completer = Completer<int>();
    _protocolStartAck = completer;
    try {
      final ctx = _context;
      channel.send(json.encode({
        'type': resume ? 'resume' : 'start',
        'protocol': _protocolVersion,
        // Offer the v2 control protocol. A v1 server ignores this and its ack
        // carries no `control`, which pins the session to v1 semantics.
        'control': AsrWireProtocol.controlProtocolVersion,
        'sessionId': sessionId,
        'sampleRate': 16000,
        'channels': 1,
        'encoding': 'pcm16le',
        if (ctx != null && ctx.isNotEmpty) 'context': ctx,
      }));
      await completer.future.timeout(_startAckTimeout());
      // The send cursor is rewound and the pump kicked in ONE place — the
      // `started`/`resumed` handler in [_onWsMessage]. Doing it again here used
      // to be harmless only because the microphone had not been opened yet at
      // handshake time; with capture-first ordering the spool already holds the
      // prefix, so the second rewind replayed every captured chunk a second
      // time. One owner for the cursor, or the wire gets duplicates.
      return true;
    } catch (e) {
      _telemetry('error', 'asr.protocol', 'open_failed', {
        'ep': _currentEndpoint?.toString(),
        'session_id': sessionId,
        'resume': resume,
        'error': e.toString(),
      });
      return false;
    } finally {
      if (identical(_protocolStartAck, completer)) {
        _protocolStartAck = null;
      }
    }
  }

  /// How many chunks may be unacked, derived from the BYTE budget and the size
  /// this device's recorder actually produces. Falls back to the byte budget at
  /// a nominal 100ms frame before any audio has been seen.
  int _unackedChunkBudget() {
    final avg = _observedChunkBytes;
    if (avg == null || avg <= 0) return 20;
    final budget = _maxUnackedAudioBytes ~/ avg;
    return budget < _minUnackedAudioChunks ? _minUnackedAudioChunks : budget;
  }

  void _sendProtocolAudio(int seq, Uint8List data) {
    final channel = _wsChannel;
    if (channel == null) return;
    final frame = AsrWireProtocol.audioFrame(seq, data);
    channel.send(frame);
    onBytesTransmitted?.call(frame.length);
  }

  /// Send every pending chunk inside the ack window.
  ///
  /// Chunks still in the spool's hot tail — the live-streaming case — are sent
  /// synchronously, so the capture path never awaits disk. A chunk that has
  /// aged out of the tail (a failover replaying from an earlier seq) is read
  /// back from the spool, which needs a Future; [_coldPumpInFlight] serializes
  /// those reads so two pumps can't double-send or reorder frames.
  void _pumpPendingAudio() {
    final channel = _wsChannel;
    if (!_protocolReady || channel == null) return;
    if (_coldPumpInFlight) {
      _coldPumpAgain = true;
      return;
    }

    final sendLimit = _ackedAudioSeq + _unackedChunkBudget();
    var sentChunks = 0;
    while (_nextAudioSeqToSend < _capturedChunkCount) {
      final seq = _nextAudioSeqToSend;
      if (seq > sendLimit) break;
      final hot = _spool?.hotChunk(seq);
      if (hot == null) {
        // Aged out of the tail — finish this pump on the spool-read path.
        _startColdPump();
        return;
      }
      _sendProtocolAudio(seq, hot);
      _nextAudioSeqToSend++;
      sentChunks++;
    }

    _reportBackpressure(sentChunks);
  }

  /// Drain pending chunks that must come off disk, one at a time, re-checking
  /// the live send window between reads.
  void _startColdPump() {
    _coldPumpInFlight = true;
    unawaited(() async {
      var sentChunks = 0;
      try {
        while (true) {
          final spool = _spool;
          if (spool == null || !_protocolReady || _wsChannel == null) break;
          final seq = _nextAudioSeqToSend;
          if (seq >= spool.chunkCount) break;
          if (seq > _ackedAudioSeq + _unackedChunkBudget()) break;
          final data = await spool.chunkAt(seq);
          if (data == null) break;
          // The session may have torn down or rewound while we were reading.
          if (_nextAudioSeqToSend != seq ||
              !_protocolReady ||
              _wsChannel == null) {
            continue;
          }
          _sendProtocolAudio(seq, data);
          _nextAudioSeqToSend++;
          sentChunks++;
        }
      } catch (e) {
        _telemetry('warn', 'asr.protocol', 'spool_replay_failed', {
          'seq': _nextAudioSeqToSend,
          'error': e.toString(),
        });
      } finally {
        _coldPumpInFlight = false;
        _reportBackpressure(sentChunks);
        if (_coldPumpAgain) {
          _coldPumpAgain = false;
          _pumpPendingAudio();
        }
      }
    }());
  }

  void _reportBackpressure(int sentChunks) {
    final pendingChunks = _capturedChunkCount - _nextAudioSeqToSend;
    if (pendingChunks <= 0) return;
    final now = DateTime.now();
    final last = _lastBackpressureTelemetryAt;
    if (last != null && now.difference(last) <= const Duration(seconds: 1)) {
      return;
    }
    _lastBackpressureTelemetryAt = now;
    _telemetry('info', 'asr.protocol', 'audio_backpressure', {
      'pending_chunks': pendingChunks,
      'sent_chunks': sentChunks,
      'next_seq_to_send': _nextAudioSeqToSend,
      'ack_seq': _ackedAudioSeq,
      'window_chunks': _unackedChunkBudget(),
      'chunk_bytes': _observedChunkBytes,
      'ep': _currentEndpoint?.toString(),
    });
  }

  Future<void> _drainPendingAudioBeforeStop(Duration timeout) async {
    if (!_protocolReady || _wsChannel == null) return;
    final startedAt = DateTime.now();
    _pumpPendingAudio();
    var loggedWait = false;
    while (_nextAudioSeqToSend < _capturedChunkCount) {
      if (DateTime.now().difference(startedAt) >= timeout) break;
      if (!loggedWait) {
        loggedWait = true;
        _telemetry('info', 'asr.protocol', 'stop_wait_audio_drain', {
          'pending_chunks': _capturedChunkCount - _nextAudioSeqToSend,
          'sent_chunks': _nextAudioSeqToSend,
          'ack_seq': _ackedAudioSeq,
          'timeout_ms': timeout.inMilliseconds,
          'ep': _currentEndpoint?.toString(),
        });
      }
      await Future<void>.delayed(const Duration(milliseconds: 25));
      _pumpPendingAudio();
    }

    final pendingChunks = _capturedChunkCount - _nextAudioSeqToSend;
    if (pendingChunks > 0) {
      _telemetry('warn', 'asr.protocol', 'stop_before_audio_drained', {
        'pending_chunks': pendingChunks,
        'sent_chunks': _nextAudioSeqToSend,
        'ack_seq': _ackedAudioSeq,
        'waited_ms': DateTime.now().difference(startedAt).inMilliseconds,
        'ep': _currentEndpoint?.toString(),
      });
    }
  }

  int? _intField(Map<String, dynamic> data, String key) {
    final value = data[key];
    if (value is int) return value;
    if (value is num) return value.toInt();
    if (value is String) return int.tryParse(value);
    return null;
  }

  int get _bufferedBytes => _spool?.spooledBytes ?? 0;

  /// Chunks captured this session. Chunk seqs run `[0, _capturedChunkCount)`,
  /// which is what the send/drain accounting indexes against.
  int get _capturedChunkCount => _spool?.chunkCount ?? 0;

  /// Frames the microphone has actually delivered into this capture's spool.
  ///
  /// Zero means the recorder had not produced a single frame yet — the mic was
  /// still arming (`first_pcm_chunk` carries `tap_to_first_pcm_ms`, ~200 ms on
  /// a phone). A capture stopped at zero cannot contain speech, whatever the
  /// finalization ladder later makes of audio that arrives after the stop.
  /// Counts the same thing on the streaming and local-first paths, which is
  /// why callers can use it instead of a duration threshold.
  int get capturedChunkCount => _capturedChunkCount;

  int get _bufferedAudioDurationMs =>
      (_bufferedBytes * 1000) ~/ _pcmBytesPerSecond;

  void dispose() {
    stopProbing();
    _cleanup();
    _recorder.dispose();
    _dropOwnerCallbacks();
  }
}
