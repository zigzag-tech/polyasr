import 'dart:async';
import 'dart:io';

import 'package:mesh_route/mesh_route.dart';

import '../asr_client.dart';
import 'voice_context.dart';
import 'voice_socket.dart';
import 'voice_wire.dart';

/// [VoiceEngine] in the voice process. Each instance is one connection, opened when first
/// needed, and one engine on the other side.
class RemoteVoiceEngine implements VoiceEngine {
  RemoteVoiceEngine({required this.connect, required this.app});

  /// A connection that has been greeted ([greetVoiceProcess]); throws [VoiceLinkDown].
  final Future<VoiceSocket> Function() connect;
  final String app;

  VoiceSocket? _socket;
  Future<VoiceSocket>? _connecting;
  Timer? _rewatch;
  bool _watching = false, _disposed = false;
  bool _recording = false;

  /// Stop was asked and no final, refusal or end has come back yet.
  bool _awaitingEnd = false;
  String? _savePath;
  var _s = const VoiceState();

  Future<VoiceSocket> _open() async {
    final open = _socket;
    if (open != null && !open.isClosed) return open;
    return _connecting ??= () async {
      try {
        final socket = await connect();
        socket.onEvent = _on;
        unawaited(socket.closed.then((_) => _lost(socket)));
        _socket = socket;
        // A new connection is a new engine on the other side: ask again for what we watch.
        if (_watching) socket.send({'op': 'watch', 'id': -1});
        return socket;
      } finally {
        _connecting = null;
      }
    }();
  }

  Future<Map<String, Object?>> _call(String op, [Map<String, Object?> args = const {}]) async {
    final answer = await (await _open()).call(op, args);
    final error = answer['error'];
    if (error != null) throw StateError('voice service: $error');
    return answer;
  }

  void _on(Map<String, Object?> m) {
    if (_disposed) return;
    final s = m['s'] as Map?;
    if (s != null) {
      _s = VoiceState(s.cast<String, Object?>());
      _recording = _s.recording;
    }
    switch (m['ev']) {
      case 'telemetry':
        onTelemetry?.call(m['level'] as String, m['source'] as String, m['msg'] as String,
            (m['ctx'] as Map).cast<String, Object?>());
      case 'routes':
        routeSnapshot = decodeRoutes((m['routes'] as Map).cast<String, Object?>());
        onRouteSnapshot?.call(routeSnapshot);
      case 'engine':
        final at = m['retry_at'] as int?;
        engineState = AsrEngineState(AsrEngineAnswer.values.byName(m['answer'] as String),
            retryAt: at == null ? null : DateTime.fromMillisecondsSinceEpoch(at));
        onEngineState?.call(engineState);
      case 'tx':
        onBytesTransmitted?.call(m['bytes'] as int);
      case 'ready':
        onCaptureReady?.call();
      case 'stalled':
        onCaptureStalled?.call();
      case 'chunk':
        final n = (m['n'] as List).cast<int>();
        onAudioChunk?.call(n[0], n[1], n[2], n[3]);
      case 'partial':
        onPartialDelta?.call(m['delta'] as String?, m['full'] as String);
      case 'final':
        _awaitingEnd = false;
        onFinal?.call(m['text'] as String);
      case 'blocked':
        _awaitingEnd = false;
        onBlocked?.call(m['reason'] as String);
      case 'done':
        _awaitingEnd = false;
        onDone?.call();
    }
  }

  /// The voice process stopped. A dictation in flight is reported blocked, after its audio,
  /// which the dead process left in its spool, is put where the app expects to find it.
  Future<void> _lost(VoiceSocket socket) async {
    if (!identical(_socket, socket)) return;
    _socket = null;
    if (_disposed) return;
    final inFlight = _recording || _awaitingEnd;
    _recording = _awaitingEnd = false;
    onTelemetry?.call('warn', 'asr.voice_link', 'voice_service_lost', {'dictation_in_flight': inFlight});
    if (_watching) _scheduleRewatch();
    if (!inFlight) return;
    final spool = _s.spool, path = _savePath;
    if (spool != null && path != null) {
      try {
        if (!await File(path).exists()) await _wavFromSpool(File(spool), File(path));
      } catch (e) {
        onTelemetry?.call('error', 'asr.voice_link', 'audio_not_recovered', {'error': '${e.runtimeType}'});
      }
    }
    onBlocked?.call('voice_service_stopped');
  }

  static Future<void> _wavFromSpool(File pcm, File wav) async {
    // A process killed mid-write may leave half a sample.
    final bytes = (await pcm.length()) & ~1;
    if (bytes == 0) return;
    final part = File('${wav.path}.part');
    final out = part.openWrite()..add(AsrWireProtocol.wavHeader(bytes));
    await out.addStream(pcm.openRead(0, bytes));
    await out.close();
    await part.rename(wav.path);
  }

  void _scheduleRewatch() {
    _rewatch?.cancel();
    _rewatch = Timer(const Duration(seconds: 5), () async {
      if (_disposed || !_watching) return;
      try {
        await _open();
      } on VoiceLinkDown {
        _scheduleRewatch();
      }
    });
  }

  Future<bool> _start(String op, String? savePath, {String? context}) async {
    startRefusal = null;
    _s = const VoiceState();
    _savePath = savePath;
    try {
      final r = await _call(op, {'path': ?savePath, 'context': ?context});
      startRefusal = r['why'] as String?;
      return r['ok'] == true;
    } on VoiceLinkDown catch (e) {
      startRefusal = _capitalized(e.why);
      return false;
    }
  }

  static String _capitalized(String s) => s.isEmpty ? s : s[0].toUpperCase() + s.substring(1);

  @override
  bool get managesOwnRoutes => true;
  @override
  String? startRefusal;

  @override
  Future<bool> canRecord() async {
    startRefusal = null;
    try {
      return (await _call('can_record'))['ok'] == true;
    } on VoiceLinkDown catch (e) {
      startRefusal = _capitalized(e.why);
      return false;
    }
  }

  @override
  Future<bool> startStreaming({String? context, String? savePath}) => _start('start', savePath, context: context);

  @override
  Future<bool> startLocalCapture({String? savePath}) => _start('start_local', savePath);

  @override
  Future<void> stopStreaming() async {
    _awaitingEnd = true;
    try {
      await _call('stop');
    } on VoiceLinkDown {
      // [_lost] has reported it.
    }
  }

  @override
  Future<void> cancelStreaming() async {
    _recording = _awaitingEnd = false;
    final socket = _socket;
    // Nothing to cancel in a process that is not there.
    if (socket == null || socket.isClosed) return;
    try {
      await socket.call('cancel');
    } on VoiceLinkDown {
      // Gone is cancelled.
    }
  }

  @override
  Future<String?> stopLocalCapture() async {
    _awaitingEnd = true;
    try {
      return (await _call('stop_local'))['path'] as String?;
    } on VoiceLinkDown {
      return _savePath;
    } finally {
      _awaitingEnd = false;
    }
  }

  @override
  Future<String?> transcribeFile(String path, {String? context}) async =>
      (await _call('transcribe', {'path': path, 'context': ?context}))['text'] as String?;

  @override
  Future<void> get recordingSettled async {
    final socket = _socket;
    if (socket == null || socket.isClosed) return;
    try {
      await socket.call('settled');
    } on VoiceLinkDown {
      // Whatever it wrote is written.
    }
  }

  @override
  void startProbing() {
    _watching = true;
    unawaited(_open().then<void>((s) => s.send({'op': 'watch', 'id': -1}), onError: (Object _) => _scheduleRewatch()));
  }

  @override
  void onNetworkChanged({bool privateHostsRoutable = true}) => _socket?.send({'op': 'network_changed'});
  @override
  void onAppResumed() {}

  @override
  void dispose() {
    _disposed = true;
    _rewatch?.cancel();
    _socket?.close();
  }

  // The voice process finds its own servers.
  @override
  List<AsrEndpoint> get endpoints => const [];
  @override
  void updateEndpointsIfChanged(List<AsrEndpoint> value) {}
  @override
  bool get credentialsNeedRefresh => false;

  @override
  VoiceSession? get session => _s.hasSession ? _s : null;
  @override
  bool get isRecording => _recording;
  @override
  int get capturedChunkCount => _s.chunks;
  @override
  AsrEndpoint? get currentEndpoint => _s.endpoint;
  @override
  MeshRouteSnapshot routeSnapshot = MeshRouteSnapshot.empty;
  @override
  AsrEngineState engineState = AsrEngineState.ready;
  @override
  String? get finalSource => _s.text('final_source');
  @override
  int? get finalizeMs => _s.number('finalize_ms');
  @override
  int? get firstPartialMs => _s.number('first_partial_ms');
  @override
  int? get transportReadyMs => _s.number('transport_ready_ms');
  @override
  int? get speechOnsetMs => _s.number('speech_onset_ms');
  @override
  int? get observedChunkBytes => _s.number('chunk_bytes');
  @override
  String? get stopReissueOutcome => _s.text('stop_reissue');
  @override
  String? get requestId => _s.text('request_id');
  @override
  BatchRecoveryDiagnosis? get batchDiagnosis => _s.batch;

  @override
  void Function(AsrEngineState state)? onEngineState;
  @override
  void Function(MeshRouteSnapshot snapshot)? onRouteSnapshot;
  @override
  AsrTelemetrySink? onTelemetry;

  /// Never called: the voice process renews its own credentials.
  @override
  Future<void> Function(SpeechRefreshReason why)? onCapabilityRejected;
  @override
  void Function(int txBytes)? onBytesTransmitted;
  @override
  void Function()? onCaptureReady;
  @override
  void Function()? onCaptureStalled;
  @override
  void Function(int chunkBytes, int totalBytes, int chunkCount, int audioMs)? onAudioChunk;
  @override
  void Function(String? delta, String fullText)? onPartialDelta;
  @override
  void Function(String text)? onFinal;
  @override
  void Function(String reason)? onBlocked;
  @override
  void Function()? onDone;
}

/// Connect to the voice process at [path] and check both sides speak the same version.
Future<VoiceSocket> greetVoiceProcess(String path, {required String app}) async {
  final socket = await VoiceSocket.connect(path);
  final answer = await socket.call('hello', {'app': app, 'v': kVoiceLinkVersion});
  if (answer['v'] == kVoiceLinkVersion) return socket..holdKey = answer['key'] as String?;
  socket.close();
  throw const VoiceLinkDown('the voice service is a different version from this app');
}

/// Loopback TCP greeting for Windows. Wrong-token closes surface only as [VoiceLinkDown].
Future<VoiceSocket> greetVoiceProcessTcp({required int port, required String token, required String app}) async {
  final socket = await VoiceSocket.connectTcp(port);
  try {
    final answer = await socket
        .call('hello', {'app': app, 'v': kVoiceLinkVersion, 'token': token})
        .timeout(const Duration(seconds: 3));
    if (answer['v'] == kVoiceLinkVersion) return socket..holdKey = answer['key'] as String?;
    socket.close();
    throw const VoiceLinkDown('the voice service is a different version from this app');
  } on VoiceLinkDown {
    socket.close();
    rethrow;
  } catch (e) {
    socket.close();
    throw VoiceLinkDown('voice service greeting failed (${e.runtimeType})');
  }
}

/// What the hold-to-talk key did while this app had focus.
enum VoiceKey { down, up, cancel }

/// Tells the voice process when this app's composer has focus, and hears the hold-to-talk
/// key while it does. For the app's other text boxes, where the voice process types, it can
/// offer context instead ([offersContext]). Reconnects for as long as it lives.
class VoiceTargetLink {
  VoiceTargetLink({required this.connect, this.onKey, this.onContext}) {
    unawaited(_open());
  }

  final Future<VoiceSocket> Function() connect;
  final void Function(VoiceKey key)? onKey;

  /// Asked when the key goes down over a box this app offers context for. Answer at once.
  final VoiceContext Function()? onContext;
  VoiceSocket? _socket;
  Timer? _retry;
  bool _focused = false, _offersContext = false, _disposed = false;

  /// The key to watch for where the app has no text box. Null while not connected.
  String? get holdKey => _socket?.holdKey;

  set focused(bool value) {
    if (value == _focused) return;
    _focused = value;
    _tell();
  }

  set offersContext(bool value) {
    if (value == _offersContext) return;
    _offersContext = value;
    _tell();
  }

  void _tell() => _socket?.send({'op': 'focus', 'on': _focused, 'context': _offersContext});

  Future<void> _open() async {
    try {
      final socket = await connect();
      if (_disposed) return socket.close();
      _socket = socket;
      socket.onEvent = (m) {
        switch (m['ev']) {
          case 'key':
            onKey?.call(VoiceKey.values.byName(m['phase'] as String));
          case 'context':
            socket.send({'op': 'context', 'ask': m['ask'], ...?onContext?.call().encode()});
        }
      };
      unawaited(socket.closed.then((_) => _again()));
      if (_focused || _offersContext) _tell();
    } on VoiceLinkDown {
      _again();
    }
  }

  void _again() {
    _socket = null;
    if (_disposed) return;
    _retry = Timer(const Duration(seconds: 5), () => unawaited(_open()));
  }

  void dispose() {
    _disposed = true;
    _retry?.cancel();
    _socket?.close();
  }
}
