import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import '../asr_client.dart';
import 'voice_context.dart';
import 'voice_socket.dart';
import 'voice_wire.dart';

/// The voice process's side: each connected app gets its own engine from [newEngine], which
/// the voice process builds on the one shared microphone.
class VoiceLinkServer {
  VoiceLinkServer({required this.newEngine, this.log});

  final AsrService Function(String app) newEngine;
  final void Function(String event, Map<String, Object?> fields)? log;
  final _peers = <_Peer>{};
  List<AsrEndpoint> _endpoints = const [];

  /// True while an update drains in-flight work: new app recording starts are
  /// refused with `update_draining` (existing `ok:false, why` refusal shape).
  bool draining = false;

  /// Whether any connected app has an open microphone/stream or a start or
  /// transcription still in flight.
  bool get hasActiveWork => _peers.any(
    (p) => p._activeOps > 0 || (p.engine?.isRecording ?? false),
  );

  /// The hold-to-talk key, as fcitx names it. An app is told on connecting, because where it
  /// has no text box the input method sees no key and the app must watch for it itself.
  String? holdKey;
  ServerSocket? _server;
  String? _requiredToken;
  String? _tokenFile;

  /// The engines in use, for the process's own route refresh and credentials.
  Iterable<AsrService> get engines => [for (final p in _peers) ?p.engine];

  /// Same user only: the socket sits in the user's private runtime directory and is
  /// readable by nobody else. Call only once this is known to be the one voice process:
  /// a file left by a dead one is replaced.
  Future<void> listen(String path) async {
    final file = File(path);
    await file.parent.create(recursive: true);
    if (FileSystemEntity.typeSync(path) != FileSystemEntityType.notFound) await file.delete();
    _server = await ServerSocket.bind(InternetAddress(path, type: InternetAddressType.unix), 0);
    final mode = await Process.run('chmod', ['600', path]);
    if (mode.exitCode != 0) {
      await close();
      throw FileSystemException('could not make the voice socket private', path);
    }
    _server!.listen((s) => _addPeer(VoiceSocket.accepted(s)));
  }

  /// Loopback TCP link for Windows. `127.0.0.1` only, so no firewall prompt; the token in
  /// [tokenFile] must accompany `hello` before any other op. The ACL is tightened on the
  /// temp file before the atomic rename, so the token is never readable at [tokenFile] with
  /// looser permissions.
  Future<void> listenLoopbackTcp({required String tokenFile}) async {
    final file = File(tokenFile);
    await file.parent.create(recursive: true);
    if (await file.exists()) await file.delete();
    _server = await ServerSocket.bind(InternetAddress.loopbackIPv4, 0);
    final bytes = List<int>.generate(32, (_) => math.Random.secure().nextInt(256));
    final token = base64UrlEncode(bytes).replaceAll('=', '');
    _requiredToken = token;
    _tokenFile = tokenFile;
    final tmp = File('$tokenFile.tmp');
    await tmp.writeAsString(jsonEncode({'port': _server!.port, 'token': token}), flush: true);
    if (!await _makeOwnerOnly(tmp)) {
      await close();
      try {
        if (await tmp.exists()) await tmp.delete();
      } on FileSystemException {
        // Already reported by the throw below; close() has stopped the listener.
      }
      throw FileSystemException('could not make the voice link token file private', tokenFile);
    }
    await tmp.rename(tokenFile);
    _server!.listen((s) => _addPeer(VoiceSocket.accepted(s)));
  }

  static Future<bool> _makeOwnerOnly(File file) async {
    if (Platform.isWindows) {
      final user = Platform.environment['USERNAME'];
      if (user == null || user.isEmpty) return false;
      final r = await Process.run('icacls', [file.path, '/inheritance:r', '/grant:r', '$user:F']);
      return r.exitCode == 0;
    }
    final mode = await Process.run('chmod', ['600', file.path]);
    return mode.exitCode == 0;
  }

  static const _maxPeers = 16;

  void _addPeer(VoiceSocket socket) {
    if (_peers.length >= _maxPeers) {
      socket.close();
      return;
    }
    _peers.add(_Peer(this, socket));
  }

  void updateEndpoints(List<AsrEndpoint> endpoints) {
    _endpoints = endpoints;
    for (final e in engines) {
      e.updateEndpointsIfChanged(endpoints);
    }
  }

  /// The app whose composer has focus, if any. It gets the key instead of the text box.
  VoiceKeyTarget? get focused {
    for (final p in _peers) {
      if (p.focused) return p;
    }
    return null;
  }

  /// Some app's text box has focus and the app will say what to expect there.
  bool get offersContext => _peers.any((p) => p.offersContext);

  /// What the app whose text box has focus wants recognised. Null when no app offers any or
  /// it does not answer in time: speech never waits longer than [timeout] for it.
  Future<VoiceContext?> askContext({Duration timeout = const Duration(milliseconds: 150)}) async {
    final peer = _peers.where((p) => p.offersContext).firstOrNull;
    if (peer == null) return null;
    final waited = Stopwatch()..start();
    final context = await peer.askContext().timeout(timeout, onTimeout: () => null);
    log?.call('context', {
      'app': peer.app,
      'answered': context != null,
      'after_ms': waited.elapsedMilliseconds,
      'terms': ?context?.terms.length,
      'text_chars': ?context?.text.length,
    });
    return context;
  }

  Future<void> close() async {
    for (final p in _peers.toList()) {
      p.socket.close();
    }
    await _server?.close();
    final tokenFile = _tokenFile, token = _requiredToken;
    if (tokenFile != null && token != null) {
      try {
        final decoded = jsonDecode(File(tokenFile).readAsStringSync());
        if (decoded is Map && decoded['token'] == token) await File(tokenFile).delete();
      } on FileSystemException {
        // Already removed.
      } on FormatException {
        // Not our file content; leave it alone.
      }
    }
  }
}

/// Where a key press goes when an app's composer has focus.
abstract interface class VoiceKeyTarget {
  String get app;
  void keyDown();
  void keyUp();
  void keyCancelled();
}

class _Peer implements VoiceKeyTarget {
  _Peer(this._server, this.socket) {
    socket.onEvent = (m) => unawaited(_on(m));
    unawaited(socket.closed.then((_) => _gone()));
    if (_server._requiredToken != null) {
      _greetTimer = Timer(const Duration(seconds: 10), () {
        if (!_greeted) socket.close();
      });
    }
  }

  final VoiceLinkServer _server;
  final VoiceSocket socket;
  Timer? _greetTimer;
  bool _greeted = false;
  @override
  String app = 'another app';
  bool focused = false;

  /// A text box of this app has focus, and the app will say what is likely to be said there.
  /// The voice process still does the dictating and the typing.
  bool offersContext = false;
  AsrService? engine;

  /// The last question, and who waits for its answer. An older answer is too late.
  int _asked = 0;
  Completer<VoiceContext?>? _asking;

  /// A start still opening the microphone when the app left must be ended too.
  Future<bool>? _starting;
  int _activeOps = 0;

  @override
  void keyDown() => socket.send({'ev': 'key', 'phase': 'down'});
  @override
  void keyUp() => socket.send({'ev': 'key', 'phase': 'up'});
  @override
  void keyCancelled() => socket.send({'ev': 'key', 'phase': 'cancel'});

  Future<VoiceContext?> askContext() {
    final asking = _asking = Completer();
    socket.send({'ev': 'context', 'ask': ++_asked});
    return asking.future;
  }

  Future<void> _on(Map<String, Object?> m) async {
    final op = m['op'], id = m['id'];
    void answer([Map<String, Object?> fields = const {}]) => socket.send({
          're': id,
          ...fields,
          if (engine case final e?) 's': _state(e),
        });
    if (op == 'hello') {
      final token = _server._requiredToken;
      if (token != null && m['token'] != token) {
        _server.log?.call('link_auth_failed', const {});
        socket.close();
        return;
      }
      _greeted = true;
      _greetTimer?.cancel();
      app = m['app'] is String ? m['app'] as String : 'app';
      return answer({'v': kVoiceLinkVersion, 'key': ?_server.holdKey});
    }
    if (!_greeted) {
      socket.close();
      return;
    }
    if (op == 'focus') {
      focused = m['on'] == true;
      offersContext = m['context'] == true;
      return;
    }
    if (op == 'context') {
      if (m['ask'] != _asked) return;
      _asking?.complete(VoiceContext.decode(m));
      _asking = null;
      return;
    }
    if (_server.draining && (op == 'start' || op == 'start_local')) {
      _server.log?.call('update_draining_refused', {'op': op, 'app': app});
      answer({'ok': false, 'why': 'update_draining'});
      return;
    }
    final e = engine ??= _attach(_server.newEngine(app));
    final path = m['path'] as String?, context = m['context'] as String?;
    try {
      switch (op) {
        case 'watch':
          e.startProbing();
          _routes(e);
          answer();
        case 'can_record':
          answer({'ok': await e.canRecord()});
        case 'start':
          _activeOps++;
          final ok = await (_starting = e.startStreaming(context: context, savePath: path))
              .whenComplete(() => _activeOps--);
          answer({'ok': ok, 'why': ?e.startRefusal});
        case 'stop':
          await e.stopStreaming();
          answer();
        case 'cancel':
          await e.cancelStreaming();
          answer();
        case 'start_local':
          _activeOps++;
          final ok = await (_starting = e.startLocalCapture(savePath: path))
              .whenComplete(() => _activeOps--);
          answer({'ok': ok, 'why': ?e.startRefusal});
        case 'stop_local':
          answer({'path': await e.stopLocalCapture()});
        case 'transcribe':
          _activeOps++;
          final text = await e.transcribeFile(path!, context: context).whenComplete(() => _activeOps--);
          answer({'text': text});
        case 'settled':
          await e.recordingSettled;
          answer();
        case 'network_changed':
          e.onNetworkChanged();
        default:
          answer({'error': 'unknown request "$op"'});
      }
    } catch (error) {
      _server.log?.call('request_failed', {'op': op, 'error': '${error.runtimeType}'});
      answer({'error': '$error'});
    }
  }

  Map<String, Object?> _state(AsrService e) => encodeVoiceState(e, spoolPath: e.spoolPath);

  void _routes(AsrService e) => socket.send({'ev': 'routes', 'routes': encodeRoutes(e.routeSnapshot), 's': _state(e)});

  AsrService _attach(AsrService e) {
    void event(String name, [Map<String, Object?> fields = const {}]) =>
        socket.send({'ev': name, ...fields, 's': _state(e)});
    // The voice process already wired its own telemetry and credential refresh: both hear it.
    final ownTelemetry = e.onTelemetry;
    return e
      ..updateEndpointsIfChanged(_server._endpoints)
      ..onTelemetry = ((level, source, msg, ctx) {
        ownTelemetry?.call(level, source, msg, ctx);
        socket.send({'ev': 'telemetry', 'level': level, 'source': source, 'msg': msg, 'ctx': ctx});
      })
      ..onRouteSnapshot = ((_) => _routes(e))
      ..onEngineState = ((s) => socket.send({
            'ev': 'engine',
            'answer': s.answer.name,
            'retry_at': ?s.retryAt?.millisecondsSinceEpoch,
          }))
      ..onBytesTransmitted = ((n) => socket.send({'ev': 'tx', 'bytes': n}))
      ..onCaptureReady = (() => event('ready'))
      ..onCaptureStalled = (() => event('stalled'))
      // About 50 a second, for as long as the spool's ceiling lets a recording run.
      ..onAudioChunk = ((bytes, total, count, ms) => event('chunk', {'n': [bytes, total, count, ms]}))
      ..onPartialDelta = ((delta, full) => event('partial', {'delta': ?delta, 'full': full}))
      ..onFinal = ((text) => event('final', {'text': text}))
      ..onBlocked = ((reason) => event('blocked', {'reason': reason}))
      ..onDone = (() => event('done'));
  }

  /// The app went away. What it was recording is finished into the file it named, so its
  /// journal finds the audio when it is back; nothing is typed anywhere.
  Future<void> _gone() async {
    focused = offersContext = false;
    _asking?.complete(null);
    _asking = null;
    final e = engine;
    try {
      await _starting;
    } catch (_) {
      // It never started.
    }
    if (e != null && e.isRecording) {
      _server.log?.call('app_left_while_recording', {'app': app});
      try {
        await e.stopStreaming();
      } catch (error) {
        _server.log?.call('request_failed', {'op': 'stop', 'error': '${error.runtimeType}'});
      }
    }
    await e?.recordingSettled;
    e?.dispose();
    _server._peers.remove(this);
  }
}
