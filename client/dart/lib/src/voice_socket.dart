import 'dart:async';
import 'dart:collection';
import 'dart:convert';
import 'dart:io';

/// Raised when the messages change shape. Each side names its own on connecting.
const int kVoiceLinkVersion = 1;

/// Closed, refused, or never there. What the app shows when the voice process is gone.
class VoiceLinkDown implements Exception {
  const VoiceLinkDown(this.why);
  final String why;

  @override
  String toString() => why;
}

/// One JSON object per line over a Unix socket. `call` waits for the answer with the same
/// number; everything else the other side sends goes to [onEvent], in order.
class VoiceSocket {
  VoiceSocket._(this._socket) {
    _socket.cast<List<int>>().transform(utf8.decoder).transform(const LineSplitter()).listen(
          (line) {
            _lines.add(line);
            if (!_reading) unawaited(_read());
          },
          onError: (Object _) => close(),
          onDone: close,
          cancelOnError: true,
        );
    // A write to a closed socket reports here and nowhere else; reading sees the close too.
    _socket.done.then((_) => close(), onError: (Object _) => close());
  }

  factory VoiceSocket.accepted(Socket socket) => VoiceSocket._(socket);

  static Future<VoiceSocket> connect(String path) async {
    try {
      return VoiceSocket._(await Socket.connect(InternetAddress(path, type: InternetAddressType.unix), 0));
    } on SocketException catch (e) {
      throw VoiceLinkDown('the voice service is not running (${e.osError?.message ?? e.message})');
    }
  }

  static Future<VoiceSocket> connectTcp(int port) async {
    try {
      return VoiceSocket._(
        await Socket.connect(InternetAddress.loopbackIPv4, port).timeout(const Duration(seconds: 3)),
      );
    } on SocketException catch (e) {
      throw VoiceLinkDown('the voice service is not running (${e.osError?.message ?? e.message})');
    } on TimeoutException {
      throw const VoiceLinkDown('the voice service did not answer in time');
    }
  }

  final Socket _socket;
  final _waiting = <int, Completer<Map<String, Object?>>>{};
  final _closed = Completer<void>();
  final _lines = Queue<String>();
  bool _reading = false;
  int _next = 0;

  /// The hold-to-talk key the voice process named when greeted.
  String? holdKey;

  void Function(Map<String, Object?> message)? onEvent;
  Future<void> get closed => _closed.future;
  bool get isClosed => _closed.isCompleted;

  void send(Map<String, Object?> message) {
    if (isClosed) return;
    _socket.writeln(jsonEncode(message, toEncodable: (v) => '$v'));
  }

  Future<Map<String, Object?>> call(String op, [Map<String, Object?> args = const {}]) {
    if (isClosed) throw const VoiceLinkDown('the voice service closed the connection');
    final id = ++_next;
    final answer = _waiting[id] = Completer();
    send({'op': op, 'id': id, ...args});
    return answer.future;
  }

  /// One at a time, and whoever waited for an answer acts on it before the next event is
  /// heard: "recording started" must not arrive after the first audio.
  Future<void> _read() async {
    _reading = true;
    while (_lines.isNotEmpty) {
      if (_onLine(_lines.removeFirst())) await Future<void>.delayed(Duration.zero);
    }
    _reading = false;
  }

  bool _onLine(String line) {
    final Map<String, Object?> message;
    try {
      message = (jsonDecode(line) as Map).cast<String, Object?>();
    } catch (_) {
      // Not our protocol: nothing after this can be trusted.
      close();
      return false;
    }
    final answered = _waiting.remove(message['re']);
    onEvent?.call(message);
    answered?.complete(message);
    return answered != null;
  }

  void close() {
    if (_closed.isCompleted) return;
    _closed.complete();
    _socket.destroy();
    for (final c in _waiting.values) {
      c.completeError(const VoiceLinkDown('the voice service stopped'));
    }
    _waiting.clear();
  }
}

/// Owner-only JSON file holding the loopback `{port, token}` of a voice service on a
/// platform without Unix sockets (Windows). Same directory as `routes.json`.
String voiceLinkTcpInfoPath({Map<String, String>? environment, bool? windows}) {
  final env = environment ?? Platform.environment;
  final isWindows = windows ?? Platform.isWindows;
  final base = env['XDG_STATE_HOME'] ?? (isWindows ? '${env['USERPROFILE']}/.local/state' : '${env['HOME']}/.local/state');
  return '$base/benchday-voice/link.json';
}
