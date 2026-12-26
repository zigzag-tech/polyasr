/// Deterministic recorder + transport doubles.
///
/// Every defect this change fixes is an ORDERING between the microphone and the
/// socket — speech before the handshake, stop during connect, a drop after stop,
/// a straggler after batch recovery won. Against a real `AudioRecorder` and a
/// real WebSocket none of those orderings can be chosen, which is exactly why
/// they shipped unnoticed. These doubles make each one a single line in a test.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:asr_client/asr_client.dart';

class FakeRecorder implements RecorderPort {
  /// A fake mic works wherever the test runs. The real one answers for the
  /// `record` package's platform reach; keeping that answer on the port is what
  /// lets this suite run on a Linux host at all.
  @override
  bool get isSupported => true;

  StreamController<Uint8List>? _controller;

  bool permissionGranted = true;
  bool startThrows = false;
  bool started = false;
  bool stopped = false;
  int startCount = 0;

  /// Frames the platform pipeline was holding internally and only releases when
  /// the recorder is told to stop. Dropping these is the original "last couple
  /// of words" bug, so drain has to see them BEFORE the frontier freezes.
  final List<Uint8List> pendingTail = [];

  @override
  Future<bool> hasPermission() async => permissionGranted;

  @override
  Future<Stream<Uint8List>> startStream() async {
    if (startThrows) throw StateError('mic unavailable');
    started = true;
    startCount++;
    final controller = StreamController<Uint8List>();
    _controller = controller;
    return controller.stream;
  }

  @override
  Future<void> stop() async {
    stopped = true;
    final controller = _controller;
    if (controller == null || controller.isClosed) return;
    for (final chunk in pendingTail) {
      controller.add(chunk);
    }
    pendingTail.clear();
    // Let the added events reach the listener before onDone.
    await Future<void>.delayed(Duration.zero);
    await controller.close();
    _controller = null;
  }

  @override
  void dispose() {
    _controller?.close();
    _controller = null;
  }

  /// The user speaks.
  void emit(Uint8List chunk) => _controller?.add(chunk);

  /// The platform ends the stream on its own mid-dictation (audio focus lost,
  /// another app took the mic) — nobody asked the recorder to stop.
  Future<void> endStreamUnprompted() async {
    final controller = _controller;
    _controller = null;
    await controller?.close();
  }
}

class FakeTransport implements AsrTransportChannel {
  final Uri uri;
  final _readyCompleter = Completer<void>();
  final _messages = StreamController<dynamic>.broadcast();

  /// Everything the client put on the wire, in order.
  final List<Object> sent = [];
  bool closed = false;

  FakeTransport(this.uri);

  @override
  Future<void> get ready => _readyCompleter.future;

  @override
  Stream<dynamic> get messages => _messages.stream;

  @override
  void send(Object data) => sent.add(data);

  @override
  Future<void> close() async {
    if (closed) return;
    closed = true;
    await _messages.close();
  }

  // --- test control -------------------------------------------------------

  /// The socket finishes opening. Holding this back is "speech during connect".
  void open() {
    if (!_readyCompleter.isCompleted) _readyCompleter.complete();
  }

  void failToOpen(Object error) {
    if (!_readyCompleter.isCompleted) _readyCompleter.completeError(error);
  }

  void deliver(Map<String, Object?> message) => _messages.add(jsonEncode(message));

  /// The socket drops.
  Future<void> drop() => close();

  /// JSON control messages the client sent, decoded.
  List<Map<String, Object?>> get controlMessages => sent
      .whereType<String>()
      .map((s) => jsonDecode(s) as Map<String, Object?>)
      .toList();

  Map<String, Object?>? controlOfType(String type) {
    for (final m in controlMessages) {
      if (m['type'] == type) return m;
    }
    return null;
  }

  /// Audio-frame sequence numbers received, in wire order. Duplicates and gaps
  /// are the whole point of asserting on this.
  List<int> get audioSeqs => sent
      .whereType<Uint8List>()
      .map((f) => ByteData.view(f.buffer, f.offsetInBytes)
          .getUint64(8, Endian.big))
      .toList();
}

/// Records transports as they are created so a test can decide when each one
/// opens, what it answers, and when it drops.
class FakeTransportFactory {
  final List<FakeTransport> created = [];

  /// Opens each new transport immediately unless a test wants to hold it.
  bool autoOpen = true;

  AsrTransportChannel call(Uri uri) {
    final transport = FakeTransport(uri);
    created.add(transport);
    if (autoOpen) transport.open();
    return transport;
  }

  FakeTransport get latest => created.last;
}

Uint8List pcm(int bytes, [int fill = 1]) =>
    Uint8List.fromList(List<int>.filled(bytes, fill));

/// Spin the event loop until [condition] holds, or fail the caller's await.
Future<void> pumpUntil(
  bool Function() condition, {
  Duration timeout = const Duration(seconds: 5),
  String? label,
}) async {
  final deadline = DateTime.now().add(timeout);
  while (!condition()) {
    if (DateTime.now().isAfter(deadline)) {
      throw StateError('pumpUntil timed out${label == null ? '' : ': $label'}');
    }
    await Future<void>.delayed(const Duration(milliseconds: 2));
  }
}
