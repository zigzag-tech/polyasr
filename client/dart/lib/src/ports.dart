/// Injection seams for the two things a dictation test cannot otherwise
/// control: the microphone and the socket.
///
/// The races this change exists to fix are all *orderings* — speech arriving
/// before the handshake completes, stop landing mid-connect, a disconnect after
/// stop, a straggler final after batch recovery won. None of them are
/// reproducible against a real `AudioRecorder` and a real `WebSocketChannel`,
/// which is why they shipped. These ports let a test hold the handshake open
/// while producing PCM, or complete it after stop, deterministically.
///
/// Production implementations are thin wrappers; no behavior lives here. The
/// microphone's is in `record_recorder.dart`, because it needs a Flutter plugin
/// and this file must load without one.
library;

import 'dart:async';
import 'dart:typed_data';

import 'package:web_socket_channel/io.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

/// The microphone.
abstract class RecorderPort {
  /// Whether this recorder can capture on this host AT ALL.
  ///
  /// Separate from [hasPermission], which is about the USER's answer. The
  /// platform question belongs here, on the port that knows the answer, rather
  /// than as a `Platform.isLinux` guard inside the service: with the guard in
  /// the service, every lifecycle test on a Linux host was rejected before it
  /// created a transport — 14 of them, permanently red and read as flaky.
  bool get isSupported => true;

  Future<bool> hasPermission();

  /// Opens the mic and returns its PCM16LE @16kHz mono stream.
  Future<Stream<Uint8List>> startStream();

  /// Stops the mic. The returned future completes when the device has been
  /// told to stop; the stream's own `onDone` is what signals that its final
  /// buffered frames have been delivered.
  Future<void> stop();

  void dispose();
}

/// The one microphone is taken. Reads as a sentence for the person.
class MicrophoneBusy implements Exception {
  const MicrophoneBusy(this.holder);
  final String holder;

  @override
  String toString() => 'The microphone is in use by $holder';
}

/// One ASR socket.
abstract class AsrTransportChannel {
  /// Completes when the socket is open, or throws.
  Future<void> get ready;

  Stream<dynamic> get messages;

  void send(Object data);

  Future<void> close();
}

/// Opens a channel to [uri]. Injected so a test can decide *when* the socket
/// becomes ready — the difference between "speech during connect" being a
/// modeled path and being an untested one.
typedef AsrTransportFactory = AsrTransportChannel Function(Uri uri);

/// Like [AsrTransportFactory] for a node route, which needs a bearer header on
/// the upgrade request (a node token is never carried in the URL).
typedef AsrAuthedTransportFactory = AsrTransportChannel Function(
  Uri uri,
  Map<String, String> headers,
);

class WebSocketAsrTransport implements AsrTransportChannel {
  final WebSocketChannel _channel;

  WebSocketAsrTransport(Uri uri) : _channel = WebSocketChannel.connect(uri);

  WebSocketAsrTransport.withHeaders(Uri uri, Map<String, String> headers)
      : _channel = IOWebSocketChannel.connect(uri, headers: headers);

  @override
  Future<void> get ready => _channel.ready;

  @override
  Stream<dynamic> get messages => _channel.stream;

  @override
  void send(Object data) => _channel.sink.add(data);

  @override
  Future<void> close() async {
    try {
      await _channel.sink.close();
    } catch (_) {
      // Closing an already-dead socket is not an error worth propagating into
      // the capture path.
    }
  }
}

AsrTransportChannel defaultAsrTransportFactory(Uri uri) =>
    WebSocketAsrTransport(uri);

AsrTransportChannel defaultAsrAuthedTransportFactory(
  Uri uri,
  Map<String, String> headers,
) => WebSocketAsrTransport.withHeaders(uri, headers);
