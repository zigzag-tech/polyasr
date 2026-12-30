import 'dart:typed_data';

import 'ports.dart';

/// One microphone for everything in the voice process: the key and each connected app.
/// A start while another holds it is refused with the holder's name, never queued.
class SharedMicrophone {
  String? _holder;
  String? get holder => _holder;

  RecorderPort port(RecorderPort recorder, {required String holder}) => _HeldRecorder(this, recorder, holder);
}

class _HeldRecorder extends RecorderPort {
  _HeldRecorder(this._mic, this._inner, this._name);

  final SharedMicrophone _mic;
  final RecorderPort _inner;
  final String _name;
  bool _mine = false;

  @override
  bool get isSupported => _inner.isSupported;

  @override
  Future<bool> hasPermission() => _inner.hasPermission();

  @override
  Future<Stream<Uint8List>> startStream() async {
    final other = _mic._holder;
    // The stall watchdog re-opens a microphone it already holds.
    if (other != null && !_mine) throw MicrophoneBusy(other);
    _mic._holder = _name;
    _mine = true;
    try {
      return await _inner.startStream();
    } catch (_) {
      _release();
      rethrow;
    }
  }

  @override
  Future<void> stop() async {
    try {
      await _inner.stop();
    } finally {
      _release();
    }
  }

  void _release() {
    if (_mine) _mic._holder = null;
    _mine = false;
  }

  @override
  void dispose() {
    _release();
    _inner.dispose();
  }
}
