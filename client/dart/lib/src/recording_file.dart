/// Turning a session spool into the WAV other tiers act on.
///
/// Its own file because the WRITE is now on the ordinary dictation path — the
/// recording is materialized when the capture frontier freezes, so the hub
/// handoff has something to hand off while recognition is still outstanding —
/// and because "exists" and "complete" have to be the same fact for a consumer
/// that POSTs whatever it finds.
library;

import 'dart:io';

import 'audio_spool.dart';
import 'wire_protocol.dart';

/// Write [spool] to [path] as a WAV, atomically.
///
/// Via a temporary name and a rename: the handoff pump POSTs this file as soon
/// as it appears, and a half-written recording would be handed off as a whole
/// one. A rename within the directory is the cheapest way to make appearing and
/// being finished the same event.
///
/// Returns true when the file is in place. Never throws — a recording we could
/// not write is a degraded path, not a failed dictation.
Future<bool> materializeRecording(
  AudioSpool spool,
  String path, {
  void Function(String message)? log,
}) async {
  if (spool.spooledBytes == 0) return false;
  final part = File('$path.part');
  try {
    final wrote = await spool.writeWav(
      part,
      AsrWireProtocol.wavHeader(spool.spooledBytes),
    );
    if (!wrote) return false;
    await part.rename(path);
    log?.call('Saved audio: $path (${spool.spooledBytes + 44} bytes)');
    return true;
  } catch (e) {
    log?.call('Failed to save audio: $e');
    try {
      if (await part.exists()) await part.delete();
    } catch (_) {
      // The outbox sweep is the backstop for a stranded temp file.
    }
    return false;
  }
}

/// Serializes one session's recording writes.
///
/// The stop no longer waits for the WAV — it is written while the engine
/// finalizes — so a later write (cancel, recovery-blocked) can start while the
/// first is still streaming. Two writers of one `.part` file would corrupt it,
/// and disposing the spool under a write would truncate it; both wait on
/// [idle].
class RecordingWriter {
  Future<void> _last = Future<void>.value();

  /// Completes when every write queued so far has finished.
  Future<void> get idle => _last;

  Future<void> write(
    AudioSpool? spool,
    String? path, {
    void Function(String message)? log,
  }) {
    final next = _last.then((_) async {
      if (spool == null || path == null) return;
      await materializeRecording(spool, path, log: log);
    });
    _last = next;
    return next;
  }
}
