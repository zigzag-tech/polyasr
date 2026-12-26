/// The ASR wire protocol: binary audio framing and WAV assembly.
///
/// A pure codec — no service state, no I/O beyond building bytes — which is why
/// it lives here rather than in `asr_client.dart`. It is the one part of the
/// client both the engine and the relay have to agree with byte-for-byte, and
/// The relay passthrough meters the PCM bytes after this header.
library;

import 'dart:typed_data';

import 'dictation_session.dart' show kAsrProtocolV2;

class AsrWireProtocol {
  /// Version stamped into every binary audio frame header. The FRAMING has not
  /// changed between v1 and v2 — only the JSON control messages gained
  /// `finalCapturedSeq`/`recognizedThroughSeq` — so this stays 1 and a v2
  /// server keeps accepting v1 frames byte-for-byte.
  static const int protocolVersion = 1;

  /// Highest control-message version this client offers on `start`. A server
  /// that does not understand it echoes v1 in its ack and the client stays on
  /// v1 semantics. See [kAsrProtocolV1].
  static const int controlProtocolVersion = kAsrProtocolV2;

  static const int audioFrameHeaderBytes = 16;
  static const int _frameMagicB = 0x42; // B
  static const int _frameMagicA = 0x41; // A
  static const int _frameMagicS = 0x53; // S
  static const int _frameMagicR = 0x52; // R

  const AsrWireProtocol._();

  static Uint8List audioFrame(int seq, Uint8List data) {
    final frame = Uint8List(audioFrameHeaderBytes + data.length);
    frame[0] = _frameMagicB;
    frame[1] = _frameMagicA;
    frame[2] = _frameMagicS;
    frame[3] = _frameMagicR;
    frame[4] = protocolVersion;
    frame[5] = 1; // audio
    frame[6] = 0;
    frame[7] = 0;
    ByteData.view(frame.buffer).setUint64(8, seq, Endian.big);
    frame.setRange(audioFrameHeaderBytes, frame.length, data);
    return frame;
  }

  /// The 44-byte PCM16LE WAV header for a payload of [totalPcmLen] bytes.
  /// Split out so the streaming spool writer and the in-memory builder below
  /// emit byte-identical headers.
  static Uint8List wavHeader(
    int totalPcmLen, {
    int sampleRate = 16000,
    int channels = 1,
  }) {
    const bitsPerSample = 16;
    final byteRate = sampleRate * channels * bitsPerSample ~/ 8;
    final blockAlign = channels * bitsPerSample ~/ 8;

    final header = ByteData(44);
    header.setUint32(0, 0x52494646, Endian.big); // "RIFF"
    header.setUint32(4, 36 + totalPcmLen, Endian.little);
    header.setUint32(8, 0x57415645, Endian.big); // "WAVE"
    header.setUint32(12, 0x666D7420, Endian.big); // "fmt "
    header.setUint32(16, 16, Endian.little);
    header.setUint16(20, 1, Endian.little); // PCM
    header.setUint16(22, channels, Endian.little);
    header.setUint32(24, sampleRate, Endian.little);
    header.setUint32(28, byteRate, Endian.little);
    header.setUint16(32, blockAlign, Endian.little);
    header.setUint16(34, bitsPerSample, Endian.little);
    header.setUint32(36, 0x64617461, Endian.big); // "data"
    header.setUint32(40, totalPcmLen, Endian.little);
    return header.buffer.asUint8List();
  }

  static Uint8List wavFromPcm16leChunks(
    Iterable<Uint8List> chunks, {
    int sampleRate = 16000,
    int channels = 1,
  }) {
    final materialized = chunks.toList(growable: false);
    var totalPcmLen = 0;
    for (final chunk in materialized) {
      totalPcmLen += chunk.length;
    }
    if (totalPcmLen == 0) return Uint8List(0);

    final builder = BytesBuilder(copy: false);
    builder.add(
      wavHeader(totalPcmLen, sampleRate: sampleRate, channels: channels),
    );
    for (final chunk in materialized) {
      builder.add(chunk);
    }
    return builder.takeBytes();
  }
}