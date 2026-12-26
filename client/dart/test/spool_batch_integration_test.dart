import 'dart:io';
import 'dart:typed_data';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/record_recorder.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

/// End-to-end check that a multi-minute spooled capture reaches a real HTTP
/// batch endpoint as a correct, streamed multipart body.
///
/// Originally written against a parallel implementation of the spool (two agents
/// built `bound-media-memory` at once); kept on merge and re-pointed at this
/// one, because its coverage is the piece the unit tests genuinely lack. They
/// check the spool's bounds and the WAV's validity SEPARATELY and in isolation;
/// only this exercises capture → spool → WAV on disk → streamed POST → parsed
/// response as one path, which is where a wrong `contentLength` or a dropped
/// part would actually bite.
void main() {
  // AsrService touches the record plugin's MethodChannel on construction.
  TestWidgetsFlutterBinding.ensureInitialized();
  // ...but that binding also stubs HttpClient to 400 every request; this test
  // talks to a real loopback server.
  HttpOverrides.global = null;
  // AsrService constructs an AudioRecorder, whose plugin has no implementation
  // under `flutter test`. This test never records; stub the channel so the
  // service can be built.
  TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
      .setMockMethodCallHandler(
    const MethodChannel('com.llfbandit.record/messages'),
    (call) async => null,
  );

  test('spooled capture streams to the batch endpoint as a valid WAV', () async {
    final tempDir = await Directory.systemTemp.createTemp('asr_e2e_');
    addTearDown(() async {
      if (await tempDir.exists()) await tempDir.delete(recursive: true);
    });

    // A server that echoes back what it received, so we can assert the body.
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    int? declaredLength;
    late Uint8List received;
    server.listen((request) async {
      if (request.uri.path.contains('health')) {
        request.response.statusCode = 200;
        await request.response.close();
        return;
      }
      declaredLength = request.contentLength;
      final builder = BytesBuilder();
      await for (final chunk in request) {
        builder.add(chunk);
      }
      received = builder.takeBytes();
      request.response.headers.contentType = ContentType.json;
      request.response.write('{"text":"hello world"}');
      await request.response.close();
    });
    addTearDown(() => server.close(force: true));

    // ~3 minutes of 32 KB/s PCM16 mono.
    final spool = await AudioSpool.open('e2e', root: tempDir);
    addTearDown(spool.dispose);
    const chunkCount = 3 * 60 * 32000 ~/ 3200;
    for (var i = 0; i < chunkCount; i++) {
      final chunk = Uint8List(3200);
      for (var b = 0; b < chunk.length; b += 64) {
        chunk[b] = (i + b) & 0xff;
      }
      expect(spool.append(chunk), i);
    }
    final pcmBytes = chunkCount * 3200;
    expect(spool.spooledBytes, pcmBytes);
    // 3 minutes of audio, and RAM still holds only the tail — the whole point.
    expect(spool.hotBytes, lessThanOrEqualTo(AudioSpool.defaultHotTailBytes));

    final wav = File('${tempDir.path}/e2e.wav');
    expect(
      await spool.writeWav(wav, AsrWireProtocol.wavHeader(spool.spooledBytes)),
      isTrue,
    );
    expect(await wav.length(), pcmBytes + 44);

    final service = AsrService(recorder: RecordPackageRecorder());
    addTearDown(service.stopProbing);
    service.endpoints = [
      AsrEndpoint('127.0.0.1', server.port),
    ];

    // The picker only ranks endpoints it has seen respond to /health.
    await service.debugProbeAllForTest();

    final text = await service.transcribeFile(wav.path, context: 'ctx');
    expect(text, 'hello world');

    // The hub saw a well-formed, correctly-sized multipart body. The declared
    // length matching the received bytes is what proves the request stayed
    // non-chunked while streaming from disk.
    expect(declaredLength, received.length);
    expect(received.length, greaterThan(pcmBytes));
    final head = String.fromCharCodes(received.take(200));
    expect(head, contains('filename="recording.wav"'));
    expect(head, contains('Content-Type: audio/wav'));
    expect(String.fromCharCodes(received.skip(received.length - 200)),
        contains('name="context"'));
  }, timeout: const Timeout(Duration(seconds: 60)));
}
