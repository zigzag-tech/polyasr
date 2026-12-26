import 'dart:io';

import 'package:asr_client/asr_client.dart';
import 'package:asr_client/record_recorder.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List _chunk(int len, int fill) =>
    Uint8List.fromList(List<int>.filled(len, fill));

void main() {
  final binding = TestWidgetsFlutterBinding.ensureInitialized();

  // AsrService builds an AudioRecorder, which reaches for the record plugin.
  // These tests exercise the spool only, so stub the channel out.
  const recordChannel = MethodChannel('com.llfbandit.record/messages');

  setUpAll(() {
    binding.defaultBinaryMessenger.setMockMethodCallHandler(
      recordChannel,
      (call) async => null,
    );
  });

  tearDownAll(() {
    binding.defaultBinaryMessenger
        .setMockMethodCallHandler(recordChannel, null);
  });

  late Directory root;
  late AsrService service;

  setUp(() async {
    root = await Directory.systemTemp.createTemp('asr_service_spool_test');
    service = AsrService(recorder: RecordPackageRecorder());
    service.debugConfigureSpoolForTest(
      root: root,
      ceilingBytes: 2048,
      hotTailBytes: 512,
    );
  });

  tearDown(() async {
    await service.debugDisposeSpoolForTest();
    if (await root.exists()) await root.delete(recursive: true);
  });

  test('captured audio is spooled to disk, not retained in RAM', () async {
    await service.debugOpenSpoolForTest('session-a');
    final spool = service.debugSpool!;

    for (var i = 0; i < 8; i++) {
      expect(service.debugAppendChunkForTest(_chunk(128, i)), i);
    }

    expect(spool.chunkCount, 8);
    expect(spool.spooledBytes, 8 * 128);
    expect(spool.hotBytes, lessThanOrEqualTo(512));
    expect(await spool.file.exists(), isTrue);
    // Chunks that aged out of the tail are still recoverable for replay.
    expect(await spool.chunkAt(0), _chunk(128, 0));
  });

  test('append reports the ceiling instead of growing past it', () async {
    await service.debugOpenSpoolForTest('session-b');
    final spool = service.debugSpool!;

    var accepted = 0;
    for (var i = 0; i < 100; i++) {
      if (service.debugAppendChunkForTest(_chunk(256, i)) != null) accepted++;
    }

    // 2048-byte ceiling / 256-byte chunks = 8 accepted, the rest refused.
    expect(accepted, 8);
    expect(spool.atCeiling, isTrue);
    expect(spool.spooledBytes, lessThanOrEqualTo(2048));
  });

  test('opening a new session disposes the previous spool file', () async {
    await service.debugOpenSpoolForTest('session-c');
    final first = service.debugSpool!.file;
    service.debugAppendChunkForTest(_chunk(64, 1));

    await service.debugOpenSpoolForTest('session-d');
    final second = service.debugSpool!.file;

    expect(await first.exists(), isFalse, reason: 'prior spool must not leak');
    expect(second.path, isNot(first.path));
    expect(service.debugSpool!.chunkCount, 0);
  });

  test('disposing the spool removes it from disk', () async {
    await service.debugOpenSpoolForTest('session-e');
    final file = service.debugSpool!.file;
    service.debugAppendChunkForTest(_chunk(64, 1));

    await service.debugDisposeSpoolForTest();

    expect(service.debugSpool, isNull);
    expect(await file.exists(), isFalse);
  });

  test('appending with no open spool is a no-op, not a crash', () {
    expect(service.debugAppendChunkForTest(_chunk(64, 1)), isNull);
  });
}
