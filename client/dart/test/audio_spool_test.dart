import 'dart:io';
import 'dart:typed_data';

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

Uint8List _chunk(int len, int fill) =>
    Uint8List.fromList(List<int>.filled(len, fill));

void main() {
  late Directory root;

  setUp(() async {
    root = await Directory.systemTemp.createTemp('asr_spool_test');
  });

  tearDown(() async {
    if (await root.exists()) await root.delete(recursive: true);
  });

  Future<AudioSpool> openSpool({
    String id = 'session-1',
    int ceilingBytes = 4096,
    int hotTailBytes = 1024,
  }) =>
      AudioSpool.open(
        id,
        root: root,
        ceilingBytes: ceilingBytes,
        hotTailBytes: hotTailBytes,
      );

  group('ceiling', () {
    test('refuses the chunk that would cross the ceiling and latches', () async {
      final spool = await openSpool(ceilingBytes: 1000);
      addTearDown(spool.dispose);

      expect(spool.append(_chunk(400, 1)), 0);
      expect(spool.append(_chunk(400, 2)), 1);
      expect(spool.atCeiling, isFalse);

      // 400 + 400 + 400 > 1000 — refused rather than truncated.
      expect(spool.append(_chunk(400, 3)), isNull);
      expect(spool.atCeiling, isTrue);
      expect(spool.spooledBytes, 800);
      expect(spool.chunkCount, 2);
    });

    test('stays latched: no further chunk is accepted after the ceiling',
        () async {
      final spool = await openSpool(ceilingBytes: 1000);
      addTearDown(spool.dispose);
      spool.append(_chunk(900, 1));
      expect(spool.append(_chunk(200, 2)), isNull);
      // A chunk that would still fit is refused too — the session is over.
      expect(spool.append(_chunk(10, 3)), isNull);
      expect(spool.chunkCount, 1);
    });

    test('accepts a chunk landing exactly on the ceiling', () async {
      final spool = await openSpool(ceilingBytes: 1000);
      addTearDown(spool.dispose);
      expect(spool.append(_chunk(1000, 1)), 0);
      expect(spool.atCeiling, isFalse);
      expect(spool.spooledBytes, 1000);
    });
  });

  group('hot tail', () {
    test('stays bounded across a long session', () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 1024);
      addTearDown(spool.dispose);

      for (var i = 0; i < 200; i++) {
        expect(spool.append(_chunk(256, i % 251)), i);
        expect(spool.hotBytes, lessThanOrEqualTo(1024));
      }
      expect(spool.chunkCount, 200);
      expect(spool.spooledBytes, 200 * 256);
      // 200 chunks captured, only the tail resident.
      expect(spool.hotBytes, lessThanOrEqualTo(1024));
    });

    test('evicted chunks leave the tail but stay readable from disk', () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 512);
      addTearDown(spool.dispose);

      for (var i = 0; i < 20; i++) {
        spool.append(_chunk(256, i));
      }
      // Oldest is long gone from RAM...
      expect(spool.hotChunk(0), isNull);
      // ...but readable by offset, byte-exact.
      expect(await spool.chunkAt(0), _chunk(256, 0));
      // Newest is served from the tail without touching disk.
      expect(spool.hotChunk(19), isNotNull);
    });

    test('a single chunk larger than the tail budget is still retained',
        () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 100);
      addTearDown(spool.dispose);
      spool.append(_chunk(4096, 7));
      expect(spool.hotChunk(0), isNotNull,
          reason: 'never evict the only chunk — the live path needs it');
    });
  });

  group('replay', () {
    test('every chunk reads back byte-exact and in order, beyond the tail',
        () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 512);
      addTearDown(spool.dispose);

      final written = <Uint8List>[];
      for (var i = 0; i < 60; i++) {
        final c = _chunk(128 + (i % 7), i % 251);
        written.add(c);
        spool.append(c);
      }

      for (var i = 0; i < written.length; i++) {
        expect(await spool.chunkAt(i), written[i], reason: 'seq $i');
      }
    });

    test('unknown seqs read as null', () async {
      final spool = await openSpool();
      addTearDown(spool.dispose);
      spool.append(_chunk(16, 1));
      expect(await spool.chunkAt(-1), isNull);
      expect(await spool.chunkAt(1), isNull);
    });

    test('reads see chunks appended after an earlier read flushed', () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 64);
      addTearDown(spool.dispose);

      spool.append(_chunk(128, 1));
      expect(await spool.chunkAt(0), _chunk(128, 1));
      spool.append(_chunk(128, 2));
      spool.append(_chunk(128, 3));
      expect(await spool.chunkAt(1), _chunk(128, 2));
      expect(await spool.chunkAt(2), _chunk(128, 3));
    });
  });

  group('writeWav', () {
    test('emits a valid header and the exact PCM payload', () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 128);
      addTearDown(spool.dispose);

      final pcm = <int>[];
      for (var i = 0; i < 40; i++) {
        final c = _chunk(256, i % 251);
        pcm.addAll(c);
        spool.append(c);
      }

      final dest = File('${root.path}${Platform.pathSeparator}out.wav');
      final wrote =
          await spool.writeWav(dest, AsrWireProtocol.wavHeader(spool.spooledBytes));
      expect(wrote, isTrue);

      final bytes = await dest.readAsBytes();
      expect(bytes.length, 44 + pcm.length);
      expect(String.fromCharCodes(bytes.sublist(0, 4)), 'RIFF');
      expect(String.fromCharCodes(bytes.sublist(8, 12)), 'WAVE');
      expect(String.fromCharCodes(bytes.sublist(36, 40)), 'data');

      final view = ByteData.sublistView(bytes);
      expect(view.getUint32(4, Endian.little), 36 + pcm.length);
      expect(view.getUint32(40, Endian.little), pcm.length);
      expect(view.getUint16(22, Endian.little), 1); // mono
      expect(view.getUint32(24, Endian.little), 16000); // sample rate
      expect(bytes.sublist(44), pcm);
    });

    test('matches the in-memory builder byte-for-byte', () async {
      final spool = await openSpool(ceilingBytes: 1 << 20, hotTailBytes: 64);
      addTearDown(spool.dispose);

      final chunks = [_chunk(100, 1), _chunk(100, 2), _chunk(100, 3)];
      for (final c in chunks) {
        spool.append(c);
      }

      final dest = File('${root.path}${Platform.pathSeparator}cmp.wav');
      await spool.writeWav(
          dest, AsrWireProtocol.wavHeader(spool.spooledBytes));

      expect(
        await dest.readAsBytes(),
        AsrWireProtocol.wavFromPcm16leChunks(chunks),
      );
    });

    test('an empty spool writes nothing', () async {
      final spool = await openSpool();
      addTearDown(spool.dispose);
      final dest = File('${root.path}${Platform.pathSeparator}empty.wav');
      expect(await spool.writeWav(dest, AsrWireProtocol.wavHeader(0)), isFalse);
    });

    test('a failed PCM stream leaves NO header-only file behind', () async {
      // The production shape (2026-08-31): the header is written before the
      // payload, so a spool file deleted mid-write once left a 44-byte WAV
      // that every tier mistook for audio.
      final spool = await openSpool();
      spool.append(_chunk(256, 7));
      await spool.flush();
      await spool.file.delete(); // the racing dispose

      final dest = File('${root.path}${Platform.pathSeparator}partial.wav');
      await expectLater(
        spool.writeWav(dest, AsrWireProtocol.wavHeader(spool.spooledBytes)),
        throwsA(anything),
      );
      expect(await dest.exists(), isFalse,
          reason: 'the partial WAV is cleaned up');
      await spool.dispose();
    });
  });

  group('lifecycle', () {
    test('dispose deletes the spool file and is idempotent', () async {
      final spool = await openSpool();
      spool.append(_chunk(64, 1));
      final file = spool.file;
      expect(await file.exists(), isTrue);

      await spool.dispose();
      expect(await file.exists(), isFalse);
      await spool.dispose(); // must not throw
      expect(spool.append(_chunk(64, 2)), isNull);
    });

    test('a new session for the same id starts from an empty spool', () async {
      final a = await openSpool(id: 'dup');
      a.append(_chunk(64, 1));
      await a.dispose();

      final b = await openSpool(id: 'dup');
      addTearDown(b.dispose);
      expect(b.chunkCount, 0);
      expect(b.spooledBytes, 0);
    });

    test('session ids are sanitized into a single spool file', () async {
      final spool = await openSpool(id: '../../etc/passwd');
      addTearDown(spool.dispose);
      // Separators are neutralized, so the spool cannot escape its directory.
      expect(spool.file.parent.path, AudioSpool.spoolDir(root).path);
      expect(spool.file.uri.pathSegments.last, '.._.._etc_passwd.pcm');
    });
  });

  group('sweepOrphans', () {
    test('deletes spools older than maxAge, keeps recent ones', () async {
      final dir = AudioSpool.spoolDir(root);
      await dir.create(recursive: true);
      final old = File('${dir.path}${Platform.pathSeparator}old.pcm');
      final fresh = File('${dir.path}${Platform.pathSeparator}fresh.pcm');
      final oldWav = File('${dir.path}${Platform.pathSeparator}old.wav');
      await old.writeAsBytes([1, 2, 3]);
      await fresh.writeAsBytes([4, 5, 6]);
      await oldWav.writeAsBytes([7, 8, 9]);

      final now = DateTime.now();
      await old.setLastModified(now.subtract(const Duration(hours: 30)));
      await oldWav.setLastModified(now.subtract(const Duration(hours: 30)));
      await fresh.setLastModified(now.subtract(const Duration(hours: 1)));

      final swept = await AudioSpool.sweepOrphans(root: root, now: now);

      expect(swept, 2, reason: 'the stale .pcm and its transient .wav');
      expect(await old.exists(), isFalse);
      expect(await oldWav.exists(), isFalse, reason: 'fallback WAVs leak too');
      expect(await fresh.exists(), isTrue);
    });

    test('leaves unrelated files alone', () async {
      final dir = AudioSpool.spoolDir(root);
      await dir.create(recursive: true);
      final other = File('${dir.path}${Platform.pathSeparator}notes.txt');
      await other.writeAsBytes([1]);
      await other.setLastModified(
        DateTime.now().subtract(const Duration(days: 9)),
      );

      expect(await AudioSpool.sweepOrphans(root: root), 0);
      expect(await other.exists(), isTrue);
    });

    test('a missing spool dir sweeps zero rather than throwing', () async {
      expect(await AudioSpool.sweepOrphans(root: root), 0);
    });
  });
}
