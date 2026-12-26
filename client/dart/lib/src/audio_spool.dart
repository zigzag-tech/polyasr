import 'dart:collection';
import 'dart:io';
import 'dart:typed_data';

/// One PCM chunk retained in the in-memory hot tail.
class _HotChunk {
  final int seq;
  final Uint8List data;

  _HotChunk(this.seq, this.data);
}

/// A bounded, disk-backed spool holding one dictation session's PCM audio.
///
/// Two bounds, both enforced on the append path itself:
///
/// * [ceilingBytes] caps the spool file. [append] refuses the chunk that would
///   cross it and latches [atCeiling]; the caller finalizes the session through
///   the user-stop path, so captured audio is never silently dropped.
/// * [hotTailBytes] caps RAM. Every append evicts the oldest hot chunks until
///   the tail fits, so only recent audio stays resident.
///
/// Chunks older than the hot tail are served back from the file by offset
/// ([chunkAt]), which keeps retransmission and failover replay complete without
/// retaining the whole recording in memory.
class AudioSpool {
  /// ~8.3 minutes of continuous 32 KB/s PCM16 mono.
  static const int defaultCeilingBytes = 16 * 1024 * 1024;
  static const int defaultHotTailBytes = 512 * 1024;
  static const Duration orphanMaxAge = Duration(hours: 24);
  static const String dirName = 'asr_spool';

  final File file;
  final int ceilingBytes;
  final int hotTailBytes;

  final List<int> _offsets = <int>[];
  final List<int> _lengths = <int>[];
  final Queue<_HotChunk> _hot = Queue<_HotChunk>();

  IOSink? _sink;
  RandomAccessFile? _reader;
  int _hotBytes = 0;
  int _spooledBytes = 0;
  bool _atCeiling = false;
  bool _closed = false;
  bool _dirty = false;
  Future<void>? _flushing;

  AudioSpool._(this.file, this.ceilingBytes, this.hotTailBytes) {
    _sink = file.openWrite();
  }

  /// The directory spools live in, under [root] (defaults to the system temp
  /// dir). Callers pass an explicit [root] in tests.
  static Directory spoolDir([Directory? root]) => Directory(
        '${(root ?? Directory.systemTemp).path}${Platform.pathSeparator}$dirName',
      );

  /// Open a spool for [sessionId]. Creates the spool directory if needed.
  static Future<AudioSpool> open(
    String sessionId, {
    Directory? root,
    int ceilingBytes = defaultCeilingBytes,
    int hotTailBytes = defaultHotTailBytes,
  }) async {
    final dir = spoolDir(root);
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    final safeId = sessionId.replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_');
    final f = File('${dir.path}${Platform.pathSeparator}$safeId.pcm');
    if (await f.exists()) {
      await f.delete();
    }
    return AudioSpool._(f, ceilingBytes, hotTailBytes);
  }

  /// Number of chunks accepted so far. Chunk `seq` is in `[0, chunkCount)`.
  int get chunkCount => _offsets.length;

  /// Total PCM bytes accepted so far (the spool file's length once flushed).
  int get spooledBytes => _spooledBytes;

  /// True once a chunk has been refused because it would cross [ceilingBytes].
  bool get atCeiling => _atCeiling;

  /// Bytes currently resident in the hot tail. Never exceeds [hotTailBytes]
  /// except when a single chunk is itself larger than the tail budget.
  int get hotBytes => _hotBytes;

  /// Append [chunk] and return its seq, or null when the spool is at its
  /// ceiling (or closed) and the chunk was refused.
  int? append(Uint8List chunk) {
    if (_closed) return null;
    if (_atCeiling) return null;
    if (_spooledBytes + chunk.length > ceilingBytes) {
      _atCeiling = true;
      return null;
    }

    final seq = _offsets.length;
    _offsets.add(_spooledBytes);
    _lengths.add(chunk.length);
    _sink!.add(chunk);
    _spooledBytes += chunk.length;
    _dirty = true;

    _hot.addLast(_HotChunk(seq, chunk));
    _hotBytes += chunk.length;
    // Evict oldest-first so the tail covers the most recent audio — the chunks
    // the live stream is most likely to re-send.
    while (_hot.length > 1 && _hotBytes > hotTailBytes) {
      _hotBytes -= _hot.removeFirst().data.length;
    }
    return seq;
  }

  /// Synchronous hot-tail lookup: the chunk's bytes if still resident, else
  /// null. The live send path uses this to stay off the disk.
  Uint8List? hotChunk(int seq) {
    for (final c in _hot) {
      if (c.seq == seq) return c.data;
    }
    return null;
  }

  /// Read chunk [seq] back, from the hot tail if resident and otherwise from
  /// the spool file by offset. Returns null for an unknown seq.
  Future<Uint8List?> chunkAt(int seq) async {
    if (seq < 0 || seq >= _offsets.length) return null;
    final hot = hotChunk(seq);
    if (hot != null) return hot;
    if (_closed) return null;
    await flush();
    final reader = _reader ??= await file.open();
    await reader.setPosition(_offsets[seq]);
    return reader.read(_lengths[seq]);
  }

  /// Flush buffered appends so file reads see every accepted chunk.
  ///
  /// Serialized: the recording write and the cold-pump reader can flush at the
  /// same time now that the stop does not wait for the write, and an IOSink
  /// refuses a second flush while one is pending.
  Future<void> flush() async {
    while (_flushing != null) {
      await _flushing;
    }
    if (!_dirty || _closed) return;
    _dirty = false;
    final pending = _sink!.flush();
    _flushing = pending;
    try {
      await pending;
    } catch (_) {
      _dirty = true;
      rethrow;
    } finally {
      _flushing = null;
    }
  }

  /// Write the spooled PCM to [dest] as a WAV, streaming the payload rather
  /// than materializing the recording in memory. Returns false when empty.
  ///
  /// On a streaming failure the partial file is deleted: the header is written
  /// before the payload, so a crashed write used to leave a 44-byte
  /// header-only WAV that every downstream tier then mistook for audio
  /// (intent-asr-fast-fail-bad-audio). Existence of the file must imply it
  /// carries its frames.
  Future<bool> writeWav(File dest, Uint8List header) async {
    if (_spooledBytes == 0 || _closed) return false;
    await flush();
    final out = dest.openWrite();
    try {
      out.add(header);
      await out.addStream(file.openRead());
      await out.flush();
    } catch (_) {
      try {
        await out.close();
      } catch (_) {}
      try {
        if (await dest.exists()) await dest.delete();
      } catch (_) {}
      rethrow;
    }
    await out.close();
    return true;
  }

  /// Close the spool and delete its file. Idempotent.
  Future<void> dispose() async {
    if (_closed) return;
    _closed = true;
    _hot.clear();
    _hotBytes = 0;
    try {
      await _sink?.flush();
      await _sink?.close();
    } catch (_) {
      // A failed flush must not strand the delete below.
    }
    _sink = null;
    try {
      await _reader?.close();
    } catch (_) {}
    _reader = null;
    try {
      if (await file.exists()) await file.delete();
    } catch (_) {
      // Best effort — the orphan sweep is the backstop.
    }
  }

  /// Delete spool files older than [maxAge]. The backstop for spools stranded
  /// by a crash, so the directory stays bounded across sessions.
  static Future<int> sweepOrphans({
    Directory? root,
    Duration maxAge = orphanMaxAge,
    DateTime? now,
  }) async {
    final dir = spoolDir(root);
    if (!await dir.exists()) return 0;
    final cutoff = (now ?? DateTime.now()).subtract(maxAge);
    var swept = 0;
    try {
      await for (final entity in dir.list(followLinks: false)) {
        // `.pcm` spools plus the transient `.wav` the HTTP batch fallback
        // assembles beside them.
        final path = entity.path;
        if (entity is! File ||
            !(path.endsWith('.pcm') || path.endsWith('.wav'))) {
          continue;
        }
        try {
          final stat = await entity.stat();
          if (stat.modified.isBefore(cutoff)) {
            await entity.delete();
            swept++;
          }
        } catch (_) {
          // Racing with another sweep or an active session — skip.
        }
      }
    } catch (_) {
      // Unreadable spool dir must never break capture.
    }
    return swept;
  }
}
