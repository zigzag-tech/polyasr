/// Bounded, retrying uploader for desktop voice `asr_outcomes` events.
/// Pure `dart:io` (`dart compile exe` safe); `HttpClient` uses the environment proxy.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import '../asr_client.dart';

class VoiceOutcomeReporter {
  VoiceOutcomeReporter({
    required Future<({String hub, String token})> Function() credentials,
    required void Function(String event, [Map<String, Object?> fields]) log,
    HttpClient Function()? clientFactory,
    int maxBuffer = 50,
    int flushBatch = 20,
    Duration batchDelay = const Duration(seconds: 3),
  })  : _credentials = credentials,
        _log = log,
        _clientFactory = clientFactory ?? (() => HttpClient()..connectionTimeout = const Duration(seconds: 6)),
        _maxBuffer = maxBuffer,
        _flushBatch = flushBatch,
        _batchDelay = batchDelay;

  final Future<({String hub, String token})> Function() _credentials;
  final void Function(String event, [Map<String, Object?> fields]) _log;
  final HttpClient Function() _clientFactory;
  final int _maxBuffer;
  final int _flushBatch;
  final Duration _batchDelay;

  final List<Map<String, dynamic>> _buffer = [];
  late final String _prefix = '${DateTime.now().microsecondsSinceEpoch.toRadixString(36)}${math.Random().nextInt(1 << 30).toRadixString(36)}';
  int _seq = 0;
  int _failures = 0;
  Timer? _timer;
  bool _flushing = false;
  bool _closed = false;

  int get pending => _buffer.length;

  void record(Map<String, Object?> event, {required bool immediate}) {
    if (_closed) return;
    final e = Map<String, dynamic>.from(event)
      ..['ts'] ??= DateTime.now().millisecondsSinceEpoch
      ..['id'] ??= 'voice:$_prefix:${_seq++}';
    _buffer.add(e);
    if (_buffer.length > _maxBuffer) {
      final removed = _buffer.removeAt(0);
      _log('outcome_dropped', {'dropped_id': '${removed['id']}', 'pending': _buffer.length});
    }
    if (immediate) {
      _timer?.cancel();
      _timer = null;
      unawaited(flushNow());
    } else {
      _timer ??= Timer(_batchDelay, () {
        _timer = null;
        unawaited(flushNow());
      });
    }
  }

  Future<void> flushNow() async {
    if (_flushing || _closed || _buffer.isEmpty) return;
    _flushing = true;
    final batch = List<Map<String, dynamic>>.from(_buffer.take(_flushBatch), growable: false);
    final ids = {for (final e in batch) e['id']};
    try {
      final c = await _credentials();
      final httpBase = _httpBase(c.hub);
      final client = _clientFactory();
      try {
        final req = await client.postUrl(Uri.parse('$httpBase/v1/asr/outcomes')).timeout(const Duration(seconds: 8));
        req.headers.contentType = ContentType.json;
        req.headers.set(HttpHeaders.authorizationHeader, 'Bearer ${c.token}');
        req.add(utf8.encode(jsonEncode({'events': batch})));
        final res = await req.close().timeout(const Duration(seconds: 15));
        final body = await utf8.decodeStream(res).timeout(const Duration(seconds: 10));
        if (res.statusCode < 200 || res.statusCode >= 300) {
          throw HttpException('HTTP ${res.statusCode}: ${body.substring(0, math.min(80, body.length))}');
        }
      } finally {
        client.close(force: true);
      }
      _buffer.removeWhere((e) => ids.contains(e['id']));
      _failures = 0;
      if (_buffer.isNotEmpty) _scheduleNext(Duration(milliseconds: 150));
    } catch (e) {
      _failures++;
      _log('outcome_upload_failed', {'pending': _buffer.length, 'attempt': _failures, 'error': redactBatchFailure('$e')});
      _scheduleNext(_backoff);
    } finally {
      _flushing = false;
    }
  }

  Duration get _backoff {
    final seconds = _batchDelay.inSeconds < 5 ? 5 : _batchDelay.inSeconds;
    final shift = _failures.clamp(0, 4);
    final mult = 1 << shift;
    return Duration(seconds: math.min(60, seconds * mult));
  }

  void _scheduleNext(Duration delay) {
    if (_closed || _timer != null) return;
    _timer = Timer(delay, () {
      _timer = null;
      unawaited(flushNow());
    });
  }

  String _httpBase(String hub) {
    if (hub.startsWith('wss://')) return 'https://${hub.substring(6)}';
    if (hub.startsWith('ws://')) return 'http://${hub.substring(5)}';
    return hub.endsWith('/') ? hub.substring(0, hub.length - 1) : hub;
  }

  void dispose() {
    _closed = true;
    _timer?.cancel();
  }
}
