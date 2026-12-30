// A real ASR engine on a real socket, with the three misbehaviours that cost
// users words.
//
// The package-level tests drive `AsrService` through an injected transport,
// which proves the ORDERING. What they cannot show is the client against a real
// WebSocket with real framing and real timing — and every defect this fixture
// exists for is one where the wire looked healthy:
//
//   dropFinal        the engine answers and the answer never lands. The socket
//                    reports nothing wrong. This is the 54s dictation
//                    (session 054546-ws-9e2fee7e): a final emitted at +13s,
//                    delivered at +54s after a full re-upload.
//   omitCoverage     a final with no `recognizedThroughSeq`, which the client
//                    used to accept as complete under the v1 assumption.
//   shortCoverage    a final whose frontier is behind what the client captured
//                    — an engine that decoded less than it received.
//
// Speaks the real protocol: `BASR`-framed binary audio in, JSON control out,
// `ack`/`started`/`partial`/`final`/`done`, and a stop-result cache keyed by
// stopId so a reissued stop replays rather than re-decoding (polyasr's
// `stop_result_is_fresh`, which is what makes the cheap recovery possible).
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

class LaneFakeAsrEngine {
  LaneFakeAsrEngine._(this._server);

  final HttpServer _server;
  final List<Map<String, Object?>> received = [];
  final _sockets = <WebSocket>{};
  bool _dead = false;

  /// Swallow the next `final` instead of sending it. The stop is still
  /// processed and cached, so a reissue can replay it.
  bool dropFinal = false;

  /// Never answer a stop at all, and cache nothing — so even a reissue gets
  /// silence. The engine is up, the socket is fine, and the utterance is owed
  /// forever: the case recovery has to bound rather than wait out.
  bool neverAnswer = false;

  /// Answer without a coverage frontier at all.
  bool omitCoverage = false;

  /// Answer with a frontier behind the client's captured frontier.
  int? shortCoverageBy;

  /// Lose audio frames from this seq on until the client RESUMES: the shape of
  /// a relay backlog that has not delivered the tail when the stop lands. The
  /// engine answers with what it has — an uncovered final, which (as polyasr
  /// must) it does not cache, so a resumed stop is decoded afresh.
  int? withholdAudioFromSeq;

  /// Send one partial when an audio frame at or past this seq arrives (none
  /// when null): the first partial the client's route ranking is fed by.
  int? partialFromSeq;
  bool _partialSent = false;

  /// Answer `start` with `warming` first, as Harmony does while the engine loads.
  bool warmOnStart = false;

  /// What the engine "recognized", for whatever it is asked.
  String transcript = 'the whole utterance';

  /// Control protocol echoed on `started`. 1 means "cannot prove coverage".
  int control = 2;

  /// Stop results, keyed by stopId — the cache a reissue hits.
  final Map<String, Map<String, Object?>> stopCache = {};

  /// How many times each stopId was asked for.
  final Map<String, int> stopAttempts = {};

  int highestContiguousSeq = -1;

  /// Plain HTTP requests — a batch re-upload of the whole recording.
  int httpRequests = 0;

  static Future<LaneFakeAsrEngine> start() async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    final engine = LaneFakeAsrEngine._(server);
    engine._serve();
    return engine;
  }

  Uri get wsUri => Uri.parse('ws://127.0.0.1:${_server.port}/ws/transcribe');
  int get port => _server.port;

  void _serve() {
    _server.listen((HttpRequest request) async {
      if (!WebSocketTransformer.isUpgradeRequest(request)) {
        httpRequests++;
        request.response.statusCode = HttpStatus.badRequest;
        await request.response.close();
        return;
      }
      final socket = await WebSocketTransformer.upgrade(request);
      _sockets.add(socket);
      socket.listen((dynamic data) {
        if (data is List<int>) {
          _onAudio(socket, Uint8List.fromList(data));
        } else if (data is String) {
          _onControl(socket, json.decode(data) as Map<String, dynamic>);
        }
      }, onError: (_) {}, onDone: () {});
    });
  }

  void _send(WebSocket socket, Map<String, Object?> msg) {
    if (!_dead && socket.readyState == WebSocket.open) socket.add(json.encode(msg));
  }

  void _onAudio(WebSocket socket, Uint8List frame) {
    // `AsrWireProtocol.audioFrame`: 'BASR', version, type, 2 pad, seq (u64 BE).
    if (frame.length < 16) return;
    if (String.fromCharCodes(frame.sublist(0, 4)) != 'BASR') return;
    final seq = ByteData.sublistView(frame, 8, 16).getUint64(0, Endian.big);
    final withheld = withholdAudioFromSeq;
    if (withheld != null && seq >= withheld) return;
    if (seq == highestContiguousSeq + 1) highestContiguousSeq = seq;
    _send(socket, {'type': 'ack', 'ackSeq': highestContiguousSeq});
    final from = partialFromSeq;
    if (from != null && seq >= from && !_partialSent) {
      _partialSent = true;
      _send(socket, {'type': 'partial', 'partial': transcript});
    }
  }

  void _onControl(WebSocket socket, Map<String, dynamic> msg) {
    received.add(msg);
    final type = msg['type'] as String?;
    switch (type) {
      case 'start':
      case 'resume':
        if (type == 'resume') withholdAudioFromSeq = null;
        if (warmOnStart && type == 'start') {
          _send(socket, {'type': 'warming', 'elapsedMs': 0, 'expectedMs': 2000});
        }
        _send(socket, {
          'type': type == 'resume' ? 'resumed' : 'started',
          'sessionId': msg['sessionId'],
          'ackSeq': highestContiguousSeq,
          'control': control,
        });
      case 'stop':
        final stopId = msg['stopId'] as String? ?? '';
        stopAttempts[stopId] = (stopAttempts[stopId] ?? 0) + 1;
        final captured = (msg['finalCapturedSeq'] as num?)?.toInt() ??
            highestContiguousSeq + 1;
        if (neverAnswer) return;
        final cached = stopCache[stopId];
        if (cached != null) {
          // A reissued stop is answered from the cache, not re-decoded.
          _send(socket, cached);
          _send(socket, {'type': 'done', 'stopId': stopId});
          return;
        }
        final held = highestContiguousSeq + 1;
        final wanted = captured - (shortCoverageBy ?? 0);
        final coverage = omitCoverage ? null : (held < wanted ? held : wanted);
        final result = <String, Object?>{
          'type': 'final',
          'sessionId': msg['sessionId'],
          'stopId': stopId,
          'final': transcript,
          'recognizedThroughSeq': ?coverage,
        };
        // Only a result covering the stop's frontier is replayable; an
        // uncovered one would answer every reissue with the same hole.
        if (coverage != null && coverage >= captured) stopCache[stopId] = result;
        if (dropFinal) {
          // The engine finished and the answer never leaves. Nothing about the
          // socket says so — which is the whole point.
          return;
        }
        _send(socket, result);
        _send(socket, {'type': 'done', 'stopId': stopId});
    }
  }

  /// The server goes away: nothing answers here, and every open dictation is cut off.
  /// [close] alone leaves upgraded sockets open.
  Future<void> die() async {
    _dead = true;
    await close();
    for (final s in _sockets) {
      unawaited(s.close());
    }
  }

  Future<void> close() async {
    await _server.close(force: true);
  }
}
