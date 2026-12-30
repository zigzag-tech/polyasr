/// One multipart POST of a recorded WAV to an engine's batch endpoint.
///
/// Extracted from `AsrService` as a MOVE, not a rewrite: the request shape —
/// field names, boundary format, and the explicit non-chunked `contentLength`
/// that keeps the upload streamed rather than buffered — is byte-identical to
/// what it was inside the service.
///
/// It returns a RESULT rather than reaching back into the service, because the
/// endpoint bookkeeping it used to do inline (quarantine, capability refresh,
/// success recording) is picker state and belongs to the caller. That also
/// makes the one thing this file does testable without an AsrService.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'asr_endpoint.dart';
import 'audio_spool.dart';
import 'wire_protocol.dart';

/// What a batch POST learned, for a caller that owns the picker.
class BatchPostResult {
  /// The transcript, when the engine returned one.
  final String? text;

  /// HTTP status, when there was a response at all.
  final int? statusCode;

  /// The exception text, when the attempt never got a response.
  final String? error;

  /// Bytes actually put on the wire, for TX attribution (retries counted).
  final int bytesSent;

  /// The relay's opaque `request_id` from a refusal body, when it sent one.
  final String? requestId;

  /// The service answered `unavailable` (no engine can serve right now): the
  /// endpoint is reachable and is not a path failure.
  final bool serviceUnavailable;

  /// Its `Retry-After`, seconds, when it named one.
  final int? retryAfterS;

  const BatchPostResult({
    this.text,
    this.statusCode,
    this.error,
    this.bytesSent = 0,
    this.requestId,
    this.serviceUnavailable = false,
    this.retryAfterS,
  });

  bool get ok => text != null;

  /// A stale relay capability token — refresh routes rather than quarantine.
  bool get capabilityRejected =>
      (statusCode == 401 || statusCode == 403);
}

/// The public refusal vocabulary's `unavailable` (`{"error":"unavailable"}`),
/// which the speech router and the relays send when no engine can serve now.
bool isServiceUnavailableRefusal(int status, String body) {
  if (status != 503) return false;
  try {
    return (json.decode(body) as Map<String, dynamic>)['error'] == 'unavailable';
  } catch (_) {
    return false;
  }
}

/// `request_id` from a relay refusal body (`{"error":..,"request_id":".."}`);
/// null for anything else, so a foreign body cannot inject text.
String? requestIdFromRefusal(String body) {
  try {
    final id = (json.decode(body) as Map<String, dynamic>)['request_id'];
    return id is String && RegExp(r'^[A-Za-z0-9._-]{1,64}$').hasMatch(id)
        ? id
        : null;
  } catch (_) {
    return null;
  }
}

const Duration _maxConnect = Duration(seconds: 10);

/// A `direct` route is a LAN/mesh address: it answers in milliseconds from a
/// network that reaches it and never answers from one that does not. Waiting
/// the full [_maxConnect] on each of three such engines spent 30 s of one
/// dictation's recovery on hosts the phone could not reach (phone log
/// 1793666295712); a relay route keeps the long wait because it may be slow.
const Duration _maxDirectConnect = Duration(seconds: 3);

/// How long to wait for a TCP connection to [ep] inside [remaining].
Duration batchConnectTimeout(AsrEndpoint ep, Duration remaining) {
  final cap = ep.route == 'direct' ? _maxDirectConnect : _maxConnect;
  return remaining < cap ? remaining : cap;
}

const Duration _minStageBudget = Duration(milliseconds: 1);
const Duration _defaultPostBudget = Duration(seconds: 60);

/// Outer cleanup grace around an injected `post` callback that ignores its
/// timeout. Network I/O inside [postWavToBatchEndpoint] already stops at its
/// `timeout` (`postBudget`), so this guard never extends network I/O and stays
/// inside `_runBatchRecovery`'s `remaining + 8s` outer backstop.
const Duration _postCallbackGrace = Duration(seconds: 3);

/// Endpoint order for ONE batch pass: deduplicated by endpoint id (never POST
/// an endpoint id twice in a pass), endpoints NOT in service-unavailable
/// cooldown first, and the cooldown list used only when every candidate is
/// cooling (defensive fallback; the inter-pass sleep already waits for at
/// least one cooldown to expire). [deprioritize] goes last ONLY when it is in
/// that chosen list — never re-inserted when cooling or filtered out.
List<AsrEndpoint> orderBatchPassEndpoints(
  List<AsrEndpoint> ranked,
  Map<String, DateTime> unavailableUntil, {
  AsrEndpoint? deprioritize,
  DateTime? now,
}) {
  final moment = now ?? DateTime.now();
  final seen = <String>{};
  final base = <AsrEndpoint>[];
  for (final ep in ranked) {
    if (seen.add(ep.id)) base.add(ep);
  }
  final ready = base
      .where((e) => !(unavailableUntil[e.id]?.isAfter(moment) ?? false))
      .toList();
  final ordered = ready.isNotEmpty ? ready : base;
  final depId = deprioritize?.id;
  final depMatches = depId == null
      ? const <AsrEndpoint>[]
      : ordered.where((e) => e.id == depId).toList();
  return <AsrEndpoint>[
    ...ordered.where((e) => e.id != depId),
    if (depMatches.isNotEmpty) depMatches.last,
  ];
}

/// POST [wavFile] to [ep]'s batch endpoint, streaming the file into the body.
///
/// [timeout] bounds the WHOLE attempt — connect, upload stream, response
/// headers and response body — not just the headers. A server that sends
/// headers and then stalls must not hold batch recovery open indefinitely.
/// The per-call `HttpClient` is force-closed on every exit path.
Future<BatchPostResult> postWavToBatchEndpoint(
  AsrEndpoint ep,
  File wavFile, {
  String? context,
  Duration timeout = const Duration(seconds: 60),
  void Function(int bytes)? onBytesTransmitted,
}) async {
  if (timeout <= Duration.zero) {
    return const BatchPostResult(
        error: 'batch budget exhausted before request start');
  }
  final clock = Stopwatch()..start();
  Duration remaining() {
    final left = timeout - clock.elapsed;
    return left > _minStageBudget ? left : _minStageBudget;
  }

  final client = HttpClient();
  try {
    final boundary =
        '----DartBoundary${DateTime.now().millisecondsSinceEpoch}';
    // Inside what is left of the budget: a fixed 10 s connect to a dead host
    // was spent outside it, so a sequence of them ran the budget out before
    // any endpoint that could answer was reached (phone log 1790366282124).
    client.connectionTimeout = batchConnectTimeout(ep, remaining());
    final request = await client.postUrl(ep.batchUri).timeout(remaining());
    final bearer = ep.bearerToken;
    if (bearer != null) {
      request.headers.set(HttpHeaders.authorizationHeader, 'Bearer $bearer');
    }
    request.headers.set(
      'Content-Type',
      'multipart/form-data; boundary=$boundary',
    );

    final prologue = <List<int>>[
      utf8.encode('--$boundary\r\n'),
      utf8.encode(
        'Content-Disposition: form-data; name="file"; '
        'filename="recording.wav"\r\n',
      ),
      utf8.encode('Content-Type: audio/wav\r\n\r\n'),
    ];

    final epilogue = <List<int>>[];
    if (context != null && context.isNotEmpty) {
      epilogue.add(utf8.encode('\r\n--$boundary\r\n'));
      epilogue.add(utf8.encode(
        'Content-Disposition: form-data; name="context"\r\n\r\n',
      ));
      epilogue.add(utf8.encode(context));
    }
    epilogue.add(utf8.encode('\r\n--$boundary--\r\n'));

    final wavLen = await wavFile.length().timeout(remaining());
    var totalLen = wavLen;
    for (final part in prologue) {
      totalLen += part.length;
    }
    for (final part in epilogue) {
      totalLen += part.length;
    }
    request.contentLength = totalLen;
    onBytesTransmitted?.call(totalLen);

    for (final part in prologue) {
      request.add(part);
    }
    await request.addStream(wavFile.openRead()).timeout(remaining());
    for (final part in epilogue) {
      request.add(part);
    }

    final response = await request.close().timeout(remaining());
    if (response.statusCode == 200) {
      final responseBody = await response
          .transform(utf8.decoder)
          .join()
          .timeout(remaining());
      final data = json.decode(responseBody) as Map<String, dynamic>;
      return BatchPostResult(
        text: data['text'] as String?,
        statusCode: 200,
        bytesSent: totalLen,
      );
    }
    final refusal = await response
        .transform(utf8.decoder)
        .join()
        .timeout(remaining());
    return BatchPostResult(
      statusCode: response.statusCode,
      bytesSent: totalLen,
      requestId: requestIdFromRefusal(refusal),
      serviceUnavailable:
          isServiceUnavailableRefusal(response.statusCode, refusal),
      retryAfterS:
          int.tryParse(response.headers.value(HttpHeaders.retryAfterHeader) ?? ''),
    );
  } catch (e) {
    return BatchPostResult(error: e.toString());
  } finally {
    client.close(force: true);
  }
}

/// Walk the ranked endpoints with ONE WAV, inside one budget.
///
/// The budget covers the SEQUENCE. Each endpoint POST bounds connect, upload,
/// headers and body inside [postWavToBatchEndpoint]; this walk adds a bounded
/// grace around each `post` callback and stops starting posts once [deadline]
/// passes (which is how one dictation once spent 65 s finalizing). Paired with
/// `postWavToBatchEndpoint` here because "try these endpoints" and "post to
/// one" are the same concern at two scales.
///
/// The WAV is assembled from the spool and deleted afterwards; the spool-dir
/// orphan sweep is the backstop for a crash in between.
Future<String?> postWavAcrossEndpoints({
  required AudioSpool spool,
  required List<AsrEndpoint> ranked,
  required Future<String?> Function(AsrEndpoint, File, Duration?) post,
  AsrEndpoint? deprioritize,
  DateTime? deadline,
  Map<String, DateTime> unavailableUntil = const {},
  void Function(String message)? log,
  void Function(AsrEndpoint ep)? onBudgetSpent,
}) async {
  File? wav;
  try {
    wav = File('${spool.file.path}.wav');
    if (!await spool.writeWav(
        wav, AsrWireProtocol.wavHeader(spool.spooledBytes))) {
      return null;
    }
    log?.call('HTTP fallback: sending ${await wav.length()} bytes');

    final tryOrder =
        orderBatchPassEndpoints(ranked, unavailableUntil, deprioritize: deprioritize);
    for (final ep in tryOrder) {
      if (deadline != null && !DateTime.now().isBefore(deadline)) {
        onBudgetSpent?.call(ep);
        return null;
      }
      final remaining = deadline?.difference(DateTime.now());
      var postBudget = remaining ?? _defaultPostBudget;
      if (postBudget > _defaultPostBudget) postBudget = _defaultPostBudget;
      final text = await post(ep, wav, postBudget).timeout(
        (postBudget > Duration.zero ? postBudget : Duration.zero) +
            _postCallbackGrace,
        onTimeout: () {
          onBudgetSpent?.call(ep);
          log?.call('HTTP fallback: POST on $ep exceeded its budget plus grace');
          return null;
        },
      );
      if (text != null) return text;
    }
    return null;
  } finally {
    try {
      if (wav != null && await wav.exists()) await wav.delete();
    } catch (_) {
      // The spool-dir orphan sweep is the backstop.
    }
  }
}
