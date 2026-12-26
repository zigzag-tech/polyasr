part of '../asr_client.dart';

extension _BatchTranscription on AsrService {
  /// Shared batch transcription core: try each ranked endpoint, then one retry
  /// after a capability-token refresh (the China-cellular relay case). Takes a
  /// file so the body streams instead of being held in memory.
  Future<String?> _transcribeWavFile(File wavFile, {String? context}) async {
    for (final ep in _ranked()) {
      final text = await _httpBatchOn(ep, wavFile, context: context);
      if (text != null) {
        _telemetry('info', 'asr.batch', 'transcribe_batch_done', {
          'ep': ep.toString(),
          'chars': text.trim().length,
        });
        return text;
      }
    }
    // If a relay rejected a stale capability token, _httpBatchOn kicked off a
    // route refresh. Await it (briefly) and retry once with the fresh token so
    // the queued audio actually lands instead of being dropped.
    final refresh = _capabilityRefresh;
    if (refresh != null) {
      await refresh.timeout(const Duration(seconds: 6), onTimeout: () {});
      _telemetry('info', 'asr.batch', 'transcribe_retry_after_refresh', {
        'bytes': await wavFile.length(),
      });
      for (final ep in _ranked()) {
        final text = await _httpBatchOn(ep, wavFile, context: context);
        if (text != null) {
          _telemetry('info', 'asr.batch', 'transcribe_batch_done', {
            'ep': ep.toString(),
            'chars': text.trim().length,
            'after_refresh': true,
          });
          return text;
        }
      }
    }
    return null;
  }

  /// Post one WAV and fold what it learned back into the picker.
  ///
  /// The request itself lives in `src/batch_post.dart`; what stays here is the
  /// endpoint bookkeeping, which is this service's state and not the POST's.
  Future<String?> _httpBatchOn(AsrEndpoint ep, File wavFile,
      {String? context, Duration? timeout}) async {
    final hasContext = context != null && context.isNotEmpty;
    _telemetry('info', 'asr.batch', 'http_batch_begin', {
      'ep': ep.toString(),
      'bytes': await wavFile.length(),
      'has_context': hasContext,
    });
    final result = await postWavToBatchEndpoint(
      ep,
      wavFile,
      context: context,
      timeout: timeout ?? const Duration(seconds: 60),
      onBytesTransmitted: (b) => onBytesTransmitted?.call(b),
    );
    if (result.ok) {
      _currentEndpoint = ep;
      _recordEndpointSuccess(ep);
      _telemetry('info', 'asr.batch', 'http_batch_ok', {
        'ep': ep.toString(),
        'chars': result.text?.trim().length ?? 0,
      });
      return result.text;
    }
    _batchAttemptFailed = true;
    _batchFailure.add(
        ep.id,
        result.error != null
            ? result.error!
            : 'status ${result.statusCode}'
                '${result.requestId != null ? ' rid ${result.requestId}' : ''}');
    if (result.error != null) {
      _telemetry('warn', 'asr.batch', 'http_batch_failed', {
        'ep': ep.toString(),
        'error': result.error,
      });
      _recordAsrPathFailure(ep, 'http_batch_failed:${result.error}');
      developer.log(
        'HTTP fallback on $ep failed: ${result.error}',
        name: 'AsrService',
      );
      return null;
    }
    _noteRequestId(result.requestId);
    _telemetry('warn', 'asr.batch', 'http_batch_status', {
      'ep': ep.toString(),
      'status': result.statusCode,
    });
    if (result.capabilityRejected && ep.route == 'regional_relay') {
      _handleCapabilityRejected(ep, 'http_batch_status:${result.statusCode}');
    } else if (result.serviceUnavailable) {
      // Reachable; the service said no engine can serve yet. Not a path
      // failure: recovery retries it (src/harmony_answer.dart).
      _harmony.batchRefusal = result.retryAfterS ?? 0;
    } else {
      _recordAsrPathFailure(ep, 'http_batch_status:${result.statusCode}');
    }
    developer.log(
      'HTTP fallback on $ep returned ${result.statusCode}',
      name: 'AsrService',
    );
    return null;
  }

}
