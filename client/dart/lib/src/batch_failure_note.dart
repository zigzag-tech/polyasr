/// Why a batch recovery attempt failed, as a bounded, secret-free line.
///
/// Build 3583 `uncovered_final` rows could not be explained because the batch
/// exception text stayed in client telemetry. This carries "which endpoint, what
/// failed" to `asr_outcomes.batch_error` (operator-only). INSTRUMENTATION ONLY:
/// nothing here gates or changes recovery.
library;

/// Hard cap on the stored text (the hub clamps to the same bound).
const int kBatchFailureMaxChars = 200;

final _url = RegExp(r'[a-zA-Z][a-zA-Z0-9+.-]*://\S+');
final _authHeader = RegExp(
    r'(authorization|bearer|cookie|set-cookie)\s*[:=]?\s*\S+(\s+\S+)?',
    caseSensitive: false);
final _secretPair = RegExp(
    r'(token|key|secret|password|passwd|sig|signature|apikey|auth)[a-z_-]*\s*[=:]\s*\S+',
    caseSensitive: false);
final _tokenLike = RegExp(r'[A-Za-z0-9_\-+/=]{24,}');

/// Strips URLs, auth headers, key=value secrets and long token-like runs.
String redactBatchFailure(String text) {
  var out = text.replaceAll(_url, '<url>');
  out = out.replaceAll(_authHeader, '<redacted>');
  out = out.replaceAll(_secretPair, '<redacted>');
  out = out.replaceAll(_tokenLike, '<redacted>');
  return out.replaceAll(RegExp(r'\s+'), ' ').trim();
}

/// Accumulates one short entry per failed attempt, bounded in total.
class BatchFailureNote {
  String _text = '';

  /// The note so far, or null when no attempt failed.
  String? get text => _text.isEmpty ? null : _text;

  void reset() => _text = '';

  /// [endpoint] is the endpoint id; [detail] an exception's text (class plus
  /// message) or `status N`.
  void add(String? endpoint, String detail) {
    if (_text.length >= kBatchFailureMaxChars) return;
    final entry = redactBatchFailure('${endpoint ?? '?'}: $detail');
    final next = _text.isEmpty ? entry : '$_text | $entry';
    _text = next.length > kBatchFailureMaxChars
        ? next.substring(0, kBatchFailureMaxChars)
        : next;
  }
}
