/// One in-flight speech-route (node credential) refresh per route set.
///
/// Every trigger that needs a fresh manifest (dictation start, prefetch at
/// pointer-down, the connect path's expired-token guard, resume, the expiry
/// timer, a node 401) goes through [run]: when a fetch is pending the caller
/// JOINS it instead of issuing a second hub round trip (2026-11-11: the mic
/// tap's fetch and the connect's fetch were 0.3 s apart and the connect then
/// waited for its own). The pending fetch keeps the first trigger's reason.
class SpeechRouteFlight {
  Future<void>? _pending;
  String? _reason;

  bool get inFlight => _pending != null;

  /// The first trigger's reason while a fetch is pending, else null.
  String? get reason => _reason;

  /// Run [fetch] unless one is pending; either way complete when the (shared)
  /// fetch does. [onJoin] receives the pending fetch's reason when this call
  /// joined rather than started.
  Future<void> run(String reason, Future<void> Function() fetch,
      {void Function(String firstReason)? onJoin}) {
    final pending = _pending;
    if (pending != null) {
      onJoin?.call(_reason!);
      return pending;
    }
    _reason = reason;
    final f = () async {
      try {
        await fetch();
      } finally {
        _pending = null;
        _reason = null;
      }
    }();
    _pending = f;
    return f;
  }
}
