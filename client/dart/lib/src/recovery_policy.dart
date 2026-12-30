/// Recovery decisions that turn on what the engine had, kept pure so the
/// orderings in `asr_client.dart` can be asserted without a socket.
library;

/// Whether the engine answered a stop without every captured chunk.
///
/// [ackedSeq] is the highest contiguous seq the engine acknowledged (inclusive);
/// [finalCapturedSeq] is the frozen frontier, a COUNT. An uncovered final with
/// audio missing is a delivery gap — a relay backlog, a reconnect — that a
/// resumed stop can close by re-sending the tail. With every chunk
/// acknowledged, the hole is in the engine's decoder and only batch covers it.
bool engineLackedAudio(int ackedSeq, int finalCapturedSeq) =>
    ackedSeq + 1 < finalCapturedSeq;

/// How much longer the no-partial watchdog must wait, or null to fire now.
///
/// Its premise is "the user spoke and nothing came back", so it measures from
/// speech onset. Counting from transport-up failed a user over to another
/// engine — replaying every chunk — for tapping the mic and pausing to think.
Duration? noPartialWatchdogRemaining({
  required DateTime? speechOnsetAt,
  required DateTime now,
  required Duration delay,
}) {
  if (speechOnsetAt == null) return delay;
  final waited = now.difference(speechOnsetAt);
  return waited >= delay ? null : delay - waited;
}

/// Audio the engine has not acknowledged, past which its path is the bottleneck.
///
/// Field, 2026-12-13 (phone log b1939c2a): a relay 3.3 s away acknowledged 37
/// of 291 chunks by the flush. Everything after was spent on audio the phone
/// still held: a 4 s drain wait, an uncovered final, a 5 s reissue over the
/// same path, then the whole recording re-uploaded elsewhere, 49 s in all.
/// Four seconds is well past what a working route holds in flight (the
/// unacked window is about 2.5 s of audio) and far short of that case.
const Duration kPathBacklogLimit = Duration(seconds: 4);

/// Minimum wall-clock silence of audio ack progress before a backlogged route
/// is left. Must exceed the router's 5 s warm pre-partial failover so the
/// router fails over its own upstream first instead of the client tearing down
/// a socket whose engine is being replaced (unacked audio crosses 4 s after
/// only ~2 s of stall once the 2 s send window fills).
const Duration kPathBacklogAckStall = Duration(seconds: 8);

/// A `warming` frame younger than this on the current route exempts a
/// backlogged socket. Recency-based so replacement loads AFTER a partial are
/// protected too, matching the router's ~3 s warming heartbeat cadence.
const Duration kPathBacklogWarmingGrace = Duration(seconds: 10);

/// Milliseconds of captured audio after [ackedSeq] (inclusive, -1 for none),
/// out of [capturedChunks] chunks totalling [capturedBytes] at
/// [bytesPerSecond]. Chunks vary in size by device, so this scales by the
/// capture's own mean.
int unackedAudioMs({
  required int ackedSeq,
  required int capturedChunks,
  required int capturedBytes,
  required int bytesPerSecond,
}) {
  final missing = capturedChunks - (ackedSeq + 1);
  if (missing <= 0 || capturedChunks <= 0) return 0;
  return capturedBytes * missing * 1000 ~/ (capturedChunks * bytesPerSecond);
}
