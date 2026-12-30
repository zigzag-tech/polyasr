/// The authoritative dictation domain object.
///
/// One mic tap creates ONE [DictationSession]. Everything else — the service's
/// transport bookkeeping, the provider's Riverpod state, the composer's spinner
/// — is a projection of it. That is the point: the shipped code represented a
/// dictation as a single `AsrCaptureMode` enum plus a widget wait, and a single
/// enum cannot truthfully say "capturing while still connecting" or "stopped
/// locally, transport recovering, submit already requested". Those are exactly
/// the states where speech was lost.
///
/// Four axes move independently and are correlated only by identity:
///
///   [capture]      the local recorder + bounded spool    (device truth)
///   [transport]    the ASR protocol session              (network truth)
///   [recognition]  server results + coverage proof       (server truth)
///   [submission]   the durable operation journal         (intent truth)
///
/// Completeness is mechanical rather than inferred. Only complete PCM chunks the
/// spool DURABLY ACCEPTED get a sequence number; [finalCapturedSeq] freezes when
/// the recorder finishes draining; and a final transcript may satisfy the
/// pending submission only by proving `recognizedThroughSeq >= finalCapturedSeq`
/// for the same session and stop identity. Text that looks complete is not
/// evidence that the recorder's last buffered frames were in it.
///
/// Backs `openspec/specs/dictation-recognition-lifecycle` and is model-checked
/// by `specs/tla/DictationLifecycle.tla`.
library;

import 'dart:async';

import 'voice_engine.dart';

/// Local recorder lifecycle. Independent of any network state.
enum CaptureState {
  /// Permission/recorder startup. NOT "capturing" — the UI must not claim
  /// speech is being recorded here.
  arming,

  /// At least one PCM chunk has been durably accepted by the spool.
  capturing,

  /// Stop requested; the recorder is flushing its final buffered frames. The
  /// frontier is not frozen yet.
  draining,

  /// Drained. [DictationSession.finalCapturedSeq] is frozen and can never
  /// advance again for this generation.
  stopped,

  /// The recorder or spool failed. The utterance is not fully owned.
  failed,
}

/// ASR transport lifecycle. A dictation is perfectly valid with no transport.
enum TransportState { idle, connecting, streaming, recovering, closed, unavailable }

/// Server recognition lifecycle, gated on coverage rather than on text.
enum RecognitionState { empty, partial, finalizing, complete, failed }

/// The durable submit intent, owned by the operation journal — never by a
/// widget's lifetime.
enum SubmissionState {
  editing,
  requested,
  waitingTranscript,
  ready,
  delivering,
  delivered,
  blocked,
}

/// Who is allowed to produce the accepted final for this generation. Ownership
/// transfer is atomic; streaming and batch never race.
enum FinalizationOwner { none, streaming, batch }

/// Why a candidate final did not win the arbitration gate. Every rejection is
/// observable — silently dropping a result is how the "last couple of words"
/// bug stayed invisible.
enum FinalRejection {
  /// Different dictation, session, or stop identity.
  staleIdentity,

  /// Capture has not been drained, so there is no frozen frontier to cover.
  frontierNotFrozen,

  /// `recognizedThroughSeq` is behind `finalCapturedSeq` — the server has not
  /// recognized audio we know we captured.
  uncovered,

  /// A v2 server returned a final with no coverage field at all.
  coverageMissing,

  /// A promoted partial / timeout-synthesized result. Never eligible.
  synthetic,

  /// Empty transcript.
  empty,

  /// The other finalization owner already won.
  alreadyAccepted,

  /// Came from an owner that does not hold finalization for this generation.
  notOwner,
}

/// The winning result. Exactly one of these exists per dictation generation.
class CoveredFinal {
  final String text;
  final FinalizationOwner source;
  final int recognizedThroughSeq;

  /// True when coverage was assumed from the protocol-v1 contract rather than
  /// proven by an explicit frontier. See [DictationSession.offerFinal].

  const CoveredFinal({
    required this.text,
    required this.source,
    required this.recognizedThroughSeq,
  });
}

/// Outcome of offering a candidate final to the single arbitration gate.
class FinalArbitration {
  final CoveredFinal? accepted;
  final FinalRejection? rejection;

  const FinalArbitration.accepted(CoveredFinal final_)
      : accepted = final_,
        rejection = null;

  const FinalArbitration.rejected(FinalRejection reason)
      : accepted = null,
        rejection = reason;

  bool get isAccepted => accepted != null;
}

/// Protocol v1 cannot prove coverage: it has no `finalCapturedSeq` on stop and
/// no `recognizedThroughSeq` on final.
///
/// A v1 final USED to be accepted anyway, under the v1 contract ("a `final`
/// after `stop` is the whole utterance"), flagged `coverageAssumed` so
/// telemetry could measure how much traffic still trusted it. That concession
/// was sound while every engine was one mid-upgrade fleet. It stopped being
/// sound when an engine negotiated v1 without acknowledging audio, so its send
/// window never opened past ~2 s — and the assumption then certified a 2-second
/// prefix as a whole utterance. The flag had stopped measuring an upgrade backlog and started
/// excusing a route that structurally cannot prove anything.
///
/// So the assumption is withdrawn: `offerFinal` requires explicit coverage on
/// every version. A v1 engine may still transcribe; what it may no longer do is
/// have its answer typed into a pane on the strength of an assumption. What v1
/// compatibility never bought back, then or now, is partial promotion — a
/// synthetic result is ineligible on every version.
const int kAsrProtocolV1 = 1;
const int kAsrProtocolV2 = 2;

class DictationSession implements VoiceSession {
  /// Stable across transport failover and reconnects; the identity every axis,
  /// journal entry, and telemetry event is correlated by.
  @override
  final String dictationId;

  /// The ASR protocol session id. Equal to [dictationId] in normal operation;
  /// kept separate because the wire protocol owns its own namespace.
  @override
  final String sessionId;

  /// The terminal-input draft this dictation belongs to, or null for quick
  /// capture with no open composer.
  final String? inputIntentId;

  DictationSession({
    required this.dictationId,
    required this.sessionId,
    this.inputIntentId,
  });

  CaptureState capture = CaptureState.arming;
  @override
  TransportState transport = TransportState.idle;
  RecognitionState recognition = RecognitionState.empty;
  SubmissionState submission = SubmissionState.editing;

  /// Negotiated from the server's `started`/`resumed` ack. Until then we assume
  /// the floor.
  int protocolVersion = kAsrProtocolV1;

  /// Sticky for this generation. Once true, no late route lookup, handshake, or
  /// reconnect callback may reopen the recorder or start a second live attempt.
  bool _stopRequested = false;
  bool get stopRequested => _stopRequested;

  /// Minted exactly once. Reconnect REISSUES it; it never mints a second one,
  /// because two stop ids for one utterance are two server finalizations.
  String? _stopId;
  @override
  String? get stopId => _stopId;

  /// Chunks durably accepted by the bounded spool. Seqs run `[0, capturedSeq)`.
  int capturedSeq = 0;

  /// Frozen at recorder drain; -1 until then. Never advances afterwards.
  @override
  int finalCapturedSeq = -1;

  /// Contiguous audio the server has acknowledged.
  int ackedSeq = -1;

  /// Set once this dictation has left a route for its backlog; once is enough.
  bool backlogFailoverSpent = false;

  /// Last time the server acknowledged audio progress (or session start ack).
  DateTime? lastAckProgressAt;

  /// When the current socket's `started`/`resumed` ack established the session.
  DateTime? socketReadyAt;

  /// One-shot re-check armed when unacked audio passed 4 s before the 8 s stall.
  Timer? backlogRecheckTimer;

  /// Per-endpoint service-unavailable cooldown deadlines for batch passes.
  /// Bounded by the endpoint count; lives and dies with this session.
  final Map<String, DateTime> batchUnavailableUntil = <String, DateTime>{};

  /// Cancel bounded per-dictation timers when the session ends.
  void disposeTimers() {
    backlogRecheckTimer?.cancel();
    backlogRecheckTimer = null;
  }

  /// True once the spool refused a chunk (ceiling). The session then cannot
  /// claim coverage of audio it does not own.
  bool spoolRejected = false;

  FinalizationOwner owner = FinalizationOwner.none;
  CoveredFinal? accepted;

  /// Latest live text. Display-only, and deliberately NOT a fallback: it proves
  /// nothing about the frozen frontier.
  String livePartialText = '';

  /// Rejections observed at the gate, for diagnostics.
  final List<FinalRejection> rejections = [];

  @override
  bool get frontierFrozen => finalCapturedSeq >= 0;

  /// The UI may show a red "capturing" surface only once real audio exists.
  /// Connectivity is a secondary badge, never the capture claim.
  bool get captureActive =>
      capture == CaptureState.capturing || capture == CaptureState.draining;

  bool get isFinalized => accepted != null;

  bool get isTerminal =>
      submission == SubmissionState.delivered ||
      submission == SubmissionState.blocked;

  // --- capture -------------------------------------------------------------

  /// The recorder produced its first chunk. Refused after stop: a late
  /// handshake must never resurrect capture.
  bool markCapturing() {
    if (_stopRequested) return false;
    if (capture != CaptureState.arming) return false;
    capture = CaptureState.capturing;
    return true;
  }

  /// A complete chunk the spool durably accepted. Returns its sequence number.
  int noteChunkAccepted() {
    final seq = capturedSeq;
    capturedSeq += 1;
    if (capture == CaptureState.arming && !_stopRequested) {
      capture = CaptureState.capturing;
    }
    return seq;
  }

  /// The spool refused a chunk — at its ceiling, or mid-drain. The frontier does
  /// NOT advance; the session becomes explicitly recoverable rather than
  /// claiming audio it never stored.
  void noteChunkRejected() {
    spoolRejected = true;
  }

  /// Flush. Valid from arming/capturing/draining and from ANY transport state —
  /// stopping while the handshake is still in flight is an ordinary modeled
  /// path, not an error. Idempotent: the second call returns the same stop id.
  String requestStop({required String Function() mintStopId}) {
    if (!_stopRequested) {
      _stopRequested = true;
      _stopId = mintStopId();
      if (capture == CaptureState.arming || capture == CaptureState.capturing) {
        capture = CaptureState.draining;
      }
      if (submission == SubmissionState.editing) {
        submission = SubmissionState.requested;
      }
    }
    return _stopId!;
  }

  /// The recorder finished flushing its final buffered frames. This is the only
  /// place the frontier freezes, and it freezes at what the SPOOL accepted.
  void completeDrain() {
    if (frontierFrozen) return;
    finalCapturedSeq = capturedSeq;
    capture = CaptureState.stopped;
    if (submission == SubmissionState.requested) {
      submission = SubmissionState.waitingTranscript;
    }
  }

  void markCaptureFailed() {
    capture = CaptureState.failed;
  }

  // --- finalization ownership ---------------------------------------------

  /// Streaming claims finalization when a stop actually goes out on the wire.
  bool claimStreamingFinalization() {
    if (owner == FinalizationOwner.batch) return false;
    owner = FinalizationOwner.streaming;
    return true;
  }

  /// Atomic transfer to full-audio batch recovery. Only legal after an EXPLICIT
  /// streaming failure or an unresolved coverage gap — never as a timer racing
  /// an otherwise healthy final, which is what spent model work twice and let a
  /// less-complete result win.
  bool takeRecoveryOwnership() {
    if (accepted != null) return false;
    if (owner == FinalizationOwner.batch) return false;
    owner = FinalizationOwner.batch;
    recognition = RecognitionState.finalizing;
    return true;
  }

  // --- the single arbitration gate ----------------------------------------

  /// Offer a candidate final. Streaming, batch recovery, resumed finalization,
  /// and every straggler go through THIS method and no other path, so "at most
  /// one covered final is delivered, exactly once" is a property of one function
  /// rather than of a scattering of `if (!_gotFinal)` checks.
  ///
  /// [recognizedThroughSeq] is the server's proof of what audio the transcript
  /// includes. [synthetic] marks a promoted partial or a timeout-manufactured
  /// result; those are ineligible on every protocol version.
  FinalArbitration offerFinal({
    required String sessionId,
    required String? stopId,
    required String text,
    required FinalizationOwner source,
    int? recognizedThroughSeq,
    bool synthetic = false,
  }) {
    FinalArbitration reject(FinalRejection reason) {
      rejections.add(reason);
      return FinalArbitration.rejected(reason);
    }

    if (synthetic) return reject(FinalRejection.synthetic);
    if (accepted != null) return reject(FinalRejection.alreadyAccepted);
    if (sessionId != this.sessionId) return reject(FinalRejection.staleIdentity);
    if (stopId != null && _stopId != null && stopId != _stopId) {
      return reject(FinalRejection.staleIdentity);
    }
    if (source != FinalizationOwner.none &&
        owner != FinalizationOwner.none &&
        source != owner) {
      return reject(FinalRejection.notOwner);
    }
    if (!frontierFrozen) return reject(FinalRejection.frontierNotFrozen);

    final trimmed = text.trim();
    if (trimmed.isEmpty) return reject(FinalRejection.empty);

    // Coverage is required from EVERY source and every protocol version.
    // Absence of proof is not proof — see [kAsrProtocolV1] for what withdrawing
    // the old v1 assumption cost and why it stopped being worth its price.
    if (recognizedThroughSeq == null) {
      return reject(FinalRejection.coverageMissing);
    }
    if (recognizedThroughSeq < finalCapturedSeq) {
      return reject(FinalRejection.uncovered);
    }
    final int coverage = recognizedThroughSeq;

    final result = CoveredFinal(
      text: trimmed,
      source: source,
      recognizedThroughSeq: coverage,
    );
    accepted = result;
    owner = source;
    recognition = RecognitionState.complete;
    if (submission == SubmissionState.requested ||
        submission == SubmissionState.waitingTranscript) {
      submission = SubmissionState.ready;
    }
    return FinalArbitration.accepted(result);
  }

  /// Neither streaming nor batch could produce a covered final. The utterance
  /// stays owned and visibly recoverable; the last partial is NOT sent.
  void markRecoveryBlocked() {
    if (accepted != null) return;
    recognition = RecognitionState.failed;
    submission = SubmissionState.blocked;
  }

  /// Content-free lifecycle snapshot for telemetry and the journal.
  Map<String, Object?> toDiagnostics() => {
        'dictationId': dictationId,
        'sessionId': sessionId,
        if (inputIntentId != null) 'inputIntentId': inputIntentId,
        'protocol': protocolVersion,
        'capture': capture.name,
        'transport': transport.name,
        'recognition': recognition.name,
        'submission': submission.name,
        'owner': owner.name,
        'stopRequested': _stopRequested,
        if (_stopId != null) 'stopId': _stopId,
        'capturedSeq': capturedSeq,
        'finalCapturedSeq': finalCapturedSeq,
        'ackedSeq': ackedSeq,
        'spoolRejected': spoolRejected,
        if (accepted != null) 'recognizedThroughSeq': accepted!.recognizedThroughSeq,
        if (rejections.isNotEmpty)
          'rejections': rejections.map((r) => r.name).toList(),
      };
}
