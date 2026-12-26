// The arbitration gate, tested in isolation from any I/O.
//
// These are the invariants `specs/tla/DictationLifecycle.tla` model-checks,
// asserted against the Dart that has to honour them: a partial never wins, an
// uncovered final never wins, one stop identity, one owner, one delivery.

import 'package:asr_client/asr_client.dart';
import 'package:flutter_test/flutter_test.dart';

DictationSession _session({String id = 'dict-1'}) =>
    DictationSession(dictationId: id, sessionId: id);

/// A session that captured [chunks] and has been stopped and drained.
DictationSession _stopped({int chunks = 3, int protocol = kAsrProtocolV2}) {
  final session = _session();
  session.protocolVersion = protocol;
  session.markCapturing();
  for (var i = 0; i < chunks; i++) {
    session.noteChunkAccepted();
  }
  session.requestStop(mintStopId: () => 'stop-1');
  session.completeDrain();
  return session;
}

void main() {
  group('capture frontier', () {
    test('only durably accepted chunks advance it', () {
      final session = _session();
      session.markCapturing();
      session.noteChunkAccepted();
      session.noteChunkAccepted();
      // The bounded spool refuses at its ceiling. That chunk is NOT ours.
      session.noteChunkRejected();
      session.requestStop(mintStopId: () => 'stop-1');
      session.completeDrain();

      expect(session.finalCapturedSeq, 2);
      expect(session.spoolRejected, isTrue);
    });

    test('freezes at drain and never advances again', () {
      final session = _stopped(chunks: 2);
      expect(session.finalCapturedSeq, 2);

      // A late recorder callback after drain must not move the frontier the
      // server is being asked to cover.
      session.noteChunkAccepted();
      expect(session.finalCapturedSeq, 2);
      expect(session.capture, CaptureState.stopped);
    });

    test('is not frozen before drain, so no final can be covered yet', () {
      final session = _session();
      session.markCapturing();
      session.noteChunkAccepted();
      session.requestStop(mintStopId: () => 'stop-1');

      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'hello',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 99,
      );
      expect(result.rejection, FinalRejection.frontierNotFrozen);
    });
  });

  group('sticky stop', () {
    test('a late handshake cannot reopen capture', () {
      final session = _session();
      session.markCapturing();
      session.requestStop(mintStopId: () => 'stop-1');

      // This is the callback that lands after the user already flushed.
      expect(session.markCapturing(), isFalse);
      expect(session.capture, CaptureState.draining);
      expect(session.stopRequested, isTrue);
    });

    test('repeated stop reissues one identity', () {
      final session = _session();
      session.markCapturing();
      var minted = 0;
      final first = session.requestStop(mintStopId: () {
        minted++;
        return 'stop-$minted';
      });
      final second = session.requestStop(mintStopId: () {
        minted++;
        return 'stop-$minted';
      });

      expect(first, second);
      expect(minted, 1, reason: 'two stop ids are two server finalizations');
    });
  });

  group('coverage gate', () {
    test('accepts a final that covers the frozen frontier', () {
      final session = _stopped(chunks: 4);
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: '  open the pod bay doors  ',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 4,
      );

      expect(result.isAccepted, isTrue);
      expect(result.accepted!.text, 'open the pod bay doors');
      expect(session.recognition, RecognitionState.complete);
      expect(session.submission, SubmissionState.ready);
    });

    test('rejects a final whose frontier is behind the capture frontier', () {
      final session = _stopped(chunks: 4);
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'open the pod bay',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 3,
      );

      expect(result.rejection, FinalRejection.uncovered);
      expect(session.isFinalized, isFalse);
      expect(session.submission, SubmissionState.waitingTranscript);
    });

    test('rejects a v2 final that carries no coverage at all', () {
      final session = _stopped();
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'anything',
        source: FinalizationOwner.streaming,
      );
      expect(result.rejection, FinalRejection.coverageMissing);
    });

    test('a synthetic partial is ineligible even when it looks complete', () {
      final session = _stopped(chunks: 2);
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'looks like a whole sentence',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 99,
        synthetic: true,
      );

      expect(result.rejection, FinalRejection.synthetic);
      expect(session.isFinalized, isFalse);
    });

    test('rejects a final for a different stop identity', () {
      final session = _stopped();
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-from-a-previous-utterance',
        text: 'stale',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 99,
      );
      expect(result.rejection, FinalRejection.staleIdentity);
    });

    test('protocol v1 no longer buys an uncovered final', () {
      final session = _stopped(chunks: 3, protocol: kAsrProtocolV1);
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'legacy server',
        source: FinalizationOwner.streaming,
      );

      // This used to be accepted and flagged `coverageAssumed`. The flag stopped
      // measuring an upgrade backlog once a vendor bridge negotiated v1 — and
      // that bridge's send window never opens past ~2s, so the assumption was
      // certifying a 2-second prefix as a whole utterance.
      expect(result.isAccepted, isFalse);
      expect(result.rejection, FinalRejection.coverageMissing);
    });

    test('a v1 engine that DOES report a frontier is still accepted', () {
      // Withdrawing the assumption is not dropping v1: an engine that proves
      // coverage is believed whatever version it negotiated.
      final session = _stopped(chunks: 3, protocol: kAsrProtocolV1);
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'legacy server that proves it',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 3,
      );

      expect(result.isAccepted, isTrue);
      expect(result.accepted!.recognizedThroughSeq, 3);
    });
  });

  group('single finalization owner', () {
    test('the first covered final wins and a straggler is ignored', () {
      final session = _stopped(chunks: 2);
      session.takeRecoveryOwnership();

      final batch = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'from batch recovery',
        source: FinalizationOwner.batch,
        recognizedThroughSeq: 2,
      );
      expect(batch.isAccepted, isTrue);

      // The streaming result the deadline gave up on finally shows up.
      final straggler = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'from streaming, too late',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 2,
      );
      expect(straggler.rejection, FinalRejection.alreadyAccepted);
      expect(session.accepted!.text, 'from batch recovery');
      expect(session.accepted!.source, FinalizationOwner.batch);
    });

    test('ownership transfer is one-way and refused after acceptance', () {
      final session = _stopped(chunks: 1);
      session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'done already',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 1,
      );
      expect(session.takeRecoveryOwnership(), isFalse,
          reason: 'batch must not spend model work on a finished utterance');
    });

    test('a non-owner cannot slip a result past the gate', () {
      final session = _stopped(chunks: 1);
      session.takeRecoveryOwnership();
      final result = session.offerFinal(
        sessionId: session.sessionId,
        stopId: 'stop-1',
        text: 'streaming still talking',
        source: FinalizationOwner.streaming,
        recognizedThroughSeq: 1,
      );
      expect(result.rejection, FinalRejection.notOwner);
    });
  });

  test('blocked recovery keeps the submission inspectable, not sent', () {
    final session = _stopped(chunks: 2);
    session.livePartialText = 'half a sentenc';
    session.takeRecoveryOwnership();
    session.markRecoveryBlocked();

    expect(session.submission, SubmissionState.blocked);
    expect(session.recognition, RecognitionState.failed);
    expect(session.accepted, isNull,
        reason: 'the partial is visible but was never promoted');
  });
}
