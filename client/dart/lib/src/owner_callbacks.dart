part of '../asr_client.dart';

extension _OwnerCallbacks on AsrService {
  /// Called last by [AsrService.dispose]. Work already in flight (batch
  /// recovery, a save, a reconnect) still runs to its end, and its callbacks
  /// would land in an owner that is gone: a Riverpod notifier's ref throws once
  /// disposed (2026-12-09: recovery's onBlocked after a sign-out or a test's
  /// teardown). A disposed service calls nothing back, including the onDone
  /// the dispose's own cleanup would fire.
  void _dropOwnerCallbacks() {
    onTelemetry = null;
    onCapabilityRejected = null;
    onRouteSnapshot = null;
    onPartial = null;
    onPartialDelta = null;
    onBytesTransmitted = null;
    onCaptureReady = null;
    onCaptureStalled = null;
    onFinal = null;
    onBlocked = null;
    onDone = null;
  }
}

/// The last path segment, for logs that must not carry a full device path.
String _tail(String path) {
  final slash = path.lastIndexOf('/');
  return slash >= 0 ? path.substring(slash + 1) : path;
}
