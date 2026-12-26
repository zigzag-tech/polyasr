/// What the app needs from whatever recognises speech.
///
/// On a phone that is [AsrService] in the app's own process. On a desktop it is the voice
/// process, reached through `RemoteVoiceEngine` (voice_link.dart), because one process per
/// desktop owns the microphone. The app's dictation code does not know which it has.
/// openspec: voice-anywhere.
library;

import 'package:mesh_route/mesh_route.dart';

import '../asr_client.dart';

/// The identity and progress of one dictation, as the app reads it.
abstract interface class VoiceSession {
  String get dictationId;
  String get sessionId;
  String? get stopId;
  bool get frontierFrozen;
  int get finalCapturedSeq;
  TransportState get transport;
}

abstract interface class VoiceEngine {
  /// True when the engine finds and refreshes its own speech servers, so the app must not.
  bool get managesOwnRoutes;

  /// Why the last start was refused, in words for the person; null when it was not.
  String? get startRefusal;

  Future<bool> canRecord();
  Future<bool> startStreaming({String? context, String? savePath});
  Future<void> stopStreaming();
  Future<void> cancelStreaming();
  Future<bool> startLocalCapture({String? savePath});
  Future<String?> stopLocalCapture();
  Future<String?> transcribeFile(String path, {String? context});
  Future<void> get recordingSettled;
  void dispose();

  List<AsrEndpoint> get endpoints;
  void updateEndpointsIfChanged(List<AsrEndpoint> value);
  bool get credentialsNeedRefresh;
  void startProbing();
  void onNetworkChanged({bool privateHostsRoutable});
  void onAppResumed();

  VoiceSession? get session;
  bool get isRecording;
  int get capturedChunkCount;
  AsrEndpoint? get currentEndpoint;
  MeshRouteSnapshot get routeSnapshot;
  AsrEngineState get engineState;
  String? get finalSource;
  int? get finalizeMs;
  int? get firstPartialMs;
  int? get transportReadyMs;
  int? get speechOnsetMs;
  int? get observedChunkBytes;
  String? get stopReissueOutcome;
  String? get requestId;
  BatchRecoveryDiagnosis? get batchDiagnosis;

  set onEngineState(void Function(AsrEngineState state)? value);
  set onRouteSnapshot(void Function(MeshRouteSnapshot snapshot)? value);
  set onTelemetry(AsrTelemetrySink? value);
  set onCapabilityRejected(Future<void> Function(SpeechRefreshReason why)? value);
  set onBytesTransmitted(void Function(int txBytes)? value);
  set onCaptureReady(void Function()? value);
  set onCaptureStalled(void Function()? value);
  set onAudioChunk(void Function(int chunkBytes, int totalBytes, int chunkCount, int audioMs)? value);
  set onPartialDelta(void Function(String? delta, String fullText)? value);
  set onFinal(void Function(String text)? value);
  set onBlocked(void Function(String reason)? value);
  set onDone(void Function()? value);
}
