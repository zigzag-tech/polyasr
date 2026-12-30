/// The app and the desktop voice process, talking over a local socket.
///
/// The app side is [RemoteVoiceEngine] (dictate) and [VoiceTargetLink] (the hold-to-talk key
/// while the app's composer has focus, and context for its other text boxes). The voice process side is [VoiceLinkServer]. Both
/// live here so one test runs them against each other. openspec: voice-anywhere.
library;

export 'src/remote_voice_engine.dart';
export 'src/shared_microphone.dart';
export 'src/voice_context.dart';
export 'src/voice_link_server.dart';
export 'src/voice_socket.dart' show VoiceLinkDown, VoiceSocket, kVoiceLinkVersion, voiceLinkTcpInfoPath;
