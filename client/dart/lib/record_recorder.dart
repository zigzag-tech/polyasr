/// The device microphone, on the `record` plugin.
///
/// Its own library so `asr_client.dart` loads without Flutter: the headless
/// client feeds [AsrService] from a file through the same [RecorderPort].
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:record/record.dart';

import 'asr_client.dart' show RecorderPort;

/// The record config used for every dictation capture. Top-level (not inline
/// in [RecordPackageRecorder.startStream]) so the regression test pins the
/// fields that have bitten us.
const RecordConfig kAsrCaptureRecordConfig = RecordConfig(
  encoder: AudioEncoder.pcm16bits,
  sampleRate: 16000,
  numChannels: 1,
  // noiseSuppress/echoCancel/autoGain are deliberately absent: they use
  // Android AudioEffect APIs that silently fail to attach on some devices
  // (Honor Magic series), after which AudioRecord returns a stream that never
  // emits a frame. The recorder *says* it started; the mic just produces
  // nothing. Server-side VAD + speaker enrollment cover the quality loss.
  //
  // manageBluetooth is deliberately false. record_android registers a
  // BluetoothReceiver (AudioDeviceCallback) per recorder while it is true,
  // and that callback calls startBluetoothSco() whenever ANY Bluetooth SCO
  // device appears — with no check that recording is in progress. The
  // receiver survives recorder.stop() (only dispose/cancel unregisters it),
  // and this recorder lives for the app's lifetime, so after the first
  // dictation every later BT event (car head unit, earbuds reconnecting)
  // re-opened a call-mode SCO link: the car showed "phone call", A2DP media
  // was suspended (background music stopped), all with no dictation running.
  // Dictation therefore captures on the phone's own mic regardless of BT.
  androidConfig: AndroidRecordConfig(manageBluetooth: false),
);

class RecordPackageRecorder implements RecorderPort {
  final AudioRecorder _recorder = AudioRecorder();

  /// The `record` package has no Linux desktop capture backend, so a session
  /// there would open a stream that never emits.
  @override
  bool get isSupported => !Platform.isLinux;

  @override
  Future<bool> hasPermission() => _recorder.hasPermission();

  @override
  Future<Stream<Uint8List>> startStream() =>
      _recorder.startStream(kAsrCaptureRecordConfig);

  @override
  Future<void> stop() async {
    try {
      await _recorder.stop();
    } catch (_) {
      // A recorder that was never started, or already torn down. Drain still
      // proceeds off the subscription's onDone.
    }
  }

  @override
  void dispose() => _recorder.dispose();
}
