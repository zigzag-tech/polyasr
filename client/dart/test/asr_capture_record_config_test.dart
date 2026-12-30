// Pins the capture record config fields whose defaults have bitten us.
//
// manageBluetooth: the record_android default (true) registers a
// BluetoothReceiver whose AudioDeviceCallback calls startBluetoothSco() on
// ANY Bluetooth SCO device appearing — even when no recording is running.
// RecorderWrapper.stop() never unregisters it (only dispose/cancel do), and
// Benchday's recorder lives for the app's lifetime, so after the first
// dictation every later BT event (car head unit, earbuds) re-opened a
// call-mode SCO link: car showed "phone call", A2DP media suspended.
// Regression: a stale watcher turning the phone into a fake call.
import 'package:asr_client/record_recorder.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('capture config disables record_android bluetooth management', () {
    expect(kAsrCaptureRecordConfig.androidConfig.manageBluetooth, isFalse);
  });

  test('capture config stays PCM16 16kHz mono', () {
    expect(kAsrCaptureRecordConfig.encoder, isNotNull);
    expect(kAsrCaptureRecordConfig.sampleRate, 16000);
    expect(kAsrCaptureRecordConfig.numChannels, 1);
  });
}
