import 'dart:async';

import 'package:mesh_route/testing.dart';

// AsrService builds a MeshRoutePicker, which needs a route core installed. The
// app installs the Rust one (root test/flutter_test_config.dart); this package
// cannot depend on the app, so it uses mesh_route's in-memory core. Without
// this every test here failed with "Meshlink route core is not initialized"
// from 2026-09-21 (meshlink 89023cd) until 2026-09-27.
Future<void> testExecutable(FutureOr<void> Function() testMain) async {
  installFakeRouteCoreBackend();
  await testMain();
}
