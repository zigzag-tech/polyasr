/// What this package used from `package:flutter/foundation.dart`, without it.
///
/// `AsrService` runs in two places: the app, and the headless client behind
/// `benchday client asr` (`tool/headless_dictation.dart`), which is a plain Dart
/// executable. One Flutter import here would make the second impossible, and a
/// second implementation of the streaming logic would measure itself instead of
/// the app. `test/no_flutter_import_test.dart` holds this line.
library;

export 'dart:typed_data';

export 'package:collection/collection.dart' show ListEquality;
export 'package:meta/meta.dart' show immutable, visibleForTesting;
