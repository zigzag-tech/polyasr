import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

/// The headless client (`tool/headless_dictation.dart`) compiles `AsrService`
/// as a plain Dart executable. No other test can show a Flutter import creeping
/// back: under `flutter test` such an import simply resolves.
void main() {
  test('only record_recorder.dart may import a Flutter package', () {
    final offenders = [
      for (final entry in Directory('lib').listSync(recursive: true))
        if (entry is File &&
            entry.path.endsWith('.dart') &&
            !entry.path.endsWith('record_recorder.dart') &&
            RegExp(r'''^(import|export) '(package:(flutter|record)/|dart:ui)''', multiLine: true)
                .hasMatch(entry.readAsStringSync()))
          entry.path,
    ];
    expect(offenders, isEmpty);
  });
}
