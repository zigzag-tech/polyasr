/// The speech-routes manifest, parsed.
///
/// Moved here with `parseSpeechRouteManifest` itself (meshlink extraction §1.1).
/// It used to live in `mesh_route`'s suite because the function did; parsing one
/// domain's wire format is not route selection, and the connectivity kernel is
/// about to be shared with an app that has no speech at all.
library;

import 'package:asr_client/asr_client.dart';
import 'package:mesh_route/mesh_route.dart' show MeshRouteKind;
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('speech route manifest', () {
  test('parseSpeechRouteManifest builds relay-aware keys, sorts by priority', () {
    final manifest = {
      'asr_targets': [
        {
          'target_id': 'cuda',
          'label': 'zz-tower0',
          'routes': [
            {
              'route': 'regional_relay',
              'relay_id': 'cn-relay',
              'priority': 5,
              'health_url': 'http://r1/health',
              'ws_url': 'ws://r1/ws',
              'batch_url': 'http://r1/batch',
            },
            {
              'route': 'regional_relay',
              'relay_id': 'eu-relay',
              'priority': 10,
              'health_url': 'http://r2/health',
              'ws_url': 'ws://r2/ws',
              'batch_url': 'http://r2/batch',
            },
            {
              'route': 'direct',
              'priority': 1,
              'health_url': 'http://d/health',
              'ws_url': 'ws://d/ws',
              'batch_url': 'http://d/batch',
            },
          ],
        },
      ],
    };
    final entries = parseSpeechRouteManifest(manifest, targetsKey: 'asr_targets', defaultTargetId: 'asr');
    // Sorted by priority: direct(1), cn-relay(5), eu-relay(10).
    expect(entries.map((e) => e.key).toList(), [
      'cuda:direct',
      'cuda:regional_relay:cn-relay',
      'cuda:regional_relay:eu-relay',
    ]);
    // Two relays to the same target get distinct keys (the bug 2.3 fixed).
    expect(entries[1].kind, MeshRouteKind.regionalRelay);
    expect(entries[0].url('ws_url'), 'ws://d/ws');
  });

  test('parseSpeechRouteManifest falls back to stream URL when target_id empty', () {
    final manifest = {
      'tts_targets': [
        {
          'routes': [
            {'route': 'direct', 'health_url': 'http://h/health', 'stream_url': 'http://s/tts/stream'},
          ],
        },
      ],
    };
    final entries = parseSpeechRouteManifest(manifest, targetsKey: 'tts_targets');
    expect(entries.single.key, 'http://s/tts/stream:direct');
  });

  test('parseSpeechRouteManifest carries the ownership-gated machine name', () {
    final manifest = {
      'asr_targets': [
        {
          'target_id': 'cuda',
          'label': 'zz-tower0',
          'machine': 'xc-tower-ubuntu',
          'routes': [
            {
              'route': 'direct',
              'priority': 1,
              'health_url': 'http://d/health',
              'ws_url': 'ws://d/ws',
              'batch_url': 'http://d/batch',
            },
            {
              'route': 'regional_relay',
              'relay_id': 'cn-relay',
              'priority': 5,
              'health_url': 'http://r1/health',
              'ws_url': 'ws://r1/ws',
              'batch_url': 'http://r1/batch',
            },
          ],
        },
        {
          'target_id': 'stranger-engine',
          'routes': [
            {
              'route': 'regional_relay',
              'relay_id': 'cn-relay',
              'health_url': 'http://r2/health',
              'ws_url': 'ws://r2/ws',
              'batch_url': 'http://r2/batch',
            },
          ],
        },
      ],
    };
    final entries = parseSpeechRouteManifest(manifest, targetsKey: 'asr_targets', defaultTargetId: 'asr');
    // Per-target: both the direct and the relay route of the owned target
    // carry the name; the stranger's target omits the key entirely.
    expect(entries[0].machine, 'xc-tower-ubuntu');
    expect(entries[1].machine, 'xc-tower-ubuntu');
    expect(entries[2].machine, isNull);
    // Display metadata only: the name must not leak into picker keys.
    expect(entries[0].key, 'cuda:direct');
    expect(entries[0].key.contains('xc-tower-ubuntu'), isFalse);
  });
  });
}
