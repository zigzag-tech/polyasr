# asr_client

The canonical PolyASR Dart/Flutter streaming speech client, maintained in the PolyASR
repository at `client/dart` (umbrella task 9.1). Consumers pin it by git commit; there is
no separate vendored copy.

## Features

- 16 kHz PCM16 mono capture through an injectable `RecorderPort` (production wrapper uses `record`)
- Session-based WebSocket streaming (`kAsrProtocolV2`) with `start`/`resume`/`stop`, sequence acks and frontiers
- On-disk audio spool for backlog and bounded retries across route failover (`mesh_route` git-pinned in `pubspec.yaml`)
- HTTP batch recovery and exclusive single-final ownership (`FinalizationOwner`) so a final is delivered once or blocked visibly, never promoted from a stale partial
- Unprompted mic-stop watchdog re-opens the recorder into the same dictation session
- Route/endpoint probing with node token headers; `no_shipped_endpoints_test.dart` enforces no shipped production endpoints

PolyTTS (speech synthesis) is independent: hosts select and run PolyTTS through their own
TTS engine/client (`tts_client` / remote speech engine). This package has no TTS dependency.

## Dependency

```yaml
dependencies:
  asr_client:
    git:
      url: git@github.com:zigzag-tech/polyasr.git
      path: client/dart
      ref: <commit sha on main>
```

`mesh_route` is fetched from `git@github.com:zigzag-tech/meshlink.git` at the commit pinned
in `pubspec.yaml` — consumers do not need a sibling `meshlink` checkout.

## Develop

```bash
flutter pub get
flutter analyze
flutter test
```

`test/fake_mobile_desktop_delivery_test.dart` runs the fake mobile and fake desktop device
matrix (capture interruption, held-handshake backlog, drop-after-stop retry, cancellation
during connect, single delivery).
