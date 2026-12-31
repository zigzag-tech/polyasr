<p align="center">
  <img src="assets/header.png" alt="polyasr — speech to text" width="100%">
</p>

<h1 align="center">polyasr</h1>

<p align="center">
  <b>A self-hosted speech-to-text server.</b><br>
  Turn spoken audio into accurate, time-stamped text — live as someone talks, or in batch from a file.
</p>

---

**polyasr** wraps Alibaba's [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
speech-recognition model and the
[Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
behind one small HTTP + WebSocket API. Point a microphone or an audio file at
it and get text back. The **same API runs on two backends** — Apple Silicon
(MLX) and NVIDIA (CUDA) — so your client doesn't change when you move from a Mac
to a GPU box. It's the speech-to-text half of the `poly*` family, alongside its
sibling [polytts](https://github.com/zigzag-tech/polytts) (text-to-speech).

### What you can do with it

- 🎙️ **Live dictation** — stream microphone audio and get partial results as you
  speak, final text when you pause. (`WS /ws/transcribe`)
- 📝 **Batch transcription** — upload an audio file, get the transcript back.
  OpenAI-compatible, so existing Whisper-style clients work unchanged.
  (`POST /v1/audio/transcriptions`)
- ⏱️ **Forced alignment** — line up an existing transcript with the audio to get
  per-word / per-character timestamps — exactly what you need for subtitles or
  karaoke-style highlighting. (`POST /v1/align`)

### Why it exists

- **One API, two GPUs.** An identical contract on Apple MLX (port `8765`) and
  NVIDIA CUDA (port `8766`) — backends are drop-in interchangeable.
- **Shares the GPU politely.** Models load lazily and are **idle-evicted** from
  VRAM after a configurable timeout, so polyasr co-exists with other GPU
  workloads (such as [polytts](https://github.com/zigzag-tech/polytts)) on a
  single card. `POST /model/unload` hands the GPU back on demand.
- **Tuned for real-world audio.** Built-in voice-activity detection (Silero VAD)
  and main-speaker filtering (Resemblyzer) keep silence and background voices
  out of the transcript.

## Layout

```text
.
├── server.py                         # Apple Silicon / MLX server (port 8765)
├── requirements.txt                  # MLX dependencies
├── polyasr_manager.py                # shared one-model-in-VRAM idle-evict manager
├── polyasr_align.py                  # shared forced-alignment helpers (chunking + sentence grouping)
├── polyasr_public_errors.py          # public client error vocabulary (code + generic message + request_id); detail only in logs
├── launchd/
│   └── io.zigzag.polyasr.plist.template
├── deploy/
│   └── polyasr.service.template      # systemd unit (CUDA)
├── cuda/
│   ├── server.py                     # NVIDIA CUDA server (port 8766)
│   └── requirements.txt              # CUDA dependencies
└── client/dart/                      # Dart/Flutter client package
```

## Backends

| Backend | Entry point | Default port | Runtime | Forced aligner |
|---|---:|---:|---|---|
| Apple Silicon / MLX | `server.py` | `8765` | `mlx-qwen3-asr` | `mlx-audio` ASR + `Qwen3-ForcedAligner` (MLX), with an 85%-coverage fallback |
| NVIDIA CUDA | `cuda/server.py` | `8766` | `qwen-asr` | `Qwen3ASRModel(forced_aligner=…)` |

Both backends support: Qwen3-ASR 0.6B/1.7B, Silero VAD, Resemblyzer
main-speaker filtering, session logging, OpenAI-compatible batch, and the
benchday ASR WebSocket protocol.

## VRAM management

polyasr embeds the `AsrModelManager` (`polyasr_manager.py`), mirroring polytts'
`ModelManager`:

- One *unit* resident at a time. The streaming/batch ASR model is the `asr`
  unit; the forced-alignment model(s) are the `align` unit. Loading one evicts
  the other so they never co-reside.
- `ensure()` loads lazily and stamps `last_used`; every model use (WS
  transcribe, batch, align) goes through it, resetting the idle timer.
- A background task sweeps every ~10s and evicts the resident unit after
  `POLYASR_IDLE_EVICT_SECONDS` of inactivity (`del model` + `gc` +
  `torch.cuda.empty_cache()` / `mx.clear_cache()` + `malloc_trim`).
- WS dictation never gets evicted mid-session — each audio frame resets the
  idle timer. On MLX, the keep-warm loop does **not** reset the idle timer and
  never resurrects an evicted model (idle-evict wins).

`GET /health` reports the manager status; `POST /model/unload` force-evicts now.

### Who is asking — `X-YakGrid-Owner`

A hub that authenticated a caller relays who they are on every engine request:

    X-YakGrid-Owner: benchday:acct_b

The header name and its semantics are owned by `livestack/YAKGRID.md` → "Who
is asking": the header is an **assertion, not a credential** — the fleet
broker resolves the owner against the engine's own delegating token, so a
caller cannot name an owner the engine's principal was not granted. Absent
header means the engine charges the request to its own identity, and the
ledger marks the admission `owner_asserted: false`.

polyasr is a passive YakGrid node today: its identity-bearing surface is the
`/livestack` lease (`owner_id`), which a hub-fronted caller sets to the
asserted owner, and this process holds no inbound-header → admission path of
its own. When a hub fronts this engine through an admitting surface, the
engine forwards `X-YakGrid-Owner` as the owner at that call, exactly as
yakgrid-llm does (see `yakgrid/python/examples/yakgrid-llm/server.py`).

## API

### Health

```http
GET /health
```

Both backends include a `manager` block (`{resident, idle_seconds, idle_for,
units}`) plus backend-specific memory info (CUDA `gpu`, MLX `memory_mb`).

```json
{
  "status": "ok",
  "model": "Qwen/Qwen3-ASR-1.7B",
  "backend": "cuda",
  "dtype": "bfloat16",
  "gpu": {"device": "NVIDIA GeForce RTX 3090", "mem_allocated_mb": 1571.2, "mem_reserved_mb": 1885.3},
  "manager": {"resident": "asr", "idle_seconds": 180, "idle_for": 1.2, "units": ["asr", "align"]}
}
```

### Batch transcription

```http
POST /v1/audio/transcriptions
```

OpenAI-compatible multipart: `file` (required), `language`, `context`,
`response_format` (`json` | `text` | `verbose_json`). `json` returns
`{"text": ...}`.

### Forced alignment

```http
POST /v1/align
```

Multipart form:

| Field | Type | Default | Notes |
|---|---|---|---|
| `file` | file | — | Audio upload (required). Any ffmpeg-decodable format. |
| `language` | string | auto | BCP-47 (`zh`) or Qwen name (`Chinese`). |
| `max_chunk_seconds` | int | `270` | Chunk size; the aligner has a ~5-min hard limit, so longer audio is split and stitched with offset timestamps. |
| `model` | string | — | Accepted for symmetry; the server's configured models are authoritative. |

Returns:

```json
{
  "text": "大家好，今天我们来学习智能农业技术。",
  "language": "Chinese",
  "segments": [
    {"text": "大家好，今天我们来学习智能农业技术。", "start": 0.0, "end": 3.92,
     "words": [{"text": "大", "start": 0.0, "end": 0.16}]}
  ],
  "model": "Qwen/Qwen3-ASR-1.7B + Qwen/Qwen3-ForcedAligner-0.6B"
}
```

Word entries carry only `{text, start, end}`. (The aligner is char-level; it is
tuned for CJK — Latin-script audio may align coarsely.)

### Forced alignment — manifest

```http
POST /v1/align/manifest
```

For aligning a **manifest** of per-element audio clips that already live on the
server's filesystem (no upload): each entry is aligned with the same backend as
`/v1/align`, its timestamps are shifted by the entry's absolute `offset`
(seconds), and text + segments are concatenated across entries in manifest
order into one combined result.

JSON body:

```json
{
  "manifest": [
    {"path": "/abs/local/el_1.wav", "offset": 0.0, "id": "el_1"},
    {"path": "/abs/local/el_2.wav", "offset": 12.34, "id": "el_2"}
  ],
  "language": "Chinese",
  "max_chunk_seconds": 270
}
```

`path` is absolute and local to the server; `offset` is added to every
timestamp produced from that entry; `id` is optional (used only in error
messages). `language`, `max_chunk_seconds`, `model` are optional and behave as
in `/v1/align`. Returns the **exact same schema** as `/v1/align` (one combined
`{text, language, segments, model}`). Errors: `400` if a path doesn't exist or
the manifest is empty; `500` (naming the failing entry) on align failure.

### Model unload

```http
POST /model/unload
```

Force-evicts the resident model from VRAM/Metal memory (returns freed heap to
the OS) without stopping the server, so a co-resident workload can reclaim the
GPU. The model reloads lazily on the next transcribe/align. Returns
`{"unloaded": <name|null>, "manager": {...}}`.

### WebSocket streaming

```text
WS /ws/transcribe
```

The client sends a required `start`/`resume` message, then framed PCM16 16 kHz
mono audio frames; the server emits `partial` / `final` / `done`. Send `stop`
to finish an utterance. (Unchanged benchday protocol.)

## Install

### Apple Silicon / MLX

```bash
python3 -m venv ~/polyasr-venv
~/polyasr-venv/bin/pip install -r requirements.txt
POLYASR_MODEL=Qwen/Qwen3-ASR-1.7B ~/polyasr-venv/bin/python server.py
```

Install as a launchd service:

```bash
sed \
  -e "s|__REPO__|$PWD|g" \
  -e "s|__VENV__|$HOME/polyasr-venv|g" \
  launchd/io.zigzag.polyasr.plist.template \
  > ~/Library/LaunchAgents/io.zigzag.polyasr.plist

launchctl load ~/Library/LaunchAgents/io.zigzag.polyasr.plist
```

### NVIDIA CUDA

Install the tested CUDA dependency set. The installer constrains Torch,
TorchAudio, and TorchVision to matching builds and runs a runtime preflight:

```bash
./cuda/install.sh

POLYASR_MODEL=Qwen/Qwen3-ASR-1.7B \
POLYASR_DEVICE=cuda:0 POLYASR_DTYPE=bfloat16 POLYASR_PORT=8766 \
cuda/venv/bin/python cuda/server.py
```

Install as a systemd service:

```bash
sed \
  -e "s|__USER__|$USER|g" \
  -e "s|__GROUP__|$(id -gn)|g" \
  -e "s|__REPO__|$PWD/..|g" \
  -e "s|__HF_HOME__|$HOME/.cache/huggingface|g" \
  -e "s|__LOG_DIR__|$HOME/.polyasr|g" \
  deploy/polyasr.service.template \
  | sudo tee /etc/systemd/system/polyasr.service

sudo systemctl daemon-reload
sudo systemctl enable --now polyasr.service
```

## Configuration

All variables use the `POLYASR_` prefix. The legacy `ASR_` names are still read
as a fallback (e.g. `POLYASR_MODEL or ASR_MODEL`) so existing launchd/systemd
units keep working until they're updated.

| Variable | Default | Meaning |
|---|---|---|
| `POLYASR_MODEL` | `Qwen/Qwen3-ASR-0.6B` (MLX), `Qwen/Qwen3-ASR-1.7B` (CUDA) | ASR model id. |
| `POLYASR_PORT` | `8765` (MLX) / `8766` (CUDA) | Bind port. |
| `POLYASR_IDLE_EVICT_SECONDS` | `180` | Evict the resident model(s) after this idle window. `0` = never evict. |
| `POLYASR_COLOAD` | `1` | Co-load model units: `asr` and `align` may be resident at once so benchday's `asr` is never evicted by an `align`. `0` = one-model-resident (loading one evicts the other). |
| `POLYASR_ALIGNER_MODEL` | `Qwen/Qwen3-ForcedAligner-0.6B` | CUDA forced aligner. |
| `POLYASR_ALIGN_ASR_MODEL` | `mlx-community/Qwen3-ASR-0.6B-4bit` | MLX align ASR model. |
| `POLYASR_ALIGN_ALIGNER_MODEL` | `mlx-community/Qwen3-ForcedAligner-0.6B-4bit` | MLX align aligner model. |
| `POLYASR_LOG_DIR` | `logs` | Session archive directory. Empty string disables. |
| `POLYASR_BACKEND` | `transformers` (CUDA) | CUDA backend: `transformers` or `vllm`. |
| `POLYASR_NATIVE_STREAMING` | off for MLX, on only for CUDA vLLM | Use backend-native stream state when supported. |
| `POLYASR_PARTIALS_ENABLED` | off for MLX, on for CUDA transformers | Hand-rolled partial inference. |
| `POLYASR_FINAL_WAIT_PARTIAL` | off | Whether stop/final waits for an in-flight partial. |
| `POLYASR_STREAM_CHUNK_SEC` | `2.0` | Native streaming chunk size. |
| `HF_ENDPOINT` | unset | Hugging Face mirror endpoint. |

Speaker filtering constants (`VAD_THRESHOLD` 0.5, `SPEAKER_SIM_THRESHOLD` 0.70,
`MIN_EMBED_SEC` 1.0, `MIN_COMMIT_SEC` 1.5, `COMMIT_SILENCE_WINDOWS` 4) are
defined in the server source.

**First-speaker mode** (`POLYASR_FIRST_SPEAKER=1`, both servers, off by default) is for a unit whose
model was trained to write only the person who speaks first. The speaker gate above is off: the model
decides whose words count. Every byte up to the stop is decoded; the VAD only chooses where pieces end
(in the ordinary mode it also drops what it does not hear as speech, such as a quiet first word). A long dictation is still decoded in pieces, and every later piece is decoded
behind the first one, whose text is already known (`first_speaker.py`), so the model can tell who the
speaker is. A piece where only others talk adds nothing. Do not set it for an ordinary model: that one
would write everybody.
Run it as its own service beside the ordinary one: it registers with YakGrid as node kind
`polyasr_first_speaker`, unit `asr_first_speaker`, so nobody asking for ordinary speech recognition is
sent to it (a meeting would lose everyone but the first speaker). A router whose callers are all
dictation asks for it with livestack's `YAKGRID_ROUTER_DICTATION_KINDS_FIRST=polyasr_first_speaker`.
On the CUDA server `POLYASR_FIRST_SPEAKER_MODEL` is the merged model's directory, and native streaming
is off: the model is trained on whole pieces. On MLX the model defaults to `POLYASR_MODEL` and can also
be set with `POLYASR_FIRST_SPEAKER_MODEL`.

**First-speaker co-unit** (`POLYASR_FIRST_SPEAKER_COLOAD=1`, off by default, both servers) hosts the
first-speaker model as an extra managed unit `asr_first_speaker` inside an ordinary `polyasr` process,
alongside ordinary `asr` (and `align` / `diarize`). Unlike dedicated `POLYASR_FIRST_SPEAKER=1`, the node
stays kind `polyasr`, `ASR_UNIT` stays `"asr"`, `inventory["asr"]` describes the ordinary model, and unit
selection happens **per WebSocket session or per batch HTTP request** — global decode state is never
flipped, so concurrent ordinary and first-speaker sessions do not interfere. First-speaker session decode
is chosen by the unit name (`session.unit == "asr_first_speaker"`), never by the process-global flag:
no speaker embedding gate, all audio decoded, later pieces decoded behind the opening, native streaming
off. Dedicated `POLYASR_FIRST_SPEAKER=1` ignores the coload flag and still exposes only `asr_first_speaker`.

| Env var | Default | Meaning |
|---|---|---|
| `POLYASR_FIRST_SPEAKER_COLOAD` | `0` | `1` registers `asr_first_speaker` beside `asr` in `_UNITS` (requires `POLYASR_COLOAD` not explicitly `"0"`). |
| `POLYASR_FIRST_SPEAKER_MODEL` | dedicated MLX: `POLYASR_MODEL` | Merged first-speaker model directory. Also accepts bare `FIRST_SPEAKER_MODEL` (checked first on CUDA/coload). Required non-empty for coload: server refuses to start without it (and without an existing directory when not fake). |
| `FIRST_SPEAKER_MODEL` | unset | Legacy fallback env name for the FS model directory. |
| `POLYASR_FIRST_SPEAKER_GPU_MEMORY_UTILIZATION` | unset (uses `r2t2.gpu_memory_utilization`, `0.30`) | Optional float override of `r2t2.gpu_memory_utilization` in a copied settings dict for the co-resident FS vLLM load only (CUDA). |
| `POLYASR_FIRST_SPEAKER_VRAM_BYTES` | `8000000000` CUDA / `5000000000` macOS | Optional positive integer byte count for the FS probe row's `footprint.vram_bytes` (invalid or non-positive values fall back to the default). |
| `POLYASR_FIRST_SPEAKER_STRIP_WAIT_MARKS` | unset | Optional `"1"`/`"0"` override for stripping R2T2 `|` wait marks on MLX `asr_first_speaker` decodes. Default: `model_family(fs_model_path)` `confucius4-r2t2` strips and `qwen3-asr` keeps; unknown family falls back to `ASR_BACKEND_NAME == "r2t2-mlx"`. |

For a livestack `process_node` worker (`node-8766.json`), setting `POLYASR_FIRST_SPEAKER_COLOAD=1`
and `POLYASR_FIRST_SPEAKER_MODEL` in the node's `env` (with `POLYASR_COLOAD` unset or `"1"`) is enough
for `units_probe` (`yakgrid_units.py`) to expose `asr_first_speaker` on the facade without editing
`units`: the `asr_first_speaker` probe row is the only row that also carries a top-level
`"footprint": {"vram_bytes": ...}`, and `process_node.probe_units` auto-adds provider-declared rows
that carry `kind`, `attributes` and `footprint` (non-FS probe rows keep their `{kind, attributes}`
shape). An explicit `asr_first_speaker` row in `config.units` remains supported and its `footprint`
and `attributes` override the probe's values.

Selecting the unit on a coload server:

- `WS /ws/transcribe`: `start` / `resume` JSON `"unit"` > `X-YakGrid-Unit` header > `?unit=` query param >
  default `ASR_UNIT`. `start` JSON `"first_speaker": true` also maps to `asr_first_speaker` when `"unit"`
  is absent. A `resume` that omits `unit` (and header/query) continues on the stored session's unit.
  `resume` (or `start` on an existing sessionId) with an explicit unit that differs from the session's
  unit is rejected (`resume unit does not match the original session`).
- `POST /v1/audio/transcriptions`: `X-YakGrid-Unit` header or `?unit=` query parameter (multipart fields
  are untouched) > `ASR_UNIT`.

**Privacy invariant:** a requested unit must be in `_UNITS` and be either `"asr"` or `"asr_first_speaker"`.
An unknown unit, or `asr_first_speaker` requested on a server without coload (or dedicated-only config that
lacks that key), fails explicitly and **never falls back to ordinary weights**: WS replies
`{"type":"error","error":"bad_request","reason":"unknown_unit","sessionId":...}` and closes with code `1008`;
batch HTTP returns `400` with `detail: {"error":"unknown_unit","unit":...}`. An ordinary backend activation
failure (`failed_activation`) also refuses ordinary unit sessions but does not block `asr_first_speaker`
requests, which load and decode on their own backend.

**VRAM and residency:** coload keeps two model footprints resident at once (ordinary `asr` plus the FS
model; each R2T2 vLLM instance defaults to `gpu_memory_utilization: 0.30` of total GPU memory). Leave
`POLYASR_FIRST_SPEAKER_COLOAD` off on GPUs without free VRAM for the second footprint, keep
`POLYASR_COLOAD=1` (default) so alternating ordinary and FS sessions never evict and reload each other
(startup fails fast if `POLYASR_COLOAD` is explicitly `"0"`), and size the `asr_first_speaker` `footprint`
in the process node `units` config accordingly. On MLX, keep-warm and streaming self-heal probe/reload only
the default `ASR_UNIT` (`manager.recover(ASR_UNIT)` on unit reload), never evicting the co-resident FS session.

## Session Logs

Each WebSocket session is archived under
`logs/sessions/YYYY-MM-DD/HHMMSS-ws-SESSION/` (`input.flac` + `events.jsonl`);
HTTP uploads under `logs/http/YYYY-MM-DD/`. Used for replay/regression; not
tracked by git.

## Client

The reusable Dart/Flutter client lives in `client/dart` (package `asr_client`) and
is the single source of truth for the streaming ASR client (capture, disk spool,
protocol v2 resume, batch recovery and route failover). Benchday consumes it as a
git dependency pinned to a commit on `main` (no vendored copy):

```yaml
dependencies:
  asr_client:
    git:
      url: git@github.com:zigzag-tech/polyasr.git
      path: client/dart
      ref: <commit sha on main>
```

The client pins `mesh_route` by git revision in its own `pubspec.yaml` (no sibling
`meshlink` checkout path). It is ASR-only: PolyTTS (speech synthesis) is selected
and run independently by the host application's TTS engine/client and is never a
dependency of `asr_client`. Tests use injected fake recorders/transports
(`flutter test` in `client/dart`); `no_shipped_endpoints_test.dart` forbids shipping
production endpoints.
