#!/usr/bin/env python3
"""
CUDA Qwen3-ASR server. Same HTTP/WS contract as the MLX server so clients
are interchangeable. Runs Qwen3-ASR on an NVIDIA GPU via the official
`qwen-asr` package.

HTTP (batch):
  POST /v1/audio/transcriptions — OpenAI-compatible, multipart file upload

WebSocket (streaming):
  WS /ws/transcribe — send binary PCM16 16kHz mono frames, receive JSON:
    {"partial": "text so far..."}   — interim result while speaking
    {"final": "complete sentence"}  — after silence detected
    {"done": true}                  — server closed stream

Health:
  GET /health

Session logging (VAD/speaker/regression archive) is preserved from the
MLX server unchanged — per-session input.pcm → FLAC + events.jsonl.
"""

import os
import sys
import io
import copy
import gc
import json
import time
import uuid
import struct
import asyncio
import tempfile
import logging
import wave
import contextlib
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Body, Query, Request, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse

# Shared poly* modules live in the repo root; this server runs from cuda/.
# Append (not insert) so the root-level MLX server.py never shadows this module
# when this file is imported as `server`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from livestack_node import ManagedUnit, ModelManager, ResidencyPolicy, free_cuda, trim_ram  # noqa: E402
import polyasr_align  # noqa: E402
import polyasr_public_errors as pub  # noqa: E402
import polyasr_diarize  # noqa: E402
from first_speaker import transcribe_after_opening_cuda  # noqa: E402
from runtime_preflight import validate_pytorch_stack  # noqa: E402
from asr_backends import load_backend  # noqa: E402
from backend_config import BackendController, DEFAULTS, context_text  # noqa: E402
from log_storage import prune_log_storage  # noqa: E402
from asr_evidence import AsrEvidence, inventory as evidence_inventory  # noqa: E402
from harmony_units import (  # noqa: E402
    FIRST_SPEAKER_KIND, FIRST_SPEAKER_UNIT, UNIT_ATTRIBUTES, UnknownUnitError,
    first_speaker_coload_enabled, model_family, resolve_fs_model_path,
    resolve_request_unit, validate_coload_startup,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("polyasr-cuda")


def _env(name: str, default: str) -> str:
    """Read POLYASR_<name>, falling back to the legacy ASR_<name> so existing
    systemd units keep working until they're updated."""
    return os.environ.get(f"POLYASR_{name}") or os.environ.get(f"ASR_{name}", default)


def _envflag(name: str, default: str) -> bool:
    return _env(name, default).lower() not in {"0", "false", "no"}


# 1.7B is the default on this node — the RTX 3090 has enough VRAM and
# the better-quality 1.7B weights are why we're here instead of on MLX.
DEVICE = _env("DEVICE", "cuda:0")
DTYPE = _env("DTYPE", "bfloat16")  # bfloat16 | float16
def _config_path() -> Path:
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--config":
            return Path(sys.argv[index + 1]).expanduser().resolve()
    return Path(__file__).with_name("asr-config.json")


backend_controller = BackendController(_config_path(), fallback=DEFAULTS)
_asr_evidence = AsrEvidence()


def _asr_settings() -> dict:
    return backend_controller.current


def _model_name() -> str:
    settings = _asr_settings()
    return settings[settings["backend"]]["model"]
# Forced aligner (loaded lazily by /v1/align as a separate managed unit).
ALIGNER_MODEL = _env("ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B")
# Speaker-diarization unit (pyannote, loaded lazily by /v1/diarize). Runs on the
# GPU by default; override with POLYASR_DIARIZE_DEVICE (e.g. "cpu").
DIARIZE_DEVICE = _env("DIARIZE_DEVICE", DEVICE)
# Idle-evict the resident model after this many seconds (0 = never evict) so a
# co-resident polytts/renderer can reclaim the GPU.
IDLE_EVICT_SECONDS = int(_env("IDLE_EVICT_SECONDS", "180"))
WARM_ON_START = _envflag("WARM_ON_START", "0")
# Co-residency: when on (default), loading a unit does NOT evict the other, so
# benchday's 'asr' stays warm even when unchain loads 'align'. Set to 0 for the
# historical one-model-in-VRAM eviction behaviour.
COLOAD = _envflag("COLOAD", "1")
ASR_FINAL_WAIT_PARTIAL = _envflag("FINAL_WAIT_PARTIAL", "0")
ASR_PARTIALS_ENABLED = _envflag("PARTIALS_ENABLED", "1")
FAKE_TRANSCRIBE = _env("FAKE_TRANSCRIBE", "").lower() in {"1", "true", "yes"}
FAKE_TRANSCRIBE_DELAY_SEC = float(_env("FAKE_TRANSCRIBE_DELAY_SEC", "0.0"))
_vad_model = None
_voice_encoder = None
# Serializes every model load/unload/transcribe/align call. The idle-evict sweep
# and POST /model/unload also take this lock so eviction never races an in-flight
# transcription. get_session()/manager.ensure() are always called while holding
# it (or from within a run_transcribe closure that holds it).
_transcribe_lock = polyasr_align.PriorityGpuLock()
# Hard ceiling on one alignment chunk's audio length, even when a caller asks
# for more. Warm 30 s chunks hold the GPU lock ~1.2 s on R2T2; 15 s bounds the
# uninterrupted batch hold well inside Benchday's 4 s backlog threshold.
ALIGN_MAX_CHUNK_SECONDS_CAP = max(1, int(_env("ALIGN_MAX_CHUNK_SECONDS_CAP", "15")))


def _cap_align_chunk_seconds(value) -> int:
    return max(1, min(int(value), ALIGN_MAX_CHUNK_SECONDS_CAP))

# Maximum audio bytes an `ack` may run ahead of decode. When GPU decode lags,
# `ackSeq` trails it so client backlog failover measures real decode lag.
ACK_DECODE_LEAD_SEC = float(_env('ACK_DECODE_LEAD_SEC', '2.0'))
# Max audio seconds per non-streaming model call at stop. Qwen returns '' (empty
# decode, no error) on a >30s single numpy blob.
STOP_DECODE_MAX_CHUNK_SEC = float(_env('STOP_DECODE_MAX_CHUNK_SEC', '15.0'))

# How many transcription requests are being served right now. Reported on the
# livestack readiness descriptor as `load.in_flight` so a client picking between
# engines can tell a busy one from an idle one BEFORE latency says so — latency
# only reports saturation after somebody's request was the one that waited.
#
# This has to be counted here rather than derived from livestack leases. The
# batch and websocket paths reach the model through `manager.ensure`, which
# takes a `__usage__:` lease; those leases mark recency, not work, and they live
# for the whole idle-evict TTL (900 s here). Counting them would report this node
# busy for fifteen minutes after a single request, and NOT counting them — which
# is correct — leaves real concurrent work invisible. Measured on
# xc-tower-ubuntu: six concurrent transcriptions, `in_flight` stuck at 0.
_in_flight_lock = threading.Lock()
_in_flight_count = 0


@contextlib.contextmanager
def _in_flight():
    """Count one request for the duration of its handler."""
    global _in_flight_count
    with _in_flight_lock:
        _in_flight_count += 1
    try:
        yield
    finally:
        with _in_flight_lock:
            _in_flight_count -= 1

# -------------------------------------------------------------------------
# Session logging: audio + events are archived per-session for troubleshooting
# (VAD tuning, speaker-embedding diagnostics, ASR regression tests). Disabled
# by setting ASR_LOG_DIR="". Raw PCM is written incrementally (crash-safe)
# and converted to FLAC (lossless, ~60% of WAV size) at session close.
# -------------------------------------------------------------------------
_log_dir_env = _env("LOG_DIR", "logs")
if _log_dir_env:
    _p = Path(_log_dir_env)
    LOG_DIR = _p if _p.is_absolute() else Path(__file__).parent / _p
else:
    LOG_DIR = None

# Silero VAD: chunk must be exactly 512 samples at 16kHz (~32ms).
VAD_CHUNK_SAMPLES = 512
VAD_THRESHOLD = 0.5
# Minimum audio length (sec) before computing a speaker embedding. Embeddings
# on very short clips are unstable.
MIN_EMBED_SEC = 1.0
MIN_EMBED_BYTES_CONST = int(MIN_EMBED_SEC * 16000 * 2)
# Cosine similarity threshold for "same speaker as reference". Was 0.70, which
# rejected the account owner's own voice: over 7 days (2026-09-16..23) every
# rejected score sat between 0.59 and 0.70 — 69 rejects, 259 s of speech — and
# each one froze coverage and sent the dictation to a full batch re-upload.
SPEAKER_SIM_THRESHOLD = float(_env("SPEAKER_SIM_THRESHOLD", "0.50"))
# The unit serves a model trained to write only the first speaker. The model
# alone decides whose words count: no speaker gate, and every piece after the
# first is decoded behind the speaker's opening (first_speaker.py).
FIRST_SPEAKER = _envflag("FIRST_SPEAKER", "0")
# Co-unit mode hosts asr_first_speaker beside ordinary asr in one server process.
FIRST_SPEAKER_COLOAD = first_speaker_coload_enabled(os.environ) and not FIRST_SPEAKER
# The merged first-speaker model: a local directory, not a pinned hub revision.
FIRST_SPEAKER_MODEL = resolve_fs_model_path(dedicated=FIRST_SPEAKER, env=os.environ)
_fs_gpu_mem_env = os.environ.get("POLYASR_FIRST_SPEAKER_GPU_MEMORY_UTILIZATION", "").strip()
FIRST_SPEAKER_GPU_MEMORY_UTILIZATION = float(_fs_gpu_mem_env) if _fs_gpu_mem_env else None
validate_coload_startup(dedicated=FIRST_SPEAKER, fake=FAKE_TRANSCRIBE, env=os.environ)
ASR_PROTOCOL_VERSION = 1
ASR_FRAME_MAGIC = b"BASR"
ASR_FRAME_HEADER_BYTES = 16
ASR_FRAME_TYPE_AUDIO = 1
ASR_RESUME_TTL_SEC = float(_env("RESUME_TTL_SEC", "300"))

# Control-message protocol. The binary audio FRAMING is unchanged (still
# ASR_PROTOCOL_VERSION), so a v2 server keeps accepting v1 frames byte for byte;
# v2 only adds `finalCapturedSeq` on stop and `recognizedThroughSeq` on final.
# Negotiated per session: a client that asks for v2 gets `control` echoed in the
# ack, and one that does not stays on v1 semantics.
ASR_CONTROL_PROTOCOL_VERSION = 2

# How long a completed stop result stays answerable so a reconnecting client
# gets the SAME transcript instead of provoking a second finalization of one
# utterance. Past this horizon the server says so explicitly (`stopExpired`)
# rather than silently decoding again under a stop id it no longer recognizes.
ASR_STOP_RESULT_TTL_SEC = float(_env("STOP_RESULT_TTL_SEC", "300"))

# How much uncommitted accepted audio must pile up before the server commits a
# stable recognized prefix. The commit boundary is always a VAD silence
# boundary (that is the only thing that appends to `gated_audio`), so segments
# never cut a word and no acoustic overlap has to be carried into the live tail
# — the bounded overlap the design allows for is zero by construction of the
# boundary, which is also why the merge needs no text-level dedup guess.
ASR_STABLE_COMMIT_MIN_SEC = float(_env("STABLE_COMMIT_MIN_SEC", "8"))


def join_transcript(prefix: str, suffix: str) -> str:
    """Concatenate two independently recognized segments.

    Chinese/Japanese/Korean do not use interword spaces, so a separator between
    two CJK characters is a visible defect; everywhere else one space is right.
    Decided on the two characters at the seam — never by guessing whether the
    segments overlap in text, which is the mistake that makes concatenated
    recognition drop or duplicate words.
    """
    prefix = (prefix or "").strip()
    suffix = (suffix or "").strip()
    if not prefix:
        return suffix
    if not suffix:
        return prefix
    sep = "" if _is_cjk(prefix[-1]) and _is_cjk(suffix[0]) else " "
    return f"{prefix}{sep}{suffix}"


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


class AsrProtocolSession:
    """In-memory journal for one ASR streaming utterance.

    WebSocket delivery can be choppy; this state lets a reconnect resume at
    the highest contiguous audio seq and prevents duplicate chunks from being
    processed twice by the same ASR server process.
    """

    def __init__(self, session_id: str, unit: Optional[str] = None):
        now = time.monotonic()
        self.session_id = session_id
        self.unit = unit or ASR_UNIT
        self.backend = _asr_settings()["backend"]
        self.context = ""
        self.created = now
        self.updated = now
        self.chunks = {}
        self.accepted_bytes = 0
        self.highest_contiguous_seq = -1
        self.gated_audio = bytearray()
        self.pending_audio = bytearray()
        self.partial_audio = bytearray()
        self.raw_partial_audio = bytearray()
        self.staging = bytearray()
        self.gate_state = {'silence_run': 0, 'gate_was_open': False}
        self.reference_embedding = None
        self.last_partial_text = ""
        self.raw_signal_bytes = 0
        self.raw_signal_bytes_at_last_partial = 0
        self.native_stream_state = None
        # Next contiguous chunk seq (exclusive count) already handed to decode.
        # Lives on the session (not the socket) so a reconnect decodes acked
        # chunks that had not yet been decoded without re-feeding earlier ones.
        self.decoded_seq = 0
        # The connection's CoverageLedger. Kept here so a resumed connection
        # continues it: a fresh ledger on resume could only claim the bytes the
        # NEW socket carried, so every final after a mid-dictation reconnect
        # read as uncovered and sent the client to a full re-upload.
        self.ledger = None
        self.opening = None
        self.final_text = None
        self.final_stop_id = None
        # Coverage proof for the cached final: the highest contiguous client
        # chunk that transcript actually includes. None means "this text was not
        # produced by decoding the accepted audio" (a promoted partial), which a
        # v2 client must not treat as complete.
        self.final_recognized_through_seq = None
        self.final_at = None
        # Immutable recognized prefix and the byte offset into `gated_audio` it
        # covers. Everything before `stable_bytes` has been decoded once and is
        # never decoded again — this is what stops a stop from costing a full
        # re-transcription of the whole utterance.
        self.stable_text = ""
        self.stable_bytes = 0

    def accept(self, seq: int, payload: bytes) -> bool:
        if time.monotonic() - self.created > _asr_settings()["max_session_seconds"]:
            raise ValueError("ASR session exceeds configured duration limit")
        if not isinstance(seq, int) or seq < 0:
            raise ValueError("audio sequence must be a nonnegative integer")
        if seq > int(_asr_settings()["max_session_seconds"] * 1000):
            raise ValueError("audio sequence exceeds configured session limit")
        if len(payload) > 2 * 16000 * 2:
            raise ValueError("audio frame exceeds 2 seconds")
        max_bytes = int(_asr_settings()["max_session_seconds"] * 16000 * 2)
        if self.accepted_bytes + len(payload) > max_bytes:
            raise ValueError("ASR session exceeds configured duration limit")
        self.updated = time.monotonic()
        if seq in self.chunks:
            return False
        self.chunks[seq] = payload
        self.accepted_bytes += len(payload)
        while self.highest_contiguous_seq + 1 in self.chunks:
            self.highest_contiguous_seq += 1
        return True

    def raw_audio(self) -> bytes:
        return b"".join(self.chunks[seq] for seq in sorted(self.chunks))

    def sync_from_connection(
        self,
        *,
        gated_audio: bytearray,
        pending_audio: bytearray,
        partial_audio: bytearray,
        raw_partial_audio: bytearray,
        staging: bytearray,
        gate_state: dict,
        reference_embedding,
        last_partial_text: str,
        raw_signal_bytes: int,
        raw_signal_bytes_at_last_partial: int,
        native_stream_state,
        stable_text: str = "",
        stable_bytes: int = 0,
    ) -> None:
        self.updated = time.monotonic()
        self.gated_audio = bytearray(gated_audio)
        self.pending_audio = bytearray(pending_audio)
        self.partial_audio = bytearray(partial_audio)
        self.raw_partial_audio = bytearray(raw_partial_audio)
        self.staging = bytearray(staging)
        self.gate_state = dict(gate_state)
        self.reference_embedding = reference_embedding
        self.last_partial_text = last_partial_text
        self.raw_signal_bytes = raw_signal_bytes
        self.raw_signal_bytes_at_last_partial = raw_signal_bytes_at_last_partial
        self.native_stream_state = native_stream_state
        self.stable_text = stable_text
        self.stable_bytes = stable_bytes

    def stop_result_is_fresh(self, stop_id: str) -> bool:
        """Can this stop id still be answered from the cache?"""
        if self.final_text is None or self.final_stop_id != stop_id:
            return False
        if self.final_at is None:
            return False
        return (time.monotonic() - self.final_at) <= ASR_STOP_RESULT_TTL_SEC


_protocol_sessions = {}


def _prune_protocol_sessions():
    now = time.monotonic()
    ttl = min(ASR_RESUME_TTL_SEC, _asr_settings()["max_session_seconds"])
    stale = [
        sid for sid, sess in _protocol_sessions.items()
        if now - sess.updated > ttl
    ]
    for sid in stale:
        _protocol_sessions.pop(sid, None)


def _ensure_session_capacity() -> None:
    _prune_protocol_sessions()
    limit = _asr_settings()["max_sessions"]
    if len(_protocol_sessions) < limit:
        return
    # Empty handshakes and completed results do not own unfinalized audio. Drop
    # the oldest of those first; live resumable audio is never silently evicted.
    removable = sorted(
        (session for session in _protocol_sessions.values()
         if not session.chunks or session.final_text is not None),
        key=lambda session: session.updated,
    )
    for session in removable:
        _protocol_sessions.pop(session.session_id, None)
        if len(_protocol_sessions) < limit:
            return
    raise RuntimeError("ASR resumable-session limit reached")


def _new_protocol_session(session_id: str) -> AsrProtocolSession:
    _ensure_session_capacity()
    sess = AsrProtocolSession(session_id)
    _protocol_sessions[session_id] = sess
    return sess


def _get_or_create_protocol_session(session_id: str) -> AsrProtocolSession:
    _prune_protocol_sessions()
    sess = _protocol_sessions.get(session_id)
    if sess is None:
        _ensure_session_capacity()
        sess = AsrProtocolSession(session_id)
        _protocol_sessions[session_id] = sess
    return sess


def _decode_protocol_audio_frame(frame: bytes):
    if len(frame) < ASR_FRAME_HEADER_BYTES:
        return None
    if frame[:4] != ASR_FRAME_MAGIC:
        return None
    version = frame[4]
    frame_type = frame[5]
    if version != ASR_PROTOCOL_VERSION or frame_type != ASR_FRAME_TYPE_AUDIO:
        return None
    seq = int.from_bytes(frame[8:16], "big", signed=False)
    return seq, frame[ASR_FRAME_HEADER_BYTES:]


def _torch_dtype():
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
        DTYPE, torch.bfloat16
    )


_ordinary_backend_ref: dict = {"backend": None}
_fs_backend_ref: dict = {"backend": None}


def _check_fs_model_dir(model_path: str) -> None:
    if not model_path:
        raise RuntimeError(
            "first-speaker unit requires a non-empty model path "
            "(POLYASR_FIRST_SPEAKER_MODEL or FIRST_SPEAKER_MODEL)"
        )
    if not FAKE_TRANSCRIBE and not Path(model_path).is_dir():
        raise RuntimeError(f"first-speaker model directory does not exist: {model_path}")


def _load_asr_model():
    """Loader for the primary unit ASR_UNIT: FS model in dedicated FIRST_SPEAKER
    mode, ordinary model otherwise (including coload)."""
    global _loaded_backend
    settings = _asr_settings()
    path = FIRST_SPEAKER_MODEL if FIRST_SPEAKER else ""
    if FIRST_SPEAKER:
        _check_fs_model_dir(path)
    log.info("Loading ASR model %s on %s (%s, backend=%s) ...",
             path or _model_name(), DEVICE, DTYPE, settings["backend"])
    model = load_backend(settings, device=DEVICE, dtype=DTYPE, model_path=path)
    _ordinary_backend_ref["backend"] = model
    _loaded_backend = model
    log.info("ASR model loaded successfully.")
    return model


def _free_asr_backend():
    global _loaded_backend
    backend = _ordinary_backend_ref["backend"]
    _ordinary_backend_ref["backend"] = None
    try:
        if backend is not None:
            backend.close()
    finally:
        if _loaded_backend is backend:
            _loaded_backend = None
        free_cuda()


def _load_fs_asr_model():
    """Loader for the co-resident asr_first_speaker unit: never loads ordinary weights."""
    _check_fs_model_dir(FIRST_SPEAKER_MODEL)
    settings = _asr_settings()
    if FIRST_SPEAKER_GPU_MEMORY_UTILIZATION is not None:
        settings = {**settings, "r2t2": {**settings["r2t2"],
                    "gpu_memory_utilization": FIRST_SPEAKER_GPU_MEMORY_UTILIZATION}}
    log.info("Loading first-speaker ASR model %s on %s (%s) ...", FIRST_SPEAKER_MODEL, DEVICE, DTYPE)
    model = load_backend(settings, device=DEVICE, dtype=DTYPE, model_path=FIRST_SPEAKER_MODEL)
    _fs_backend_ref["backend"] = model
    log.info("First-speaker ASR model loaded successfully.")
    return model


def _free_fs_asr_backend():
    # Holds only its own backend reference: never closes ordinary _loaded_backend.
    backend = _fs_backend_ref["backend"]
    _fs_backend_ref["backend"] = None
    try:
        if backend is not None:
            backend.close()
    finally:
        free_cuda()


def _load_align_model():
    """Loader for the forced-alignment model (managed unit 'align'): an ASR
    model bundled with the forced aligner so transcribe(return_time_stamps=True)
    emits per-char timestamps."""
    settings = _asr_settings()
    selected = settings[settings["backend"]]
    align_asr_model = selected["model"]
    try:
        from huggingface_hub import snapshot_download
        align_asr_path = snapshot_download(repo_id=align_asr_model, revision=selected["revision"])
    except Exception:
        align_asr_path = align_asr_model
    log.info("Loading aligner %s + %s on %s (backend=%s) ...",
             align_asr_path, ALIGNER_MODEL, DEVICE, settings["backend"])
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(
        align_asr_path,
        dtype=_torch_dtype(),
        device_map=DEVICE,
        # Dense Chinese narration in a 270s chunk can be ~600-1200 chars; 256
        # silently truncated. Match unchain's qwen3_asr.py budget.
        max_new_tokens=2048,
        forced_aligner=ALIGNER_MODEL,
        forced_aligner_kwargs=dict(dtype=_torch_dtype(), device_map=DEVICE),
    )
    log.info("Aligner model loaded successfully.")
    return model


def _load_diarize_model():
    """Loader for the speaker-diarization unit 'diarize': a pyannote pipeline
    (shared loader so the MLX and CUDA servers stay DRY). Runs on DIARIZE_DEVICE
    (the GPU by default)."""
    log.info("Loading diarization pipeline: %s (device=%s) ...",
             polyasr_diarize.DEFAULT_MODEL, DIARIZE_DEVICE)
    pipeline = polyasr_diarize.load_pipeline(DIARIZE_DEVICE)
    log.info("Diarization pipeline loaded.")
    return pipeline


# polycore model units. asr is HARD_PIN by default — benchday needs an engine hot
# at all times; it is never idle-evicted. align/diarize are demand-driven (load
# lazily, evict when idle). The manager + residency policy (LocalCoordinator
# standalone, or livestack's LivestackCoordinator) is wired by attach() once `app`
# exists, below.
#
# A SECOND polyasr sharing one card is a different case, and the reason this tier
# is a knob. Residency is per PROCESS: two nodes serving `asr` on one GPU hold two
# copies of the weights, and two HARD_PINs are two floors neither of which Harmony
# may ever preempt. On xc-tower-ubuntu that was 9.5 GB of un-evictable VRAM on a
# 24 GB card sitting at 96%, for a replica serving 3 requests a day. The replica is
# worth having for concurrency; it is not worth a permanent floor. So the PRIMARY
# keeps the floor and a replica sets POLYASR_ASR_RESIDENCY=unpinned (or soft_pin,
# to stay warm until the card is actually under pressure) and earns its residence.
HOST_ID = _env("HOST_ID", "zz-tower0")
_RESIDENCY_TIERS = {"hard_pin": ResidencyPolicy.HARD_PIN,
                    "soft_pin": ResidencyPolicy.SOFT_PIN,
                    "unpinned": ResidencyPolicy.UNPINNED}
_asr_tier = _env("ASR_RESIDENCY", "unpinned").strip().lower()
if _asr_tier not in _RESIDENCY_TIERS:
    # Invalid policy must not create an unevictable GPU floor.
    log.warning("POLYASR_ASR_RESIDENCY=%r is not one of %s — using unpinned",
                _asr_tier, ", ".join(sorted(_RESIDENCY_TIERS)))
    _asr_tier = "unpinned"
_loaded_backend = None

# A first-speaker server is another kind of node with another unit name; see the
# MLX server.py for why.
ASR_UNIT = FIRST_SPEAKER_UNIT if FIRST_SPEAKER else "asr"
NODE_KIND = FIRST_SPEAKER_KIND if FIRST_SPEAKER else "polyasr"
_UNITS = {
    # footprint = VRAM bytes (weights + peak activation). Initial estimates from the
    # 2026-06-27 align OOM + /health; refine with livestack_node.measure_footprint().
    ASR_UNIT: ManagedUnit(ASR_UNIT, _load_asr_model, _free_asr_backend, attributes=UNIT_ATTRIBUTES[ASR_UNIT], footprint=8_000_000_000,
                          residency_policy=_RESIDENCY_TIERS[_asr_tier]),
}
if not FIRST_SPEAKER:
    _UNITS |= {
        "align": ManagedUnit("align", _load_align_model, free_cuda, attributes=UNIT_ATTRIBUTES["align"], footprint=8_000_000_000),
        "diarize": ManagedUnit("diarize", _load_diarize_model, free_cuda, attributes=UNIT_ATTRIBUTES["diarize"], footprint=2_500_000_000),
    }
if FIRST_SPEAKER_COLOAD:
    _fs_unit_attributes = {
        **UNIT_ATTRIBUTES[FIRST_SPEAKER_UNIT],
        "asr_model": FIRST_SPEAKER_MODEL or UNIT_ATTRIBUTES[FIRST_SPEAKER_UNIT]["asr_model"],
        "asr_family": model_family(FIRST_SPEAKER_MODEL or UNIT_ATTRIBUTES[FIRST_SPEAKER_UNIT]["asr_model"]),
    }
    _UNITS[FIRST_SPEAKER_UNIT] = ManagedUnit(
        FIRST_SPEAKER_UNIT, _load_fs_asr_model, _free_fs_asr_backend,
        attributes=_fs_unit_attributes, footprint=8_000_000_000)
manager = None      # polycore.ModelManager: inert below, replaced by _attach_livestack()
residence = None    # LivestackCoordinator (None until _attach_livestack())


def get_session(unit: Optional[str] = None):
    """Return the resident backend for `unit` (default ASR_UNIT), loading it if
    needed. Resets the idle timer. Call only from the GPU executor thread or
    code already holding _transcribe_lock."""
    target = unit or ASR_UNIT
    return manager.ensure(ASR_UNIT) if target == ASR_UNIT else manager.ensure(target)


def _is_fs_unit(unit: Optional[str]) -> bool:
    return (unit or ASR_UNIT) == FIRST_SPEAKER_UNIT


def _unit_call_kwargs(unit: Optional[str]) -> dict:
    # Omit `unit` on default-unit calls so existing zero-arg/monkeypatched
    # decoders and stream helpers keep their exact call signature.
    return {} if unit in (None, ASR_UNIT) else {"unit": unit}


def get_vad():
    """Lazy-load Silero VAD (ONNX)."""
    global _vad_model
    if _vad_model is None:
        log.info("Loading Silero VAD ...")
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad(onnx=True)
        log.info("Silero VAD loaded.")
    return _vad_model


def get_encoder():
    """Lazy-load Resemblyzer voice encoder."""
    global _voice_encoder
    if _voice_encoder is None:
        log.info("Loading Resemblyzer voice encoder ...")
        from resemblyzer import VoiceEncoder
        _voice_encoder = VoiceEncoder(device="cpu", verbose=False)
        log.info("Voice encoder loaded.")
    return _voice_encoder


def pcm_to_float32(pcm: bytes) -> np.ndarray:
    """Convert PCM16 bytes to normalized float32 mono samples."""
    if len(pcm) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def pcm_has_signal(pcm: bytes) -> bool:
    """Cheap energy gate for raw partial scheduling.

    Silero VAD can miss short or quiet tails, so this intentionally uses a
    low bar. It only suppresses obvious silence from repeatedly triggering
    expensive raw-buffer transcription.
    """
    if len(pcm) < 2:
        return False
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return False
    abs_samples = np.abs(samples.astype(np.int32))
    return float(abs_samples.mean()) >= 80 or int(abs_samples.max()) >= 900


def vad_for(gate_state: dict):
    """This utterance's own VAD: the shared weights, its own memory. Silero is
    recurrent. With one memory for the whole process, an utterance began with
    whatever the previous one left, which could deafen the VAD to all of it, and
    simultaneous utterances disturbed each other."""
    if gate_state.get('vad') is None:
        gate_state['vad'] = copy.copy(get_vad())
        gate_state['vad'].reset_states()
    return gate_state['vad']


def vad_speech_prob(pcm_bytes: bytes, gate_state: dict) -> float:
    """Max Silero-VAD speech probability across the chunks in *pcm_bytes*."""
    if FAKE_TRANSCRIBE:
        return 1.0 if pcm_has_signal(pcm_bytes) else 0.0
    samples = pcm_to_float32(pcm_bytes)
    if len(samples) < VAD_CHUNK_SAMPLES:
        return 0.0
    import torch
    model = vad_for(gate_state)
    max_prob = 0.0
    for i in range(0, len(samples) - VAD_CHUNK_SAMPLES + 1, VAD_CHUNK_SAMPLES):
        chunk = torch.from_numpy(samples[i:i + VAD_CHUNK_SAMPLES])
        prob = model(chunk, 16000).item()
        if prob > max_prob:
            max_prob = prob
    return max_prob


def compute_embedding(pcm_bytes: bytes) -> Optional[np.ndarray]:
    """Compute a speaker embedding for the given PCM16 audio.

    Returns None if the clip is too short or preprocessing fails.
    """
    if len(pcm_bytes) < MIN_EMBED_BYTES_CONST:
        return None
    if FAKE_TRANSCRIBE:
        return np.ones(256, dtype=np.float32)
    try:
        from resemblyzer import preprocess_wav
        wav = pcm_to_float32(pcm_bytes)
        wav = preprocess_wav(wav, source_sr=16000)
        if len(wav) < 16000:  # preprocess_wav trims silence; need >=1s
            return None
        enc = get_encoder()
        return enc.embed_utterance(wav)
    except Exception:
        log.exception("Embedding failed")
        return None


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SessionLogger:
    """Per-connection logger. Writes raw PCM to *input.pcm* as audio arrives
    (append-only, crash-safe) and events to *events.jsonl*. On close, PCM is
    transcoded to lossless FLAC and the .pcm file is removed.

    All methods swallow exceptions — logging failures must not break ASR.
    """

    def __init__(self, kind: str = "ws"):
        self.enabled = False
        self.dir: Optional[Path] = None
        self.pcm_file = None
        self.events_file = None
        self.start_monotonic = time.monotonic()
        self.session_id = uuid.uuid4().hex[:8]
        self.bytes_written = 0
        if LOG_DIR is None:
            return
        try:
            now = datetime.now()
            day_dir = LOG_DIR / "sessions" / now.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            self.dir = day_dir / f"{now.strftime('%H%M%S')}-{kind}-{self.session_id}"
            self.dir.mkdir()
            self.pcm_file = open(self.dir / "input.pcm", "wb")
            self.events_file = open(self.dir / "events.jsonl", "w", encoding="utf-8")
            self.enabled = True
            self.event("start", {"session_id": self.session_id, "kind": kind,
                                 "model": _model_name(), "backend": "cuda"})
        except Exception:
            log.exception("SessionLogger init failed; logging disabled for this session")
            self.enabled = False

    def _ms(self) -> int:
        return int((time.monotonic() - self.start_monotonic) * 1000)

    def audio(self, data: bytes) -> None:
        if not self.enabled:
            return
        try:
            self.pcm_file.write(data)
            self.bytes_written += len(data)
        except Exception:
            log.exception("SessionLogger.audio write failed")

    def event(self, type_: str, data: Optional[dict] = None) -> None:
        if not self.enabled:
            return
        try:
            ev = {"t_ms": self._ms(), "type": type_}
            if data:
                ev.update(data)
            self.events_file.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self.events_file.flush()
        except Exception:
            log.exception("SessionLogger.event write failed")

    def close(self) -> None:
        """Close handles and transcode PCM → FLAC. Safe to call once."""
        if not self.enabled:
            return
        # Logged BEFORE disabling: event() is a no-op once disabled, so the
        # other order never wrote `close` or the session's duration.
        self.event("close", {"audio_bytes": self.bytes_written,
                             "duration_ms": self._ms()})
        self.enabled = False
        try:
            if self.pcm_file:
                self.pcm_file.close()
            if self.events_file:
                self.events_file.close()
        except Exception:
            log.exception("SessionLogger close failed")
        # Transcode PCM → FLAC (lossless, ~40% smaller than WAV).
        pcm_path = self.dir / "input.pcm"
        flac_path = self.dir / "input.flac"
        try:
            if pcm_path.exists() and pcm_path.stat().st_size > 0:
                import soundfile as sf
                pcm = np.fromfile(str(pcm_path), dtype=np.int16)
                sf.write(str(flac_path), pcm, 16000,
                         format="FLAC", subtype="PCM_16")
                pcm_path.unlink()
                log.info("Session log: %s (%.2fs audio)", self.dir,
                         len(pcm) / 16000.0)
            elif pcm_path.exists():
                pcm_path.unlink()  # empty file — drop it
        except Exception:
            log.exception("FLAC transcode failed; keeping .pcm")
        try:
            prune_log_storage(LOG_DIR)
        except Exception:
            log.exception("polyASR log retention failed")


def _log_http_request(audio_bytes: bytes, filename: str, text: str,
                       language: Optional[str]) -> None:
    """Archive an HTTP batch request + its transcription."""
    if LOG_DIR is None:
        return
    try:
        now = datetime.now()
        day_dir = LOG_DIR / "http" / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        rid = uuid.uuid4().hex[:8]
        prefix = day_dir / f"{now.strftime('%H%M%S')}-{rid}"
        suffix = Path(filename).suffix if filename else ".bin"
        (prefix.with_suffix(suffix)).write_bytes(audio_bytes)
        meta = {"timestamp": now.isoformat(timespec="seconds"),
                "filename": filename,
                "language": language,
                "model": _model_name(),
                "backend": "cuda",
                "text": text}
        (prefix.with_suffix(".json")).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        prune_log_storage(LOG_DIR)
    except Exception:
        log.exception("HTTP request logging failed")


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw PCM16 mono data in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def rms_energy(pcm_data: bytes) -> float:
    """Calculate RMS energy of PCM16 data."""
    n_samples = len(pcm_data) // 2
    if n_samples == 0:
        return 0.0
    samples = struct.unpack(f"<{n_samples}h", pcm_data[:n_samples * 2])
    return (sum(s * s for s in samples) / n_samples) ** 0.5


def native_streaming_available(unit: Optional[str] = None) -> bool:
    if FAKE_TRANSCRIBE or FIRST_SPEAKER or _is_fs_unit(unit):
        return False        # a first-speaker model is trained on whole pieces
    with _transcribe_lock:
        session = get_session() if unit in (None, ASR_UNIT) else get_session(unit)
    return bool(getattr(session, "native_streaming", False))


def init_native_stream(context: str, unit: Optional[str] = None):
    with _transcribe_lock:
        session = get_session() if unit in (None, ASR_UNIT) else get_session(unit)
        return session.init_stream(context)


def _init_native_stream_sync(context: str, unit: Optional[str] = None):
    available = (native_streaming_available() if unit in (None, ASR_UNIT)
                 else native_streaming_available(unit))
    if not available:
        return None
    return init_native_stream(context) if unit in (None, ASR_UNIT) else init_native_stream(context, unit)


async def init_native_stream_async(context: str, unit: Optional[str] = None):
    """Run native availability check + init off the ASGI event loop thread.

    Both acquire `_transcribe_lock` synchronously, which would freeze every
    socket on the worker if called directly from a coroutine while align holds
    the lock. The decoder cursor holds incoming audio meanwhile.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _init_native_stream_sync, context, unit)


async def feed_native_stream(state, pcm_data: bytes, unit: Optional[str] = None) -> str:
    if state is None or not pcm_data:
        return ""
    pcm = pcm_to_float32(pcm_data)
    if pcm.size == 0:
        return getattr(state, "text", "") or ""
    loop = asyncio.get_event_loop()

    def run_feed():
        with _transcribe_lock:
            session = get_session() if unit in (None, ASR_UNIT) else get_session(unit)
            return session.feed_stream(state, pcm)

    return (await loop.run_in_executor(None, run_feed) or "").strip()


async def finish_native_stream(state, unit: Optional[str] = None) -> str:
    if state is None:
        return ""
    loop = asyncio.get_event_loop()

    def run_finish():
        with _transcribe_lock:
            session = get_session() if unit in (None, ASR_UNIT) else get_session(unit)
            return session.finish_stream(state)

    return (await loop.run_in_executor(None, run_finish) or "").strip()


def _flatten_result_text(result) -> str:
    """qwen-asr `.transcribe()` returns a list of result objects (one per
    internal 30s chunk). Concatenate `.text` across them, preserving order.
    MLX Session.transcribe returned a single object; this helper normalizes
    both shapes so the WS/HTTP handlers don't care."""
    if result is None:
        return ""
    if isinstance(result, list):
        parts = [getattr(r, "text", "") or "" for r in result]
        return "".join(parts).strip()
    return (getattr(result, "text", "") or "").strip()


def _flatten_result_language(result) -> Optional[str]:
    if result is None:
        return None
    if isinstance(result, list):
        for r in result:
            lang = getattr(r, "language", None)
            if lang:
                return lang
        return None
    return getattr(result, "language", None)


# ---------------------------------------------------------------------------
app = FastAPI(title="polyasr (CUDA)", version="2.0.0")
pub.install(app)


def _gpu_call(fn):
    """Run a thunk under the GPU lock (warm/evict from the /livestack facade)."""
    with _transcribe_lock:
        return fn()


# Importing this module must stay inert: `manager` starts as a broker-less
# ModelManager (no threads, no network) so tests that import the module have
# something to call. Only the server entry point (`__main__`, below) attaches
# to Livestack. attach() starts the registrar that reports this port to the
# host broker, mesh attach, the idle sweep and the host-RAM ledger. When it
# ran at import, pytest on zz-joe (2026-11-21) registered the TEST process with
# the live broker under the live engine's own address, 127.0.0.1:8766/livestack.
# test_import_isolation.py pins this down.
manager = ModelManager(_UNITS, IDLE_EVICT_SECONDS, coload=COLOAD)


def _attach_livestack() -> None:
    """Become a livestack node: lease-driven residence exposed under /livestack.
    Call once, before uvicorn starts (attach() adds middleware). The server
    refuses to run without livestack_node: no standalone GPU residency."""
    global manager, residence
    try:
        from livestack_node import attach
        # `port` is what lets this node report for duty to the host broker on its
        # own — no LIVESTACK_PEERS entry, no broker restart. Same value we hand
        # uvicorn below; the broker cannot infer it, because a POST shows it our
        # source address, not what we listen on.
        # `in_flight` is now a first-class attach() argument rather than something
        # smuggled through `readiness()`. The facade labels it
        # `load.in_flight_source: "server"`, which is the part a consumer needs: it
        # tells 0-because-idle apart from 0-because-this-node-cannot-see-its-work.
        def _count() -> int:
            with _in_flight_lock:
                return _in_flight_count

        def _inventory() -> dict:
            cfg = _asr_settings()
            name = backend_controller.active or cfg["backend"]
            selected = cfg[name]
            streaming = "synthetic" if FIRST_SPEAKER else "native" if name == "r2t2" or selected.get("native_streaming") else "synthetic"
            from harmony_units import model_family
            inv = evidence_inventory(backend=name, model=selected["model"],
                                     model_revision=selected["revision"], streaming=streaming,
                                     evidence=_asr_evidence)
            align_model = _align_asr_model_id()
            inv["align_model"] = align_model
            inv["align_family"] = model_family(align_model)
            return inv

        manager, residence = attach(app, host_id=HOST_ID, kind=NODE_KIND, units=_UNITS,
                                    idle_seconds=IDLE_EVICT_SECONDS, coload=COLOAD,
                                    gpu_call=_gpu_call, port=int(_env("PORT", "8766")),
                                    in_flight=_count, inventory=_inventory)
    except ImportError as exc:
        raise RuntimeError("PolyASR requires Livestack Harmony; refusing standalone GPU residency") from exc


async def _idle_evict_loop():
    """Sweep every ~10s; evict the resident model once idle past the timeout so
    the GPU is freed for a co-resident polytts/renderer. Takes _transcribe_lock
    so eviction never races an in-flight transcription."""
    if IDLE_EVICT_SECONDS <= 0:
        return
    loop = asyncio.get_event_loop()

    def sweep():
        with _transcribe_lock:
            return manager.maybe_evict()

    while True:
        await asyncio.sleep(10)
        try:
            await loop.run_in_executor(None, sweep)
        except Exception:
            log.exception("idle-evict sweep failed")


def _has_unfinished_sessions() -> bool:
    _prune_protocol_sessions()
    return any(session.final_text is None for session in _protocol_sessions.values())


def _activate_configured_backend() -> None:
    if FAKE_TRANSCRIBE:
        return
    with _transcribe_lock:
        try:
            manager.recover(ASR_UNIT)
        except AttributeError as exc:
            # Older LivestackCoordinator deployments predate the optional
            # degradation notification. ModelManager raises only after its
            # reload has succeeded; verify that exact state before accepting it.
            expected = _asr_settings()["backend"]
            if ("on_degraded" not in str(exc)
                    or _loaded_backend is None
                    or _loaded_backend.name != expected
                    or not _UNITS[ASR_UNIT].loaded):
                raise
            log.warning("ASR reload succeeded; coordinator has no on_degraded hook")


async def _backend_config_loop() -> None:
    await backend_controller.watch(_has_unfinished_sessions, _activate_configured_backend)


@app.on_event("startup")
async def startup_event():
    if FAKE_TRANSCRIBE:
        backend_controller.active = _asr_settings()["backend"]
        asyncio.create_task(_backend_config_loop())
        log.info("POLYASR_FAKE_TRANSCRIBE enabled; skipping model/VAD/encoder preload.")
        return
    versions = validate_pytorch_stack()
    log.info("Runtime preflight passed: %s", versions)
    # Validate the inexpensive CPU-side dependencies before allocating several
    # gigabytes for Qwen. A broken VAD/encoder must fail cheap.
    get_vad()
    get_encoder()
    if LOG_DIR is not None:
        prune_log_storage(LOG_DIR)
    if WARM_ON_START:
        log.info("Pre-loading ASR model at startup (idle_evict=%ss)...", IDLE_EVICT_SECONDS)
        # A failed preload does not exit: the process stays up with /health 503 and
        # the config loop retries the activation with backoff (see
        # RETRY_FIRST_SECONDS in backend_config.py for the boot-time VRAM race).
        try:
            with _transcribe_lock:
                get_session()
        except Exception as exc:
            backend_controller.record_activation_failure(_asr_settings()["backend"], exc)
        else:
            backend_controller.active = _asr_settings()["backend"]
    else:
        # Configuration is selected; weights load only on real demand.
        backend_controller.active = _asr_settings()["backend"]
    asyncio.create_task(_idle_evict_loop())
    asyncio.create_task(_backend_config_loop())
    log.info("Server ready%s.", "" if backend_controller.active else
             " (ASR model NOT loaded; retrying)")


@app.on_event("shutdown")
async def shutdown_event():
    if manager is None:
        return
    loop = asyncio.get_event_loop()
    def unload():
        with _transcribe_lock:
            return manager.unload_now()
    await loop.run_in_executor(None, unload)
    log.info("Server shutdown released managed model executors.")


def _controller_refusal_code(exc: Exception) -> str:
    """backend_controller.request() refuses with RuntimeError: a full session
    table is rate_limited, anything else (failed activation) is unavailable."""
    return "rate_limited" if "concurrent request limit" in str(exc) else "unavailable"


@app.get("/health")
async def health():
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            idx = 0
            gpu = {
                "device": torch.cuda.get_device_name(idx),
                "mem_allocated_mb": round(torch.cuda.memory_allocated(idx) / 1e6, 1),
                "mem_reserved_mb": round(torch.cuda.memory_reserved(idx) / 1e6, 1),
            }
    except Exception:
        pass
    backend = backend_controller.status()
    backend_failed = bool(backend["error"])
    # Activation errors are exception text and config_file is a host path:
    # clients get a code, the full text is already in the server log.
    backend = {k: v for k, v in backend.items() if k != "config_file"}
    backend["error"] = "activation_failed" if backend_failed else None
    body = {"status": "error" if backend_failed else "ok",
            "model": _model_name(), "backend": "cuda",
            "asr_backend": backend, "dtype": DTYPE,
            "fake_transcribe": FAKE_TRANSCRIBE, "gpu": gpu,
            "manager": manager.status()}
    return JSONResponse(body, status_code=503 if backend_failed else 200)


@app.post("/model/unload")
async def model_unload():
    """Force-evict the resident model from VRAM (and return freed heap to the
    OS) without stopping the server, so a co-resident workload can reclaim the
    GPU. The model reloads lazily on the next transcribe/align."""
    if backend_controller.requests or _has_unfinished_sessions():
        raise HTTPException(status_code=409, detail="ASR recognition has not drained")
    loop = asyncio.get_event_loop()

    def do_unload():
        with _transcribe_lock:
            return manager.unload_now()

    evicted = await loop.run_in_executor(None, do_unload)
    return {"unloaded": evicted, "manager": manager.status()}


# ---------------------------------------------------------------------------
# HTTP batch endpoint
# ---------------------------------------------------------------------------
def _resolve_batch_unit(request: Request, unit_query: Optional[str]) -> str:
    try:
        return resolve_request_unit(
            header_unit=request.headers.get("x-harmony-unit"),
            query_unit=unit_query,
            available_units=_UNITS.keys(),
            default_unit=ASR_UNIT,
        )
    except UnknownUnitError:
        raise HTTPException(
            status_code=400,
            detail={"error": "unknown_unit",
                    "unit": unit_query or request.headers.get("x-harmony-unit")},
        )


@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    context: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    unit: Optional[str] = Query(None),
):
    chosen_unit = _resolve_batch_unit(request, unit)
    bypass_failed = chosen_unit == FIRST_SPEAKER_UNIT and not FIRST_SPEAKER
    try:
        async with backend_controller.request(bypass_failed_activation=bypass_failed):
            with _in_flight():
                return await _transcribe_impl(file, model, language, context, response_format, unit=chosen_unit)
    except RuntimeError as exc:
        raise pub.PublicError(_controller_refusal_code(exc), detail=repr(exc), status=503) from exc


async def _transcribe_impl(file, model, language, context, response_format, unit: Optional[str] = None):
    t0 = time.monotonic()
    try:
        context = context_text(context, _asr_settings())
    except ValueError as exc:
        raise pub.PublicError("bad_request", detail=repr(exc), status=422) from exc
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        upload_limit = _asr_settings()["max_upload_bytes"]
        content = await file.read(upload_limit + 1)
        if not content:
            raise HTTPException(status_code=422, detail="empty upload: no audio bytes")
        if len(content) > upload_limit:
            raise HTTPException(status_code=413, detail="audio upload exceeds configured byte limit")
        tmp.write(content)
        tmp.flush()
        tmp.close()

        # A header-only WAV can never transcribe (the CUDA stack fails it with
        # a tensor-shape error). Unprocessable input is a 4xx, not a 500: the
        # benchday hub treats 500 as retryable and burned 9 cross-engine
        # attempts per such intent on 2026-08-31.
        try:
            import wave as _wave
            with _wave.open(tmp.name, "rb") as _wf:
                if _wf.getnframes() == 0:
                    raise HTTPException(
                        status_code=422, detail="empty audio: WAV contains no frames"
                    )
        except HTTPException:
            raise
        except Exception:
            pass  # not a WAV — the engine arbitrates containers we don't parse

        kwargs = {"audio": tmp.name}
        if language:
            # This is an OpenAI-compatible endpoint, so `language` arrives as a
            # BCP-47 code ("zh", "zh-CN") as often as a full name ("Chinese").
            # The Qwen backend only accepts full names and raises on a code,
            # which surfaced as a 500 on every `language=zh` request. The align
            # path already normalizes; transcribe must too.
            kwargs["language"] = polyasr_align.normalize_language(language)
        if context:
            kwargs["context"] = context
        loop = asyncio.get_event_loop()
        def run_transcribe():
            with _transcribe_lock:
                session = get_session() if unit in (None, ASR_UNIT) else get_session(unit)
                return session.transcribe(**kwargs)

        result = await loop.run_in_executor(None, run_transcribe)
        text = _flatten_result_text(result)
        lang = _flatten_result_language(result)

        elapsed = time.monotonic() - t0
        _asr_evidence.observe("finalization_ms", elapsed * 1000)
        _asr_evidence.observe("failure", 0)
        log.info("Transcribed in %.2fs: %s", elapsed, text[:80])
        _log_http_request(content, file.filename or "upload", text, language)

        fmt = (response_format or "json").lower()
        if fmt == "text":
            return PlainTextResponse(text)
        elif fmt == "verbose_json":
            return JSONResponse({
                "text": text,
                "language": lang,
                "duration": elapsed,
            })
        else:
            return JSONResponse({"text": text})
    except HTTPException:
        # Deliberate 4xx (empty/undecodable input): keep the status; the
        # catch-all below would otherwise re-map it to a retryable 500.
        raise
    except Exception as e:
        _asr_evidence.observe("failure", 1)
        log.exception("Transcription failed")
        raise pub.PublicError("internal", detail=repr(e))
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Forced-alignment endpoint (port of unchain scripts/python/qwen3_asr.py)
# ---------------------------------------------------------------------------
def _align_one_chunk(item, language: Optional[str], max_chunk_seconds: int) -> dict:
    """Align one chunk on a worker thread under _transcribe_lock (align ensured
    per chunk), returning {text, segs, language} before cross-chunk merge."""
    chunk_idx, offset, chunk_path = item
    norm = polyasr_align.normalize_language(language)
    log.info("align chunk %d: offset=%.1fs file=%s",
             chunk_idx, offset, chunk_path.name)
    with _transcribe_lock.batch_scope(), manager.run_scope("align") as model:
        kwargs = {"audio": str(chunk_path), "return_time_stamps": True}
        if norm:
            kwargs["language"] = norm
        results = model.transcribe(**kwargs)
        if not results:
            return {"text": "", "segs": [], "language": None}
        r = results[0]
        chunk_text = r.text or ""
        if _asr_settings()["backend"] == "r2t2":
            chunk_text = chunk_text.split("|", 1)[0]
        chunk_lang = getattr(r, "language", None) or language or "auto"

        char_timings: list[dict] = []
        for ts in (r.time_stamps or []):
            t_text = getattr(ts, "text", None)
            if t_text is None:
                t_text = ts.get("text", "")  # type: ignore[union-attr]
            t_start = getattr(ts, "start_time", None)
            if t_start is None:
                t_start = ts.get("start_time", 0.0)  # type: ignore[union-attr]
            t_end = getattr(ts, "end_time", None)
            if t_end is None:
                t_end = ts.get("end_time", t_start)  # type: ignore[union-attr]
            char_timings.append({
                "text": t_text,
                "start": float(t_start) + offset,
                "end": float(t_end) + offset,
            })

        segs = polyasr_align.group_chars_into_sentences(char_timings, chunk_text)
        return {"text": chunk_text, "segs": segs, "language": chunk_lang}


def _merge_align_parts(parts: list[dict], language: Optional[str]) -> dict:
    detected_language = next((p["language"] for p in parts if p.get("language")), None)
    return {
        "text": "".join(p["text"] for p in parts),
        "language": detected_language or language or "auto",
        "segments": [s for p in parts for s in p["segs"]],
    }


def align_local_path(path: Path, language: Optional[str], max_chunk_seconds: int) -> dict:
    """Align one local audio file (chunked ≤ max_chunk_seconds) and return
    {text, language, segments} (NO 'model' key — callers add it). Locks
    _transcribe_lock per chunk on a worker thread so interactive ASR work can
    interleave between chunks. Shared by /v1/align and /v1/align/manifest."""
    parts = []
    max_chunk_seconds = _cap_align_chunk_seconds(max_chunk_seconds)
    for item in polyasr_align.load_audio_chunks(path, max_chunk_seconds):
        parts.append(_align_one_chunk(item, language, max_chunk_seconds))
    return _merge_align_parts(parts, language)


async def _align_path_async(path: Path, language: Optional[str], max_chunk_seconds: int) -> dict:
    max_chunk_seconds = _cap_align_chunk_seconds(max_chunk_seconds)
    async def run_one(item):
        return await asyncio.to_thread(_align_one_chunk, item, language, max_chunk_seconds)

    parts = await polyasr_align.run_interleaved_lazy(
        polyasr_align.load_audio_chunks(path, max_chunk_seconds), run_one
    )
    return _merge_align_parts(parts, language)


_align_serial_lock = asyncio.Lock()


def _align_asr_model_id() -> str:
    settings = _asr_settings()
    return settings[settings["backend"]]["model"]


def _align_model_label() -> str:
    return f"{_align_asr_model_id()} + {ALIGNER_MODEL}"


def _offset_segments(segments: list[dict], offset: float) -> list[dict]:
    """Return copies of `segments` with every start/end (segment + word) shifted
    by `offset` seconds. Used to place a manifest entry's timings at its absolute
    position in the stitched timeline."""
    if not offset:
        return segments
    shifted: list[dict] = []
    for seg in segments:
        words = [
            {**w, "start": w["start"] + offset, "end": w["end"] + offset}
            for w in seg.get("words", [])
        ]
        shifted.append({
            **seg,
            "start": seg["start"] + offset,
            "end": seg["end"] + offset,
            "words": words,
        })
    return shifted


def _merge_manifest_ones(ones: list, language: Optional[str], max_items: list) -> dict:
    merged_text_parts: list[str] = []
    merged_segments: list[dict] = []
    detected_language: Optional[str] = None
    for one, item in zip(ones, max_items):
        offset = float(item.get("offset", 0.0))
        if not detected_language:
            detected_language = one.get("language")
        merged_text_parts.append(one["text"])
        merged_segments.extend(_offset_segments(one["segments"], offset))
    return {
        "text": "".join(merged_text_parts),
        "language": detected_language or language or "auto",
        "segments": merged_segments,
    }


def _align_manifest(items: list[dict], language: Optional[str],
                    max_chunk_seconds: int) -> dict:
    """Sync manifest align (per-chunk lock inside align_local_path)."""
    ones = []
    for idx, item in enumerate(items):
        try:
            ones.append(align_local_path(item["_path"], language, max_chunk_seconds))
        except Exception as e:
            entry_id = item.get("id", idx)
            raise RuntimeError(f"align failed for manifest entry {entry_id} "
                               f"({item['_path']}): {e}") from e
    return _merge_manifest_ones(ones, language, items)


async def _align_manifest_async(items: list[dict], language: Optional[str],
                                max_chunk_seconds: int) -> dict:
    ones = []
    for idx, item in enumerate(items):
        try:
            ones.append(await _align_path_async(item["_path"], language, max_chunk_seconds))
        except Exception as e:
            entry_id = item.get("id", idx)
            raise RuntimeError(f"align failed for manifest entry {entry_id} "
                               f"({item['_path']}): {e}") from e
    return _merge_manifest_ones(ones, language, items)


@app.post("/v1/align")
async def align(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    max_chunk_seconds: int = Form(15),
    model: Optional[str] = Form(None),
):
    """Forced alignment (multipart upload, for the non-co-located case): returns
    text + per-sentence segments with per-char word timestamps ({text,start,end}).
    `model` is accepted for API symmetry but the server's configured
    POLYASR_MODEL/POLYASR_ALIGNER_MODEL are authoritative."""
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.flush()
        tmp.close()
        loop = asyncio.get_event_loop()
        t0 = time.monotonic()
        async with _align_serial_lock:
            result = await _align_path_async(
                Path(tmp.name), language, int(max_chunk_seconds)
            )
        result["model"] = _align_model_label()
        log.info("Aligned in %.2fs: %d segments, %d chars",
                 time.monotonic() - t0, len(result["segments"]), len(result["text"]))
        return JSONResponse(result)
    except Exception as e:
        log.exception("Alignment failed")
        raise pub.PublicError("internal", detail=repr(e))
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Speaker-diarization endpoint (pyannote, shared loader via polyasr_diarize)
# ---------------------------------------------------------------------------
def diarize_local_path(
    path: Path,
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> dict:
    """Diarize one local audio file. Returns {segments:[{start,end,speaker}],
    speakers, num_speakers}. Holds _transcribe_lock so the pipeline load + run
    are serialized with the other managed units, exactly like align."""
    with _transcribe_lock, manager.run_scope("diarize") as pipeline:
        return polyasr_diarize.diarize(
            pipeline, path, num_speakers, min_speakers, max_speakers
        )


@app.post("/v1/diarize")
async def diarize(
    file: UploadFile = File(...),
    num_speakers: Optional[int] = Form(None),
    min_speakers: Optional[int] = Form(None),
    max_speakers: Optional[int] = Form(None),
):
    """Speaker diarization (multipart upload). Returns speaker turns
    `[{start, end, speaker}]` (sorted) plus the speaker label set. Pass
    `num_speakers` when known, or `min_speakers`/`max_speakers` to bound it."""
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        content = await file.read()
        tmp.write(content)
        tmp.flush()
        tmp.close()
        loop = asyncio.get_event_loop()
        t0 = time.monotonic()
        result = await loop.run_in_executor(
            None, diarize_local_path, Path(tmp.name),
            num_speakers, min_speakers, max_speakers,
        )
        result["model"] = polyasr_diarize.DEFAULT_MODEL
        log.info("Diarized in %.2fs: %d turns, %d speakers",
                 time.monotonic() - t0, len(result["segments"]),
                 result["num_speakers"])
        return JSONResponse(result)
    except Exception as e:
        log.exception("Diarization failed")
        raise pub.PublicError("internal", detail=repr(e))
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


@app.post("/v1/align/manifest")
async def align_manifest(payload: dict = Body(...)):
    """Forced alignment of a MANIFEST of co-located local audio clips at absolute
    offsets (no upload — paths are local to this server). For each entry the
    audio at `path` is aligned with the same backend as /v1/align, every
    timestamp is shifted by the entry's `offset` (seconds), and text + segments
    are concatenated across entries in manifest order. Returns one combined
    result in the exact /v1/align schema.

    Body: {"manifest":[{"path","offset","id"?},...], "language"?,
           "max_chunk_seconds"?, "model"?}
    400 if a path does not exist; 500 (naming the entry) on align failure."""
    manifest = payload.get("manifest")
    if not isinstance(manifest, list) or not manifest:
        raise HTTPException(status_code=400, detail="manifest must be a non-empty array")
    language = payload.get("language")
    max_chunk_seconds = _cap_align_chunk_seconds(payload.get("max_chunk_seconds", 15))

    items: list[dict] = []
    for idx, entry in enumerate(manifest):
        if not isinstance(entry, dict) or not entry.get("path"):
            raise HTTPException(status_code=400,
                                detail=f"manifest entry {idx} missing 'path'")
        p = Path(str(entry["path"]))
        if not p.exists():
            raise pub.PublicError("bad_request",
                                  detail=f"manifest entry {entry.get('id', idx)} "
                                         f"path not found: {p}")
        items.append({**entry, "_path": p})

    loop = asyncio.get_event_loop()
    t0 = time.monotonic()
    try:
        async with _align_serial_lock:
            result = await _align_manifest_async(
                items, language, max_chunk_seconds
            )
    except Exception as e:
        log.exception("Manifest alignment failed")
        raise pub.PublicError("internal", detail=repr(e))
    result["model"] = _align_model_label()
    log.info("Aligned manifest (%d entries) in %.2fs: %d segments, %d chars",
             len(items), time.monotonic() - t0,
             len(result["segments"]), len(result["text"]))
    return JSONResponse(result)


# ---------------------------------------------------------------------------
# WebSocket streaming endpoint
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
BYTES_PER_SEC = SAMPLE_RATE * 2  # 16-bit mono

# Partial interval: how often to emit a live partial.
PARTIAL_INTERVAL_SEC = float(_env("PARTIAL_INTERVAL_SEC", "0.6"))

# Minimum new non-silent audio before scheduling another partial. This keeps
# tiny audio dribbles from causing an expensive reparse of the same tail.
PARTIAL_MIN_DELTA_SEC = float(_env("PARTIAL_MIN_DELTA_SEC", "0.5"))
PARTIAL_MIN_DELTA_BYTES = int(PARTIAL_MIN_DELTA_SEC * BYTES_PER_SEC)

# Once the speaker goes quiet, a smaller remainder is still owed a partial. The
# minimum above only ever advances on NEW sound, so trailing words worth less
# than PARTIAL_MIN_DELTA_SEC of signal, followed by silence, were never shown:
# the last partial sat on screen short of the utterance until the final.
PARTIAL_TRAILING_IDLE_SEC = float(_env("PARTIAL_TRAILING_IDLE_SEC", "0.4"))


def partial_due(new_signal_bytes: int, since_partial_sec: float,
                since_signal_sec: float) -> bool:
    """Whether unseen speech warrants another live partial now."""
    if new_signal_bytes <= 0 or since_partial_sec < PARTIAL_INTERVAL_SEC:
        return False
    return (new_signal_bytes >= PARTIAL_MIN_DELTA_BYTES
            or since_signal_sec >= PARTIAL_TRAILING_IDLE_SEC)

# Sliding window for live partials.  The model re-transcribes the last N
# seconds of audio on every partial tick.  20 s covers almost all natural
# sentences; the final pass still transcribes the full utterance.
PARTIAL_WINDOW_SEC = float(_env("PARTIAL_WINDOW_SEC", "20.0"))
PARTIAL_WINDOW_BYTES = int(PARTIAL_WINDOW_SEC * BYTES_PER_SEC)

# VAD windowing: 160ms analysis windows (5 Silero chunks each).
GATE_WINDOW_SEC = 0.16
GATE_WINDOW_BYTES = int(GATE_WINDOW_SEC * BYTES_PER_SEC)
# Audio kept from before the first speech the VAD hears: it misses quiet first
# words (12 lost over 112 dictations; it hears speech within 1.2 s). Must stay
# well under STOP_DECODE_MAX_CHUNK_SEC, or a stop's first chunk could hold no
# speech, decode empty and void the whole final.
LEAD_IN_SEC = 3.0
LEAD_IN_WINDOWS = int(LEAD_IN_SEC / GATE_WINDOW_SEC)

# Incremental commit: after this many consecutive non-speech windows (and
# at least MIN_COMMIT_SEC of pending speech), run speaker check and
# transcribe the chunk once. Live partials are coalesced separately and never
# run more than one model pass at a time.
COMMIT_SILENCE_WINDOWS = 4       # ~640ms of silence marks a chunk boundary
MIN_COMMIT_SEC = 1.5             # don't commit chunks shorter than this
MIN_COMMIT_BYTES = int(MIN_COMMIT_SEC * BYTES_PER_SEC)
STABLE_COMMIT_MIN_BYTES = int(ASR_STABLE_COMMIT_MIN_SEC * BYTES_PER_SEC)
# Past this much uncommitted audio the stable commit stops yielding to live
# partials. Yielding indefinitely is starvation: on a busy session a partial is
# almost always in flight, the prefix never advances, and stop pays for the
# whole utterance after all — exactly the cost this is here to remove.
STABLE_COMMIT_MAX_BYTES = 2 * STABLE_COMMIT_MIN_BYTES


class CoverageLedger:
    """Which received audio a transcript can honestly claim to include.

    `recognizedThroughSeq` is a promise to the client that the returned text is
    a decode of the audio it captured. The receive frontier
    (`highest_contiguous_seq`) cannot make that promise: this server decodes
    `gated_audio`, and the VAD/speaker gates drop speech on the way there. A
    final assembled from a subset, reported at the receive frontier, is a
    truncated transcript wearing a proof of completeness — which is exactly how
    "Sometimes the title bar disappears briefly and then comes back." was
    delivered without its "Figure out why."

    So coverage is tracked in RAW-STREAM BYTE OFFSETS as audio passes the gate:

      silence         -> covered (there was nothing to decode)
      speech committed-> covered (it is in `gated_audio`, which the final decodes)
      speech discarded-> the frontier FREEZES at that point, forever

    Freezing is deliberate. Coverage is a prefix property: reporting past a hole
    would be the same lie in a smaller place. A frozen ledger makes the final
    read as uncovered, and an uncovered final is a case the client already
    handles — it recovers. Losing a clause silently is not.
    """

    def __init__(self):
        # Bytes that have left `staging` and been classified by the VAD gate.
        self.consumed = 0
        # Frontier: every raw byte below this is decoded-or-silence.
        self.covered = 0
        # Where the open speech segment started, or None between segments.
        self.segment_start = None
        # Byte offset of the silence window held as the attack buffer, so a
        # segment that opens with a replayed onset starts where the onset did.
        self.attack_start = None
        # Set by the first discard. The frontier never advances again.
        self.frozen = False

    def note_silence(self, nbytes: int) -> None:
        self.attack_start = self.consumed
        self.consumed += nbytes
        if self.segment_start is None and not self.frozen:
            self.covered = self.consumed

    def note_speech(self, nbytes: int, *, replayed: bool = False) -> None:
        """A speech window entered the pending segment.

        `replayed` marks the attack buffer — a silence window already counted by
        `note_silence` and now re-emitted as audio. Counting its bytes twice
        would drift the ledger past the real stream.
        """
        if self.segment_start is None:
            self.segment_start = (
                self.attack_start if replayed else self.consumed
            )
        if not replayed:
            self.consumed += nbytes

    def commit_segment(self) -> None:
        """The open segment is in `gated_audio`, so the final will decode it."""
        self.segment_start = None
        if not self.frozen:
            self.covered = self.consumed

    def discard_segment(self) -> None:
        """The open segment was dropped. Nothing after it can be claimed."""
        self.segment_start = None
        self.frozen = True

    def note_undecided(self, nbytes: int) -> None:
        """Audio that reached us but never reached the gate at all."""
        self.consumed += nbytes
        self.frozen = True

    def covered_through_bytes(self) -> int:
        return self.covered


def _seq_for_covered_bytes(session, covered_bytes: int) -> int:
    """Highest contiguous chunk seq fully inside `covered_bytes`, client units.

    Client units are an EXCLUSIVE count ("chunks 0..N-1 are mine"), which is why
    this returns `seq + 1` — the same convention `recognized_frontier()` has
    always reported, so a healthy full-coverage final still compares equal.

    Chunks are measured in seq order over the contiguous prefix, while
    `covered_bytes` counts bytes in ARRIVAL order. Those agree unless chunks
    arrived out of order, in which case this under-reports and the final reads
    as uncovered — the safe direction.
    """
    total = 0
    covered_seq = -1
    for seq in range(0, session.highest_contiguous_seq + 1):
        chunk = session.chunks.get(seq)
        if chunk is None:
            break
        if total + len(chunk) > covered_bytes:
            break
        total += len(chunk)
        covered_seq = seq
    return covered_seq + 1


def _process_staged_audio(staging, prev_window, gate_state):
    """Split *staging* into fixed-size windows and classify each with
    Silero VAD. Emits events:
      ('audio', bytes, replayed) — a window containing speech; `replayed` marks
                        the attack buffer, whose bytes are already accounted for
      ('silence', nbytes, bytes) — a window with no speech
      ('boundary',)    — silence run long enough to mark a chunk boundary
      ('lead', bytes)  — what came before the first speech, already accounted
                        for as silence

    A one-window attack buffer (prev_window) is prepended when speech
    resumes so onsets aren't clipped. Before the first speech it holds up to
    LEAD_IN_WINDOWS, because the VAD misses quiet first words.

    gate_state: dict with 'silence_run' (int), 'gate_was_open' (bool),
    'heard_speech' (bool), 'lead_bytes' (int), 'vad' (see vad_for),
    tracked across calls so boundaries can span receive iterations.
    """
    events = []
    while len(staging) >= GATE_WINDOW_BYTES:
        window = bytes(staging[:GATE_WINDOW_BYTES])
        del staging[:GATE_WINDOW_BYTES]

        is_speech = vad_speech_prob(window, gate_state) >= VAD_THRESHOLD

        if is_speech:
            if prev_window:
                # The attack buffer: a silence window already accounted for,
                # replayed so the onset isn't clipped. Marked so the coverage
                # ledger does not count its bytes a second time.
                if len(prev_window) > 1:
                    events.append(('lead', b"".join(prev_window[:-1])))
                events.append(('audio', prev_window[-1], True))
                prev_window.clear()
            events.append(('audio', window, False))
            gate_state['silence_run'] = 0
            gate_state['gate_was_open'] = True
            gate_state['heard_speech'] = True
        else:
            events.append(('silence', len(window), window))
            keep = 1 if gate_state.get('heard_speech') else LEAD_IN_WINDOWS
            prev_window.append(window)
            del prev_window[:-keep]
            if gate_state.get('gate_was_open'):
                gate_state['silence_run'] += 1
                if gate_state['silence_run'] >= COMMIT_SILENCE_WINDOWS:
                    events.append(('boundary',))
                    gate_state['gate_was_open'] = False
                    gate_state['silence_run'] = 0

    return events


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    try:
        # In coload mode an ordinary failed activation must not block FS sockets;
        # start/resume re-checks failed_activation for ordinary unit sessions.
        async with backend_controller.request(bypass_failed_activation=bool(FIRST_SPEAKER_COLOAD)):
            with _in_flight():
                await _ws_transcribe_impl(ws)
    except RuntimeError as exc:
        await ws.accept()
        await ws.send_json(pub.ws_error(_controller_refusal_code(exc), pub.new_request_id(), detail=repr(exc)))
        await ws.close(code=1013)


async def _ws_transcribe_impl(ws: WebSocket):
    await ws.accept()
    evidence_started = time.monotonic()
    evidence_first_partial = False
    log.info("WebSocket client connected")

    # Tail-first streaming transcription.
    #
    # We keep a single growing audio buffer of accepted primary-speaker
    # speech (`gated_audio`) for the final pass, but live partials only
    # transcribe the recent speech tail. Re-transcribing the whole utterance
    # on each tick makes the last few spoken words lag further behind as
    # the utterance grows.
    #
    # `pending_audio` is still the current silence-bounded chunk — we use
    # it for speaker-enrollment/rejection at each boundary. Once a chunk
    # is accepted (or is the enrollment chunk), its bytes are appended to
    # `gated_audio` for the final pass and cleared; rejected chunks are
    # discarded.
    gated_audio = bytearray()
    pending_audio = bytearray()
    raw_audio = bytearray()      # full mic stream, used when VAD is too strict
    raw_partial_audio = bytearray()
    partial_audio = bytearray()  # all audio for partial transcription (never cleared)
    staging = bytearray()
    prev_window = []
    gate_state = {'silence_run': 0, 'gate_was_open': False}
    # What this connection may honestly claim to have decoded. See CoverageLedger.
    ledger = CoverageLedger()
    # Late frames collected during the stop-time audio wait, for the native
    # decoder — which reads what it is handed, not the staging buffer.
    reference_embedding = None
    last_partial_time = time.monotonic()
    last_partial_text = ""
    raw_signal_bytes = 0
    raw_signal_bytes_at_last_partial = 0
    last_signal_time = time.monotonic()
    native_stream_state = None
    partial_task = None
    decoder_task = None
    native_init_task = None
    decoder_stopping = False
    decoder_wakeup = asyncio.Event()
    decoder_error = None
    # The last incremental partial's decode: (stable_bytes, audio, text). When
    # stop's tail is byte-identical, that decode IS the tail decode.
    partial_decode = None
    closing = False
    final_emitted = False
    socket_gone = False
    last_sent_ack_seq = -1
    loop = asyncio.get_event_loop()
    slog = SessionLogger("ws")
    protocol_session: Optional[AsrProtocolSession] = None
    protocol_session_id = ""
    protocol_stop_id = ""
    send_lock = asyncio.Lock()
    # Negotiated per session from the client's `start`/`resume`. v1 clients
    # never see the coverage fields and keep the exact behaviour they had.
    control_protocol = 1
    # Stable recognized prefix (see AsrProtocolSession) and the in-flight commit.
    stable_text = ""
    stable_bytes = 0
    opening = None               # (pcm, text) of the first piece: whose dictation this is
    commit_task = None
    # Highest `upto` whose commit decoded to nothing. Retrying the identical
    # range would spin; the range has to grow before it is worth another pass.
    stable_commit_empty_upto = 0

    # ASR context hint (distilled terminal vocabulary, etc.).  Received as
    # part of the required protocol start/resume message before audio frames.
    asr_context = ""
    active_unit = ASR_UNIT

    def current_unit() -> str:
        return protocol_session.unit if protocol_session is not None else active_unit

    async def send_json(payload: dict) -> None:
        nonlocal evidence_first_partial, final_emitted, socket_gone
        message_type = payload.get("type")
        if message_type in ("final", "stopExpired"):
            final_emitted = True
        if message_type == "partial" and payload.get("text") and not evidence_first_partial:
            _asr_evidence.observe("first_partial_ms", (time.monotonic() - evidence_started) * 1000)
            evidence_first_partial = True
        elif message_type == "final":
            _asr_evidence.observe("finalization_ms", (time.monotonic() - evidence_started) * 1000)
            _asr_evidence.observe("failure", 0)
        elif message_type == "error":
            _asr_evidence.observe("failure", 1)
        async with send_lock:
            try:
                await ws.send_json(payload)
            except (RuntimeError, WebSocketDisconnect) as exc:
                # Transport closed underneath a background drain/emit: never let
                # socket teardown errors abort decode cursor or finalization.
                socket_gone = True

    def sync_protocol_session() -> None:
        if protocol_session is None:
            return
        protocol_session.sync_from_connection(
            gated_audio=gated_audio,
            pending_audio=pending_audio,
            partial_audio=partial_audio,
            raw_partial_audio=raw_partial_audio,
            staging=staging,
            gate_state=gate_state,
            reference_embedding=reference_embedding,
            last_partial_text=last_partial_text,
            raw_signal_bytes=raw_signal_bytes,
            raw_signal_bytes_at_last_partial=raw_signal_bytes_at_last_partial,
            native_stream_state=native_stream_state,
            stable_text=stable_text,
            stable_bytes=stable_bytes,
        )
        protocol_session.ledger = ledger
        protocol_session.opening = opening
        protocol_session.unit = current_unit()

    def hydrate_from_protocol_session(sess: AsrProtocolSession) -> None:
        nonlocal ledger, active_unit
        active_unit = sess.unit
        if sess.ledger is not None:
            ledger = sess.ledger
        nonlocal gated_audio, pending_audio, raw_audio, raw_partial_audio
        nonlocal partial_audio, staging, gate_state, reference_embedding
        nonlocal last_partial_text, raw_signal_bytes
        nonlocal raw_signal_bytes_at_last_partial, native_stream_state
        nonlocal stable_text, stable_bytes, opening
        gated_audio = bytearray(sess.gated_audio)
        pending_audio = bytearray(sess.pending_audio)
        raw_audio = bytearray(sess.raw_audio())
        raw_partial_audio = bytearray(sess.raw_partial_audio)
        partial_audio = bytearray(sess.partial_audio)
        staging = bytearray(sess.staging)
        gate_state = dict(sess.gate_state)
        reference_embedding = sess.reference_embedding
        last_partial_text = sess.last_partial_text
        raw_signal_bytes = sess.raw_signal_bytes
        raw_signal_bytes_at_last_partial = sess.raw_signal_bytes_at_last_partial
        native_stream_state = sess.native_stream_state
        # A resumed session keeps the work it already paid for.
        stable_text = sess.stable_text
        stable_bytes = sess.stable_bytes
        opening = sess.opening

    def ack_frontier_seq() -> int:
        """Highest contiguous seq this socket may ack without getting too far ahead
        of what decode has actually consumed (bounded by ACK_DECODE_LEAD_SEC)."""
        if protocol_session is None:
            return -1
        hi = protocol_session.highest_contiguous_seq
        if hi < 0:
            return -1
        lo = max(-1, min(last_sent_ack_seq, hi))
        dec_seq = protocol_session.decoded_seq
        lead_bytes = max(3200, int(BYTES_PER_SEC * 2 * ACK_DECODE_LEAD_SEC))
        target = max(dec_seq - 1, lo)
        if dec_seq <= hi:
            acc = 0
            s = dec_seq
            while s <= hi:
                b = protocol_session.chunks.get(s)
                if b is None:
                    break
                if acc > 0 and acc + len(b) > lead_bytes:
                    break
                acc += len(b)
                if s > target:
                    target = s
                s += 1
        return min(hi, max(lo, target))

    async def send_protocol_ack() -> None:
        nonlocal last_sent_ack_seq
        if protocol_session is None:
            return
        seq = ack_frontier_seq()
        if seq <= last_sent_ack_seq:
            return
        await send_json({
            "type": "ack",
            "protocol": ASR_PROTOCOL_VERSION,
            "sessionId": protocol_session.session_id,
            "ackSeq": seq,
            "decodedSeq": protocol_session.decoded_seq - 1,
        })
        last_sent_ack_seq = seq

    def received_frontier() -> int:
        """Everything that ARRIVED, in the client's units.

        Two conventions meet here and the difference is one off-by-one away
        from rejecting every healthy final: `highest_contiguous_seq` is the
        INCLUSIVE index of the last contiguous chunk, while the client's
        `finalCapturedSeq` is an EXCLUSIVE count ("chunks 0..N-1 are mine").
        Both frontiers below are reported in the client's units so the
        comparison it makes — recognizedThroughSeq >= finalCapturedSeq — is
        between two of the same kind of number.

        This answers a question about ARRIVAL and is the right number for the
        stop-time audio wait. It is NOT coverage; see `recognized_frontier`.
        """
        return protocol_session.highest_contiguous_seq + 1

    def recognized_frontier() -> int:
        """Coverage frontier in the CLIENT's units: what the DECODER read.

        This used to return `received_frontier()`, which promised the client
        that the transcript covered every chunk that arrived. It does not: the
        final is assembled from `gated_audio`, and the gates above drop speech
        on the way there. The ledger tracks what actually survived to the
        decoder, so a dropped segment leaves this behind `finalCapturedSeq` and
        the client recovers rather than typing a shortened transcript.
        """
        if protocol_session is None:
            return 0
        return _seq_for_covered_bytes(
            protocol_session, ledger.covered_through_bytes()
        )

    async def send_covered_final(
        final_text: str,
        recognized_through_seq,
        *,
        source: str,
    ) -> None:
        """Emit the final with its coverage proof, cache it, then `done`.

        `recognizedThroughSeq` is the highest contiguous client chunk this
        transcript actually includes. It is OMITTED when the text did not come
        from decoding the accepted audio — a promoted last partial, say — so a
        v2 client can tell "here is your utterance" from "here is my best
        guess", and recover instead of committing the guess. That distinction
        did not exist on the wire before, which is why a stale partial could
        arrive in the pane looking exactly like a final.
        """
        protocol_session.final_text = final_text
        protocol_session.final_stop_id = protocol_stop_id
        protocol_session.final_recognized_through_seq = recognized_through_seq
        protocol_session.final_at = time.monotonic()
        protocol_session.updated = time.monotonic()
        payload = {
            "type": "final",
            "sessionId": protocol_session.session_id,
            "stopId": protocol_stop_id,
            "text": final_text,
        }
        if control_protocol >= 2 and recognized_through_seq is not None:
            payload["recognizedThroughSeq"] = recognized_through_seq
        await send_json(payload)
        slog.event("final_sent", {
            "stop_id": protocol_stop_id,
            "source": source,
            "chars": len(final_text),
            "recognized_through_seq": recognized_through_seq,
            "control_protocol": control_protocol,
        })
        slog.event("done", {"stop_id": protocol_stop_id})
        await send_json({
            "type": "done",
            "sessionId": protocol_session.session_id,
            "stopId": protocol_stop_id,
        })

    async def await_audio_coverage(final_captured_seq) -> bool:
        """Wait, briefly, for the audio the client says it captured.

        A stop can overtake the last frames on a slow link. Answering before
        they land would produce a transcript that is missing the end of the
        sentence while looking complete, so we wait for the contiguous frontier
        to reach the client's, then report honestly either way.
        """
        if final_captured_seq is None:
            return True
        deadline = time.monotonic() + 2.0
        while protocol_session.highest_contiguous_seq < final_captured_seq - 1:
            if time.monotonic() > deadline:
                slog.event("stop_audio_incomplete", {
                    "stop_id": protocol_stop_id,
                    "have_through_seq": protocol_session.highest_contiguous_seq,
                    "want_through_seq": final_captured_seq - 1,
                })
                return False
            try:
                data = await asyncio.wait_for(ws.receive(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            except Exception:
                return False
            if "bytes" not in data:
                continue
            decoded = _decode_protocol_audio_frame(data["bytes"])
            if decoded is None:
                continue
            seq, audio_bytes = decoded
            if protocol_session.accept(seq, audio_bytes):
                raw_audio.extend(audio_bytes)
                decoder_wakeup.set()
            await send_protocol_ack()
        return True

    async def emit_partial(text: str, audio_sec: Optional[float] = None) -> None:
        nonlocal last_partial_text
        if final_emitted or socket_gone or not text or text == last_partial_text:
            return
        delta = None
        if text.startswith(last_partial_text):
            delta = text[len(last_partial_text):]
        payload = {
            "type": "partial",
            "sessionId": protocol_session_id,
            "partial": text,
        }
        if delta:
            payload["delta"] = delta
        await send_json(payload)
        last_partial_text = text
        sync_protocol_session()
        log.info("Partial: %s", text[:80])
        ev = {"text": text}
        if audio_sec is not None:
            ev["audio_sec"] = audio_sec
        slog.event("partial", ev)

    def using_native_stream() -> bool:
        return native_stream_state is not None

    async def feed_native_partial(audio_bytes: bytes) -> None:
        if not using_native_stream():
            return
        if getattr(native_stream_state, "finished", False):
            # Late frames after this stream was sealed (a resume delivering
            # audio that missed the first stop). They are already in raw_audio;
            # a reissued stop re-decodes from there. Feeding a sealed R2T2
            # stream raises and would kill the connection.
            return
        text = await feed_native_stream(native_stream_state, audio_bytes,
                                        **_unit_call_kwargs(current_unit()))
        await emit_partial(text, len(raw_audio) / BYTES_PER_SEC)

    async def apply_events(events):
        nonlocal reference_embedding
        is_fs = _is_fs_unit(current_unit())
        for ev in events:
            if ev[0] == 'silence':
                ledger.note_silence(ev[1])
                if is_fs:
                    # Every byte up to the button press is decoded. The VAD only
                    # picks where pieces end: it misses quiet first words.
                    pending_audio.extend(ev[2])
            elif ev[0] == 'lead':
                if not is_fs:     # there it is in already
                    pending_audio.extend(ev[1])
                    gate_state['lead_bytes'] = len(ev[1])
            elif ev[0] == 'audio':
                ledger.note_speech(len(ev[1]), replayed=ev[2])
                if is_fs and ev[2]:
                    continue          # the attack window is in already
                pending_audio.extend(ev[1])
                partial_audio.extend(ev[1])
            elif ev[0] == 'boundary':
                lead = gate_state.get('lead_bytes', 0)
                if len(pending_audio) - lead < MIN_COMMIT_BYTES:
                    # DEFER, do not delete. A segment this short is a poor unit
                    # to run a speaker embedding on (MIN_EMBED_SEC), which is
                    # the only reason the boundary is refused — the audio itself
                    # is speech and belongs in the transcript. Clearing it here
                    # is how a trailing "Figure out why." disappeared while the
                    # partial that showed it was already on screen. Keeping it
                    # pending coalesces it into the next segment, or into the
                    # final tail at stop.
                    slog.event("boundary_deferred", {
                        "pending_bytes": len(pending_audio)})
                    continue

                # Speaker check (off-thread — embedding takes ~30-50ms), on what
                # the VAD heard as speech: the lead-in may be somebody else.
                chunk_bytes = bytes(pending_audio)
                embedding = None if is_fs else await loop.run_in_executor(
                    None, compute_embedding, chunk_bytes[lead:])

                accept = True
                sim_val = None
                if embedding is None:
                    slog.event("embedding_skipped",
                               {"chunk_sec": len(chunk_bytes) / BYTES_PER_SEC})
                elif reference_embedding is None:
                    reference_embedding = embedding
                    log.info(
                        "Enrolled main speaker (%.2fs of speech)",
                        len(chunk_bytes) / BYTES_PER_SEC,
                    )
                    slog.event("enrolled",
                               {"ref_sec": len(chunk_bytes) / BYTES_PER_SEC})
                else:
                    sim_val = cosine_sim(embedding, reference_embedding)
                    if sim_val >= SPEAKER_SIM_THRESHOLD:
                        log.info("Chunk accepted (speaker sim=%.2f)", sim_val)
                    else:
                        accept = False
                        log.info("Chunk rejected (speaker sim=%.2f)", sim_val)

                if accept:
                    gated_audio.extend(pending_audio)
                    ledger.commit_segment()
                    slog.event("chunk_accepted", {
                        "chunk_sec": len(chunk_bytes) / BYTES_PER_SEC,
                        "speaker_sim": sim_val,
                        "gated_sec": len(gated_audio) / BYTES_PER_SEC,
                    })
                else:
                    # The speaker policy still applies — but it is removing
                    # speech from the transcript, so this final can no longer
                    # claim to cover the audio the client captured. The ledger
                    # freezes, the final reads as uncovered, and the client
                    # recovers over the whole recording instead of being handed
                    # a shortened transcript stamped complete.
                    ledger.discard_segment()
                    slog.event("reject", {
                        "chunk_sec": len(chunk_bytes) / BYTES_PER_SEC,
                        "speaker_sim": sim_val,
                        "coverage_frozen": True})

                pending_audio.clear()
                gate_state['lead_bytes'] = 0

    def partial_snapshot():
        """Audio for the next partial, and the stable prefix it continues.

        Incremental when it can be: the stable prefix is already decoded, so a
        partial decodes only the accepted speech after it — the same bytes stop
        will decode — and shows prefix + tail. The text then always runs from
        the start of the utterance. The 20 s sliding window re-transcribed its
        overlap differently each time ("QW. QW E and ASR" vs "QWEN ASR"), which
        the client could not reconcile, so long dictations showed sentences
        repeated in the draft. The window remains the fallback for a tail too
        long to decode per partial (stable commits kept coming back empty).
        """
        tail = bytes(gated_audio[stable_bytes:]) + bytes(pending_audio)
        if len(tail) <= PARTIAL_WINDOW_BYTES:
            return tail, stable_bytes, stable_text
        buf = raw_partial_audio if raw_partial_audio else partial_audio
        if len(buf) > PARTIAL_WINDOW_BYTES:
            return bytes(buf[-PARTIAL_WINDOW_BYTES:]), None, ""
        return bytes(buf), None, ""

    async def decode_piece(buf: bytes, start: int) -> Optional[str]:
        """Decode accepted audio that begins at byte `start`; in first-speaker
        unit sessions, a later piece is decoded behind the first one."""
        after = opening if _is_fs_unit(current_unit()) and start > 0 else None
        return await _transcribe_buffer(
            bytearray(buf), context=asr_context,
            **_unit_call_kwargs(current_unit()),
            **({"opening": after} if after is not None else {}))

    async def transcribe_partial(buf: bytes, start: int = 0) -> str:
        """Transcribe the last N seconds of audio for live partials.
        Uses a sliding window so long utterances don't blow up.
        Returns stripped text ("" if empty/failed)."""
        if len(buf) < int(BYTES_PER_SEC * 0.3):
            return ""
        return (await decode_piece(buf, start) or "").strip()

    async def run_partial(buf: bytes, signal_snapshot: int,
                          prefix_bytes=None, prefix_text: str = "") -> None:
        nonlocal last_partial_time, last_partial_text, partial_decode
        nonlocal raw_signal_bytes_at_last_partial
        audio_sec = len(buf) / BYTES_PER_SEC
        slog.event("partial_begin", {
            "audio_sec": audio_sec,
            "signal_bytes": signal_snapshot,
        })
        try:
            # None = the sliding window, which is past the opening by now.
            text = await transcribe_partial(
                buf, len(gated_audio) if prefix_bytes is None else prefix_bytes)
            if prefix_bytes is not None:
                partial_decode = (prefix_bytes, buf, text)
                text = join_transcript(prefix_text, text)
            if closing:
                slog.event("partial_suppressed", {"reason": "closing"})
                return
            await emit_partial(text, audio_sec)
        finally:
            last_partial_time = time.monotonic()
            raw_signal_bytes_at_last_partial = max(
                raw_signal_bytes_at_last_partial,
                signal_snapshot,
            )
            slog.event("partial_done", {
                "audio_sec": audio_sec,
                "signal_bytes": signal_snapshot,
            })

    def observe_partial_task(task) -> None:
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("Partial transcription task failed")
            slog.event("partial_error")

    async def run_stable_commit(start: int, upto: int) -> None:
        """Decode one immutable segment of accepted audio, once."""
        nonlocal stable_text, stable_bytes, stable_commit_empty_upto, opening
        segment = bytes(gated_audio[start:upto])
        began = time.monotonic()
        heard = await decode_piece(segment, start)
        text = (heard or "").strip()
        if stable_bytes != start:
            # Another commit advanced the frontier while we were decoding.
            slog.event("stable_prefix_superseded", {"start": start})
            return
        # A first-speaker model writes nothing for a piece where only others talk;
        # that piece is done. Everywhere else, and when inference failed:
        if not text and not (_is_fs_unit(current_unit()) and start > 0 and heard is not None):
            # An empty decode is not a decoded prefix. Advancing on it retires
            # audio that no transcript represents — a swallowed failure inside
            # `_transcribe_buffer` looks exactly like this — so leave the
            # segment in the unfinished tail, where the final pass decodes it.
            stable_commit_empty_upto = upto
            slog.event("stable_prefix_empty", {
                "segment_sec": len(segment) / BYTES_PER_SEC,
                "decode_ms": int((time.monotonic() - began) * 1000),
            })
            return
        if _is_fs_unit(current_unit()) and start == 0:
            opening = (segment, text)
        stable_bytes = upto
        stable_text = join_transcript(stable_text, text)
        sync_protocol_session()
        slog.event("stable_prefix_committed", {
            "segment_sec": len(segment) / BYTES_PER_SEC,
            "stable_sec": stable_bytes / BYTES_PER_SEC,
            "decode_ms": int((time.monotonic() - began) * 1000),
            "chars": len(text),
        })

    async def maybe_commit_stable_prefix() -> None:
        """Advance the immutable recognized prefix during natural silences.

        Everything before `stable_bytes` is decoded exactly once, so a stop only
        has to seal the unfinished tail. Without this, stop re-transcribed the
        WHOLE utterance every time — which is what put stopped sessions in a
        queue behind the global model lock and made stop-to-final latency scale
        with how long the user spoke rather than with what was left to do.

        Only ever cuts at the end of `gated_audio`, which by construction is a
        VAD silence boundary: segments never split a word, so the merge needs no
        overlap and no text-level dedup.
        """
        nonlocal commit_task
        if closing or using_native_stream():
            return
        # Deliberately NOT gated on ASR_PARTIALS_ENABLED: partials are about what
        # the user sees while speaking, this is about what stop has to pay for.
        # Tying them together made the whole feature inert on any config with
        # partials off — which is the default here.
        if commit_task is not None and not commit_task.done():
            return
        upto = len(gated_audio)
        start = stable_bytes
        uncommitted = upto - start
        if uncommitted < STABLE_COMMIT_MIN_BYTES:
            return
        if upto - stable_commit_empty_upto < STABLE_COMMIT_MIN_BYTES:
            # This range already decoded to nothing; wait for more audio.
            return
        # Prefer not to contend with a live partial for the model lock — the
        # user is watching that one — but only up to a point.
        if (
            partial_task is not None
            and not partial_task.done()
            and uncommitted < STABLE_COMMIT_MAX_BYTES
        ):
            return
        commit_task = asyncio.create_task(run_stable_commit(start, upto))
        commit_task.add_done_callback(observe_partial_task)

    async def finalize_with_stable_prefix():
        """Seal the utterance. Returns (text, recognized_through_seq).

        `recognized_through_seq` is None when the text is NOT a decode of the
        accepted audio — the caller must not present that as covered.
        """
        if commit_task is not None and not commit_task.done():
            try:
                await commit_task
            except Exception:
                log.exception("Stable prefix commit failed before final")
        if partial_task is not None and not partial_task.done():
            # It holds the model lock, so the tail decode would wait for it
            # anyway — and it may have decoded exactly the tail.
            try:
                await partial_task
            except Exception:
                log.exception("Partial transcription failed before final")
        tail = bytes(gated_audio[stable_bytes:])
        tail_text = ""
        reused = (
            partial_decode is not None
            and partial_decode[0] == stable_bytes
            and partial_decode[1] == tail
        )
        # No length floor: the tail is the end of the utterance and a floor here
        # silently drops a short last word. The decoder is the judge of whether
        # there are words in it.
        if reused:
            # Same bytes, same context, same model: the partial's decode is the
            # tail decode, so the final covers exactly what it would have.
            tail_text = partial_decode[2]
        elif tail:
            tail_text = (
                await (decode_piece(tail, stable_bytes) if _is_fs_unit(current_unit())
                       else _transcribe_chunked(tail, asr_context,
                                                **_unit_call_kwargs(current_unit())))
                or ""
            ).strip()
        final_text = join_transcript(stable_text, tail_text)
        if final_text:
            slog.event("final_incremental", {
                "stable_sec": stable_bytes / BYTES_PER_SEC,
                "tail_sec": len(tail) / BYTES_PER_SEC,
                "reused_stable": bool(stable_text),
                "reused_partial_decode": reused,
            })
            return final_text, recognized_frontier()
        # Short commands can fall below the VAD commit threshold, leaving
        # `gated_audio` empty while `raw_audio` holds the whole utterance.
        if len(raw_audio) >= int(BYTES_PER_SEC * 0.3):
            final_text = (
                await _transcribe_chunked(bytes(raw_audio), asr_context,
                                          **_unit_call_kwargs(current_unit()))
                or ""
            ).strip()
            if final_text:
                slog.event("final_raw_fallback", {"text": final_text})
                return final_text, recognized_frontier()
        if last_partial_text:
            # A guess, and labelled as one: no coverage is returned, so a v2
            # client refuses it and recovers rather than typing it into a pane.
            slog.event("final_from_last_partial", {"text": last_partial_text})
            return last_partial_text, None
        return "", None

    async def maybe_send_partial() -> None:
        nonlocal partial_task

        if not ASR_PARTIALS_ENABLED:
            return
        if closing:
            return
        if partial_task is not None and not partial_task.done():
            return
        now = time.monotonic()
        new_signal_bytes = raw_signal_bytes - raw_signal_bytes_at_last_partial
        if not partial_due(new_signal_bytes, now - last_partial_time,
                           now - last_signal_time):
            return

        buf, prefix_bytes, prefix_text = partial_snapshot()
        if len(buf) < int(BYTES_PER_SEC * 0.3):
            return

        signal_snapshot = raw_signal_bytes
        partial_task = asyncio.create_task(
            run_partial(buf, signal_snapshot, prefix_bytes, prefix_text))
        partial_task.add_done_callback(observe_partial_task)

    async def ensure_native_ready() -> None:
        nonlocal native_stream_state, native_init_task
        task = native_init_task
        if native_stream_state is None and task is not None:
            try:
                state = await asyncio.shield(task)
            except Exception:
                log.exception("Native stream init failed")
                state = None
            if native_init_task is task:
                native_init_task = None
            if state is not None and native_stream_state is None:
                native_stream_state = state
                sync_protocol_session()
                slog.event("native_stream_started", {
                    "chunk_sec": _asr_settings()[_asr_settings()["backend"]]["chunk_seconds"],
                    "backend": _asr_settings()["backend"],
                })

    async def decoder_loop() -> None:
        nonlocal raw_signal_bytes, last_signal_time
        batch_max_bytes = int(BYTES_PER_SEC * 0.64)
        while not decoder_stopping:
            sess = protocol_session
            if sess is None or sess.decoded_seq not in sess.chunks:
                decoder_wakeup.clear()
                if not using_native_stream():
                    events = _process_staged_audio(staging, prev_window, gate_state)
                    await apply_events(events)
                    await maybe_send_partial()
                    await maybe_commit_stable_prefix()
                if decoder_stopping:
                    break
                sess = protocol_session
                if sess is not None and sess.decoded_seq in sess.chunks:
                    continue
                try:
                    await asyncio.wait_for(decoder_wakeup.wait(), timeout=0.1)
                except asyncio.TimeoutError:
                    pass
                continue

            if native_stream_state is None and native_init_task is not None:
                await ensure_native_ready()

            start_seq = sess.decoded_seq
            seqs = []
            batch = bytearray()
            s = start_seq
            while s in sess.chunks and (
                not seqs or len(batch) + len(sess.chunks[s]) <= batch_max_bytes
            ):
                part = sess.chunks[s]
                batch.extend(part)
                seqs.append(s)
                s += 1

            if using_native_stream():
                await feed_native_partial(bytes(batch))
            else:
                for seq_i in seqs:
                    b = sess.chunks[seq_i]
                    if pcm_has_signal(b):
                        raw_partial_audio.extend(b)
                        raw_signal_bytes += len(b)
                        last_signal_time = time.monotonic()
                staging.extend(batch)
                events = _process_staged_audio(staging, prev_window, gate_state)
                await apply_events(events)
                await maybe_send_partial()
                await maybe_commit_stable_prefix()

            sess.decoded_seq = seqs[-1] + 1
            sess.updated = time.monotonic()
            sync_protocol_session()
            await send_protocol_ack()

    async def run_decoder_guarded() -> None:
        nonlocal decoder_error
        try:
            await decoder_loop()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("Decoder task failed")
            decoder_error = exc

    async def drain_decoder(timeout: float = 15.0) -> bool:
        await ensure_native_ready()
        deadline = time.monotonic() + timeout
        while True:
            if decoder_error is not None:
                raise decoder_error
            sess = protocol_session
            if sess is None or sess.decoded_seq > sess.highest_contiguous_seq:
                return True
            if time.monotonic() >= deadline:
                slog.event("decoder_drain_timeout", {
                    "decoded_seq": sess.decoded_seq,
                    "ack_seq": sess.highest_contiguous_seq,
                })
                return False
            decoder_wakeup.set()
            await asyncio.sleep(0.02)

    async def stop_decoder(grace: float = 4.0) -> None:
        nonlocal decoder_stopping, native_init_task
        decoder_stopping = True
        decoder_wakeup.set()
        task = decoder_task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=grace)
            except asyncio.TimeoutError:
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if native_init_task is not None and not native_init_task.done():
            native_init_task.cancel()
        sync_protocol_session()

    try:
        while True:
            if decoder_error is not None:
                raise decoder_error
            try:
                data = await asyncio.wait_for(ws.receive(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            except RuntimeError as e:
                if "disconnect message" in str(e):
                    raise WebSocketDisconnect
                raise
            if data.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect

            if "bytes" in data:
                if protocol_session is None:
                    await send_json({
                        "type": "error",
                        "error": "ASR protocol start required before audio",
                    })
                    slog.event("protocol_error", {"reason": "audio_before_start"})
                    break
                decoded = _decode_protocol_audio_frame(data["bytes"])
                if decoded is None:
                    await send_json({
                        "type": "error",
                        "error": "unframed ASR audio is not accepted",
                    })
                    slog.event("protocol_error", {"reason": "unframed_audio"})
                    break
                seq, audio_bytes = decoded
                accepted = protocol_session.accept(seq, audio_bytes)
                await send_protocol_ack()
                if not accepted:
                    slog.event("duplicate_audio", {
                        "session_id": protocol_session.session_id,
                        "seq": seq,
                        "ack_seq": protocol_session.highest_contiguous_seq,
                    })
                    continue
                slog.audio(audio_bytes)
                # Keep the ASR model resident for the life of an active
                # dictation: every audio frame resets the idle timer so a long
                # pause mid-session can't trigger an idle-evict.
                manager.touch()
                raw_audio.extend(audio_bytes)
                decoder_wakeup.set()
            elif "text" in data:
                msg = json.loads(data["text"])
                msg_type = msg.get("type")
                if msg_type in {"start", "resume"}:
                    if msg.get("protocol") != ASR_PROTOCOL_VERSION:
                        await send_json({
                            "type": "error",
                            "error": "unsupported ASR protocol version",
                        })
                        slog.event("protocol_error", {
                            "reason": "unsupported_version",
                            "protocol": msg.get("protocol"),
                        })
                        break
                    # Version negotiation. `control` is additive: a v1 client
                    # omits it and gets exactly the v1 wire it always got.
                    try:
                        requested_control = int(msg.get("control") or 1)
                    except (TypeError, ValueError):
                        requested_control = 1
                    control_protocol = max(
                        1, min(requested_control, ASR_CONTROL_PROTOCOL_VERSION)
                    )
                    protocol_session_id = str(msg.get("sessionId") or "")
                    if not protocol_session_id:
                        await send_json({
                            "type": "error",
                            "error": "sessionId is required",
                        })
                        slog.event("protocol_error", {"reason": "missing_session_id"})
                        break
                    _prune_protocol_sessions()
                    prior_sess = _protocol_sessions.get(protocol_session_id)
                    header_unit = ws.headers.get("x-harmony-unit")
                    query_unit = ws.query_params.get("unit")
                    try:
                        resolved_unit = resolve_request_unit(
                            msg_unit=msg.get("unit"),
                            header_unit=header_unit,
                            query_unit=query_unit,
                            first_speaker=msg.get("first_speaker") is True,
                            stored_unit=(prior_sess.unit
                                         if msg_type == "resume" and prior_sess is not None
                                         else None),
                            available_units=_UNITS.keys(),
                            default_unit=ASR_UNIT,
                        )
                    except UnknownUnitError:
                        slog.event("protocol_error", {"reason": "unknown_unit"})
                        await send_json({
                            "type": "error",
                            "error": "bad_request",
                            "reason": "unknown_unit",
                            "sessionId": protocol_session_id,
                        })
                        await ws.close(code=1008)
                        return
                    explicit_unit_given = bool(
                        msg.get("unit") or header_unit or query_unit
                        or msg.get("first_speaker"))
                    if prior_sess is not None and (
                        (msg_type == "resume" and explicit_unit_given
                         and resolved_unit != prior_sess.unit)
                        or (msg_type == "start" and resolved_unit != prior_sess.unit)
                    ):
                        await send_json({
                            "type": "error",
                            "error": ("resume unit does not match the original session"
                                      if msg_type == "resume" else
                                      "start unit does not match the original session"),
                        })
                        break
                    if (resolved_unit == "asr" and not FIRST_SPEAKER
                            and backend_controller.failed_activation):
                        await send_json(pub.ws_error("unavailable", slog.session_id))
                        await ws.close(code=1013)
                        return
                    protocol_session = (
                        _new_protocol_session(protocol_session_id)
                        if msg_type == "start"
                        else _get_or_create_protocol_session(protocol_session_id)
                    )
                    protocol_session.unit = resolved_unit
                    active_unit = resolved_unit
                    hydrate_from_protocol_session(protocol_session)
                    try:
                        requested_context = (
                            protocol_session.context
                            if msg_type == "resume" and "context" not in msg
                            else context_text(msg.get("context"), _asr_settings())
                        )
                    except ValueError as exc:
                        await send_json(pub.ws_error("bad_request", slog.session_id, detail=repr(exc)))
                        break
                    if msg_type == "resume" and protocol_session.context != requested_context:
                        await send_json({
                            "type": "error",
                            "error": "resume context does not match the original session",
                        })
                        break
                    if msg_type == "start":
                        protocol_session.context = requested_context
                    asr_context = protocol_session.context
                    if protocol_session.backend != _asr_settings()["backend"]:
                        await send_json({
                            "type": "error",
                            "error": "session backend is no longer active",
                        })
                        break
                    if native_init_task is not None and not native_init_task.done():
                        native_init_task.cancel()
                    native_init_task = None
                    if native_stream_state is None and not _is_fs_unit(active_unit):
                        native_init_task = asyncio.create_task(
                            init_native_stream_async(asr_context, **_unit_call_kwargs(active_unit)))
                    slog.event("protocol_started", {
                        "session_id": protocol_session_id,
                        "resume": msg_type == "resume",
                        "ack_seq": protocol_session.highest_contiguous_seq,
                        "context_len": len(asr_context),
                    })
                    started_payload = {
                        "type": "resumed" if msg_type == "resume" else "started",
                        "protocol": ASR_PROTOCOL_VERSION,
                        "sessionId": protocol_session_id,
                        "ackSeq": protocol_session.highest_contiguous_seq,
                    }
                    if control_protocol >= 2:
                        started_payload["control"] = control_protocol
                    await send_json(started_payload)
                    if decoder_task is None:
                        decoder_task = asyncio.create_task(run_decoder_guarded())
                    continue
                if msg_type == "stop":
                    if protocol_session is None:
                        await send_json({
                            "type": "error",
                            "error": "ASR protocol stop before start",
                        })
                        slog.event("protocol_error", {"reason": "stop_before_start"})
                        break
                    closing = True
                    protocol_stop_id = str(msg.get("stopId") or "")
                    final_captured_seq = msg.get("finalCapturedSeq")
                    try:
                        final_captured_seq = (
                            int(final_captured_seq)
                            if final_captured_seq is not None else None
                        )
                    except (TypeError, ValueError):
                        final_captured_seq = None
                    slog.event("stop_requested", {
                        "session_id": protocol_session.session_id,
                        "stop_id": protocol_stop_id,
                        "ack_seq": protocol_session.highest_contiguous_seq,
                        "final_captured_seq": final_captured_seq,
                        "control_protocol": control_protocol,
                    })
                    # A cached final that does not cover what the client says it
                    # captured is not an answer to replay: the client reissues
                    # precisely because the first final came back short (audio
                    # still in flight at stop). The resume has since delivered
                    # the rest, so finalize again over what is now held rather
                    # than hand back the same short answer and force the client
                    # to re-upload the whole recording.
                    cached_seq = protocol_session.final_recognized_through_seq
                    cached_short = (
                        protocol_session.final_stop_id == protocol_stop_id
                        and protocol_session.final_text is not None
                        and final_captured_seq is not None
                        and (cached_seq is None or cached_seq < final_captured_seq)
                    )
                    if cached_short:
                        slog.event("stop_refinalize_uncovered", {
                            "stop_id": protocol_stop_id,
                            "cached_through_seq": cached_seq,
                            "final_captured_seq": final_captured_seq,
                            "ack_seq": protocol_session.highest_contiguous_seq,
                        })
                    # Reconnect reissues the SAME stop id; answer it from the
                    # cache so one utterance is finalized once.
                    elif protocol_session.stop_result_is_fresh(protocol_stop_id):
                        payload = {
                            "type": "final",
                            "sessionId": protocol_session.session_id,
                            "stopId": protocol_stop_id,
                            "text": protocol_session.final_text,
                        }
                        seq = protocol_session.final_recognized_through_seq
                        if control_protocol >= 2 and seq is not None:
                            payload["recognizedThroughSeq"] = seq
                        slog.event("stop_result_replayed", {
                            "stop_id": protocol_stop_id,
                        })
                        await send_json(payload)
                        await send_json({
                            "type": "done",
                            "sessionId": protocol_session.session_id,
                            "stopId": protocol_stop_id,
                        })
                        break
                    elif (
                        protocol_session.final_stop_id == protocol_stop_id
                        and protocol_session.final_text is not None
                    ):
                        # We had this result and let it age out. Say so; do not
                        # quietly run a second, unidentified finalization.
                        slog.event("stop_result_expired", {
                            "stop_id": protocol_stop_id,
                            "ttl_sec": ASR_STOP_RESULT_TTL_SEC,
                        })
                        await send_json({
                            "type": "stopExpired",
                            "sessionId": protocol_session.session_id,
                            "stopId": protocol_stop_id,
                            "reason": "stop_result_expired",
                        })
                        break
                    if (
                        final_captured_seq is not None
                        and final_captured_seq > 0
                        and protocol_session.highest_contiguous_seq < 0
                        and not protocol_session.chunks
                    ):
                        # The client is resuming a stop against a session this
                        # process no longer holds (pruned, or a different node).
                        # It owns the audio; tell it so it can recover.
                        slog.event("stop_session_lost", {
                            "stop_id": protocol_stop_id,
                            "want_through_seq": final_captured_seq - 1,
                        })
                        await send_json({
                            "type": "stopExpired",
                            "sessionId": protocol_session.session_id,
                            "stopId": protocol_stop_id,
                            "reason": "session_not_held",
                        })
                        break
                    audio_complete = await await_audio_coverage(final_captured_seq)
                    # Decode every accepted contiguous frame BEFORE sealing so
                    # the final covers the audio acks already told the client we
                    # had. If decode itself stalls past the budget, report an
                    # uncovered final rather than a guessed or hung one.
                    drained_ok = await drain_decoder()
                    await stop_decoder()
                    audio_complete = audio_complete and drained_ok
                    if using_native_stream():
                        if getattr(native_stream_state, "finished", False):
                            # Re-finalizing (stop_refinalize_uncovered): a sealed
                            # stream cannot take the late audio, so decode what
                            # this session holds on a fresh one. One local decode
                            # instead of the client re-uploading everything.
                            fresh_state = await init_native_stream_async(
                                asr_context, **_unit_call_kwargs(current_unit()))
                            if fresh_state is not None:
                                native_stream_state = fresh_state
                                slog.event("native_stream_redecode", {
                                    "audio_sec": len(raw_audio) / BYTES_PER_SEC})
                                await feed_native_partial(bytes(raw_audio))
                        final_text = await finish_native_stream(
                            native_stream_state, **_unit_call_kwargs(current_unit()))
                        # The native decoder consumes every chunk it is fed, so
                        # what it read IS what arrived.
                        recognized_through = (
                            received_frontier() if final_text else None
                        )
                        source = "native_stream"
                        if not final_text and len(raw_audio) >= int(BYTES_PER_SEC * 0.3):
                            final_text = (
                                await _transcribe_chunked(
                                    bytes(raw_audio), asr_context,
                                    **_unit_call_kwargs(current_unit()))
                                or ""
                            ).strip()
                            if final_text:
                                slog.event("final_raw_fallback", {"text": final_text})
                                # A decode of the RAW stream covers everything
                                # that arrived, by construction.
                                recognized_through = received_frontier()
                                source = "raw_fallback"
                        if not final_text and last_partial_text:
                            final_text = last_partial_text
                            recognized_through = None
                            source = "last_partial"
                            slog.event("final_from_last_partial", {"text": final_text})
                        if not audio_complete:
                            # We answered without audio the client says it has.
                            # Never claim coverage we cannot prove.
                            recognized_through = None
                            source += "_incomplete_audio"
                        slog.event("final", {
                            "text": final_text,
                            "native_stream": True,
                        })
                        await send_covered_final(
                            final_text, recognized_through, source=source,
                        )
                        if final_text:
                            log.info("Final (native stop): %s", final_text[:80])
                        await asyncio.sleep(0.05)
                        break
                    events = _process_staged_audio(staging, prev_window, gate_state)
                    await apply_events(events)
                    # Whatever is left in `staging` is shorter than one VAD
                    # window and can never be classified — but it is the END of
                    # the utterance, and dropping it silently was one of the
                    # ways a last word went missing. Stop does not need the VAD:
                    # the tail below is decoded regardless of gating.
                    if staging:
                        remainder = bytes(staging)
                        staging.clear()
                        pending_audio.extend(remainder)
                        ledger.note_speech(len(remainder))
                        slog.event("stop_staging_remainder", {
                            "bytes": len(remainder)})
                    if partial_task is not None and not partial_task.done():
                        if ASR_FINAL_WAIT_PARTIAL:
                            slog.event("final_wait_partial")
                            try:
                                await partial_task
                            except Exception:
                                log.exception("Partial transcription failed before final")
                        else:
                            slog.event("final_skip_partial")

                    # Tail: roll the open segment into gated_audio before the
                    # final pass. There is no length floor here any more — a
                    # 0.3 s floor discards a whole short word ("yes", "do it"),
                    # and at stop there is no later segment for it to join.
                    if pending_audio:
                        chunk_bytes = bytes(pending_audio)
                        accept = True
                        sim_val = None
                        if reference_embedding is not None and not _is_fs_unit(current_unit()):
                            emb = await loop.run_in_executor(
                                None, compute_embedding, chunk_bytes)
                            if emb is not None:
                                sim_val = cosine_sim(emb, reference_embedding)
                                if sim_val < SPEAKER_SIM_THRESHOLD:
                                    accept = False
                                    log.info(
                                        "Final tail rejected (speaker sim=%.2f)",
                                        sim_val,
                                    )
                        if accept:
                            gated_audio.extend(pending_audio)
                            ledger.commit_segment()
                            sync_protocol_session()
                            slog.event("final_tail_accepted", {
                                "chunk_sec": len(chunk_bytes) / BYTES_PER_SEC,
                                "speaker_sim": sim_val})
                        else:
                            # Same rule as a mid-utterance rejection: the policy
                            # stands, the coverage claim does not.
                            ledger.discard_segment()
                            slog.event("final_tail_reject", {
                                "chunk_sec": len(chunk_bytes) / BYTES_PER_SEC,
                                "speaker_sim": sim_val,
                                "coverage_frozen": True})
                        pending_audio.clear()

                    # Seal only the unfinished tail: everything before the
                    # stable frontier was decoded once, while the user was
                    # speaking, and is never decoded again.
                    final_text, recognized_through = (
                        await finalize_with_stable_prefix()
                    )
                    if not audio_complete:
                        recognized_through = None
                    slog.event("final", {"text": final_text})
                    await send_covered_final(
                        final_text,
                        recognized_through,
                        source="incremental" if recognized_through is not None
                        else "unproven",
                    )
                    if final_text:
                        log.info("Final (stop): %s", final_text[:80])
                    await asyncio.sleep(0.05)
                    break
                await send_json({
                    "type": "error",
                    "error": "unsupported ASR protocol message",
                })
                slog.event("protocol_error", {
                    "reason": "unsupported_message",
                    "message_type": msg_type,
                })
                break

        # Close with 1000 once the loop ends (after `final`, or after reporting
        # an unsupported message). Returning without a close frame drops the
        # connection: the Harmony facade read that as ConnectionClosedError and
        # the speech router logged every served dictation as 503 (2026-12-15).
        try:
            await ws.close(code=1000)
        except Exception:
            pass

    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
        slog.event("disconnect", {
            "session_id": protocol_session_id,
            "ack_seq": (
                protocol_session.highest_contiguous_seq
                if protocol_session is not None else None
            ),
        })
    except Exception as e:
        log.exception("WebSocket error: %s", e)
        slog.event("error", {"message": str(e)})
        try:
            await send_json(pub.ws_error("internal", slog.session_id, detail=repr(e)))
        except Exception:
            pass
    finally:
        closing = True
        socket_gone = True
        try:
            await drain_decoder(timeout=5.0)
        except Exception:
            pass
        await stop_decoder()
        try:
            await loop.run_in_executor(None, slog.close)
        except Exception:
            log.exception("Session logger close failed")


async def _transcribe_chunked(audio_bytes, context: str = "",
                              unit: Optional[str] = None) -> str:
    """Decode arbitrary-length PCM16 via `_transcribe_buffer` in bounded pieces.

    Non-streaming Qwen3-ASR silently returns '' (immediate EOS, no exception) when
    handed a single >30 s blob — observed on zz-joe for a 60 s stop tail. Returns
    "" when any non-silent sub-piece decodes empty so the caller never claims
    coverage over words the decoder dropped; silent pieces may be empty.

    A first-speaker model gets the audio whole: a later chunk would not hold the
    speaker's opening, and writing nothing for one is a valid answer.
    """
    if not audio_bytes:
        return ""
    unit_kw = _unit_call_kwargs(unit)
    if _is_fs_unit(unit):
        return await _transcribe_buffer(bytearray(audio_bytes), context=context, **unit_kw) or ""
    step = int(max(1.0, float(STOP_DECODE_MAX_CHUNK_SEC)) * BYTES_PER_SEC)
    out = ""
    for off in range(0, len(audio_bytes), step):
        piece = bytes(audio_bytes[off:off + step])
        piece_text = (await _transcribe_buffer(bytearray(piece), context=context, **unit_kw) or "").strip()
        if not piece_text and any(piece):
            log.warning("stop decode segment empty on non-silent audio (len=%.1fs); refusing false coverage",
                        len(piece) / BYTES_PER_SEC)
            return ""
        out = join_transcript(out, piece_text)
    return out


async def _transcribe_buffer(audio_buffer: bytearray, context: str = "",
                             opening: Optional[tuple] = None,
                             unit: Optional[str] = None) -> Optional[str]:
    """Transcribe the accumulated PCM16 buffer. None = inference failed, which
    is not the same as "" (heard, nothing to write). `opening` = (pcm, text) of
    the speaker's opening, for a first-speaker model decoding a piece that does
    not start with it. Passes a (np.float32, 16000)
    tuple directly to qwen-asr so we skip a WAV write/read on the partial hot
    path — meaningful at 1 partial/second."""
    if len(audio_buffer) == 0:
        return ""
    if FAKE_TRANSCRIBE:
        if FAKE_TRANSCRIBE_DELAY_SEC > 0:
            await asyncio.sleep(FAKE_TRANSCRIBE_DELAY_SEC)
        audio_sec = len(audio_buffer) / BYTES_PER_SEC
        buckets = max(1, int(audio_sec / 0.8))
        return " ".join(f"fake{idx + 1}" for idx in range(buckets))
    wav = pcm_to_float32(bytes(audio_buffer))
    try:
        loop = asyncio.get_event_loop()
        kwargs = {"audio": (wav, SAMPLE_RATE)}
        if context:
            kwargs["context"] = context
        unit_name = unit or ASR_UNIT
        is_fs = _is_fs_unit(unit_name)

        def run_transcribe():
            with _transcribe_lock:
                sess = get_session() if unit_name == ASR_UNIT else get_session(unit_name)
                if opening is not None and is_fs:
                    return SimpleNamespace(text=transcribe_after_opening_cuda(
                        sess.model, pcm_to_float32(opening[0]), opening[1],
                        wav, context=context).split("|", 1)[0])
                return sess.transcribe(**kwargs)

        result = await loop.run_in_executor(None, run_transcribe)
        return _flatten_result_text(result)
    except Exception:
        log.exception("Transcription error")
        return None


if __name__ == "__main__":
    _attach_livestack()
    # Serve THIS module's app. A "server:app" string made uvicorn import the
    # file a second time as `server`, i.e. a second module whose attach state
    # differs from this one.
    uvicorn.run(
        app,
        host=os.environ.get("LIVESTACK_LISTEN_HOST", "0.0.0.0"),
        port=int(_env("PORT", "8766")),
        log_level="info",
    )
