#!/usr/bin/env python3
"""Shared pure-Python helpers for forced-alignment, used by both polyasr
backends (MLX `server.py` and CUDA `cuda/server.py`).

This is a self-contained copy of the chunking + sentence-grouping logic from
unchain's `scripts/python/qwen3_asr.py` so polyasr has NO runtime dependency on
the unchain repo. Keep the output schema identical to the unchain aligners:

    {
      "text": "...",
      "language": "zh",
      "segments": [
        {"text": "...", "start": 0.0, "end": 4.16,
         "words": [{"text": "...", "start": 0.0, "end": 0.5}]}
      ],
      "model": "..."
    }

Note: words carry only {text, start, end} — no probability field.
"""
from __future__ import annotations

import asyncio
import atexit
import threading
import time
import shutil
import subprocess
import tempfile
import wave
import re
from pathlib import Path


CHUNK_SECONDS_DEFAULT = 270  # 4.5 min — leaves headroom under the 5-min limit
SAMPLE_RATE = 16000

# One temp dir per process for all wav conversions, removed at exit.
_WORK_DIR: str | None = None


def _work_dir() -> Path:
    global _WORK_DIR
    if _WORK_DIR is None:
        _WORK_DIR = tempfile.mkdtemp(prefix="polyasr_audio_")
        atexit.register(shutil.rmtree, _WORK_DIR, ignore_errors=True)
    return Path(_WORK_DIR)


def _log(msg: str) -> None:
    import sys
    print(f"[polyasr_align] {msg}", file=sys.stderr, flush=True)


def convert_to_wav(path: Path) -> Path:
    """ffmpeg → 16k mono WAV."""
    wav_path = _work_dir() / f"{path.stem}.wav"
    _log(f"converting {path.name} to wav for ASR")
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(path),
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-f", "wav",
            str(wav_path),
        ],
        check=True,
    )
    return wav_path


def ensure_wav_source(path: Path) -> Path:
    try:
        with wave.open(str(path), "rb"):
            return path
    except wave.Error:
        return convert_to_wav(path)


def load_audio_chunks(path: Path, chunk_seconds: int):
    """Yield (chunk_index, offset_seconds, tmp_wav_path) tuples.

    For audio shorter than chunk_seconds, yields one entry with offset 0 and
    the (possibly converted) wav path.
    """
    wav_path = ensure_wav_source(path)

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        sample_width = wf.getsampwidth()

    duration = n_frames / sample_rate
    if duration <= chunk_seconds:
        yield 0, 0.0, wav_path
        return

    _log(f"Audio duration {duration:.1f}s > chunk size {chunk_seconds}s — splitting")

    chunk_idx = 0
    prev_tmpdir = None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            per_chunk = chunk_seconds * sample_rate
            offset_seconds = 0.0
            while True:
                frames = wf.readframes(per_chunk)
                if not frames:
                    break
                # The consumer is done with the previously-yielded chunk once it
                # resumes us; delete it so a long file does not pile chunk dirs up in
                # /tmp. ~390 leaked chunk dirs filling the tmpfs was the original align
                # OOM. The last chunk (and any in flight on early-break/exception via
                # GeneratorExit) is cleaned in the finally below.
                if prev_tmpdir is not None:
                    shutil.rmtree(prev_tmpdir, ignore_errors=True)
                    prev_tmpdir = None
                tmpdir = tempfile.mkdtemp(prefix="polyasr_chunk_")
                prev_tmpdir = tmpdir
                chunk_path = Path(tmpdir) / f"chunk_{chunk_idx:03d}.wav"
                with wave.open(str(chunk_path), "wb") as out:
                    out.setnchannels(n_channels)
                    out.setsampwidth(sample_width)
                    out.setframerate(sample_rate)
                    out.writeframes(frames)
                yield chunk_idx, offset_seconds, chunk_path
                offset_seconds += chunk_seconds
                chunk_idx += 1
    finally:
        if prev_tmpdir is not None:
            shutil.rmtree(prev_tmpdir, ignore_errors=True)


_BCP47_TO_QWEN_LANG = {
    "zh": "Chinese", "zh-cn": "Chinese", "zh-hk": "Cantonese", "yue": "Cantonese",
    "en": "English", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian",
    "ko": "Korean", "ru": "Russian", "th": "Thai", "vi": "Vietnamese",
    "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish",
    "pl": "Polish", "cs": "Czech", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


def normalize_language(lang: str | None) -> str | None:
    """Accept BCP-47 codes ('zh') and full names ('Chinese'). Return Qwen format."""
    if not lang:
        return None
    key = lang.lower()
    return _BCP47_TO_QWEN_LANG.get(key, lang)


_SENTENCE_END_CHARS = set("。！？!?")


def group_chars_into_sentences(
    char_timings: list[dict],
    full_text: str,
) -> list[dict]:
    """Group character-level timings into sentence-level segments.

    Qwen3-ForcedAligner emits one entry per character (no entry for
    punctuation). We walk full_text in order and attach char timings as we
    encounter matching characters, emitting a new sentence at every
    sentence-end punctuation.

    Robust to timing/text desync: if the current char does not match the
    current timing entry, we scan a bounded window ahead in char_timings to
    resync (skipping stray/extra timings) instead of stalling. A char with no
    matching timing still keeps its TEXT — only its per-char time is left to
    interpolation — so no transcript text is dropped. Segments missing explicit
    timings inherit the surrounding segment bounds.

    Returns segments shaped like Whisper's: each has start/end/text and a
    `words` array with start/end/text.
    """
    # Qwen's aligner uses characters for CJK but word/subword units for Latin
    # scripts. Sending word units through the character matcher preserves text
    # but cannot match any timing, collapsing an entire English recording to
    # 0s. Handle those units explicitly before the character path.
    if char_timings and any(len(str(t.get("text", "")).strip()) > 1 for t in char_timings):
        return _group_word_units_into_sentences(char_timings, full_text)

    RESYNC_WINDOW = 8  # how far ahead to look for the matching timing
    segments: list[dict] = []
    cur_words: list[dict] = []
    cur_text = ""
    cur_start: float | None = None
    cur_end: float | None = None
    last_end: float = 0.0  # carry timeline forward for untimed segments

    timing_idx = 0
    n = len(char_timings)

    def flush():
        nonlocal cur_words, cur_text, cur_start, cur_end
        if cur_text.strip():
            st = cur_start if cur_start is not None else last_end
            en = cur_end if cur_end is not None else st
            segments.append({
                "text": cur_text,
                "start": st,
                "end": en,
                "words": cur_words,
            })
        cur_words = []
        cur_text = ""
        cur_start = None
        cur_end = None

    for ch in full_text:
        cur_text += ch
        if ch in _SENTENCE_END_CHARS:
            flush()
            continue

        # Try to match this char to a timing, resyncing if drifted.
        if timing_idx < n:
            t = char_timings[timing_idx]
            if t.get("text", "") == ch:
                match_at = timing_idx
            else:
                # scan ahead for the same char to recover from desync
                match_at = -1
                hi = min(n, timing_idx + RESYNC_WINDOW)
                for j in range(timing_idx, hi):
                    if char_timings[j].get("text", "") == ch:
                        match_at = j
                        break
            if match_at >= 0:
                t = char_timings[match_at]
                if cur_start is None:
                    cur_start = t["start"]
                cur_end = t["end"]
                last_end = t["end"]
                cur_words.append({"text": ch, "start": t["start"], "end": t["end"]})
                timing_idx = match_at + 1
            else:
                # no timing for this char (extra text / punctuation drift):
                # keep the text, leave timing to interpolation
                cur_words.append({"text": ch, "start": cur_end if cur_end is not None else last_end,
                                  "end": cur_end if cur_end is not None else last_end})
        else:
            cur_words.append({"text": ch, "start": last_end, "end": last_end})

    flush()
    return segments


def _group_word_units_into_sentences(units: list[dict], full_text: str) -> list[dict]:
    """Map Latin word-unit timings onto the recognizer's sentence text.

    The recognizer and aligner can differ slightly in whitespace/punctuation,
    so boundaries are assigned by cumulative non-space character weight rather
    than brittle exact string matching. Text stays byte-for-byte ASR text while
    timestamps remain monotonic and sourced from the forced aligner.
    """
    sentences = [s for s in re.split(r"(?<=[.!?。！？])\s+", full_text) if s.strip()]
    if not sentences:
        return []
    weight = lambda value: max(1, len(re.sub(r"[\W_]+", "", value, flags=re.UNICODE)))
    weights = [weight(str(u.get("text", ""))) for u in units]
    sentence_weights = [weight(s) for s in sentences]
    total_text = max(1, sum(sentence_weights))
    total_units = sum(weights)
    results: list[dict] = []
    unit_start = 0
    consumed_text = 0
    consumed_units = 0
    for index, sentence in enumerate(sentences):
        consumed_text += sentence_weights[index]
        target = total_units if index == len(sentences) - 1 else total_units * consumed_text / total_text
        unit_end = unit_start
        while unit_end < len(units) and (consumed_units < target or unit_end == unit_start):
            consumed_units += weights[unit_end]
            unit_end += 1
        selected = units[unit_start:unit_end]
        if selected:
            results.append({
                "text": sentence,
                "start": float(selected[0]["start"]),
                "end": float(selected[-1]["end"]),
                "words": [{"text": str(u.get("text", "")),
                           "start": float(u["start"]), "end": float(u["end"])}
                          for u in selected],
            })
        unit_start = unit_end
    return results


def _next_or_none(it):
    return next(it, None)


async def run_interleaved_lazy(gen, run_one) -> list:
    """Consume a lazy chunk generator one item per turn via `await run_one(item)`,
    yielding to the event loop after each chunk so queued interactive work runs
    between align chunks instead of waiting out the whole file.

    `gen` is advanced only after the previous chunk's `run_one` has finished
    (`load_audio_chunks` deletes the previous chunk's temp dir on advance), and
    closed on any exit so its `finally` cleanup runs deterministically.
    """
    results: list = []
    try:
        while True:
            item = await asyncio.to_thread(_next_or_none, gen)
            if item is None:
                break
            results.append(await run_one(item))
            await asyncio.sleep(0)
    finally:
        close = getattr(gen, "close", None)
        if close is not None:
            await asyncio.to_thread(close)
    return results


from contextlib import contextmanager


class PriorityGpuLock:
    """Non-reentrant lock for _transcribe_lock: ordinary callers acquire() / `with lock`,
    batch align uses `with lock.batch_scope():`. Once a batch chunk releases, queued
    ordinary (interactive ASR) callers always run before the next batch chunk, and no
    second batch thread can barge in ahead of them.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._held = False
        self._interactive_waiters = 0
        self._batch_waiters = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        with self._cond:
            self._interactive_waiters += 1
            try:
                if not blocking and self._held:
                    return False
                deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
                while self._held:
                    if not blocking:
                        return False
                    if deadline is None:
                        self._cond.wait()
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return False
                        self._cond.wait(remaining)
                self._held = True
                return True
            finally:
                self._interactive_waiters -= 1
                self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            if not self._held:
                raise RuntimeError("PriorityGpuLock released while not held")
            self._held = False
            self._cond.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    @contextmanager
    def interactive_intent(self):
        """Register interactive intent BEFORE queueing on a single-thread executor.

        Never blocks waiting for the GPU lock, so an executor job holding intent
        cannot deadlock against an in-flight batch chunk; batch_scope() simply
        refuses to start a NEW batch chunk until the intent count drops to zero.
        """
        with self._cond:
            self._interactive_waiters += 1
        try:
            yield
        finally:
            with self._cond:
                self._interactive_waiters -= 1
                self._cond.notify_all()

    @contextmanager
    def batch_scope(self):
        with self._cond:
            self._batch_waiters += 1
            try:
                while self._held or self._interactive_waiters > 0:
                    self._cond.wait()
            finally:
                self._batch_waiters -= 1
            self._held = True
        try:
            yield
        finally:
            self.release()
