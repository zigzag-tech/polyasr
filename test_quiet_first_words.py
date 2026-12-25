"""Quiet first words, which the VAD does not hear as speech, must still be decoded. Fake decoder, no model.

    ~/asr-venv/bin/python -m pytest test_quiet_first_words.py -q      (CUDA server: PYTHONPATH=cuda)
"""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from test_covered_finalization import CHUNK_BYTES, audio_frame

server = pytest.importorskip("server")
SEC = server.BYTES_PER_SEC
LOUD, QUIET, LATER = 8000, 50, 60       # sample values; the fake VAD hears only LOUD


def tone(level, seconds):
    return np.full(int(seconds * SEC) // 2, level, dtype=np.int16).tobytes()


def dictate(monkeypatch, *parts):
    """Returns (audio decoded, audio the speaker check heard), as lists of sample arrays."""
    decoded, embedded = [], []

    async def fake(buf, context="", opening=None):
        decoded.append(np.frombuffer(bytes(buf), np.int16))
        return f"p{len(decoded)}"

    def embedding(pcm):
        embedded.append(np.frombuffer(bytes(pcm), np.int16))
        return np.ones(4)

    monkeypatch.setattr(server, "FIRST_SPEAKER", False)
    monkeypatch.setattr(server, "ASR_PARTIALS_ENABLED", False)
    monkeypatch.setattr(server, "ASR_NATIVE_STREAMING", False, raising=False)   # MLX server only
    monkeypatch.setattr(server, "_transcribe_buffer", fake)
    monkeypatch.setattr(server, "compute_embedding", embedding)
    monkeypatch.setattr(server, "vad_speech_prob",
                        lambda pcm, _: float(np.abs(np.frombuffer(pcm, np.int16)).max() >= LOUD))
    sid = f"lead-{time.monotonic_ns()}"
    pcm = b"".join(tone(*p) for p in parts)
    with TestClient(server.app) as c, c.websocket_connect("/ws/transcribe") as ws:
        decoded.clear()
        ws.send_json(dict(type="start", protocol=server.ASR_PROTOCOL_VERSION, control=2, sessionId=sid,
                          sampleRate=16000, channels=1, encoding="pcm16le"))
        ws.receive_json()
        seq = 0
        for i in range(0, len(pcm), CHUNK_BYTES):
            ws.send_bytes(audio_frame(seq, pcm[i:i + CHUNK_BYTES])); seq += 1
        ws.send_json(dict(type="stop", protocol=server.ASR_PROTOCOL_VERSION, sessionId=sid, stopId=sid + "s",
                          finalCapturedSeq=seq))
        while (m := ws.receive_json())["type"] != "final":
            pass
    assert m["recognizedThroughSeq"] == seq
    return decoded, embedded


def seconds(arrays, level):
    return sum((a == level).sum() for a in arrays) * 2 / SEC


def test_quiet_first_words_are_decoded(monkeypatch):
    decoded, _ = dictate(monkeypatch, (QUIET, 1.6), (LOUD, 3.2))
    assert seconds(decoded, QUIET) == pytest.approx(1.6, abs=.01)
    assert seconds(decoded, LOUD) == pytest.approx(3.2, abs=.01)


def test_a_long_lead_in_is_bounded(monkeypatch):
    # A stop decodes in 15 s chunks and refuses the lot when one is empty, so
    # the first chunk must always reach the speech.
    decoded, _ = dictate(monkeypatch, (QUIET, 32), (LOUD, 3.2))
    assert seconds(decoded, QUIET) == pytest.approx(server.LEAD_IN_SEC, abs=server.GATE_WINDOW_SEC)
    assert (decoded[0] == LOUD).any()


def test_only_the_start_is_kept_not_later_quiet_stretches(monkeypatch):
    decoded, _ = dictate(monkeypatch, (QUIET, 1.6), (LOUD, 3.2), (LATER, 3.2), (LOUD, 3.2))
    assert seconds(decoded, QUIET) == pytest.approx(1.6, abs=.01)
    assert seconds(decoded, LATER) <= server.GATE_WINDOW_SEC + .01


def test_the_speaker_check_does_not_hear_the_lead_in(monkeypatch):
    # Someone quiet in the background must not become part of the main voice.
    _, embedded = dictate(monkeypatch, (QUIET, 2.4), (LOUD, 3.2), (LATER, 1.6), (LOUD, 3.2))
    assert len(embedded) == 2
    assert seconds(embedded, QUIET) <= server.GATE_WINDOW_SEC + .01
    assert seconds(embedded, LOUD) == pytest.approx(6.4, abs=.01)


def test_each_utterance_has_its_own_vad_memory(monkeypatch):
    # The real VAD is recurrent; one memory for all let one utterance deafen the next.
    class Vad:
        def __init__(self): self.reset_states()
        def reset_states(self): self.heard = 0
        def __call__(self, chunk, rate):
            self.heard += 1
            return chunk.sum() * 0 + self.heard / 1000
    monkeypatch.setattr(server, "FAKE_TRANSCRIBE", False, raising=False)            # CUDA server only
    monkeypatch.setattr(server, "_vad_model", Vad())
    window, a, b = tone(LOUD, server.GATE_WINDOW_SEC), {}, {}
    first = server.vad_speech_prob(window, a)
    assert server.vad_speech_prob(window, a) > first            # it remembers within an utterance
    assert server.vad_speech_prob(window, b) == first           # and starts clean in another
    assert server.vad_speech_prob(window, a) > 2 * first        # which did not disturb it
