"""First-speaker mode: pieces after the first are decoded behind the speaker's opening. Fake decoder, no model.

    ~/asr-venv/bin/python -m pytest test_first_speaker.py -q
"""
import time

import pytest
from fastapi.testclient import TestClient

import first_speaker
from test_covered_finalization import CHUNK_BYTES, audio_frame, silence, speech

server = pytest.importorskip("server")
SEC = server.BYTES_PER_SEC
if not hasattr(server, "FIRST_SPEAKER"):
    pytest.skip("MLX server only", allow_module_level=True)


@pytest.mark.parametrize("tag,text,lang", [
    ("English", "I think", "English"), ("Chinese", "I think", "Chinese"),
    ("English", "我觉得", "Chinese"), ("", "I think", "English"),
    ("English", "I think.", "English"), ("Chinese", "我觉得。", "Chinese")])
def test_any_chinese_means_the_chinese_tag(tag, text, lang):
    assert first_speaker.answer_prefix(tag, text) == f"language {lang}<asr_text>{text.rstrip('.。')}"


def dictate(monkeypatch, first_speaker_mode, decode, seconds=(9, 9, 3)):
    """Speak the given stretches with a pause between, then stop. Returns (decode calls, final text)."""
    calls = []

    async def fake(buf, context="", opening=None, unit=None):
        calls.append((len(buf) / SEC, opening))
        return decode(len(calls), len(buf) / SEC, opening)

    def embedding(*a, **k):
        assert not first_speaker_mode, "the speaker gate must not run in first-speaker mode"

    # Decode behaviour is per-session unit now, not the process-global FIRST_SPEAKER flag.
    monkeypatch.setitem(server._UNITS, server.FIRST_SPEAKER_UNIT,
                        server._UNITS.get(server.FIRST_SPEAKER_UNIT) or object())
    monkeypatch.setattr(server, "ASR_PARTIALS_ENABLED", False)
    monkeypatch.setattr(server, "ASR_NATIVE_STREAMING", False, raising=False)
    monkeypatch.setattr(server, "_transcribe_buffer", fake)
    monkeypatch.setattr(server, "compute_embedding", embedding)
    monkeypatch.setattr(server, "vad_speech_prob", lambda pcm, _: 1.0 if any(pcm) else 0.0)
    unit = server.FIRST_SPEAKER_UNIT if first_speaker_mode else server.ASR_UNIT
    sid = f"fs-{time.monotonic_ns()}"
    with TestClient(server.app) as c, c.websocket_connect("/ws/transcribe") as ws:
        calls.clear()
        ws.send_json(dict(type="start", protocol=server.ASR_PROTOCOL_VERSION, control=2, sessionId=sid,
                          unit=unit, sampleRate=16000, channels=1, encoding="pcm16le"))
        ws.receive_json()
        seq = 0
        for s in seconds:
            pcm = speech(s * SEC) + silence(SEC)
            for i in range(0, len(pcm), CHUNK_BYTES):
                ws.send_bytes(audio_frame(seq, pcm[i:i + CHUNK_BYTES])); seq += 1
            time.sleep(.4)
        ws.send_json(dict(type="stop", protocol=server.ASR_PROTOCOL_VERSION, sessionId=sid, stopId=sid + "s",
                          finalCapturedSeq=seq))
        while (m := ws.receive_json())["type"] != "final":
            pass
    return calls, m["text"]


def test_later_pieces_are_decoded_behind_the_first_one(monkeypatch):
    calls, text = dictate(monkeypatch, True, lambda n, sec, o: f"p{n}")
    assert [o is None for _, o in calls] == [True, False, False], "three decodes, none extra"
    first_sec = calls[0][0]
    assert all(o[1] == "p1" and len(o[0]) / SEC == first_sec for _, o in calls[1:])
    assert text == "p1 p2 p3"


def test_every_byte_is_decoded_once_even_what_the_vad_calls_silence(monkeypatch):
    calls, _ = dictate(monkeypatch, True, lambda n, sec, o: f"p{n}")
    assert sum(sec for sec, _ in calls) == pytest.approx(9 + 9 + 3 + 3, abs=.01)


def test_a_piece_where_only_others_talk_is_done_and_adds_nothing(monkeypatch):
    calls, text = dictate(monkeypatch, True, lambda n, sec, o: "mine" if o is None else "" if sec > 5 else "end")
    assert text == "mine end"
    assert max(sec for sec, _ in calls) < 12, "a silent piece must not be decoded again with the next one"


def test_a_failed_decode_is_not_taken_for_silence(monkeypatch):
    def decode(n, sec, o):
        if o is None:
            return "mine"
        return None if 5 < sec < 12 else "rest"
    calls, text = dictate(monkeypatch, True, decode)
    assert text == "mine rest" and calls[-1][0] > 12


def test_the_normal_server_never_sends_an_opening(monkeypatch):
    calls, text = dictate(monkeypatch, False, lambda n, sec, o: f"p{n}")
    assert all(o is None for _, o in calls) and text == "p1 p2 p3"


def test_a_long_tail_is_decoded_whole_behind_the_opening(monkeypatch):
    calls, text = dictate(monkeypatch, True, lambda n, sec, o: f"p{n}", seconds=(9, 1, 17))
    assert max(sec for sec, _ in calls) > server.STOP_DECODE_MAX_CHUNK_SEC
    assert [o is None for _, o in calls].count(True) == 1


@pytest.mark.parametrize("flag,kind,units", [
    ("0", "polyasr", ["align", "asr", "diarize"]), ("1", "polyasr_first_speaker", ["asr_first_speaker"])])
def test_the_mode_decides_what_the_node_offers(flag, kind, units):
    import os, subprocess, sys
    out = subprocess.run([sys.executable, "-c", "import server; print('NODE', server.NODE_KIND, sorted(server._UNITS))"],
                         capture_output=True, text=True, cwd=os.path.dirname(server.__file__),
                         env={**os.environ, "POLYASR_FIRST_SPEAKER": flag})
    assert f"NODE {kind} {units}" in out.stdout, out.stderr[-800:]
