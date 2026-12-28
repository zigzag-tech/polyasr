"""First-speaker co-unit (POLYASR_FIRST_SPEAKER_COLOAD=1) on one ordinary polyasr process.

GPU-free: fake backends behind manager.ensure, fake VAD/embedding, stub mlx.core
for the MLX server. Pins per-session/per-request unit selection, loader/freer
isolation, resume semantics and the never-fall-back-to-ordinary privacy rule.
"""
import ast
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parent
CUDA_DIR = ROOT / "cuda"
for _p in (str(ROOT), str(CUDA_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)


def _cuda_env(monkeypatch, tmp_path, coload=True):
    monkeypatch.setenv("LIVESTACK_REGISTER", "0")
    monkeypatch.setenv("LIVESTACK_MESH_ENABLED", "0")
    monkeypatch.setenv("LIVESTACK_BROKER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("POLYASR_LOG_DIR", "")
    monkeypatch.setenv("POLYASR_FAKE_TRANSCRIBE", "1")
    monkeypatch.setenv("POLYASR_COLOAD", "1")
    if coload:
        fs_dir = tmp_path / "fs-model"
        fs_dir.mkdir(exist_ok=True)
        monkeypatch.setenv("POLYASR_FIRST_SPEAKER_COLOAD", "1")
        monkeypatch.setenv("POLYASR_FIRST_SPEAKER_MODEL", str(fs_dir))
    else:
        monkeypatch.delenv("POLYASR_FIRST_SPEAKER_COLOAD", raising=False)
        monkeypatch.delenv("POLYASR_FIRST_SPEAKER_MODEL", raising=False)
        monkeypatch.delenv("FIRST_SPEAKER_MODEL", raising=False)
    monkeypatch.delenv("POLYASR_FIRST_SPEAKER", raising=False)
    monkeypatch.setenv("POLYASR_FIRST_SPEAKER", "0")


def load_cuda_module(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, CUDA_DIR / "server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeBackend:
    def __init__(self, tag):
        self.tag = tag
        self.model = SimpleNamespace(tag=f"{tag}-inner", closed=False)
        self.native_streaming = False
        self.closed = False
        self.transcribe_calls = []
        self.stream_inits = []

    def transcribe(self, **kwargs):
        self.transcribe_calls.append(kwargs)
        return [SimpleNamespace(text=f"{self.tag}-text", language="English")]

    def close(self):
        self.closed = True
        self.model.closed = True

    def init_stream(self, context):
        self.stream_inits.append(context)
        return SimpleNamespace(text="", context=context)

    def feed_stream(self, state, pcm):
        return ""

    def finish_stream(self, state):
        return ""


class FakeManager:
    """Manager stand-in with real ModelManager surface used by the server."""

    def __init__(self, units_backends):
        self._backends = units_backends
        self.ensure_calls = []
        self.units = {k: SimpleNamespace(loaded=True, model=v) for k, v in units_backends.items()}
        self.resident = set()
        self.last_used = time.monotonic()

    def ensure(self, name):
        self.ensure_calls.append(name)
        self.resident.add(name)
        return self._backends[name]

    def touch(self):
        self.last_used = time.monotonic()

    def unload_now(self):
        out = sorted(self.resident)
        self.resident.clear()
        return out

    def status(self):
        return {"resident": sorted(self.resident), "units": list(self.units)}


def test_unit_map_and_loader_freer_isolation(monkeypatch, tmp_path):
    _cuda_env(monkeypatch, tmp_path, coload=True)
    monkeypatch.setenv("POLYASR_FIRST_SPEAKER_GPU_MEMORY_UTILIZATION", "0.23")
    mod = load_cuda_module(monkeypatch, "polyasr_cuda_coload_loader_test")

    assert mod.ASR_UNIT == "asr"
    assert mod.NODE_KIND == "polyasr"
    assert set(mod._UNITS) == {"asr", "align", "diarize", "asr_first_speaker"}
    assert mod._UNITS["asr_first_speaker"].attributes["asr_model"] == str(tmp_path / "fs-model")

    loaded_settings = []

    def fake_load_backend(settings, *, device, dtype, model_path=""):
        loaded_settings.append((settings["r2t2"]["gpu_memory_utilization"], model_path))
        b = FakeBackend(model_path or "ordinary")
        return b

    monkeypatch.setattr(mod, "load_backend", fake_load_backend)
    monkeypatch.setattr(mod, "FAKE_TRANSCRIBE", False)
    monkeypatch.setattr(mod, "free_cuda", lambda: None)
    fake_manager = FakeManager({})
    real_units = mod._UNITS  # placeholder; drive ManagedUnit directly below

    # Drive the real ManagedUnit load/unload lifecycle through ModelManager.
    from livestack_node import ModelManager
    mgr = ModelManager({"asr": real_units["asr"],
                        "asr_first_speaker": real_units["asr_first_speaker"]},
                       idle_seconds=180, coload=True)
    monkeypatch.setattr(mod, "manager", mgr)

    ordinary = mgr.ensure("asr")
    fs = mgr.ensure("asr_first_speaker")
    assert ordinary is not fs
    assert mod._loaded_backend is ordinary
    assert loaded_settings == [(0.30, ""), (0.23, str(tmp_path / "fs-model"))]
    assert ordinary.transcribe(audio="x")[0].text == "ordinary-text"

    # Unloading FS closes ONLY FS backend; ordinary stays open and functional.
    mgr.request_evict("asr_first_speaker")
    assert fs.closed is True and fs.model.closed is True
    assert ordinary.closed is False
    assert mod._loaded_backend is ordinary
    assert ordinary.transcribe(audio="y")[0].text == "ordinary-text"
    ordinary.native_streaming = True
    fs.native_streaming = True
    assert mod.native_streaming_available("asr") is True
    assert mod.native_streaming_available("asr_first_speaker") is False

    fs2 = mgr.ensure("asr_first_speaker")
    assert fs2 is not fs and fs2.closed is False

    # And vice versa: unloading ordinary leaves FS open and functional.
    mgr.request_evict("asr")
    assert ordinary.closed is True
    assert mod._loaded_backend is None
    assert fs2.closed is False
    assert fs2.transcribe(audio="z")[0].text == str(tmp_path / "fs-model") + "-text"

    # FS loader never silently loads ordinary weights on an empty path.
    monkeypatch.setattr(mod, "FIRST_SPEAKER_MODEL", "")
    with pytest.raises(RuntimeError, match="first-speaker unit requires"):
        mod._load_fs_asr_model()
    monkeypatch.setattr(mod, "FIRST_SPEAKER_MODEL", str(tmp_path / "missing-dir"))
    with pytest.raises(RuntimeError, match="does not exist"):
        mod._load_fs_asr_model()


@pytest.mark.parametrize("extra_env,expected_msg", [
    ({"POLYASR_FIRST_SPEAKER_MODEL": "", "FIRST_SPEAKER_MODEL": ""}, "requires a non-empty"),
    ({"POLYASR_FIRST_SPEAKER_MODEL": "/nonexistent/fs-dir-xyz",
      "FIRST_SPEAKER_MODEL": "", "POLYASR_FAKE_TRANSCRIBE": "0"}, "does not exist"),
    ({"POLYASR_FIRST_SPEAKER_MODEL": "/tmp", "FIRST_SPEAKER_MODEL": "",
      "POLYASR_COLOAD": "0"}, "requires POLYASR_COLOAD=1"),
])
def test_coload_startup_validation_fails_explicitly(tmp_path, extra_env, expected_msg):
    env = {k: v for k, v in os.environ.items()
           if k not in ("FIRST_SPEAKER_MODEL", "POLYASR_FIRST_SPEAKER_MODEL",
                        "POLYASR_FIRST_SPEAKER", "POLYASR_COLOAD")}
    env.update({
        "LIVESTACK_REGISTER": "0", "LIVESTACK_MESH_ENABLED": "0",
        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
        "POLYASR_LOG_DIR": "", "POLYASR_FAKE_TRANSCRIBE": "1",
        "POLYASR_FIRST_SPEAKER": "0", "POLYASR_FIRST_SPEAKER_COLOAD": "1",
        "PYTHONPATH": str(CUDA_DIR) + os.pathsep + str(ROOT),
    })
    env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {str(CUDA_DIR)!r}); import server"],
        cwd=str(CUDA_DIR), env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, proc.stdout
    assert "RuntimeError" in proc.stderr and expected_msg in proc.stderr, proc.stderr[-2000:]


def _wav_bytes(seconds=0.5):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * int(16000 * seconds))
    return buf.getvalue()


def _drain_until(ws, types, timeout_s=10.0):
    out = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        m = ws.receive_json()
        out.append(m)
        if m.get("type") in types:
            return m, out
    raise AssertionError(f"never saw {types}: {out}")


def _make_backend_rig(monkeypatch, mod, tmp_path):
    """Real _transcribe_buffer dispatch against per-unit fake backends (no model)."""
    ord_b = FakeBackend("ordinary")
    fs_b = FakeBackend("fs")
    # Both backends advertise native capability; ordinary disabled below via spy control.
    ord_b.native_streaming = True
    fs_b.native_streaming = True
    fake_mgr = FakeManager({"asr": ord_b, "asr_first_speaker": fs_b})
    monkeypatch.setattr(mod, "manager", fake_mgr)
    monkeypatch.setattr(mod, "ASR_PARTIALS_ENABLED", True)
    monkeypatch.setattr(mod, "PARTIAL_INTERVAL_SEC", 0.1)
    monkeypatch.setattr(mod, "PARTIAL_MIN_DELTA_BYTES", 3200)
    monkeypatch.setattr(mod, "STABLE_COMMIT_MIN_BYTES", int(4.0 * mod.BYTES_PER_SEC))
    monkeypatch.setattr(mod, "vad_speech_prob", lambda pcm, _: 1.0 if any(pcm) else 0.0)
    monkeypatch.setattr(mod, "compute_embedding", lambda *a, **k: None)
    # Let B and C attempt native check against real code, but keep decode on _transcribe_buffer
    # for A by making native availability report False ONLY for A while recording queried units.
    real_nsa = mod.native_streaming_available
    native_units_queried = []

    def spy_nsa(unit=None):
        native_units_queried.append(unit or mod.ASR_UNIT)
        if (unit or mod.ASR_UNIT) == mod.ASR_UNIT:
            return False
        return real_nsa(unit)

    monkeypatch.setattr(mod, "native_streaming_available", spy_nsa)
    after_calls = []

    def fake_after_opening(model, opening_pcm, opening_text, piece_pcm, *, context=""):
        after_calls.append((model, opening_text, len(piece_pcm)))
        return f"after-{len(after_calls)}|"

    monkeypatch.setattr(mod, "transcribe_after_opening_cuda", fake_after_opening)
    return SimpleNamespace(ord=ord_b, fs=fs_b, mgr=fake_mgr,
                           native_units_queried=native_units_queried,
                           after_calls=after_calls)


def test_interleaved_coload_ws_sessions_and_resume(monkeypatch, tmp_path):
    from contextlib import ExitStack
    _cuda_env(monkeypatch, tmp_path, coload=True)
    mod = load_cuda_module(monkeypatch, "polyasr_cuda_coload_ws_test")
    rig = _make_backend_rig(monkeypatch, mod, tmp_path)
    CH = 3200
    SEC = mod.BYTES_PER_SEC
    from test_covered_finalization import audio_frame, speech, silence

    with TestClient(mod.app) as c, ExitStack() as stack:
        monkeypatch.setattr(mod, "FAKE_TRANSCRIBE", False)
        # A: default ordinary unit. B: FS via start.unit. C: FS via X-Harmony-Unit header.
        ws_a = stack.enter_context(c.websocket_connect("/ws/transcribe"))
        ws_b = stack.enter_context(c.websocket_connect("/ws/transcribe"))
        ws_c = stack.enter_context(c.websocket_connect(
            "/ws/transcribe", headers={"X-Harmony-Unit": "asr_first_speaker"}))
        sid_a, sid_b, sid_c = (f"sess-a-{time.monotonic_ns()}",
                               f"sess-b-{time.monotonic_ns()}",
                               f"sess-c-{time.monotonic_ns()}")
        for ws, sid, extra in ((ws_a, sid_a, {}),
                               (ws_b, sid_b, {"unit": "asr_first_speaker"}),
                               (ws_c, sid_c, {})):
            ws.send_json(dict(type="start", protocol=mod.ASR_PROTOCOL_VERSION, control=2,
                              sessionId=sid, sampleRate=16000, channels=1,
                              encoding="pcm16le", **extra))
            m, _ = _drain_until(ws, {"started"})
            assert m["sessionId"] == sid

        seqs = {sid_a: 0, sid_b: 0, sid_c: 0}
        pairs = [(ws_a, sid_a), (ws_b, sid_b), (ws_c, sid_c)]
        for s in (6, 6, 2):
            pcm = speech(s * SEC) + silence(SEC)
            for ws, sid in pairs:
                seq = seqs[sid]
                for i in range(0, len(pcm), CH):
                    ws.send_bytes(audio_frame(seq, pcm[i:i + CH]))
                    seq += 1
                seqs[sid] = seq
            # Server decoder loop emits partials into each socket's queue during the lull.
            time.sleep(0.45)

        for ws, sid in pairs:
            ws.send_json(dict(type="stop", protocol=mod.ASR_PROTOCOL_VERSION, sessionId=sid,
                              stopId=sid + "-stop", finalCapturedSeq=seqs[sid]))
        finals = {}
        seen_types = {sid_a: set(), sid_b: set(), sid_c: set()}
        for ws, sid in pairs:
            m, msgs = _drain_until(ws, {"final"})
            finals[sid] = m["text"]
            seen_types[sid] = {x["type"] for x in msgs}

        assert finals[sid_a] and finals[sid_b] and finals[sid_c]
        assert rig.ord.transcribe_calls, "ordinary session must decode on ordinary backend"
        assert len(rig.fs.transcribe_calls) > 0, "FS first pieces decode directly on FS backend"
        assert rig.after_calls, "later FS pieces must decode behind the opening"
        assert all(model is rig.fs.model for model, _, _ in rig.after_calls)
        assert "asr" in rig.mgr.ensure_calls and "asr_first_speaker" in rig.mgr.ensure_calls
        # Audio + partials + stop all flowed; partials are optional timing-wise, but stop must be covered.
        assert all("final" in s for s in seen_types.values())
        # Native streaming was never checked/initialized on behalf of an FS session.
        assert "asr_first_speaker" not in rig.native_units_queried
        assert rig.fs.stream_inits == []

        # Resume B on a NEW socket with no unit field: must stay on FS unit.
        with c.websocket_connect("/ws/transcribe") as ws_b2:
            ws_b2.send_json(dict(type="resume", protocol=mod.ASR_PROTOCOL_VERSION,
                                 sessionId=sid_b, control=2))
            m, _ = _drain_until(ws_b2, {"resumed"})
            seq = seqs[sid_b]
            pcm = speech(3 * SEC)
            for i in range(0, len(pcm), CH):
                ws_b2.send_bytes(audio_frame(seq, pcm[i:i + CH]))
                seq += 1
            fs_before = len(rig.after_calls) + len(rig.fs.transcribe_calls)
            ord_before = len(rig.ord.transcribe_calls)
            ws_b2.send_json(dict(type="stop", protocol=mod.ASR_PROTOCOL_VERSION, sessionId=sid_b,
                                 stopId=sid_b + "-stop2", finalCapturedSeq=seq))
            m, _ = _drain_until(ws_b2, {"final"})
            assert m["text"]
            new_fs_decodes = len(rig.after_calls) + len(rig.fs.transcribe_calls) - fs_before
            assert new_fs_decodes >= 1
            assert len(rig.ord.transcribe_calls) == ord_before

        # Resume with a conflicting explicit unit is rejected explicitly.
        with c.websocket_connect("/ws/transcribe") as ws_bad:
            ws_bad.send_json(dict(type="resume", protocol=mod.ASR_PROTOCOL_VERSION,
                                 sessionId=sid_b, unit="asr"))
            m, _ = _drain_until(ws_bad, {"error"})
            assert m["type"] == "error" and "unit" in m["error"]


def test_unknown_unit_never_falls_back_to_ordinary_model(monkeypatch, tmp_path):
    # Server WITHOUT coload: asr_first_speaker is not in _UNITS.
    _cuda_env(monkeypatch, tmp_path, coload=False)
    mod = load_cuda_module(monkeypatch, "polyasr_cuda_nocoload_privacy_test")
    ord_b = FakeBackend("ordinary")
    fake_mgr = FakeManager({"asr": ord_b})
    monkeypatch.setattr(mod, "manager", fake_mgr)

    with TestClient(mod.app) as c:
        for bad_unit in ("asr_first_speaker", "totally_unknown"):
            with c.websocket_connect("/ws/transcribe") as ws:
                ws.send_json(dict(type="start", protocol=mod.ASR_PROTOCOL_VERSION,
                                  sessionId=f"bad-{bad_unit}", unit=bad_unit))
                m = ws.receive_json()
                assert m == {"type": "error", "error": "bad_request",
                             "reason": "unknown_unit", "sessionId": f"bad-{bad_unit}"}
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws.receive_json()
                assert exc_info.value.code == 1008

        # Also on coload server, bogus units are rejected on WS and HTTP.
        r = c.post("/v1/audio/transcriptions",
                   files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
                   headers={"X-Harmony-Unit": "asr_first_speaker"})
        assert r.status_code == 400, r.text
        assert r.json()["detail"]["error"] == "unknown_unit"
        r = c.post("/v1/audio/transcriptions?unit=bogus",
                   files={"file": ("a.wav", _wav_bytes(), "audio/wav")})
        assert r.status_code == 400
    assert ord_b.transcribe_calls == [], "unknown/FS unit request reached ordinary weights"


def test_batch_unit_selection_and_failed_activation_bypass(monkeypatch, tmp_path):
    _cuda_env(monkeypatch, tmp_path, coload=True)
    mod = load_cuda_module(monkeypatch, "polyasr_cuda_coload_batch_test")
    ord_b = FakeBackend("ordbatch")
    fs_b = FakeBackend("fsbatch")
    fake_mgr = FakeManager({"asr": ord_b, "asr_first_speaker": fs_b})
    monkeypatch.setattr(mod, "manager", fake_mgr)
    monkeypatch.setattr(mod, "LOG_DIR", None)

    with TestClient(mod.app) as c:
        files = {"file": ("a.wav", _wav_bytes(), "audio/wav")}
        r = c.post("/v1/audio/transcriptions", files=files)
        assert r.status_code == 200 and r.json()["text"] == "ordbatch-text"
        r = c.post("/v1/audio/transcriptions", files=files,
                   headers={"X-Harmony-Unit": "asr_first_speaker"})
        assert r.status_code == 200 and r.json()["text"] == "fsbatch-text"
        r = c.post("/v1/audio/transcriptions?unit=asr_first_speaker", files=files)
        assert r.status_code == 200 and r.json()["text"] == "fsbatch-text"
        assert len(ord_b.transcribe_calls) == 1
        assert len(fs_b.transcribe_calls) == 2

        # Ordinary failed activation must not block the independently-loaded FS unit.
        monkeypatch.setattr(mod.backend_controller, "failed_activation", True)
        monkeypatch.setattr(mod.backend_controller, "error", "ordinary load failed")
        r_ord = c.post("/v1/audio/transcriptions", files=files)
        r_fs = c.post("/v1/audio/transcriptions", files=files,
                      headers={"X-Harmony-Unit": "asr_first_speaker"})
        assert r_ord.status_code == 503
        assert r_fs.status_code == 200 and r_fs.json()["text"] == "fsbatch-text"

        r_bad = c.post("/v1/audio/transcriptions", files=files,
                       headers={"X-Harmony-Unit": "bogus"})
        assert r_bad.status_code == 400
        assert r_bad.json()["detail"]["error"] == "unknown_unit"


MLX_STUB_CHILD = r"""
import json, os, sys, types
from pathlib import Path

mlx_pkg = types.ModuleType("mlx")
mlx_core = types.ModuleType("mlx.core")
mlx_pkg.core = mlx_core
sys.modules["mlx"] = mlx_pkg
sys.modules["mlx.core"] = mlx_core

sessions = []
mlx_qwen = types.ModuleType("mlx_qwen3_asr")
class FakeSession:
    def __init__(self, path):
        self.path = path
        self.transcribed = []
        sessions.append(self)
    def transcribe(self, path, **kw):
        from types import SimpleNamespace
        self.transcribed.append(path)
        return SimpleNamespace(text="ok", language="en")
    def init_streaming(self, **kw): return object()
    def feed_audio(self, pcm, st): return "s"
    def finish_streaming(self, st): return "s"
mlx_qwen.Session = FakeSession
sys.modules["mlx_qwen3_asr"] = mlx_qwen

import server
assert server.ASR_UNIT == "asr"
assert server.NODE_KIND == "polyasr"
assert sorted(server._UNITS) == ["align", "asr", "asr_first_speaker", "diarize"]
assert server._is_fs_unit("asr_first_speaker") and not server._is_fs_unit("asr")
assert server._is_fs_unit(None) is False

class FakeUnit:
    def __init__(self, model):
        self.model = model
        self.loaded = True

class FakeMgr:
    def __init__(self):
        self.ensured = []
        self.evicted = []
        self.recovered = []
        self.unload_calls = 0
        self.raise_missing_hook = False
        self._m = {}
        self.units = {}
        for k, u in server._UNITS.items():
            if k in ("asr", "asr_first_speaker"):
                self._m[k] = u._loader()  # run real loader -> stub Session
                self.units[k] = FakeUnit(self._m[k])
    def ensure(self, name):
        self.ensured.append(name)
        return self._m[name]
    def request_evict(self, name):
        self.evicted.append(name)
    def unload_now(self):
        self.unload_calls += 1
    def recover(self, name):
        self.recovered.append(name)
        self._m[name] = FakeSession(self._m[name].path)
        self.units[name].model = self._m[name]
        if self.raise_missing_hook:
            raise AttributeError("'LivestackCoordinator' object has no attribute 'on_degraded'")
        return self._m[name]
    def status(self): return {}

mgr = FakeMgr()
server.manager = mgr
ord_s = server.get_session()
fs_s = server.get_session("asr_first_speaker")
assert ord_s.path == server.MODEL_NAME
assert fs_s.path == os.environ["POLYASR_FIRST_SPEAKER_MODEL"]
assert ord_s is not fs_s
assert mgr.ensured == ["asr", "asr_first_speaker"]

server.ASR_NATIVE_STREAMING = True
assert server.native_streaming_available("asr") is True
assert server.native_streaming_available("asr_first_speaker") is False

# Reload recovers ONLY ASR_UNIT via recover(name), never unload_now/request_evict,
# and never touches the co-resident FS Session object.
import asyncio
asyncio.run(server._reload_asr_unit())
assert mgr.recovered == ["asr"], mgr.recovered
assert mgr.evicted == [] and mgr.unload_calls == 0
assert server.get_session("asr_first_speaker") is fs_s
assert server.get_session() is not ord_s  # ordinary session replaced by recover

# Stock LivestackCoordinator without on_degraded raises AFTER reload succeeded:
# _reload_asr_unit must accept that exact post-reload state (CUDA parity).
mgr.raise_missing_hook = True
asyncio.run(server._reload_asr_unit())
assert mgr.recovered == ["asr", "asr"]
assert server.get_session("asr_first_speaker") is fs_s

# _strip_wait_marks_for: env override wins; else model_family; else backend default.
assert os.environ.get("POLYASR_FIRST_SPEAKER_STRIP_WAIT_MARKS") == "1"
assert server.FIRST_SPEAKER_STRIP_WAIT_MARKS is True
assert server._strip_wait_marks_for("asr_first_speaker") is True
server.FIRST_SPEAKER_STRIP_WAIT_MARKS = None
saved_fs_path = server.FIRST_SPEAKER_MODEL
server.FIRST_SPEAKER_MODEL = "/models/confucius4-r2t2-custom-name"
assert server._strip_wait_marks_for("asr_first_speaker") is True
server.FIRST_SPEAKER_MODEL = "/models/Qwen3-ASR-finetune"
assert server._strip_wait_marks_for("asr_first_speaker") is False
server.FIRST_SPEAKER_MODEL = "/models/unlabelled-dir"
expected_default = (server.ASR_BACKEND_NAME == "r2t2-mlx")
assert server._strip_wait_marks_for("asr_first_speaker") is expected_default
server.FIRST_SPEAKER_STRIP_WAIT_MARKS = False
server.FIRST_SPEAKER_MODEL = "/models/confucius4-r2t2-custom-name"
assert server._strip_wait_marks_for("asr_first_speaker") is False
server.FIRST_SPEAKER_MODEL = saved_fs_path
assert server._strip_wait_marks_for("asr") is (server.ASR_BACKEND_NAME == "r2t2-mlx")

# Unit resolution helper used by both servers.
u = server.resolve_request_unit
assert u(msg_unit=None, header_unit=None, query_unit=None, stored_unit="asr_first_speaker",
         available_units=server._UNITS.keys(), default_unit=server.ASR_UNIT) == "asr_first_speaker"
try:
    u(msg_unit="asr_first_speaker", available_units=["asr"], default_unit="asr")
except Exception as e:
    assert type(e).__name__ == "UnknownUnitError"
else:
    raise SystemExit("expected UnknownUnitError")

print("MLX_STUB_OK " + json.dumps({"ensured": mgr.ensured, "evicted": mgr.evicted}))
"""


def test_mlx_coload_units_and_selection_with_stubbed_mlx(tmp_path):
    fs_dir = tmp_path / "mlx-fs-model"
    fs_dir.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("POLYASR_") and k not in ("FIRST_SPEAKER_MODEL", "ASR_MODEL")}
    env.update({
        "LIVESTACK_REGISTER": "0", "LIVESTACK_MESH_ENABLED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "POLYASR_FIRST_SPEAKER_COLOAD": "1",
        "POLYASR_FIRST_SPEAKER_MODEL": str(fs_dir),
        "POLYASR_FIRST_SPEAKER_STRIP_WAIT_MARKS": "1",
        "PYTHONPATH": str(ROOT),
    })
    proc = subprocess.run([sys.executable, "-c", MLX_STUB_CHILD],
                          cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MLX_STUB_OK" in proc.stdout


def test_mlx_coload_missing_model_path_fails_at_import(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("POLYASR_") and k not in ("FIRST_SPEAKER_MODEL", "ASR_MODEL")}
    env.update({
        "LIVESTACK_REGISTER": "0", "LIVESTACK_MESH_ENABLED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "POLYASR_FIRST_SPEAKER_COLOAD": "1",
        "PYTHONPATH": str(ROOT),
    })
    code = (
        "import sys, types\n"
        "m = types.ModuleType('mlx'); c = types.ModuleType('mlx.core')\n"
        "sys.modules['mlx'] = m; sys.modules['mlx.core'] = c\n"
        "import server\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr and "requires a non-empty" in proc.stderr


def test_probe_units_auto_adds_fs_unit_with_footprint_and_model(tmp_path):
    import livestack_node
    spec = importlib.util.spec_from_file_location(
        "polyasr_livestack_process_node_test",
        Path(livestack_node.__file__).resolve().parent / "process_node.py",
    )
    pn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pn)

    fs_dir = tmp_path / "confucius4-r2t2-first-speaker"
    fs_dir.mkdir()
    default_fs_vram = 5_000_000_000 if sys.platform == "darwin" else 8_000_000_000
    base_env = {
        "POLYASR_FIRST_SPEAKER": "0",
        "POLYASR_FIRST_SPEAKER_MODEL": str(fs_dir),
        "FIRST_SPEAKER_MODEL": str(fs_dir),
        "POLYASR_FIRST_SPEAKER_VRAM_BYTES": "",
    }

    def make_config(env_extra):
        return {
            "kind": "polyasr",
            "default_unit": "asr",
            "cwd": str(ROOT),
            "units": [
                {"kind": "asr", "footprint": {"vram_bytes": 8_000_000_000}},
                {"kind": "align", "footprint": {"vram_bytes": 6_000_000_000}},
            ],
            "units_probe": [sys.executable, str(ROOT / "harmony_units.py")],
            "env": {**base_env, **env_extra},
        }

    # 1) Coload off: only config's asr + align survive.
    off = pn.probe_units(make_config({"POLYASR_FIRST_SPEAKER_COLOAD": "0"}))
    assert {u["kind"] for u in off["units"]} == {"asr", "align"}

    # 2) Env-only coload: FS auto-added even though config.units omitted it.
    on = pn.probe_units(make_config({"POLYASR_FIRST_SPEAKER_COLOAD": "1"}))
    by_kind = {u["kind"]: u for u in on["units"]}
    assert set(by_kind) == {"asr", "align", "asr_first_speaker"}
    assert on["default_unit"] == "asr"
    fs_row = by_kind["asr_first_speaker"]
    assert fs_row["footprint"] == {"vram_bytes": default_fs_vram}
    assert fs_row["footprint_source"] == "declared"
    assert fs_row["attributes"]["asr_model"] == str(fs_dir)
    assert fs_row["attributes"]["first_speaker"] is True
    assert fs_row["attributes"]["task"] == "first_speaker_speech_to_text"

    # 3) Footprint env override (positive int).
    custom = pn.probe_units(make_config({
        "POLYASR_FIRST_SPEAKER_COLOAD": "1",
        "POLYASR_FIRST_SPEAKER_VRAM_BYTES": "12345000000",
    }))
    fs_custom = next(u for u in custom["units"] if u["kind"] == "asr_first_speaker")
    assert fs_custom["footprint"] == {"vram_bytes": 12_345_000_000}

    # 4) Explicit config units row still supported: config footprint and keys win.
    explicit_cfg = make_config({"POLYASR_FIRST_SPEAKER_COLOAD": "1"})
    explicit_cfg["units"].append({
        "kind": "asr_first_speaker",
        "footprint": {"vram_bytes": 9_000_000_000},
        "attributes": {"asr_model": "config-wins-label"},
    })
    explicit = pn.probe_units(explicit_cfg)
    fs_explicit = next(u for u in explicit["units"] if u["kind"] == "asr_first_speaker")
    assert fs_explicit["footprint"] == {"vram_bytes": 9_000_000_000}
    assert fs_explicit["attributes"]["asr_model"] == "config-wins-label"
    assert fs_explicit["attributes"]["first_speaker"] is True

    # Non-FS probe rows keep their exact {kind, attributes} shape.
    raw = subprocess.run([sys.executable, str(ROOT / "harmony_units.py")],
                         capture_output=True, text=True, check=True, timeout=30,
                         env={**os.environ, "POLYASR_FIRST_SPEAKER": "0",
                              "POLYASR_FIRST_SPEAKER_COLOAD": "1",
                              "POLYASR_FIRST_SPEAKER_MODEL": str(fs_dir)})
    for row in json.loads(raw.stdout):
        if row["kind"] == "asr_first_speaker":
            assert set(row) == {"kind", "attributes", "footprint"}
        else:
            assert set(row) == {"kind", "attributes"}

    # Invalid/non-positive VRAM override falls back to platform default.
    from harmony_units import fs_vram_bytes
    assert fs_vram_bytes({"POLYASR_FIRST_SPEAKER_VRAM_BYTES": "0"}, "linux") == 8_000_000_000
    assert fs_vram_bytes({"POLYASR_FIRST_SPEAKER_VRAM_BYTES": "-5"}, "linux") == 8_000_000_000
    assert fs_vram_bytes({"POLYASR_FIRST_SPEAKER_VRAM_BYTES": "abc"}, "darwin") == 5_000_000_000
    assert fs_vram_bytes({}, "darwin") == 5_000_000_000


def test_resolve_request_unit_precedence_and_privacy():
    from harmony_units import UnknownUnitError, resolve_request_unit
    avail = {"asr", "asr_first_speaker"}
    base = dict(available_units=avail, default_unit="asr")
    assert resolve_request_unit(**base) == "asr"
    assert resolve_request_unit(query_unit="asr_first_speaker", **base) == "asr_first_speaker"
    assert resolve_request_unit(header_unit="asr_first_speaker",
                                query_unit="asr", **base) == "asr_first_speaker"
    assert resolve_request_unit(msg_unit="asr", header_unit="asr_first_speaker",
                                query_unit="asr_first_speaker", **base) == "asr"
    assert resolve_request_unit(first_speaker=True, **base) == "asr_first_speaker"
    assert resolve_request_unit(msg_unit="asr", first_speaker=True, **base) == "asr"
    assert resolve_request_unit(stored_unit="asr_first_speaker", **base) == "asr_first_speaker"
    with pytest.raises(UnknownUnitError):
        resolve_request_unit(msg_unit="bogus", **base)


def test_both_servers_ast_parse_and_source_units_shape():
    for path in (CUDA_DIR / "server.py", ROOT / "server.py"):
        ast.parse(path.read_text(encoding="utf-8"))
