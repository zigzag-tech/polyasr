"""Interactive streaming must stay responsive while GPU decode or align holds locks.

Pins down:
* acks keep flowing while native decode is slow;
* `decodedSeq` is reported separately from `ackSeq` so decode lag is visible;
* stop waits for queued decode before sealing and proves full coverage;
* `start` never blocks the ASGI event loop on `_transcribe_lock` (init and acks continue);
* reconnect decodes acked-but-not-yet-decoded audio exactly once;
* `/v1/align` and `/v1/align/manifest` enforce a server-side `max_chunk_seconds` ceiling;
* `PriorityGpuLock.interactive_intent` reserves priority before executor queueing.
"""
import asyncio
import json
import os
import struct
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

import pytest
import uvicorn
import websockets

os.environ.setdefault("POLYASR_FAKE_TRANSCRIBE", "1")

from fastapi.testclient import TestClient  # noqa: E402

try:
    import server  # noqa: E402
except ModuleNotFoundError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda"))
    import server  # noqa: E402

BYTES_PER_SEC = server.BYTES_PER_SEC
CHUNK_BYTES = 3200  # 100ms


def audio_frame(seq: int, payload: bytes) -> bytes:
    header = bytearray(server.ASR_FRAME_HEADER_BYTES)
    header[0:4] = server.ASR_FRAME_MAGIC
    header[4] = server.ASR_PROTOCOL_VERSION
    header[5] = server.ASR_FRAME_TYPE_AUDIO
    header[8:16] = struct.pack(">Q", seq)
    return bytes(header) + payload


def speech(nbytes: int) -> bytes:
    out = bytearray()
    state = 0x12345678
    while len(out) < nbytes:
        state = (state * 1103515245 + 12345) & 0xFFFFFFFF
        out += struct.pack("<h", (state >> 16) % 12000 - 6000)
    return bytes(out[:nbytes])


class UvicornInstance:
    def __enter__(self):
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.port = None

        def runner():
            asyncio.set_event_loop(self.loop)
            config = uvicorn.Config(server.app, host="127.0.0.1", port=0,
                                    log_level="error", access_log=False)
            srv = uvicorn.Server(config)
            self.srv = srv

            async def main():
                task = asyncio.create_task(srv.serve())
                while not srv.started:
                    await asyncio.sleep(0.01)
                self.port = srv.servers[0].sockets[0].getsockname()[1]
                self.ready.set()
                await task

            try:
                self.loop.run_until_complete(main())
            finally:
                self.loop.close()

        self.thread = threading.Thread(target=runner, daemon=True)
        self.thread.start()
        assert self.ready.wait(timeout=15), "uvicorn failed to start"
        return f"ws://127.0.0.1:{self.port}/ws/transcribe"

    def __exit__(self, *exc):
        self.srv.should_exit = True
        self.thread.join(timeout=15)


def test_acks_keep_flowing_during_slow_native_decode_and_stop_covers_all(monkeypatch):
    decoded = []
    native_state = object()

    monkeypatch.setattr(server, "native_streaming_available", lambda: True, raising=False)
    monkeypatch.setattr(server, "init_native_stream", lambda ctx: native_state, raising=False)

    async def slow_feed(state, pcm_data):
        await asyncio.sleep(0.2)
        decoded.append(pcm_data)
        return f"part{len(decoded)}"

    monkeypatch.setattr(server, "feed_native_stream", slow_feed, raising=False)

    async def fake_finish(state):
        return "part-done"

    monkeypatch.setattr(server, "finish_native_stream", fake_finish, raising=False)

    async def scenario(uri):
        async with websockets.connect(uri) as ws:
            await ws.send(json.dumps({
                "type": "start", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "decouple-slow", "control": 2,
            }))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                if m.get("type") in ("started", "resumed"):
                    break

            t0 = time.monotonic()
            payload = speech(CHUNK_BYTES)
            for i in range(8):
                await ws.send(audio_frame(i, payload))
            acks = []
            deadline = time.monotonic() + 1.5
            while len(acks) < 8:
                m = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=max(0.01, deadline - time.monotonic())))
                if m.get("type") == "ack":
                    acks.append(m)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.2, f"acks stalled behind slow native decode: {elapsed:.2f}s"
            assert len(acks) == 8
            assert "decodedSeq" in acks[-1], "ack must carry decodedSeq"
            assert acks[-1]["decodedSeq"] <= acks[-1]["ackSeq"]

            await ws.send(json.dumps({
                "type": "stop", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "decouple-slow", "stopId": "stop-slow", "finalCapturedSeq": 8,
            }))
            final = None
            end = time.monotonic() + 8.0
            while time.monotonic() < end:
                m = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=max(0.05, end - time.monotonic())))
                if m.get("type") == "final":
                    final = m
                    break
            assert final is not None
            assert final.get("recognizedThroughSeq") == 8
            assert b"".join(decoded) == payload * 8, "decoder must feed all bytes once in order"

    with UvicornInstance() as uri:
        asyncio.run(scenario(uri))


def test_event_loop_not_blocked_by_transcribe_lock_during_native_init(monkeypatch):
    def slow_available():
        with server._transcribe_lock:
            return True

    def slow_init(ctx):
        with server._transcribe_lock:
            time.sleep(0.2)
            return object()

    monkeypatch.setattr(server, "native_streaming_available", slow_available, raising=False)
    monkeypatch.setattr(server, "init_native_stream", slow_init, raising=False)
    monkeypatch.setattr(server, "feed_native_stream",
                        lambda s, p: asyncio.sleep(0, result="ok"), raising=False)

    release_lock = threading.Event()
    held = threading.Event()

    def hold_lock():
        with server._transcribe_lock:
            held.set()
            release_lock.wait(timeout=3.0)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert held.wait(timeout=2.0)

    async def scenario(uri):
        try:
            async with websockets.connect(uri) as ws:
                t0 = time.monotonic()
                await ws.send(json.dumps({
                    "type": "start", "protocol": server.ASR_PROTOCOL_VERSION,
                    "sessionId": "decouple-lock", "control": 2,
                }))
                deadline = time.monotonic() + 1.0
                while True:
                    m = json.loads(await asyncio.wait_for(
                        ws.recv(), timeout=max(0.01, deadline - time.monotonic())))
                    if m.get("type") in ("started", "resumed"):
                        break
                assert time.monotonic() - t0 < 0.8, "start blocked on transcribe lock"

                for i in range(3):
                    await ws.send(audio_frame(i, speech(CHUNK_BYTES)))
                acked = 0
                deadline = time.monotonic() + 0.6
                while acked < 3:
                    m = json.loads(await asyncio.wait_for(
                        ws.recv(), timeout=max(0.01, deadline - time.monotonic())))
                    if m.get("type") == "ack":
                        acked = max(acked, m.get("ackSeq", -1) + 1)
                assert acked == 3
        finally:
            release_lock.set()

    try:
        with UvicornInstance() as uri:
            asyncio.run(scenario(uri))
    finally:
        release_lock.set()
        holder.join(timeout=2.0)


def test_reconnect_decodes_acked_undecoded_audio_exactly_once(monkeypatch):
    fed = []
    fed_lock = threading.Lock()

    monkeypatch.setattr(server, "native_streaming_available", lambda: True, raising=False)
    monkeypatch.setattr(server, "init_native_stream", lambda ctx: object(), raising=False)

    async def tracking_feed(state, pcm_data):
        await asyncio.sleep(0.1)
        with fed_lock:
            fed.append(pcm_data)
        return f"t{len(fed)}"

    monkeypatch.setattr(server, "feed_native_stream", tracking_feed, raising=False)

    async def fake_finish(state):
        return "done-text"

    monkeypatch.setattr(server, "finish_native_stream", fake_finish, raising=False)

    payload = speech(CHUNK_BYTES)
    session_id = "decouple-resume"

    async def scenario(uri):
        ws1 = await websockets.connect(uri)
        await ws1.send(json.dumps({
            "type": "start", "protocol": server.ASR_PROTOCOL_VERSION, "sessionId": session_id, "control": 2,
        }))
        while True:
            m = json.loads(await asyncio.wait_for(ws1.recv(), timeout=3))
            if m.get("type") in ("started", "resumed"):
                break
        for i in range(12):
            await ws1.send(audio_frame(i, payload))
        deadline = time.monotonic() + 5
        while True:
            m = json.loads(await asyncio.wait_for(
                ws1.recv(), timeout=max(0.05, deadline - time.monotonic())))
            if m.get("type") == "ack" and m.get("ackSeq") == 11:
                break
        # Abrupt drop without close handshake, so server must clean up on transport loss.
        ws1.transport.abort()
        await asyncio.sleep(0.3)

        async with websockets.connect(uri) as ws2:
            await ws2.send(json.dumps({
                "type": "resume", "protocol": server.ASR_PROTOCOL_VERSION, "sessionId": session_id, "control": 2,
            }))
            resumed = None
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                m = json.loads(await asyncio.wait_for(
                    ws2.recv(), timeout=max(0.05, deadline - time.monotonic())))
                if m.get("type") in ("resumed", "started"):
                    resumed = m
                    break
            assert resumed is not None and resumed.get("ackSeq") == 11
            await ws2.send(json.dumps({
                "type": "stop", "protocol": server.ASR_PROTOCOL_VERSION, "sessionId": session_id,
                "stopId": "stop-resume", "finalCapturedSeq": 12,
            }))
            final = None
            end = time.monotonic() + 10.0
            while time.monotonic() < end:
                m = json.loads(await asyncio.wait_for(
                    ws2.recv(), timeout=max(0.05, end - time.monotonic())))
                if m.get("type") == "final":
                    final = m
                    break
            assert final is not None and final.get("recognizedThroughSeq") == 12

    with UvicornInstance() as uri:
        asyncio.run(scenario(uri))

    all_fed = b"".join(fed)
    assert all_fed == payload * 12, (
        f"expected exactly {len(payload) * 12} bytes fed once, got {len(all_fed)}"
    )


def test_align_chunk_seconds_capped_server_side(monkeypatch):
    seen = []
    from pathlib import Path

    class AsrOut:
        text = "hi"
        language = "en"
        time_stamps = []

    class FakeModel:
        def transcribe(self, **kw):
            return [AsrOut()]

        def generate(self, *a, **kw):
            class R:
                text = "hi"
                language = "en"
                items = []
            return R()

    class FakeMgr:
        def ensure(self, name):
            return (FakeModel(), FakeModel())

        @contextmanager
        def run_scope(self, name):
            yield FakeModel()

        def unload_now(self):
            return []

        def touch(self):
            pass

        def status(self):
            return {}

    monkeypatch.setattr(server, "manager", FakeMgr())
    if hasattr(server, "_clear_mlx_cache"):
        monkeypatch.setattr(server, "_clear_mlx_cache", lambda: None)

    def fake_chunks(path, chunk_seconds):
        seen.append(chunk_seconds)
        yield (0, 0.0, Path(path))

    monkeypatch.setattr(server.polyasr_align, "load_audio_chunks", fake_chunks)
    cap = server.ALIGN_MAX_CHUNK_SECONDS_CAP

    with TestClient(server.app) as client:
        resp = client.post("/v1/align", data={"max_chunk_seconds": "270"},
                           files={"file": ("a.wav", b"RIFF0000WAVEfmt ", "audio/wav")})
        assert resp.status_code == 200, resp.text
        assert seen and all(s <= cap for s in seen), f"uncapped chunk sizes: {seen} (cap={cap})"

        seen.clear()
        with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
            resp2 = client.post("/v1/align/manifest", json={
                "manifest": [{"path": tf.name, "offset": 0.0}],
                "max_chunk_seconds": 270,
            })
        assert resp2.status_code == 200, resp2.text
        assert seen and all(s <= cap for s in seen), f"manifest uncapped chunk sizes: {seen}"


def test_priority_gpu_lock_interactive_intent_reserves_ahead_of_batch():
    import polyasr_align
    lock = polyasr_align.PriorityGpuLock()
    entered_batch = threading.Event()

    def batch():
        with lock.batch_scope():
            entered_batch.set()

    with lock.interactive_intent():
        bt = threading.Thread(target=batch)
        bt.start()
        time.sleep(0.05)
        assert not entered_batch.is_set(), "batch entered while interactive intent was pending"
        with lock:
            pass

    bt.join(timeout=1.0)
    assert entered_batch.is_set()


@pytest.mark.skipif(not hasattr(server, "_gpu_executor"), reason="MLX single-thread executor specific")
def test_interactive_feed_beats_already_queued_align_batches_on_mlx_executor(monkeypatch):
    import time as _t
    order = []

    class StreamState:
        text = ""

    state = StreamState()

    class FakeSession:
        def feed_audio(self, pcm, st):
            _t.sleep(0.03)
            order.append("interactive")
            st.text = "x"
            return "x"

    monkeypatch.setattr(server, "get_session", lambda: FakeSession(), raising=False)

    def batch_job(n):
        _t.sleep(0.08)
        order.append(f"batch{n}")
        return n

    async def scenario():
        # Simulate align chunks already queued on the single GPU executor.
        tasks = [
            asyncio.create_task(server._run_batch_on_gpu(batch_job, i))
            for i in range(5)
        ]
        await asyncio.sleep(0.005)
        feeds = [
            asyncio.create_task(server.feed_native_stream(state, speech(CHUNK_BYTES)))
            for _ in range(3)
        ]
        await asyncio.gather(*tasks, *feeds)

    asyncio.run(scenario())
    assert len([x for x in order[:5] if x == "interactive"]) == 3, (
        f"interactive feeds starved behind queued align executor jobs: {order}"
    )


async def _cancel_batch_scenario():
    lock = server._transcribe_lock
    intent = lock.interactive_intent()
    intent.__enter__()
    caught = []

    async def work():
        await server._run_batch_on_gpu(lambda: "should not run")

    task = asyncio.create_task(work())
    deadline = time.monotonic() + 2.0
    while lock._batch_waiters < 1 and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    assert lock._batch_waiters >= 1, "batch never entered batch_scope wait"

    task.cancel()
    try:
        await task
    except BaseException as exc:
        caught.append(exc)
    finally:
        intent.__exit__(None, None, None)

    assert caught and isinstance(caught[0], asyncio.CancelledError), (
        f"expected clean CancelledError, got {caught!r}"
    )
    await asyncio.sleep(0.1)
    got = lock.acquire(True, 1.0)
    assert got, "GPU lock was leaked by cancelled batch task"
    lock.release()


@pytest.mark.skipif(not hasattr(server, "_gpu_executor"), reason="MLX batch helper specific")
def test_cancelled_queued_batch_does_not_leak_gpu_lock():
    asyncio.run(_cancel_batch_scenario())


def test_ack_lead_is_bounded_by_decode_and_drain_partials_are_emitted(monkeypatch):
    decoded = []
    native_state = object()

    monkeypatch.setattr(server, "native_streaming_available", lambda: True, raising=False)
    monkeypatch.setattr(server, "init_native_stream", lambda ctx: native_state, raising=False)

    async def slow_feed(state, pcm_data):
        await asyncio.sleep(0.25)
        decoded.append(pcm_data)
        return f"word{len(decoded)}"

    monkeypatch.setattr(server, "feed_native_stream", slow_feed, raising=False)

    async def fake_finish(state):
        return "final text"

    monkeypatch.setattr(server, "finish_native_stream", fake_finish, raising=False)
    monkeypatch.setattr(server, "ACK_DECODE_LEAD_SEC", 1.0, raising=False)

    payload = speech(CHUNK_BYTES)

    async def scenario(uri):
        async with websockets.connect(uri) as ws:
            await ws.send(json.dumps({
                "type": "start", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "ack-lead-test", "control": 2,
            }))
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
                if m.get("type") in ("started", "resumed"):
                    break

            # 60 chunks = 6s audio; decode is slow, ack lead window is 1s (~10 chunks).
            for i in range(60):
                await ws.send(audio_frame(i, payload))

            max_ack_early = -1
            t_end = time.monotonic() + 0.6
            partials_before_final = []
            final_msg = None
            while time.monotonic() < t_end:
                try:
                    m = json.loads(await asyncio.wait_for(
                        ws.recv(), timeout=max(0.01, t_end - time.monotonic())))
                except asyncio.TimeoutError:
                    break
                if m.get("type") == "ack":
                    max_ack_early = max(max_ack_early, m.get("ackSeq", -1))
            assert max_ack_early < 50, (
                f"acks ran unbounded ahead of slow decode (early max ackSeq={max_ack_early})"
            )

            await ws.send(json.dumps({
                "type": "stop", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "ack-lead-test", "stopId": "st-lead", "finalCapturedSeq": 60,
            }))
            end = time.monotonic() + 25
            while time.monotonic() < end and final_msg is None:
                m = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=max(0.05, end - time.monotonic())))
                if m.get("type") == "partial":
                    partials_before_final.append(m.get("partial"))
                elif m.get("type") == "final":
                    final_msg = m

            assert final_msg is not None and final_msg.get("recognizedThroughSeq") == 60, final_msg
            assert partials_before_final, "native partials decoded during stop drain were suppressed"

    with UvicornInstance() as uri:
        asyncio.run(scenario(uri))


def test_synthetic_stop_decodes_long_tail_in_bounded_chunks_not_one_blob(monkeypatch):
    from fastapi.testclient import TestClient

    seen_secs = []
    monkeypatch.setattr(server, "native_streaming_available", lambda: False, raising=False)
    monkeypatch.setattr(server, "ASR_PARTIALS_ENABLED", False)

    async def model_like_decode(audio_buffer, context=""):
        sec = len(audio_buffer) / BYTES_PER_SEC
        seen_secs.append(sec)
        if sec <= 0:
            return ""
        # Qwen non-streaming behaviour observed on zz-joe: a single 60 s blob
        # decodes to immediate EOS ('') without raising.
        if sec > 30.0:
            return ""
        return "seg-text"

    monkeypatch.setattr(server, "_transcribe_buffer", model_like_decode)
    monkeypatch.setattr(server, "compute_embedding", lambda *a, **k: None)
    monkeypatch.setattr(server, "vad_speech_prob", lambda pcm: 1.0)
    monkeypatch.setattr(server, "STOP_DECODE_MAX_CHUNK_SEC", 25.0, raising=False)

    payload = speech(CHUNK_BYTES)
    with TestClient(server.app) as client:
        with client.websocket_connect("/ws/transcribe") as ws:
            ws.send_text(json.dumps({
                "type": "start", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "long-stop-60s", "control": 2,
            }))
            while True:
                m = json.loads(ws.receive_text())
                if m.get("type") in ("started", "resumed"):
                    break
            for i in range(600):  # 60 seconds of speech with no VAD boundary
                ws.send_bytes(audio_frame(i, payload))
            ws.send_text(json.dumps({
                "type": "stop", "protocol": server.ASR_PROTOCOL_VERSION,
                "sessionId": "long-stop-60s", "stopId": "st-long", "finalCapturedSeq": 600,
            }))
            final = None
            for _ in range(1500):
                m = json.loads(ws.receive_text())
                if m.get("type") == "final":
                    final = m
                    break

    assert final is not None
    assert max(seen_secs) <= 30.0, f"unbounded decode blob handed to model: {max(seen_secs)}s"
    assert final.get("text"), f"long utterance stop returned empty text: {final}"
    assert final.get("recognizedThroughSeq") == 600, final
