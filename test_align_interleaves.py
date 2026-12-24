"""Batch align must release _transcribe_lock between chunks so an interactive
ASR decode does not wait out an entire multi-chunk file."""
import asyncio
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("POLYASR_FAKE_TRANSCRIBE", "1")

try:
    import server  # noqa: F401
    _IS_MLX = True
except ModuleNotFoundError:  # no mlx — run the CUDA build like test_covered_finalization
    sys.path.insert(0, str(Path(__file__).resolve().parent / "cuda"))
    import server  # noqa: E402
    _IS_MLX = False


def test_interactive_transcribe_lock_acquired_before_multichunk_align_finishes(monkeypatch):
    items = [(0, 0.0, Path("/tmp/c0.wav")), (1, 60.0, Path("/tmp/c1.wav")),
             (2, 120.0, Path("/tmp/c2.wav"))]

    class AsrOut:
        text = "你好"
        language = "zh"
        time_stamps = []

    class FakeAsr:
        def generate(self, *a, **kw):
            time.sleep(0.15)
            return AsrOut()

    class Item:
        text = "你"
        start_time = 0.0
        end_time = 0.5

    class AlResult:
        items = [Item()]

    class FakeAlign:
        def generate(self, *a, **kw):
            return [AlResult()]

    class FakeCudaModel:
        def transcribe(self, **kw):
            time.sleep(0.15)
            return [AsrOut()]

    class FakeMgr:
        def ensure(self, name):
            return (FakeAsr(), FakeAlign())

        @contextmanager
        def run_scope(self, name):
            yield FakeCudaModel()

    monkeypatch.setattr(server, "manager", FakeMgr())
    if hasattr(server, "_clear_mlx_cache"):
        monkeypatch.setattr(server, "_clear_mlx_cache", lambda: None)
    monkeypatch.setattr(server.polyasr_align, "load_audio_chunks",
                        lambda path, chunk_seconds: (x for x in items))

    async def main():
        align_done = threading.Event()
        align_task = asyncio.create_task(
            server._align_path_async(Path("/tmp/in.wav"), None, 60))

        async def mark_done():
            await align_task
            align_done.set()

        asyncio.create_task(mark_done())
        await asyncio.sleep(0.03)
        got = []

        def try_interactive():
            if server._transcribe_lock.acquire(timeout=0.25):
                got.append(not align_done.is_set())
                server._transcribe_lock.release()

        await asyncio.to_thread(try_interactive)
        result = await align_task
        assert got and got[0] is True, "interactive ASR had to wait for whole align job"
        assert result["text"] == "你好你好你好"

    asyncio.run(main())


def test_back_to_back_align_threads_cannot_starve_interactive_lock(monkeypatch):
    import time as _t
    import polyasr_align

    assert isinstance(server._transcribe_lock, polyasr_align.PriorityGpuLock)

    class AsrOut2:
        text = "你好"
        language = "zh"
        time_stamps = []

    class FakeAsr2:
        def generate(self, *a, **kw):
            _t.sleep(0.03)
            return AsrOut2()

    class Item2:
        text = "你"
        start_time = 0.0
        end_time = 0.5

    class AlResult2:
        items = [Item2()]

    class FakeAlign2:
        def generate(self, *a, **kw):
            return [AlResult2()]

    class FakeCudaModel2:
        def transcribe(self, **kw):
            _t.sleep(0.03)
            return [AsrOut2()]

    from contextlib import contextmanager

    class FakeMgr2:
        def ensure(self, name):
            return (FakeAsr2(), FakeAlign2())

        @contextmanager
        def run_scope(self, name):
            yield FakeCudaModel2()

    monkeypatch.setattr(server, "manager", FakeMgr2())
    stop = threading.Event()
    errors = []

    def worker(i):
        while not stop.is_set():
            try:
                server._align_one_chunk((0, 0.0, Path(f"/tmp/c{i}.wav")), None, 30)
            except Exception as e:
                errors.append(e)
                stop.set()

    ws = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for w in ws:
        w.start()
    try:
        waits = []
        for _ in range(6):
            t0 = _t.monotonic()
            with server._transcribe_lock:
                waits.append(_t.monotonic() - t0)
                _t.sleep(0.01)
        assert max(waits) < 0.4, f"interactive lock starved by align threads: {waits}"
    finally:
        stop.set()
        for w in ws:
            w.join(timeout=3)
    assert not errors, errors
