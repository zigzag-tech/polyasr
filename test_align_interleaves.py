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
