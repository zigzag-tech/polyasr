from polyasr_align import group_chars_into_sentences, normalize_language


def test_english_word_units_keep_forced_alignment_timestamps():
    units = [
        {"text": "Hello", "start": 1.0, "end": 1.5},
        {"text": "world", "start": 1.6, "end": 2.0},
        {"text": "Next", "start": 3.0, "end": 3.4},
        {"text": "thought", "start": 3.5, "end": 4.0},
    ]
    got = group_chars_into_sentences(units, "Hello world. Next thought.")
    assert [x["text"] for x in got] == ["Hello world.", "Next thought."]
    assert [(x["start"], x["end"]) for x in got] == [(1.0, 2.0), (3.0, 4.0)]


def test_character_units_keep_existing_path():
    units = [
        {"text": "你", "start": 0.2, "end": 0.4},
        {"text": "好", "start": 0.4, "end": 0.6},
    ]
    got = group_chars_into_sentences(units, "你好。")
    assert got[0]["text"] == "你好。"
    assert (got[0]["start"], got[0]["end"]) == (0.2, 0.6)


def test_language_codes_are_normalized_for_the_qwen_backend():
    """The HTTP transcribe endpoint is OpenAI-compatible, where `language` is a
    BCP-47 code. The Qwen backend validates full names and raised on "zh",
    surfacing as a 500 on every dictation request (2026-11-24)."""
    assert normalize_language("zh") == "Chinese"
    assert normalize_language("zh-CN") == "Chinese"
    assert normalize_language("zh-HK") == "Cantonese"
    assert normalize_language("en") == "English"
    assert normalize_language("Chinese") == "Chinese"
    assert normalize_language(None) is None


import asyncio
import time
from polyasr_align import run_interleaved_lazy


def test_interleaved_lazy_lets_queued_interactive_task_run_between_chunks():
    events = []

    async def run_one(item):
        events.append(f"start:{item}")
        await asyncio.sleep(0.02)
        events.append(f"end:{item}")
        return item

    async def interactive():
        await asyncio.sleep(0.005)
        events.append("interactive")

    async def main():
        gen = (i for i in range(4))
        t = asyncio.create_task(interactive())
        results = await run_interleaved_lazy(gen, run_one)
        await t
        return results

    results = asyncio.run(main())
    assert results == [0, 1, 2, 3]
    assert "interactive" in events
    pos_i = events.index("interactive")
    # Interactive task ran while align was mid-job, before later chunks started.
    assert pos_i < events.index("start:3")
    assert pos_i > events.index("start:0")


def test_interleaved_lazy_never_advances_generator_before_previous_chunk_done():
    cleaned = []

    def gen():
        for i in range(3):
            yield i
            cleaned.append(i)

    finished = []

    async def run_one(item):
        await asyncio.sleep(0.01)
        finished.append(item)
        return item

    async def main():
        return await run_interleaved_lazy(gen(), run_one)

    assert asyncio.run(main()) == [0, 1, 2]
    assert finished == [0, 1, 2]
    assert cleaned == [0, 1, 2]


def test_interleaved_lazy_closes_generator_on_error():
    closed = []

    def gen():
        try:
            for i in range(5):
                yield i
        finally:
            closed.append(True)

    async def run_one(item):
        if item == 2:
            raise ValueError("boom")
        return item

    async def main():
        await run_interleaved_lazy(gen(), run_one)

    try:
        asyncio.run(main())
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    assert closed == [True]


def test_priority_gpu_lock_prioritizes_interactive_and_never_overlaps():
    import threading
    from polyasr_align import PriorityGpuLock

    lock = PriorityGpuLock()
    state = {"active": 0, "max_active": 0, "stop": False, "batch_chunks": 0}
    mutex = threading.Lock()
    batch_stop = threading.Event()

    def enter_body(dwell):
        with mutex:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(dwell)
        with mutex:
            state["active"] -= 1

    def batch_worker():
        while not batch_stop.is_set():
            with lock.batch_scope():
                enter_body(0.015)
                with mutex:
                    state["batch_chunks"] += 1

    import time
    threads = [threading.Thread(target=batch_worker) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    interactive_waits = []
    t_start = time.monotonic()

    def interactive():
        t0 = time.monotonic()
        with lock:
            enter_body(0.02)
        interactive_waits.append(time.monotonic() - t0)

    it = [threading.Thread(target=interactive) for _ in range(8)]
    for t in it:
        t.start()
    for t in it:
        t.join(timeout=2)
    assert not any(t.is_alive() for t in it), "interactive waiter starved behind batch threads"
    batch_stop.set()
    for t in threads:
        t.join(timeout=2)
    assert state["max_active"] == 1, f"mutual exclusion broken: {state}"
    assert state["batch_chunks"] > 0
    assert max(interactive_waits) < 0.6, f"interactive waited too long: {interactive_waits}"
