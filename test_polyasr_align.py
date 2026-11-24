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
