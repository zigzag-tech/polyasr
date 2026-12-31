"""polyasr's YakGrid units declare their attributes once (yakgrid_units.py), and both
servers use that declaration for every unit they register."""
import json
import re
import subprocess
import sys
from pathlib import Path

from yakgrid_units import UNIT_ATTRIBUTES

ROOT = Path(__file__).resolve().parent


def test_every_unit_both_servers_register_carries_its_declared_attributes():
    for server in (ROOT / "cuda" / "server.py", ROOT / "server.py"):
        units = re.findall(r'("?)(\w+)\1: ManagedUnit\(\1\2\1, [^\n]*attributes=UNIT_ATTRIBUTES\[\1\2\1\]',
                           server.read_text())
        # ASR_UNIT is `asr`, or `asr_first_speaker` in first-speaker mode.
        assert sorted(name for _, name in units) == ["ASR_UNIT", "align", "diarize"], server
        assert set(UNIT_ATTRIBUTES) == {"asr", "asr_first_speaker", "align", "diarize"}


def test_the_probe_prints_the_rows_a_process_node_merges():
    out = subprocess.run([sys.executable, str(ROOT / "yakgrid_units.py")], capture_output=True,
                         text=True, check=True, timeout=30)
    rows = json.loads(out.stdout)
    assert {r["kind"] for r in rows} == {"asr", "align", "diarize"}
    assert all(r["attributes"]["class"] == "speech" for r in rows)


def test_a_first_speaker_server_offers_only_its_own_unit():
    import json, os, subprocess, sys
    from pathlib import Path
    here = Path(__file__).resolve().parent

    def rows(flag):
        out = subprocess.run([sys.executable, str(here / "yakgrid_units.py")], capture_output=True, text=True,
                             check=True, env={**os.environ, "POLYASR_FIRST_SPEAKER": flag}).stdout
        return {r["kind"]: r["attributes"] for r in json.loads(out)}

    assert set(rows("0")) == {"asr", "align", "diarize"}
    only = rows("1")
    assert set(only) == {"asr_first_speaker"}
    # `task` differs too: a need for ordinary speech_to_text must not match it.
    assert only["asr_first_speaker"]["first_speaker"] is True
    assert only["asr_first_speaker"]["task"] != "speech_to_text"
    assert only["asr_first_speaker"]["asr_model"] != rows("0")["asr"]["asr_model"]


def test_coload_probe_offers_both_asr_units_with_distinct_models(tmp_path):
    import os
    here = Path(__file__).resolve().parent
    fs_dir = tmp_path / "confucius4-r2t2-first-speaker"
    fs_dir.mkdir()
    env = {**os.environ, "POLYASR_FIRST_SPEAKER": "0",
           "POLYASR_FIRST_SPEAKER_COLOAD": "1",
           "POLYASR_FIRST_SPEAKER_MODEL": str(fs_dir)}
    env.pop("FIRST_SPEAKER_MODEL", None)
    out = subprocess.run([sys.executable, str(here / "yakgrid_units.py")], capture_output=True,
                         text=True, check=True, env=env, timeout=30).stdout
    rows = {r["kind"]: r["attributes"] for r in json.loads(out)}
    assert set(rows) == {"asr", "asr_first_speaker", "align", "diarize"}
    assert rows["asr_first_speaker"]["asr_model"] == str(fs_dir)
    assert rows["asr_first_speaker"]["asr_model"] != rows["asr"]["asr_model"]
    assert rows["asr_first_speaker"]["first_speaker"] is True


def test_cuda_alignment_reserves_space_for_both_models():
    # With Qwen4 loaded on Whitby, a 3 GB prior admitted a pair of models
    # that ran out of memory. Leaky measured 6,840,909,824 bytes on load.
    source = (ROOT / "cuda" / "server.py").read_text()
    row = next(line for line in source.splitlines() if 'ManagedUnit("align",' in line)
    declared = int(re.search(r'footprint=([0-9_]+)', row).group(1))
    assert declared >= 6_840_909_824
