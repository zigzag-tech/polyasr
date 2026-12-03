"""polyasr's Harmony units declare their attributes once (harmony_units.py), and both
servers use that declaration for every unit they register."""
import json
import re
import subprocess
import sys
from pathlib import Path

from harmony_units import UNIT_ATTRIBUTES

ROOT = Path(__file__).resolve().parent


def test_every_unit_both_servers_register_carries_its_declared_attributes():
    for server in (ROOT / "cuda" / "server.py", ROOT / "server.py"):
        units = re.findall(r'"(\w+)": ManagedUnit\("\1", [^\n]*attributes=UNIT_ATTRIBUTES\["\1"\]',
                           server.read_text())
        assert sorted(units) == sorted(UNIT_ATTRIBUTES), server


def test_the_probe_prints_the_rows_a_process_node_merges():
    out = subprocess.run([sys.executable, str(ROOT / "harmony_units.py")], capture_output=True,
                         text=True, check=True, timeout=30)
    rows = json.loads(out.stdout)
    assert {r["kind"] for r in rows} == {"asr", "align", "diarize"}
    assert all(r["attributes"]["class"] == "speech" for r in rows)
