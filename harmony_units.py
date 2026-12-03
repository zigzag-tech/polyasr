"""What polyasr's Harmony units ARE, declared once.

Both servers (cuda/server.py, the MLX server.py) pass these attributes to their
ManagedUnits, so the fleet's unit catalog, placement and request vocabulary can see the
units (2026-12-03: they carried none and were reachable only by naming the node's API).
Run as a script it prints the rows for a livestack process node's `units_probe`, without
importing torch or MLX.
"""
import json

UNIT_ATTRIBUTES = {
    "asr": {"class": "speech", "task": "speech_to_text"},
    "align": {"class": "speech", "task": "forced_alignment"},
    "diarize": {"class": "speech", "task": "speaker_diarization"},
}

if __name__ == "__main__":
    print(json.dumps([{"kind": k, "attributes": v} for k, v in UNIT_ATTRIBUTES.items()]))
