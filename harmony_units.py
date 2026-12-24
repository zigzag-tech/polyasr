"""What polyasr's Harmony units ARE, declared once.

Both servers (cuda/server.py, the MLX server.py) pass these attributes to their
ManagedUnits, so the fleet's unit catalog, placement and request vocabulary can see the
units (2026-12-03: they carried none and were reachable only by naming the node's API).
Run as a script it prints the rows for a livestack process node's `units_probe`, without
importing torch or MLX.
"""
import json
import os
import sys
from pathlib import Path

UNIT_ATTRIBUTES = {
    "asr": {"class": "speech", "task": "speech_to_text"},
    "align": {"class": "speech", "task": "forced_alignment"},
    "diarize": {"class": "speech", "task": "speaker_diarization"},
}


# A first-speaker server (POLYASR_FIRST_SPEAKER=1): its own node kind and unit, see server.py.
FIRST_SPEAKER_KIND = "polyasr_first_speaker"
FIRST_SPEAKER_UNIT = "asr_first_speaker"


def model_family(model: str) -> str:
    low = (model or "").lower()
    if "confucius4-r2t2" in low:
        return "confucius4-r2t2"
    if "qwen3-asr" in low:
        return "qwen3-asr"
    return model or ""


def _configured_asr_model() -> str:
    if sys.platform == "darwin" and os.environ.get("POLYASR_MODEL"):
        return os.environ["POLYASR_MODEL"]
    here = Path(__file__).resolve().parent
    for candidate in (Path.cwd() / "asr-config.json", here / "asr-config.json",
                      here / "cuda" / "asr-config.json"):
        try:
            cfg = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        backend = cfg.get("backend", "qwen")
        section = cfg.get(backend)
        if isinstance(section, dict) and section.get("model"):
            return section["model"]
    return "Qwen/Qwen3-ASR-1.7B"


_MODEL = _configured_asr_model()
UNIT_ATTRIBUTES["asr"] = {
    **UNIT_ATTRIBUTES["asr"],
    "asr_model": _MODEL,
    "asr_family": model_family(_MODEL),
}
UNIT_ATTRIBUTES[FIRST_SPEAKER_UNIT] = {
    **UNIT_ATTRIBUTES["asr"],
    "task": "first_speaker_speech_to_text",
    "first_speaker": True,
}

_FIRST_SPEAKER = os.environ.get("POLYASR_FIRST_SPEAKER", "0").lower() not in ("0", "false", "no")  # as server._envflag

if __name__ == "__main__":
    print(json.dumps([{"kind": k, "attributes": v} for k, v in UNIT_ATTRIBUTES.items()
                      if (k == FIRST_SPEAKER_UNIT) == _FIRST_SPEAKER]))
