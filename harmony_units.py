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
def env_flag(env, name: str, default: bool = False) -> bool:
    raw = env.get(f"POLYASR_{name}") or env.get(f"ASR_{name}")
    if raw is None or raw == "":
        return default
    return raw.lower() not in ("0", "false", "no")


def first_speaker_coload_enabled(env=None) -> bool:
    return env_flag(os.environ if env is None else env, "FIRST_SPEAKER_COLOAD", False)


def resolve_fs_model_path(*, dedicated: bool = False, darwin: bool = False, env=None) -> str:
    env = os.environ if env is None else env
    explicit = (env.get("FIRST_SPEAKER_MODEL") or env.get("POLYASR_FIRST_SPEAKER_MODEL")
                or env.get("ASR_FIRST_SPEAKER_MODEL") or "").strip()
    if explicit:
        return explicit
    if dedicated and darwin:
        return (env.get("POLYASR_MODEL") or env.get("ASR_MODEL") or "").strip()
    return ""


def validate_coload_startup(*, dedicated: bool = False, fake: bool = False, env=None) -> bool:
    """Validate co-unit startup env; returns whether FS coload is active."""
    env = os.environ if env is None else env
    active = first_speaker_coload_enabled(env) and not dedicated
    if not active:
        return False
    raw_coload = env.get("POLYASR_COLOAD") or env.get("ASR_COLOAD")
    if raw_coload is not None and raw_coload.lower() in ("0", "false", "no"):
        raise RuntimeError(
            "POLYASR_FIRST_SPEAKER_COLOAD=1 requires POLYASR_COLOAD=1: "
            "alternating sessions would otherwise evict and reload both models"
        )
    path = resolve_fs_model_path(dedicated=False, env=env)
    if not path:
        raise RuntimeError(
            "POLYASR_FIRST_SPEAKER_COLOAD=1 requires a non-empty "
            "POLYASR_FIRST_SPEAKER_MODEL or FIRST_SPEAKER_MODEL path"
        )
    if not fake and not Path(path).is_dir():
        raise RuntimeError(f"first-speaker model directory does not exist: {path}")
    return True


class UnknownUnitError(ValueError):
    def __init__(self, unit):
        self.unit = unit
        super().__init__(f"unknown or unavailable ASR unit: {unit!r}")


def resolve_request_unit(*, msg_unit=None, header_unit=None, query_unit=None,
                         first_speaker=False, stored_unit=None,
                         available_units, default_unit) -> str:
    explicit = msg_unit or header_unit or query_unit
    if not explicit and first_speaker:
        explicit = FIRST_SPEAKER_UNIT
    candidate = explicit or stored_unit or default_unit
    if candidate not in ("asr", FIRST_SPEAKER_UNIT) or candidate not in available_units:
        raise UnknownUnitError(candidate)
    return candidate


_FS_MODEL = resolve_fs_model_path() or "confucius4-r2t2-first-speaker"
UNIT_ATTRIBUTES[FIRST_SPEAKER_UNIT] = {
    **UNIT_ATTRIBUTES["asr"],
    "asr_model": _FS_MODEL,
    "asr_family": model_family(_FS_MODEL),
    "task": "first_speaker_speech_to_text",
    "first_speaker": True,
}

_FIRST_SPEAKER = env_flag(os.environ, "FIRST_SPEAKER", False)
_COLOAD_FS = first_speaker_coload_enabled(os.environ)

def fs_vram_bytes(env=None, platform_name=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get("POLYASR_FIRST_SPEAKER_VRAM_BYTES") or "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    platform_name = sys.platform if platform_name is None else platform_name
    return 5_000_000_000 if platform_name == "darwin" else 8_000_000_000


if __name__ == "__main__":
    kinds = [k for k in UNIT_ATTRIBUTES
             if (k == FIRST_SPEAKER_UNIT) == _FIRST_SPEAKER
             or (_COLOAD_FS and not _FIRST_SPEAKER)]
    rows = []
    for k in kinds:
        row = {"kind": k, "attributes": UNIT_ATTRIBUTES[k]}
        # Only FS declares a top-level footprint: process_node.probe_units
        # auto-adds undeclared units that carry kind + attributes + footprint.
        if k == FIRST_SPEAKER_UNIT:
            row["footprint"] = {"vram_bytes": fs_vram_bytes()}
        rows.append(row)
    print(json.dumps(rows))
