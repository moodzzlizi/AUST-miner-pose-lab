from __future__ import annotations
from pathlib import Path
import copy, yaml

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "demo.yaml"
_cache = None

def _relocate(value):
    """Rebase original D:/kuangshan paths onto this extracted bundle's root."""
    if isinstance(value, str):
        normalized = value.replace("\\", "/")
        old_prefix = "d:/kuangshan"
        if normalized.casefold().startswith(old_prefix):
            tail = normalized[len(old_prefix):]
            return WORKSPACE.as_posix().rstrip("/") + tail
        return value
    if isinstance(value, list):
        return [_relocate(item) for item in value]
    if isinstance(value, dict):
        return {key: _relocate(item) for key, item in value.items()}
    return value

def load_config(path: str | Path | None = None) -> dict:
    global _cache
    if path is None and _cache is not None:
        return copy.deepcopy(_cache)
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, "r", encoding="utf-8") as f:
        c = _relocate(yaml.safe_load(f))
    if path is None: _cache = c
    return copy.deepcopy(c)

def ensure_dirs(cfg: dict) -> None:
    for key in ("jobs",):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
        (Path(cfg["paths"][key]) / "_uploads").mkdir(exist_ok=True)
