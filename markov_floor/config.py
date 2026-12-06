"""Config loading (TOML, stdlib only)."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.toml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_root"] = str(p.resolve().parent)
    return cfg


def resolve(cfg: dict, rel: str) -> Path:
    """Resolve a config-relative path."""
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg.get("_root", ROOT)) / p


def trade_tokens(cfg: dict) -> list[str]:
    return [t for t in cfg["tokens"] if t != "USDC"]
