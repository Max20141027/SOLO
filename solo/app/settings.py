"""App settings kept on this computer (never in the data folder, never sent anywhere)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["app_home", "find_data_folder", "load_settings", "save_settings"]

DEFAULTS: dict[str, Any] = {
    "data_dir": None,
    "max_parallel": None,
    "theme": None,
    "github_token": None,  # read-only key for updates while the code is private
    # New copies ask before updating. Older settings files already hold "auto_update": true
    # (every save writes every key), so anyone who had SOLO before keeps updating by itself.
    "auto_update": False,
    "update_branch": None,
    "last_seen_version": None,
    "tutorial_done": False,
    "intro_seen": False,
    "gentle": False,  # fewer cores and one job at a time, so the computer stays usable
}


def app_home() -> Path:
    """Per-user folder for the app's own files (settings, job list, job logs)."""
    env = os.environ.get("SOLO_APP_HOME")
    if env:
        return Path(env)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "SOLO"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "SOLO"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "solo"


def _path(home: Path | None) -> Path:
    return (home or app_home()) / "settings.json"


def load_settings(home: Path | None = None) -> dict[str, Any]:
    out = dict(DEFAULTS)
    with contextlib.suppress(OSError, ValueError):
        out.update(json.loads(_path(home).read_text(encoding="utf-8")))
    return out


def save_settings(values: dict[str, Any], home: Path | None = None) -> dict[str, Any]:
    out = load_settings(home)
    out.update({k: v for k, v in values.items() if k in DEFAULTS})
    p = _path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(p)
    return out


def find_data_folder() -> Path | None:
    """An existing SOLO data folder in the usual places, for the first start."""
    names = ("SOLO_data", "solo_data")
    places: list[Path] = []
    if os.name == "nt":
        for letter in "CDEFGHIJ":
            places += [Path(f"{letter}:/") / n for n in names]
    places += [Path.home() / n for n in names]
    for p in places:
        try:
            if p.is_dir() and any((p / sub).is_dir() for sub in ("runs", "cache")):
                return p
        except OSError:
            continue
    return None
