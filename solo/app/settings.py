"""App settings kept on this computer (never in the data folder, never sent anywhere)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["app_home", "find_data_folder", "forget_old_keys", "load_settings", "save_settings"]

DEFAULTS: dict[str, Any] = {
    "data_dir": None,
    "max_parallel": None,
    "theme": None,
    # New copies ask before updating. Older settings files already hold "auto_update": true
    # (every save writes every key), so anyone who had SOLO before keeps updating by itself.
    "auto_update": False,
    "last_seen_version": None,
    "tutorial_done": False,
    "intro_seen": False,
    "gentle": False,  # fewer cores and one job at a time, so the computer stays usable
}
# From the time SOLO's code was private: a GitHub key and the branch to follow. Updates
# now come from the public releases only, so these are dropped wherever they turn up.
OBSOLETE = ("github_token", "update_branch", "update_repo")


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
    for key in OBSOLETE:
        out.pop(key, None)
    return out


def forget_old_keys(home: Path | None = None) -> bool:
    """Take settings SOLO no longer uses out of the file; True if any were there.

    The one that matters is the GitHub key from before the code was public: SOLO has
    no use for it any more, so it should not stay on the disk.
    """
    p = _path(home)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or not any(key in data for key in OBSOLETE):
        return False
    for key in OBSOLETE:
        data.pop(key, None)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)
    return True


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
