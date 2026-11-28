"""A short, readable run record stamped on results and exports.

It says which SOLO made a result, when, and with which settings. It is an aid
to honesty, not proof: anyone can edit files on their own computer. It holds no
folder paths, so it is safe to share.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import solo
from solo.citation import citation

if TYPE_CHECKING:
    from solo.io.rundir import RunDir

__all__ = ["RECORD_FILE", "run_record", "run_record_text"]

RECORD_FILE = "RUN_RECORD.txt"
_VET_STATE = "vet_run.json"


def _read_json(path: Any) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def run_record(run_dir: RunDir | None) -> dict[str, Any]:
    """Facts about a run (or just this SOLO when ``run_dir`` is None). No paths."""
    out: dict[str, Any] = {
        "exported_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "exported_by_solo_version": solo.__version__,
    }
    if run_dir is None:
        return out
    prov = _read_json(run_dir.provenance_path)
    vet = _read_json(run_dir.root / _VET_STATE)
    out.update(
        {
            "run_id": run_dir.run_id,
            "run_started_utc": prov.get("created_at"),
            "run_solo_version": prov.get("solo_version"),
            "code_commit": prov.get("git_sha"),
            "code_had_local_changes": prov.get("git_dirty"),
            "settings_fingerprint": prov.get("config_hash"),
            "random_seed": prov.get("seed"),
            "python_version": prov.get("python_version"),
            "vetting_rules": vet.get("rules_tag") or None,
            "vetting_rules_version": vet.get("rules_version"),
            "vetting_updated_utc": vet.get("updated_at"),
        }
    )
    return out


_LABELS = {
    "run_id": "Run",
    "run_started_utc": "Run started (UTC)",
    "run_solo_version": "SOLO version used for the run",
    "code_commit": "Code version (git commit)",
    "code_had_local_changes": "Code had unsaved local changes",
    "settings_fingerprint": "Settings fingerprint",
    "random_seed": "Random seed",
    "python_version": "Python version",
    "vetting_rules": "Vetting rules",
    "vetting_rules_version": "Vetting rules version",
    "vetting_updated_utc": "Vetting last updated (UTC)",
    "exported_at_utc": "This file made (UTC)",
    "exported_by_solo_version": "Made by SOLO version",
}


def run_record_text(record: dict[str, Any], *, comment: str = "") -> str:
    """The record as plain lines; ``comment`` prefixes each line (e.g. '# ')."""
    lines = [f"{comment}SOLO run record (an aid to honesty, not proof)"]
    for key, label in _LABELS.items():
        if key in record and record[key] is not None:
            value = record[key]
            if isinstance(value, bool):
                value = "yes" if value else "no"
            lines.append(f"{comment}{label}: {value}")
    lines.append(f"{comment}Please credit SOLO (Maxwell Gergely) for any candidate found with it.")
    lines.append(f"{comment}How to cite: {citation(record.get('exported_by_solo_version'))}")
    return "\n".join(lines) + "\n"
