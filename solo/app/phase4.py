"""What the app shows from Phase 4: the planet models' ranking and the fake-planet tests."""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from solo.app.store import _FRAMES, RunStore, _read_frame, _stamp, clean

__all__ = ["injection_detail", "list_injections", "ml_for_run", "ml_row", "models_status"]

ML_FILE = "s4_ml.parquet"
ML_HEALTH_FILE = "ml_health.json"
NAME_OK = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
LEVELS = (
    ("recovered", "Found by the search"),
    ("survives_lc_vetting", "Found and kept by the light-curve checks"),
    ("lc_lead", "Found and passed every light-curve part of the strict lead rule"),
)
ML_COLUMNS = (
    "event_id",
    "tic_id",
    "sector",
    "t0",
    "duration_h",
    "measured_duration_h",
    "depth_ppm",
    "snr_emp",
    "m1_score",
    "m2_score",
    "m1_rank",
    "shortlist_pos",
    "ml_verdict",
    "ml_why",
    "ml_veto",
    "m2_disagrees",
    "m1_reasons",
    "p2_verdict",
    "p2_lead_grade",
    "known",
    "catalogue",
    "qlp_status",
)


def models_status(data_root: Path) -> dict[str, Any]:
    folder = Path(data_root) / "models" / "phase4"
    try:
        meta = json.loads((folder / "ml_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"installed": False, "folder": str(folder)}
    return {
        "installed": True,
        "folder": str(folder),
        "veto_mode": meta.get("veto_mode"),
    }


def ml_for_run(store: RunStore, run_id: str) -> dict[str, Any]:
    rd = store.run_dir(run_id)
    path = rd.root / ML_FILE
    out: dict[str, Any] = {"run_id": run_id, "scored": path.is_file()}
    if not path.is_file():
        return out
    try:
        out["health"] = json.loads((rd.root / ML_HEALTH_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out["health"] = {}
    frame = _read_frame(path)
    assert frame is not None
    cols = [c for c in ML_COLUMNS if c in frame.columns]
    frame = frame[cols]
    out["n_dips"] = len(frame)
    kept = frame[frame["ml_verdict"] == "KEEP"].sort_values("m1_rank")
    out["n_kept"] = len(kept)
    known = pd.Series(False, index=kept.index)
    if "known" in kept:
        known = kept["known"].fillna(False).astype(bool)
    if "p2_verdict" in kept:
        known = known | (kept["p2_verdict"] == "known")
    out["kept"] = clean(kept.head(200).to_dict("records"))
    out["new"] = clean(kept[~known].head(50).to_dict("records")) if len(kept) else []
    by = frame[frame["ml_verdict"] == "DROP"]["ml_veto"].fillna("").replace("", "both models low")
    out["dropped_by"] = {str(k): int(v) for k, v in by.value_counts().items()}
    return out


def ml_row(store: RunStore, run_id: str, event_id: str) -> dict[str, Any] | None:
    path = store.run_dir(run_id).root / ML_FILE
    if not path.is_file():
        return None
    try:
        frame = _read_frame(path)
    except Exception:
        return None
    if frame is None:
        return None
    match = frame[frame["event_id"] == event_id]
    if match.empty:
        return None
    return dict(clean(match.iloc[0].to_dict()))


def _injection_root(data_root: Path) -> Path:
    return Path(data_root) / "injections"


def list_injections(data_root: Path) -> list[dict[str, Any]]:
    root = _injection_root(data_root)
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not NAME_OK.match(path.name):
            continue
        state: dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            state = json.loads((path / "inject.json").read_text(encoding="utf-8"))
        results = path / "injections.parquet"
        n = None
        if results.is_file():
            try:
                import pyarrow.parquet as pq

                n = pq.ParquetFile(results).metadata.num_rows
            except Exception:
                n = None
        out.append(
            {
                "name": path.name,
                "finished": results.is_file(),
                "n_fakes": n,
                "rules_version": state.get("rules_version"),
                "created": state.get("created_at"),
                "planned": state.get("n_injections"),
                "sources": sorted((state.get("run_roots") or {}).keys()),
            }
        )
    return out


def _table(frame: pd.DataFrame, by: list[str]) -> list[dict[str, Any]]:
    from solo.inject.completeness import completeness_table

    if frame.empty:
        return []
    return clean(completeness_table(frame, by).to_dict("records"))


def injection_detail(data_root: Path, name: str) -> dict[str, Any]:
    if not NAME_OK.match(name):
        raise FileNotFoundError(name)
    path = _injection_root(data_root) / name / "injections.parquet"
    key = _stamp(path)
    if key is None:
        raise FileNotFoundError(name)
    # Tens of thousands of fake planets: work the tables out once per version of the file.
    return dict(_FRAMES.get(("injections", key), lambda: _injection_detail(path, name)))


def _injection_detail(path: Path, name: str) -> dict[str, Any]:
    from solo.inject.completeness import observed

    frame = observed(pd.read_parquet(path))
    frame = frame.assign(all="all")
    out: dict[str, Any] = {
        "name": name,
        "n_fakes": len(frame),
        "levels": [{"key": k, "label": label} for k, label in LEVELS],
        "overall": _table(frame, ["all"]),
    }

    def first_number(v: Any) -> float:
        m = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(v))
        return float(m.group(1)) if m else float("inf")

    for key, column in (
        ("by_size", "rp_rearth"),
        ("by_length", "t14_h"),
        ("by_brightness", "tmag_bin"),
        ("by_host", "host_kind"),
    ):
        rows = _table(frame, [column]) if column in frame.columns else []
        out[key] = sorted(rows, key=lambda r: first_number(r.get(column)))
    if {"rp_rearth", "t14_h"} <= set(frame.columns):
        out["grid"] = _table(frame, ["rp_rearth", "t14_h"])
    return out
