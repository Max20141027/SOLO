from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

__all__ = ["EVENT_COLS", "FeatureMatrix", "design_matrix", "event_feature_rows"]

EVENT_COLS = [
    "event_id",
    "tic_id",
    "sector",
    "t0",
    "duration_h",
    "depth_ppm",
    "depth_err_ppm",
    "snr_white",
    "snr_emp",
    "dlogl",
    "template_family",
    "ingress_frac",
    "coverage_frac",
    "partial",
    "gap_adjacent",
    "nearest_gap_h",
    "nearest_dump_h",
    "rank_in_star",
    "scale_band_lo_h",
    "scale_band_hi_h",
    "detrend_iteration",
    "injection_id",
]
STATUS_JOIN = "=="
FAMILY_FEATURES = {"family_box": "box", "family_comet": "comet"}


def _num(x: Any) -> float | None:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, int | float):
        return float(x)
    return None


def event_feature_rows(root: Path) -> pd.DataFrame:
    root = Path(root)
    ev = pq.read_table(root / "s4_events.parquet").to_pylist()
    rows: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for e in ev:
        r = {c: e.get(c) for c in EVENT_COLS}
        for k, v in json.loads(e.get("level1_shape") or "{}").items():
            r["l1__" + k] = _num(v)
        if e["event_id"] not in rows:
            order.append(e["event_id"])
        rows[e["event_id"]] = r
    vt = pq.read_table(
        root / "s4_vetting.parquet", columns=["event_id", "test", "status", "metrics", "rules_tag"]
    )
    for batch in vt.to_batches(max_chunksize=50000):
        for x in batch.to_pylist():
            r = rows.get(x["event_id"])
            if r is None:
                continue
            test = x["test"]
            r["status__" + test] = x["status"]
            r["rules_tag"] = x["rules_tag"]
            for k, v in json.loads(x["metrics"] or "{}").items():
                fv = _num(v)
                if fv is not None:
                    r[f"m__{test}__{k}"] = fv
    verdicts = root / "s4_verdicts.parquet"
    if verdicts.is_file():
        for x in pq.read_table(
            verdicts, columns=["event_id", "verdict", "stopped_at", "n_fail", "n_uncertain"]
        ).to_pylist():
            r = rows.get(x["event_id"])
            if r is not None:
                r.update(
                    {
                        "p2_verdict": x["verdict"],
                        "p2_stopped_at": x["stopped_at"],
                        "p2_n_fail": x["n_fail"],
                        "p2_n_uncertain": x["n_uncertain"],
                    }
                )
    return pd.DataFrame([rows[k] for k in order])


@dataclass(frozen=True)
class FeatureMatrix:
    x: np.ndarray
    numeric: np.ndarray
    missing_columns: tuple[str, ...]
    bad_values: np.ndarray

    def coverage(self) -> np.ndarray:
        if not self.numeric.any():
            return np.ones(self.x.shape[0])
        return (~np.isnan(self.x[:, self.numeric])).mean(axis=1)


def _as_float(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(
        series.map(lambda v: float(v) if isinstance(v, bool) else v), errors="coerce"
    )
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def design_matrix(frame: pd.DataFrame, names: Sequence[str]) -> FeatureMatrix:
    n = len(frame)
    x = np.full((n, len(names)), np.nan, dtype=np.float64)
    numeric = np.zeros(len(names), dtype=bool)
    missing: list[str] = []
    bad = np.zeros(n, dtype=np.int64)
    for j, name in enumerate(names):
        if name in FAMILY_FEATURES:
            if "template_family" not in frame.columns:
                missing.append("template_family")
                continue
            x[:, j] = (frame["template_family"] == FAMILY_FEATURES[name]).to_numpy(dtype=np.float64)
            continue
        if STATUS_JOIN in name:
            base, value = name.split(STATUS_JOIN, 1)
            if base not in frame.columns:
                missing.append(base)
                x[:, j] = 0.0
                continue
            x[:, j] = (frame[base] == value).to_numpy(dtype=np.float64)
            continue
        numeric[j] = True
        if name not in frame.columns:
            missing.append(name)
            continue
        col = _as_float(frame[name])
        bad += np.isinf(col)
        x[:, j] = col
    return FeatureMatrix(
        x=x, numeric=numeric, missing_columns=tuple(sorted(set(missing))), bad_values=bad
    )
