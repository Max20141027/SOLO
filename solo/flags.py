from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from solo.config import SoloConfig
from solo.data.tables import KnownSources
from solo.logging import get_logger
from solo.models import EventRecord, PipelineFlags

log = get_logger(__name__)

__all__ = ["QLP_NOTE", "pipeline_flags"]

HOURS_PER_DAY = 24.0
QLP_NOTE = "QLP TCE catalogue unavailable: QLP-sourced TOI/CTOI match only"
_QLP = re.compile("qlp", re.IGNORECASE)
MAX_PHASE_FRACTION = 0.1


@dataclass(frozen=True)
class _Match:
    position: int
    dt_d: float


def _tolerance_d(event: EventRecord, cfg: SoloConfig) -> float:
    recovery = cfg.recovery
    return max(
        recovery.min_match_tolerance_d,
        recovery.match_tolerance_durations * event.duration_h / HOURS_PER_DAY,
    )


def _offsets(epochs: np.ndarray, periods: np.ndarray, t0: float) -> np.ndarray:
    has_period = np.isfinite(periods) & (periods > 0.0)
    safe_period = np.where(has_period, periods, 1.0)
    with np.errstate(invalid="ignore"):
        cycles = np.where(has_period, np.round((t0 - epochs) / safe_period), 0.0)
        return t0 - (epochs + cycles * safe_period)


def _matches(rows: pd.DataFrame, t0: float, tolerance: float) -> list[_Match]:
    if rows.empty:
        return []
    epochs = rows["epoch_btjd"].to_numpy(dtype="float64")
    periods = rows["period_d"].to_numpy(dtype="float64")
    offsets = _offsets(epochs, periods, t0)
    has_period = np.isfinite(periods) & (periods > 0.0)
    limits = np.where(has_period, np.minimum(tolerance, MAX_PHASE_FRACTION * periods), tolerance)
    with np.errstate(invalid="ignore"):
        inside = np.flatnonzero(np.abs(offsets) <= limits)
    ordered = sorted(inside.tolist(), key=lambda i: (abs(float(offsets[i])), i))
    return [_Match(position=i, dt_d=float(offsets[i])) for i in ordered]


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: Any) -> str:
    if value is None or (not isinstance(value, str) and bool(pd.isna(value))):
        return ""
    return str(value)


def _cutoff(cfg: SoloConfig) -> pd.Timestamp | None:
    raw = cfg.recovery.toi_alert_cutoff_utc
    if raw is None:
        return None
    stamp = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(stamp):
        raise ValueError(f"recovery.toi_alert_cutoff_utc is not a valid timestamp: {raw!r}")
    return stamp


def _alerted_by(alerted: str, cutoff: pd.Timestamp | None) -> bool:
    if cutoff is None:
        return True
    stamp = pd.to_datetime(alerted, utc=True, errors="coerce") if alerted else pd.NaT
    if pd.isna(stamp):
        return True
    return bool(stamp <= cutoff)


def _spoc_flags(rows: pd.DataFrame, t0: float, tolerance: float) -> dict[str, object]:
    found = _matches(rows, t0, tolerance)
    if not found:
        return {"spoc_tce": False}
    best = found[0]
    row = rows.iloc[best.position]
    planet = _finite_or_none(row["planet_number"])
    return {
        "spoc_tce": True,
        "spoc_tce_planet": None if planet is None else int(planet),
        "spoc_tce_dt_d": best.dt_d,
        "spoc_tce_period_d": _finite_or_none(row["period_d"]),
    }


def _toi_flags(
    known: KnownSources,
    rows: pd.DataFrame,
    t0: float,
    tolerance: float,
    cutoff: pd.Timestamp | None,
) -> dict[str, object]:
    if known.toi.empty:
        return {"toi_at_time": None}
    found = _matches(rows, t0, tolerance)
    if not found:
        return {"toi_at_time": False}
    in_time = [m for m in found if _alerted_by(_text(rows.iloc[m.position]["alerted_utc"]), cutoff)]
    chosen = (
        in_time[0]
        if in_time
        else min(found, key=lambda m: (_text(rows.iloc[m.position]["alerted_utc"]), abs(m.dt_d)))
    )
    row = rows.iloc[chosen.position]
    return {
        "toi_at_time": bool(in_time),
        "toi_id": _finite_or_none(row["toi"]),
        "toi_disposition": _text(row["tfopwg_disposition"]),
        "toi_alerted_utc": _text(row["alerted_utc"]),
    }


def _mentions_qlp(row: pd.Series, columns: Sequence[str]) -> bool:
    return any(_QLP.search(_text(row[name])) for name in columns if name in row.index)


def _qlp_flag(known: KnownSources, tic_id: int, t0: float, tolerance: float) -> bool | None:
    if known.toi.empty and known.ctoi.empty:
        return None
    for rows, columns in (
        (known.toi_for(tic_id), ("source", "detection")),
        (known.ctoi_for(tic_id), ("source",)),
    ):
        for match in _matches(rows, t0, tolerance):
            if _mentions_qlp(rows.iloc[match.position], columns):
                return True
    return False


def pipeline_flags(
    events: Sequence[EventRecord], known: KnownSources, cfg: SoloConfig
) -> list[PipelineFlags]:
    cutoff = _cutoff(cfg)
    flags: list[PipelineFlags] = []
    for event in events:
        tolerance = _tolerance_d(event, cfg)
        tic_id = int(event.tic_id)
        fields: dict[str, object] = {}
        fields.update(_spoc_flags(known.tces_for(tic_id), event.t0, tolerance))
        fields.update(_toi_flags(known, known.toi_for(tic_id), event.t0, tolerance, cutoff))
        fields["qlp_public"] = _qlp_flag(known, tic_id, event.t0, tolerance)
        fields["qlp_note"] = QLP_NOTE
        flags.append(
            PipelineFlags.model_validate(
                {
                    "event_id": event.event_id,
                    "tic_id": tic_id,
                    "sector": int(event.sector),
                    **fields,
                }
            )
        )
    log.info(
        "flags.done",
        n_events=len(flags),
        n_spoc_tce=sum(f.spoc_tce for f in flags),
        n_toi_at_time=sum(1 for f in flags if f.toi_at_time),
        n_qlp_public=sum(1 for f in flags if f.qlp_public),
    )
    return flags
