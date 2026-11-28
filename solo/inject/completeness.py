from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "LEVELS",
    "TEFF_BINS_K",
    "completeness_table",
    "observed",
    "wilson_interval",
]

Z_95 = 1.959963984540054
LEVELS = (
    ("recovered", "found by the search"),
    ("survives_lc_vetting", "found and not thrown out by the light-curve checks"),
    ("lc_lead", "found and passing every light-curve part of the strict lead rule"),
)
TEFF_BINS_K: tuple[float, ...] = (2500.0, 3900.0, 5300.0, 6000.0, 7500.0, 12000.0)
MIN_COVERAGE = 0.5


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return (low, high)


def observed(frame: pd.DataFrame, min_coverage: float = MIN_COVERAGE) -> pd.DataFrame:
    usable = frame["error"].fillna("") == "" if "error" in frame.columns else True
    return frame[usable & (frame["coverage"].fillna(0.0) >= min_coverage)]


def _flags(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame[column].fillna(False).astype(bool)


def completeness_table(frame: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    usable = frame[frame["error"].fillna("") == ""] if "error" in frame.columns else frame
    for key, part in usable.groupby(list(by), sort=True, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(by, values, strict=True))
        n = len(part)
        row["n"] = n
        for column, _ in LEVELS:
            k = int(_flags(part, column).sum())
            low, high = wilson_interval(k, n)
            row[f"k_{column}"] = k
            row[f"c_{column}"] = k / n if n else np.nan
            row[f"lo_{column}"] = low
            row[f"hi_{column}"] = high
        rows.append(row)
    return pd.DataFrame(rows)
