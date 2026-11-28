from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ["DURATIONS_H", "measure_dip", "trapezoid"]

HOURS_PER_DAY = 24.0
BIN_D = 10.0 / 1440.0
DURATIONS_H = np.geomspace(0.5, 30.0, 24)
INGRESS_FRACS = (0.1, 0.5)
MIN_WINDOW_D = 0.5
WINDOW_DURATIONS = 2.5
KEEP_SHARE = 0.9
MIN_POINTS = 20


def trapezoid(t: np.ndarray, t0: float, dur_d: float, ingress_frac: float) -> np.ndarray:
    x = np.abs(t - t0)
    half = 0.5 * dur_d
    ramp = ingress_frac * dur_d
    return np.clip((half - x) / ramp, 0.0, 1.0)


def _binned(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor((t - t[0]) / BIN_D).astype(np.int64)
    _, inv, counts = np.unique(idx, return_inverse=True, return_counts=True)
    return np.bincount(inv, t) / counts, np.bincount(inv, y) / counts


def _gain(x: np.ndarray, y: np.ndarray, model: np.ndarray) -> tuple[float, float]:
    base = np.column_stack((np.ones_like(x), x, x * x))
    c0, *_ = np.linalg.lstsq(base, y, rcond=None)
    r0 = y - base @ c0
    full = np.column_stack((base, -model))
    c1, *_ = np.linalg.lstsq(full, y, rcond=None)
    r1 = y - full @ c1
    return float(r0 @ r0 - r1 @ r1), float(c1[3])


def measure_dip(lc: Mapping[str, Any], t0: float, duration_h: float) -> dict[str, float]:
    out = {
        "measured_duration_h": float("nan"),
        "measured_depth_ppm": float("nan"),
        "measured_t0": float("nan"),
        "measured_ingress_frac": float("nan"),
    }
    t = np.asarray(lc["t"], dtype=np.float64)
    y = np.asarray(lc["pdc"], dtype=np.float64)
    good = np.isfinite(t) & np.isfinite(y) & (np.asarray(lc["q"]) == 0)
    far = np.abs(t - t0) < 8.0
    good &= far
    if good.sum() < MIN_POINTS or not (np.isfinite(t0) and duration_h > 0):
        return out
    level = float(np.median(y[good]))
    if not level > 0:
        return out
    tb, yb = _binned(t[good], y[good] / level - 1.0)
    d = np.diff(yb)
    noise = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
    if not noise > 0:
        return out
    start_d = float(duration_h) / HOURS_PER_DAY
    rows = []
    for dur_h in DURATIONS_H:
        dur_d = float(dur_h) / HOURS_PER_DAY
        half_w = max(WINDOW_DURATIONS * dur_d, MIN_WINDOW_D)
        reach = 0.5 * max(start_d, 0.5 * dur_d)
        for centre in t0 + np.linspace(-reach, reach, 7):
            sel = np.abs(tb - centre) <= half_w
            if sel.sum() < MIN_POINTS or (np.abs(tb[sel] - centre) < 0.5 * dur_d).sum() < 3:
                continue
            x = tb[sel] - centre
            for frac in INGRESS_FRACS:
                model = trapezoid(tb[sel], centre, dur_d, frac)
                gain, depth = _gain(x, yb[sel], model)
                if depth > 0:
                    rows.append((gain / noise**2, float(dur_h), depth, float(centre), frac))
    if not rows:
        return out
    best = max(r[0] for r in rows)
    pick = min((r for r in rows if r[0] >= KEEP_SHARE * best), key=lambda r: r[1])
    out.update(
        measured_duration_h=pick[1],
        measured_depth_ppm=pick[2] * 1e6,
        measured_t0=pick[3],
        measured_ingress_frac=pick[4],
    )
    return out
