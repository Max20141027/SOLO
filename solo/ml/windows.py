from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

__all__ = ["GLOBAL_HALF_D", "LOCAL_HALF_DUR", "N_GLOBAL", "N_LOCAL", "bin_view", "star_windows"]

N_LOCAL, LOCAL_HALF_DUR = 201, 2.5
N_GLOBAL, GLOBAL_HALF_D = 401, 1.5
OUT_OF_DIP_DUR = 1.0
HOURS_PER_DAY = 24.0
WINDOW_RUN_ID = "inject"


def bin_view(t, f, t0, dur_d, depth, half_d, nb):
    edges = np.linspace(t0 - half_d, t0 + half_d, nb + 1)
    sel = (t >= edges[0]) & (t < edges[-1])
    ts, fs = t[sel], f[sel]
    out = np.zeros(nb, dtype=np.float64)
    mask = np.zeros(nb, dtype=bool)
    if ts.size == 0:
        return out, mask
    far = np.abs(ts - t0) > OUT_OF_DIP_DUR * dur_d
    base = float(np.median(fs[far])) if far.any() else float(np.median(fs))
    idx = np.clip(np.searchsorted(edges, ts, side="right") - 1, 0, nb - 1)
    order = np.argsort(idx, kind="stable")
    idx, fs_o = idx[order], fs[order]
    starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    ends = np.r_[starts[1:], idx.size]
    for a, b in zip(starts, ends, strict=True):
        out[idx[a]] = np.median(fs_o[a:b])
        mask[idx[a]] = True
    out[mask] = (out[mask] - base) / depth
    return out, mask


def star_windows(
    fits_path: Path, rows: Sequence[Mapping[str, Any]], cfg: Any
) -> list[dict[str, Any]]:
    from solo.sector import analyze_star
    from solo.stages.s4_vetting.context import detrend_for_event

    products = analyze_star(Path(fits_path), cfg, run_id=WINDOW_RUN_ID, level1=False)
    if not products.detrends:
        raise ValueError("no detrended light curve")
    t = np.asarray(products.lc.time, dtype=np.float64)
    out = []
    for r in rows:
        band = (float(r["scale_band_lo_h"]), float(r["scale_band_hi_h"]))
        det = detrend_for_event(
            SimpleNamespace(event_id=r["event_id"], scale_band_h=band), products.detrends
        )
        f = np.asarray(det.flux_flat, dtype=np.float64)
        ok = np.asarray(det.usable, dtype=bool) & np.isfinite(f) & np.isfinite(t)
        dur_d = float(r["duration_h"]) / HOURS_PER_DAY
        depth = float(r["depth_ppm"]) * 1e-6
        if not (np.isfinite(depth) and depth > 0 and np.isfinite(dur_d) and dur_d > 0):
            raise ValueError("dip depth or length is not usable")
        lv, lm = bin_view(
            t[ok], f[ok], float(r["t0"]), dur_d, depth, LOCAL_HALF_DUR * dur_d, N_LOCAL
        )
        gv, gm = bin_view(t[ok], f[ok], float(r["t0"]), dur_d, depth, GLOBAL_HALF_D, N_GLOBAL)
        out.append(
            {
                "event_id": r["event_id"],
                "local": np.clip(lv, -60000, 60000).astype(np.float16),
                "local_mask": lm,
                "global": np.clip(gv, -60000, 60000).astype(np.float16),
                "global_mask": gm,
            }
        )
    return out
