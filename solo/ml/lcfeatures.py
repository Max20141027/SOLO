from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

__all__ = ["LC_FEATURES", "STRAY_BITS", "dip_lc_features", "file_lc_features", "read_lc"]

HOURS_PER_DAY = 24.0
NEAR_D = 1.0
MIN_IN = 3
MIN_NEAR = 10
RATIO_CLIP = 5.0
STRAY_BITS = 2048 | 4096 | 8192 | 32768
LC_FEATURES = (
    "lc__sap_pdc_ratio",
    "lc__raw_over_sap",
    "lc__bkg_rise_frac",
    "lc__pointing_mpx",
    "lc__pointing_z",
    "lc__stray_frac",
    "lc__flagged_frac",
)


def read_lc(path: Path) -> dict[str, Any]:
    with fits.open(path, memmap=False) as hdul:
        d = hdul[1].data
        h = hdul[1].header
        cols = {
            "t": np.asarray(d["TIME"], dtype=np.float64),
            "sap": np.asarray(d["SAP_FLUX"], dtype=np.float64),
            "pdc": np.asarray(d["PDCSAP_FLUX"], dtype=np.float64),
            "bkg": np.asarray(d["SAP_BKG"], dtype=np.float64),
            "pc1": np.asarray(d["POS_CORR1"], dtype=np.float64),
            "pc2": np.asarray(d["POS_CORR2"], dtype=np.float64),
            "q": np.asarray(d["QUALITY"], dtype=np.int64),
        }
        crowd = h.get("CROWDSAP")
    cols["crowd"] = (
        float(crowd) if isinstance(crowd, int | float) and np.isfinite(crowd) and crowd > 0 else 1.0
    )
    return cols


def _depth(x: np.ndarray, inn: np.ndarray, near: np.ndarray) -> float:
    a, b = x[inn], x[near]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < MIN_IN or b.size < MIN_NEAR:
        return float("nan")
    return float(np.median(b) - np.median(a))


def _ratio(num: float, den: float) -> float:
    if not (np.isfinite(num) and np.isfinite(den)) or den <= 0:
        return float("nan")
    return float(np.clip(num / den, -RATIO_CLIP, RATIO_CLIP))


def dip_lc_features(lc: Mapping[str, Any], t0: float, duration_h: float) -> dict[str, float]:
    out = dict.fromkeys(LC_FEATURES, float("nan"))
    t = lc["t"]
    dur = float(duration_h) / HOURS_PER_DAY
    if not (np.isfinite(t0) and np.isfinite(dur) and dur > 0):
        return out
    dt = np.abs(t - t0)
    span = np.isfinite(t) & (dt < 0.5 * dur)
    good = lc["q"] == 0
    inn = span & good
    near = np.isfinite(t) & good & (dt > dur) & (dt < dur + NEAR_D)
    n_span = int(span.sum())
    if n_span:
        out["lc__stray_frac"] = float(np.mean((lc["q"][span] & STRAY_BITS) > 0))
        out["lc__flagged_frac"] = float(np.mean(lc["q"][span] != 0))
    sap_level = np.nanmedian(lc["sap"][near]) if near.any() else float("nan")
    pdc_level = np.nanmedian(lc["pdc"][near]) if near.any() else float("nan")
    d_sap = _depth(lc["sap"], inn, near)
    d_pdc = _depth(lc["pdc"], inn, near)
    d_raw = _depth(lc["sap"] + lc["bkg"], inn, near)
    d_bkg = _depth(lc["bkg"], inn, near)
    if np.isfinite(sap_level) and sap_level > 0 and np.isfinite(pdc_level) and pdc_level > 0:
        frac_sap = d_sap / sap_level
        frac_pdc = d_pdc / pdc_level
        out["lc__sap_pdc_ratio"] = _ratio(frac_sap, frac_pdc * lc["crowd"])
        out["lc__raw_over_sap"] = _ratio(d_raw, d_sap)
        if np.isfinite(d_bkg):
            out["lc__bkg_rise_frac"] = float(-d_bkg / sap_level)
    p_ok = np.isfinite(lc["pc1"]) & np.isfinite(lc["pc2"])
    pin, pnear = inn & p_ok, near & p_ok
    if pin.sum() >= MIN_IN and pnear.sum() >= MIN_NEAR:
        shift = np.hypot(
            np.median(lc["pc1"][pin]) - np.median(lc["pc1"][pnear]),
            np.median(lc["pc2"][pin]) - np.median(lc["pc2"][pnear]),
        )
        out["lc__pointing_mpx"] = float(shift * 1000.0)
        allp = good & p_ok
        if allp.sum() > 50:
            scat = np.hypot(
                1.4826 * np.median(np.abs(lc["pc1"][allp] - np.median(lc["pc1"][allp]))),
                1.4826 * np.median(np.abs(lc["pc2"][allp] - np.median(lc["pc2"][allp]))),
            )
            if scat > 0:
                out["lc__pointing_z"] = float(min(shift / scat, 1e3))
    return out


def file_lc_features(path: Path, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    lc = read_lc(Path(path))
    return [
        {"event_id": r["event_id"], **dip_lc_features(lc, float(r["t0"]), float(r["duration_h"]))}
        for r in rows
    ]
