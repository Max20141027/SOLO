from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import batman
import numpy as np
from astropy.io import fits

from solo.stages.s4_vetting.ensemble import (
    BIN_H,
    HOURS_PER_DAY,
    MIN_BIN_FILL,
    Ensemble,
    StarFile,
    _bin_star,
    _median_cadence,
    _read_file,
)

__all__ = [
    "PLACEHOLDER_PERIOD_D",
    "REARTH_PER_RSUN",
    "InjectedFile",
    "TransitShape",
    "inject_file",
    "patch_ensemble",
    "scaled_axis",
    "transit_model",
]

REARTH_PER_RSUN = 6371.0 / 695700.0
PLACEHOLDER_PERIOD_D = 1000.0
WINDOW_FACTOR = 0.75


@dataclass(frozen=True)
class TransitShape:
    t0: float
    k: float
    b: float
    t14_h: float
    u1: float
    u2: float
    period_d: float = PLACEHOLDER_PERIOD_D


@dataclass(frozen=True)
class InjectedFile:
    path: Path
    depth_max: float
    n_in_transit: int
    n_in_transit_good: int
    crowdsap: float


def scaled_axis(k: float, b: float, t14_d: float, period_d: float) -> float | None:
    if not (k > 0.0 and b >= 0.0 and t14_d > 0.0 and period_d > 2.0 * t14_d):
        return None
    if b >= 1.0 + k:
        return None
    x = math.sin(math.pi * t14_d / period_d)
    return math.sqrt(((1.0 + k) ** 2 - b * b) / (x * x) + b * b)


def transit_model(time: np.ndarray, shape: TransitShape) -> np.ndarray:
    t = np.asarray(time, dtype=np.float64)
    out = np.ones(t.shape, dtype=np.float64)
    t14_d = shape.t14_h / HOURS_PER_DAY
    a = scaled_axis(shape.k, shape.b, t14_d, shape.period_d)
    if a is None:
        return out
    near = np.isfinite(t) & (np.abs(t - shape.t0) <= WINDOW_FACTOR * t14_d)
    if not near.any():
        return out
    params = batman.TransitParams()
    params.t0 = shape.t0
    params.per = shape.period_d
    params.rp = shape.k
    params.a = a
    params.inc = math.degrees(math.acos(min(1.0, shape.b / a)))
    params.ecc = 0.0
    params.w = 90.0
    params.u = [shape.u1, shape.u2]
    params.limb_dark = "quadratic"
    out[near] = batman.TransitModel(params, t[near]).light_curve(params)
    return out


def _header_number(header: fits.Header, key: str, default: float) -> float:
    value = header.get(key)
    if isinstance(value, int | float) and math.isfinite(float(value)) and float(value) > 0.0:
        return float(value)
    return default


def inject_file(source: Path, target: Path, shape: TransitShape, bitmask: int) -> InjectedFile:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with fits.open(source, memmap=False) as hdul:
        hdu = hdul[1]
        data = hdu.data
        time = np.asarray(data["TIME"], dtype=np.float64)
        model = transit_model(time, shape)
        crowd = _header_number(hdu.header, "CROWDSAP", 1.0)
        loss = 1.0 - model
        pdc = np.asarray(data["PDCSAP_FLUX"], dtype=np.float64)
        data["PDCSAP_FLUX"][:] = pdc * model
        if "SAP_FLUX" in data.names:
            sap = np.asarray(data["SAP_FLUX"], dtype=np.float64)
            level = float(np.nanmedian(sap)) if np.isfinite(sap).any() else 0.0
            data["SAP_FLUX"][:] = sap - loss * crowd * level
        quality = np.asarray(data["QUALITY"]).astype(np.int64)
        hdul.writeto(target, overwrite=True)
    inside = loss > 0.0
    good = inside & np.isfinite(pdc) & ((quality & bitmask) == 0)
    return InjectedFile(
        path=target,
        depth_max=float(loss.max()) if loss.size else 0.0,
        n_in_transit=int(inside.sum()),
        n_in_transit_good=int(good.sum()),
        crowdsap=crowd,
    )


def patch_ensemble(ensemble: Ensemble, tic_id: int, path: Path) -> Ensemble:
    own = ensemble.index_of(tic_id)
    if own is None:
        return ensemble
    read = _read_file(StarFile(int(tic_id), 0, 0, Path(path)), ensemble.quality_bitmask)
    if read is None:
        return ensemble
    bin_d = float(ensemble.bin_d)
    origin = float(ensemble.time[0]) - 0.5 * bin_d
    need = max(1.0, MIN_BIN_FILL * (BIN_H / HOURS_PER_DAY) / _median_cadence([read]))
    sap_row, pdc_row, bkg_row, _ = _bin_star(read, origin, bin_d, ensemble.time.size, need)
    sap, pdc, bkg = ensemble.sap.copy(), ensemble.pdc.copy(), ensemble.bkg.copy()
    sap[own], pdc[own], bkg[own] = sap_row, pdc_row, bkg_row
    return replace(ensemble, sap=sap, pdc=pdc, bkg=bkg)
