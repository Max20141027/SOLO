from __future__ import annotations

import logging
from typing import Any

import numpy as np
from wotan import flatten as wotan_flatten

from solo.config import SoloConfig
from solo.models import Interval
from solo.stages.s2_detrend.base import Detrender, ParamValue


def _get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _get_logger(__name__)


class BiweightDetrender:
    name: str = "biweight"

    def __init__(self, edge_cutoff_d: float, break_tolerance_d: float, cval: float) -> None:
        if edge_cutoff_d < 0:
            raise ValueError(f"edge_cutoff_d must be >= 0, got {edge_cutoff_d}")
        if cval <= 0:
            raise ValueError(f"cval must be positive, got {cval}")
        self.edge_cutoff_d = float(edge_cutoff_d)
        self.break_tolerance_d = float(break_tolerance_d) if break_tolerance_d > 0 else np.inf
        self.cval = float(cval)

    def params(self) -> dict[str, ParamValue]:
        return {
            "edge_cutoff_d": self.edge_cutoff_d,
            "break_tolerance_d": self.break_tolerance_d,
            "cval": self.cval,
        }

    def fit_trend(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray,
        usable: np.ndarray,
        *,
        window_d: float,
        segments: list[Interval],
    ) -> np.ndarray:
        time = np.asarray(time, dtype=np.float64)
        flux = np.asarray(flux, dtype=np.float64)
        usable = np.asarray(usable, dtype=bool)
        if not time.shape == flux.shape == usable.shape or time.ndim != 1:
            raise ValueError("time, flux and usable must be 1-D arrays of the same length")
        if window_d <= 0:
            raise ValueError(f"window_d must be positive, got {window_d}")
        n = time.size
        trend = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            return trend

        fit = usable & np.isfinite(time) & np.isfinite(flux)
        n_fit = int(fit.sum())
        if n_fit < 2:
            if isinstance(log, logging.Logger):
                log.warning("biweight: only %d fit cadences, trend undefined everywhere", n_fit)
            else:
                log.warning("biweight: too few fit cadences, trend undefined", n_fit=n_fit)
            return trend

        t_fit = time[fit]
        f_fit = flux[fit]
        _, trend_fit = wotan_flatten(
            t_fit,
            f_fit,
            method="biweight",
            window_length=float(window_d),
            edge_cutoff=self.edge_cutoff_d,
            break_tolerance=self.break_tolerance_d if np.isfinite(self.break_tolerance_d) else 0,
            cval=self.cval,
            return_trend=True,
        )
        trend_fit = np.asarray(trend_fit, dtype=np.float64)
        ok = np.isfinite(trend_fit)
        t_ok = t_fit[ok]
        y_ok = trend_fit[ok]
        if t_ok.size == 0:
            return trend

        t_data = time[np.isfinite(flux)]
        in_any_seg = np.zeros(n, dtype=bool)
        segs = segments or [
            Interval(start=float(time.min()), end=float(time.max()), kind="segment")
        ]
        for seg in segs:
            in_seg = (time >= seg.start) & (time <= seg.end)
            if not in_seg.any():
                continue
            sel = (t_ok >= seg.start) & (t_ok <= seg.end)
            ts = t_ok[sel]
            ys = y_ok[sel]
            if ts.size == 0:
                continue
            tt = time[in_seg]
            interp = np.interp(tt, ts, ys)
            if np.isfinite(self.break_tolerance_d) and t_data.size:
                j = np.searchsorted(t_data, tt, side="right")
                inside = (j >= 1) & (j < t_data.size)
                jj = j[inside]
                strictly_between = tt[inside] > t_data[jj - 1]
                long_gap = (t_data[jj] - t_data[jj - 1]) > self.break_tolerance_d
                gap_flags = np.zeros(tt.size, dtype=bool)
                gap_flags[inside] = strictly_between & long_gap
                interp[gap_flags] = np.nan
            trend[in_seg] = interp
            in_any_seg |= in_seg
        keep = fit & in_any_seg
        trend[keep] = trend_fit[keep[fit]]
        return trend


def get_detrender(cfg: SoloConfig, method: str | None = None) -> Detrender:
    name = method or cfg.detrend.method
    if name == "biweight":
        bw = cfg.detrend.biweight
        return BiweightDetrender(
            edge_cutoff_d=bw.edge_cutoff_d,
            break_tolerance_d=bw.break_tolerance_d,
            cval=bw.cval,
        )
    if name == "gp":
        from solo.stages.s2_detrend.gp import get_gp_detrender

        return get_gp_detrender(cfg)
    raise ValueError(f"unknown detrend method {name!r}; expected 'biweight' or 'gp'")
