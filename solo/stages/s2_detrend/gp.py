from __future__ import annotations

import logging
from typing import Any

import numpy as np
from astropy.timeseries import LombScargle
from celerite2 import GaussianProcess, terms
from scipy.optimize import minimize

from solo.config import SoloConfig
from solo.models import Interval
from solo.stages.s2_detrend.base import Detrender, ParamValue

PPM = 1e-6

MAD_TO_SIGMA: float = 1.4826

_MIN_FIT_POINTS = 2
_MIN_PERIODOGRAM_POINTS = 4

_NLL_PENALTY = 1.0e25

RHO_FLOOR_FACTOR: float = np.pi * np.sqrt(2.0)


def _get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _get_logger(__name__)


def _segments_mask(time: np.ndarray, segments: list[Interval]) -> np.ndarray:
    if not segments:
        return np.ones(time.shape, dtype=bool)
    mask = np.zeros(time.shape, dtype=bool)
    for seg in segments:
        mask |= (time >= seg.start) & (time <= seg.end)
    return mask


def _bin_for_optimization(
    t: np.ndarray, y: np.ndarray, yerr: np.ndarray, width_d: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if width_d <= 0.0 or t.size == 0:
        return t, y, yerr
    idx = np.floor((t - t[0]) / width_d).astype(np.int64)
    n_bins = int(idx[-1]) + 1
    if n_bins >= t.size:
        return t, y, yerr
    counts = np.bincount(idx, minlength=n_bins)
    sum_t = np.bincount(idx, weights=t, minlength=n_bins)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    sum_e2 = np.bincount(idx, weights=yerr * yerr, minlength=n_bins)
    keep = counts > 0
    n = counts[keep].astype(np.float64)
    t_b = sum_t[keep] / n
    y_b = sum_y[keep] / n
    e_b = np.sqrt(sum_e2[keep]) / n
    return t_b, y_b, e_b


def _initial_period_d(t: np.ndarray, y: np.ndarray, period_lo: float, period_hi: float) -> float:
    fallback = float(np.sqrt(max(period_lo, 1e-12) * max(period_hi, period_lo * (1 + 1e-9))))
    if t.size < _MIN_PERIODOGRAM_POINTS or not period_hi > period_lo:
        return fallback
    try:
        freq_lo = 1.0 / period_hi
        freq_hi = 1.0 / period_lo
        frequency, power = LombScargle(t, y).autopower(
            minimum_frequency=freq_lo, maximum_frequency=freq_hi
        )
    except Exception as exc:
        log.warning("gp: Lomb-Scargle initial-period search failed, using fallback", error=str(exc))
        return fallback
    if frequency.size == 0 or not np.any(np.isfinite(power)):
        return fallback
    best = int(np.nanargmax(power))
    period = float(1.0 / frequency[best])
    return period if np.isfinite(period) and period > 0 else fallback


def _rotation_q0_floor(period_lo: float, window_d: float) -> float:
    if period_lo <= 0.0:
        return 0.0
    ratio = 4.0 * np.pi * window_d / period_lo
    q2_min = 0.5 * np.sqrt(1.0 + ratio * ratio)
    return max(0.0, q2_min - 0.5)


class GPDetrender:
    name: str = "gp"

    def __init__(self, cfg: SoloConfig) -> None:
        self.cfg = cfg.detrend.gp
        self._last: dict[str, ParamValue] = {
            "max_iter": self.cfg.max_iter,
            "optimizer": self.cfg.optimizer,
            "jitter_ppm_init": self.cfg.jitter_ppm_init,
        }

    def params(self) -> dict[str, ParamValue]:
        return dict(self._last)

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
        flux_err = np.asarray(flux_err, dtype=np.float64)
        usable = np.asarray(usable, dtype=bool)
        if not time.shape == flux.shape == flux_err.shape == usable.shape or time.ndim != 1:
            raise ValueError(
                "time, flux, flux_err and usable must be 1-D arrays of the same length"
            )
        if window_d <= 0:
            raise ValueError(f"window_d must be positive, got {window_d}")

        n = time.size
        trend = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            self._last = {**self._last, "n_fit": 0}
            return trend

        fit = (
            usable & np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0)
        )
        n_fit = int(fit.sum())
        if n_fit < _MIN_FIT_POINTS:
            log.warning(f"gp: only {n_fit} fit cadences, trend undefined everywhere")
            self._last = {**self._last, "n_fit": n_fit, "fallback": True}
            return trend

        t_fit = time[fit]
        y_fit = flux[fit]
        e_fit = flux_err[fit]
        mean_val = float(np.median(y_fit))
        baseline = max(float(t_fit[-1] - t_fit[0]), 1e-6)

        gp_cfg = self.cfg
        amp_lo, amp_hi = gp_cfg.amplitude_bounds_ppm[0] * PPM, gp_cfg.amplitude_bounds_ppm[1] * PPM
        q_lo, q_hi = gp_cfg.q_bounds
        f_lo, f_hi = gp_cfg.f_bounds
        period_lo = max(gp_cfg.rotation_period_min_d, window_d)
        period_hi = max(
            period_lo * (1.0 + 1e-6), gp_cfg.rotation_period_max_frac_baseline * baseline
        )
        rho_lo = window_d * RHO_FLOOR_FACTOR
        rho_hi = max(rho_lo * (1.0 + 1e-6), gp_cfg.timescale_max_frac_baseline * baseline)
        q0_lo = max(q_lo, _rotation_q0_floor(period_lo, window_d))

        resid = y_fit - mean_val
        sigma_est = MAD_TO_SIGMA * float(np.median(np.abs(resid - np.median(resid))))
        if not np.isfinite(sigma_est) or sigma_est <= 0:
            sigma_est = amp_lo
        sigma_est = float(np.clip(sigma_est, amp_lo, amp_hi))

        ls_lo = gp_cfg.rotation_period_min_d
        ls_hi = max(ls_lo * (1.0 + 1e-6), gp_cfg.rotation_period_max_frac_baseline * baseline)
        period_init = _initial_period_d(t_fit, resid, ls_lo, ls_hi)
        period_init = float(np.clip(period_init, period_lo, period_hi))

        rho_init = float(np.clip(window_d, rho_lo, rho_hi))
        q0_init = float(np.clip(gp_cfg.q0_init, q0_lo, q_hi))
        dq_init = float(np.clip(gp_cfg.dq_init, q_lo, q_hi))
        f_init = float(np.clip(gp_cfg.f_init, f_lo, f_hi))
        jitter_init = float(np.clip(gp_cfg.jitter_ppm_init * PPM, amp_lo, amp_hi))

        bounds = [
            (np.log(amp_lo), np.log(amp_hi)),
            (np.log(period_lo), np.log(period_hi)),
            (np.log(q0_lo), np.log(q_hi)),
            (np.log(q_lo), np.log(q_hi)),
            (np.log(f_lo), np.log(f_hi)),
            (np.log(amp_lo), np.log(amp_hi)),
            (np.log(rho_lo), np.log(rho_hi)),
            (np.log(amp_lo), np.log(amp_hi)),
        ]
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        x0 = np.clip(
            np.log(
                [
                    sigma_est,
                    period_init,
                    q0_init,
                    dq_init,
                    f_init,
                    sigma_est,
                    rho_init,
                    jitter_init,
                ]
            ),
            lo,
            hi,
        )

        if gp_cfg.fit_bin_s > 0:
            t_opt, y_opt, e_opt = _bin_for_optimization(
                t_fit, y_fit, e_fit, gp_cfg.fit_bin_s / 86400.0
            )
        else:
            t_opt, y_opt, e_opt = t_fit, y_fit, e_fit

        def _kernel(params: np.ndarray) -> terms.Term:
            sigma_rot, period, q0, dq, f, sigma_sho, rho, _jitter = np.exp(params)
            return terms.RotationTerm(
                sigma=sigma_rot, period=period, Q0=q0, dQ=dq, f=f
            ) + terms.SHOTerm(sigma=sigma_sho, rho=rho, Q=1.0 / np.sqrt(2.0))

        def _neg_log_likelihood(params: np.ndarray) -> float:
            jitter = float(np.exp(params[7]))
            try:
                gp = GaussianProcess(_kernel(params), mean=mean_val)
                gp.compute(t_opt, diag=e_opt * e_opt + jitter * jitter, quiet=True)
                ll = float(gp.log_likelihood(y_opt))
            except Exception:
                return _NLL_PENALTY
            return -ll if np.isfinite(ll) else _NLL_PENALTY

        result = None
        try:
            result = minimize(
                _neg_log_likelihood,
                x0,
                method=gp_cfg.optimizer,
                bounds=bounds,
                options={"maxiter": gp_cfg.max_iter},
            )
        except Exception as exc:
            log.warning(f"gp: optimizer raised {exc!r}, falling back to initial hyper-parameters")

        if result is not None and bool(result.success) and np.isfinite(result.fun):
            best = np.asarray(result.x, dtype=np.float64)
            optimizer_success = True
        else:
            if result is not None:
                log.warning(
                    f"gp: optimizer did not converge ({result.message}), "
                    "falling back to initial hyper-parameters"
                )
            best = x0
            optimizer_success = False

        sigma_rot, period, q0, dq, f, sigma_sho, rho, jitter = (float(v) for v in np.exp(best))

        kernel = terms.RotationTerm(
            sigma=sigma_rot, period=period, Q0=q0, dQ=dq, f=f
        ) + terms.SHOTerm(sigma=sigma_sho, rho=rho, Q=1.0 / np.sqrt(2.0))
        gp = GaussianProcess(kernel, mean=mean_val)
        try:
            gp.compute(t_fit, diag=e_fit * e_fit + jitter * jitter, quiet=True)
        except Exception as exc:
            log.warning(f"gp: final gp.compute failed ({exc!r}), returning NaN trend")
            self._last = {
                **self._last,
                "n_fit": n_fit,
                "fallback": True,
                "optimizer_success": optimizer_success,
            }
            return trend

        in_seg = _segments_mask(time, segments)
        t_pred = time[in_seg]
        if t_pred.size:
            try:
                mu = gp.predict(y_fit, t=t_pred, return_var=False)
                trend[in_seg] = np.asarray(mu, dtype=np.float64)
            except Exception as exc:
                log.warning(f"gp: gp.predict failed ({exc!r}), returning NaN trend")

        self._last = {
            "max_iter": gp_cfg.max_iter,
            "optimizer": gp_cfg.optimizer,
            "n_fit": n_fit,
            "optimizer_success": optimizer_success,
            "mean": mean_val,
            "sigma_rot_ppm": sigma_rot / PPM,
            "period_d": period,
            "q0": q0,
            "dq": dq,
            "f": f,
            "sigma_sho_ppm": sigma_sho / PPM,
            "rho_d": rho,
            "jitter_ppm": jitter / PPM,
            "window_d_floor": window_d,
        }
        return trend


def get_gp_detrender(cfg: SoloConfig) -> Detrender:
    return GPDetrender(cfg)
