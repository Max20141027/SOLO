from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import math
import os
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter, sleep
from time import time as wall_time
from typing import Any

import batman
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.special import ndtr, ndtri

from solo.config import SoloConfig
from solo.data.bulk import new_session, tables_dir
from solo.data.guard import DownloadBlocked, resolve_guard
from solo.io.atomic import atomic_write_text
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

try:
    from batman import _quadratic_ld as _batman_quadratic_ld
except ImportError:
    _batman_quadratic_ld = None

__all__ = ["attach_level2", "level2_evidence", "limb_darkening"]

log = get_logger(__name__)

HOURS_PER_DAY = 24.0
SECONDS_PER_DAY = 86400.0
MAD_TO_SIGMA = 1.4826
G_CGS = 6.6743e-8
RHO_SUN_CGS = 1.4097
R_SUN_CM = 6.957e10

CLARET_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
CLARET_ADQL = (
    'SELECT "logg","Teff","aLSM","bLSM" FROM "J/A+A/600/A30/table25" WHERE "Z"=0 AND "xi"=2'
)
CLARET_STEM = "claret2017_tess_ld"
CLARET_TIMEOUT_S = (10.0, 60.0)
CLARET_EXPECTED_BYTES = 2_000_000
CLARET_RETRY_AFTER_S = 3600.0
CLARET_LOCK_WAIT_S = CLARET_TIMEOUT_S[0] + CLARET_TIMEOUT_S[1] + 20.0
CLARET_LOCK_POLL_S = 0.05
LOCK_CONTENDED_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK})
DEFAULT_LD = (0.4, 0.25)
DEFAULT_LOGG = 4.5
APPROX_LD_TABLE = np.array(
    [
        [3500.0, 0.311, 0.345],
        [4000.0, 0.409, 0.253],
        [4500.0, 0.513, 0.151],
        [5000.0, 0.434, 0.201],
        [5500.0, 0.346, 0.254],
        [6000.0, 0.271, 0.293],
        [6500.0, 0.218, 0.311],
        [7000.0, 0.181, 0.322],
        [8000.0, 0.139, 0.327],
        [9000.0, 0.170, 0.257],
        [10000.0, 0.149, 0.249],
        [12000.0, 0.124, 0.237],
        [15000.0, 0.098, 0.212],
        [20000.0, 0.081, 0.195],
    ]
)

PERIOD_MAX_D = 2000.0
T0_HALF_DURATIONS = 0.5
DEPTH_RANGE_FACTOR = 5.0
DEPTH_MAX_FLOOR = 1e-4
K_MAX_FACTOR = 2.0
FWHM_MIN_DURATIONS = 0.1
FWHM_MAX_DURATIONS = 2.5
GAUSS_FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
LEVEL_SIGMAS = 8.0
LEVEL_FLOOR_SIGMAS = 0.5
RHO_FALLBACK_CGS = RHO_SUN_CGS
RHO_FALLBACK_SIGMA_CGS = 1.0
RADIUS_ONLY_MASS_RANGE = (0.1, 1.5)
RADIUS_ONLY_MASS_REL_ERR = 0.5
RHO_BRANCH_FALLBACK = 0
RHO_BRANCH_CATALOGUE = 1
RHO_BRANCH_MASS_RADIUS = 2
RHO_BRANCH_LOGG_RADIUS = 3
RHO_BRANCH_RADIUS_ONLY = 4
LEVEL2_BUDGET_S = 120.0
LEVEL2_MAX_CALLS = 1_000_000
RHO_MIN_FRAC = 0.05
RHO_SIGMA_SPAN = 5.0
COMET_SUPPORT_MARGIN = 1.5
MIN_IN_TRANSIT_POINTS = 3
MIN_OOT_POINTS = 10
QUANTILES = (0.16, 0.5, 0.84)
U_EPS = 1e-12

MODEL_NAMES = ("transit", "v", "gauss", "flat")


class _EvidenceError(RuntimeError):
    def __init__(self, message: str, n_points: int = 0) -> None:
        super().__init__(message)
        self.n_points = n_points


def _claret_paths(cfg: SoloConfig) -> tuple[Path, Path, Path]:
    base = tables_dir(cfg)
    return base / f"{CLARET_STEM}.csv", base / f"{CLARET_STEM}.json", base / f"{CLARET_STEM}.failed"


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _try_lock(fd: int) -> bool:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in LOCK_CONTENDED_ERRNOS:
            return False
        raise
    return True


def _unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _single_flight(path: Path, wait_s: float) -> Iterator[bool]:
    with _THREAD_LOCKS_GUARD:
        thread_lock = _THREAD_LOCKS.setdefault(str(path), threading.Lock())
    deadline = monotonic() + wait_s
    holds_thread_lock = thread_lock.acquire(timeout=max(wait_s, 0.0))
    fd: int | None = None
    locked = False
    try:
        if holds_thread_lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_RDWR | os.O_CREAT)
            except OSError:
                fd = None
            while fd is not None:
                try:
                    locked = _try_lock(fd)
                except OSError:
                    break
                if locked or monotonic() >= deadline:
                    break
                sleep(CLARET_LOCK_POLL_S)
        yield locked
    finally:
        if fd is not None:
            if locked:
                _unlock(fd)
            os.close(fd)
        if holds_thread_lock:
            thread_lock.release()


def _normalize_claret(text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    missing = {"logg", "Teff", "aLSM", "bLSM"} - set(frame.columns)
    if missing:
        raise ValueError(f"limb-darkening table lacks columns {sorted(missing)}")
    table = pd.DataFrame(
        {
            "logg": frame["logg"].astype("float64"),
            "teff_k": frame["Teff"].astype("float64"),
            "u1": frame["aLSM"].astype("float64"),
            "u2": frame["bLSM"].astype("float64"),
        }
    )
    table = table.replace([np.inf, -np.inf], np.nan).dropna()
    if len(table) < 4:
        raise ValueError("limb-darkening table has too few usable rows")
    return table.sort_values(["teff_k", "logg"]).reset_index(drop=True)


def _read_claret_cache(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        table = pd.read_csv(path)
        if {"logg", "teff_k", "u1", "u2"} - set(table.columns) or len(table) < 4:
            return None
        return table
    except (OSError, ValueError):
        return None


def _recent_failure(failed_path: Path) -> bool:
    if not failed_path.is_file():
        return False
    try:
        age_s = wall_time() - failed_path.stat().st_mtime
    except OSError:
        return False
    return age_s < CLARET_RETRY_AFTER_S


def _claret_table(cfg: SoloConfig, session: requests.Session | None) -> pd.DataFrame | None:
    csv_path, meta_path, failed_path = _claret_paths(cfg)
    cached = _read_claret_cache(csv_path)
    if cached is not None:
        return cached
    if _recent_failure(failed_path):
        return None
    with _single_flight(csv_path.with_suffix(".lock"), CLARET_LOCK_WAIT_S):
        cached = _read_claret_cache(csv_path)
        if cached is not None:
            return cached
        if _recent_failure(failed_path):
            return None
        return _fetch_claret(cfg, session, csv_path, meta_path, failed_path)


def _fetch_claret(
    cfg: SoloConfig,
    session: requests.Session | None,
    csv_path: Path,
    meta_path: Path,
    failed_path: Path,
) -> pd.DataFrame | None:
    guard = resolve_guard(cfg)
    try:
        guard.allow(CLARET_EXPECTED_BYTES, what="Claret limb-darkening table")
    except DownloadBlocked as exc:
        log.warning("limb-darkening table download blocked", error=str(exc)[:200])
        return None
    http = session or new_session()
    try:
        response = http.post(
            CLARET_TAP_URL,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": CLARET_ADQL},
            timeout=CLARET_TIMEOUT_S,
        )
        response.raise_for_status()
        guard.record(len(response.text.encode("utf-8")))
        table = _normalize_claret(response.text)
    except (requests.RequestException, ValueError) as exc:
        log.warning("limb-darkening table unavailable", error=str(exc)[:200])
        marker = {"failed_at": datetime.now(UTC).isoformat(), "error": str(exc)[:200]}
        with contextlib.suppress(OSError):
            atomic_write_text(failed_path, json.dumps(marker))
        return None
    text = table.to_csv(index=False, lineterminator="\n")
    try:
        atomic_write_text(csv_path, text)
        meta = {
            "fetched_at": datetime.now(UTC).isoformat(),
            "url": CLARET_TAP_URL,
            "query": CLARET_ADQL,
            "n_rows": len(table),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        atomic_write_text(meta_path, json.dumps(meta, indent=2))
        failed_path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("could not cache the limb-darkening table", error=str(exc)[:200])
    return table


def _interpolate_ld(table: pd.DataFrame, teff_k: float, logg: float) -> tuple[float, float]:
    points = np.column_stack([table["teff_k"].to_numpy() / 1000.0, table["logg"].to_numpy()])
    values = table[["u1", "u2"]].to_numpy()
    query = np.array([[teff_k / 1000.0, logg]])
    out = LinearNDInterpolator(points, values)(query)[0]
    if not np.all(np.isfinite(out)):
        out = NearestNDInterpolator(points, values)(query)[0]
    return float(out[0]), float(out[1])


def _approx_ld(teff_k: float) -> tuple[float, float]:
    return (
        float(np.interp(teff_k, APPROX_LD_TABLE[:, 0], APPROX_LD_TABLE[:, 1])),
        float(np.interp(teff_k, APPROX_LD_TABLE[:, 0], APPROX_LD_TABLE[:, 2])),
    )


def _pos(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) and x > 0.0 else None


def limb_darkening(
    teff_k: float | None,
    logg: float | None,
    cfg: SoloConfig,
    *,
    session: requests.Session | None = None,
) -> tuple[float, float, str]:
    teff = _pos(teff_k)
    if teff is None:
        return DEFAULT_LD[0], DEFAULT_LD[1], "default"
    gravity = float(logg) if logg is not None and math.isfinite(logg) else DEFAULT_LOGG
    table = _claret_table(cfg, session)
    if table is not None:
        try:
            u1, u2 = _interpolate_ld(table, teff, gravity)
            if math.isfinite(u1) and math.isfinite(u2):
                return u1, u2, "claret2017"
        except (ValueError, RuntimeError) as exc:
            log.warning("limb-darkening interpolation failed", error=str(exc)[:200])
    u1, u2 = _approx_ld(teff)
    return u1, u2, "approx"


def radius_only_mass(radius_rsun: float) -> float:
    return min(max(float(radius_rsun), RADIUS_ONLY_MASS_RANGE[0]), RADIUS_ONLY_MASS_RANGE[1])


def _rho_prior_branch(target: TargetRecord, cfg: SoloConfig) -> tuple[float, float, int]:
    floor = cfg.evidence.rho_floor_frac
    rho = _pos(target.rho_star_cgs)
    radius = _pos(target.radius_rsun)
    mass = _pos(target.mass_msun)
    rel_r = (_pos(target.radius_err_rsun) or 0.0) / radius if radius is not None else 0.0
    if rho is not None:
        branch = RHO_BRANCH_CATALOGUE
        mu = rho
        sigma = _pos(target.rho_star_err_cgs) or 0.0
    elif mass is not None and radius is not None:
        branch = RHO_BRANCH_MASS_RADIUS
        mu = RHO_SUN_CGS * mass / radius**3
        rel_m = (_pos(target.mass_err_msun) or 0.0) / mass
        sigma = mu * math.hypot(rel_m, 3.0 * rel_r)
    elif target.logg is not None and math.isfinite(target.logg) and radius is not None:
        branch = RHO_BRANCH_LOGG_RADIUS
        gravity = 10.0**target.logg
        mu = 3.0 * gravity / (4.0 * math.pi * G_CGS * radius * R_SUN_CM)
        rel_g = math.log(10.0) * (_pos(target.logg_err) or 0.0)
        sigma = mu * math.hypot(rel_g, rel_r)
    elif radius is not None:
        branch = RHO_BRANCH_RADIUS_ONLY
        mu = RHO_SUN_CGS * radius_only_mass(radius) / radius**3
        sigma = mu * math.hypot(RADIUS_ONLY_MASS_REL_ERR, 3.0 * rel_r)
    else:
        sigma = max(RHO_FALLBACK_SIGMA_CGS, floor * RHO_FALLBACK_CGS)
        return RHO_FALLBACK_CGS, sigma, RHO_BRANCH_FALLBACK
    return mu, max(sigma, floor * mu), branch


def _rho_prior(target: TargetRecord, cfg: SoloConfig) -> tuple[float, float]:
    mu, sigma, _ = _rho_prior_branch(target, cfg)
    return mu, sigma


def _comet_support_d(event: EventRecord, cfg: SoloConfig) -> float | None:
    if event.template_family != "comet" or not 0.0 < event.ingress_frac <= 0.5:
        return None
    duration_d = event.duration_h / HOURS_PER_DAY
    d_in = duration_d * event.ingress_frac
    tau = duration_d * (1.0 - event.ingress_frac)
    return max(d_in, cfg.search.comet_extent_taus * tau)


def _dip_support_d(event: EventRecord, cfg: SoloConfig) -> float:
    support = _comet_support_d(event, cfg)
    return 0.5 * event.duration_h / HOURS_PER_DAY if support is None else support


def _support_halfwidth_d(event: EventRecord, cfg: SoloConfig) -> float:
    duration_d = event.duration_h / HOURS_PER_DAY
    half = cfg.evidence.window_durations * duration_d
    support = _comet_support_d(event, cfg)
    if support is not None:
        half = max(half, COMET_SUPPORT_MARGIN * support)
    return half


def _robust_sigma(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


@dataclass(frozen=True)
class _Window:
    t: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    n_window: int
    bin_factor: int
    cadence_d: float
    err_scale: float
    level_center: float
    level_halfwidth: float
    sigma_loc: float


def _bin_arrays(
    t: np.ndarray, y: np.ndarray, sigma: np.ndarray, factor: int, cadence_d: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.floor((t - t[0]) / (factor * cadence_d)).astype(np.int64)
    _, inverse, counts = np.unique(idx, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n_bins = counts.size
    tb = np.bincount(inverse, weights=t, minlength=n_bins) / counts
    yb = np.bincount(inverse, weights=y, minlength=n_bins) / counts
    sb = np.sqrt(np.bincount(inverse, weights=sigma**2, minlength=n_bins)) / counts
    return tb, yb, sb


def _prepare_window(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    event: EventRecord,
    cfg: SoloConfig,
) -> _Window:
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    if t.shape != y.shape or t.ndim != 1:
        raise _EvidenceError("time and flux must be matching one-dimensional arrays")
    ok = np.isfinite(t) & np.isfinite(y)
    err: np.ndarray | None = None
    if flux_err is not None:
        err = np.asarray(flux_err, dtype=np.float64)
        if err.shape != t.shape:
            raise _EvidenceError("flux_err must match time")
        ok &= np.isfinite(err) & (err > 0.0)
    half = _support_halfwidth_d(event, cfg)
    ok &= np.abs(t - event.t0) <= half
    t, y = t[ok], y[ok]
    if err is not None:
        err = err[ok]
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        if err is not None:
            err = err[order]
    n_window = int(t.size)
    if n_window < cfg.shapes.min_points:
        raise _EvidenceError("too few points in the evidence window", n_window)
    duration_d = event.duration_h / HOURS_PER_DAY
    dt = np.abs(t - event.t0)
    if int(np.count_nonzero(dt <= 0.5 * duration_d)) < MIN_IN_TRANSIT_POINTS:
        raise _EvidenceError("no data inside the event", n_window)
    oot = dt > max(duration_d, _dip_support_d(event, cfg))
    if int(np.count_nonzero(oot)) < MIN_OOT_POINTS:
        oot = np.ones(n_window, dtype=bool)
    level_center = float(np.median(y[oot]))
    sigma_loc = _robust_sigma(y[oot])
    if not (math.isfinite(sigma_loc) and sigma_loc > 0.0):
        raise _EvidenceError("degenerate local scatter", n_window)
    if err is not None:
        scale = max(1.0, sigma_loc / float(np.median(err)))
        sigma = err * scale
    else:
        scale = 1.0
        sigma = np.full(n_window, sigma_loc)
    cadence_d = float(np.median(np.diff(t))) if n_window > 1 else 0.0
    factor = 1
    if n_window > cfg.evidence.max_points:
        factor = math.ceil(n_window / cfg.evidence.max_points)
        t, y, sigma = _bin_arrays(t, y, sigma, factor, cadence_d)
    sigma_med = float(np.median(sigma))
    halfwidth = max(LEVEL_SIGMAS * sigma_med / math.sqrt(t.size), LEVEL_FLOOR_SIGMAS * sigma_med)
    return _Window(
        t=t,
        y=y,
        sigma=sigma,
        n_window=n_window,
        bin_factor=factor,
        cadence_d=cadence_d,
        err_scale=float(scale),
        level_center=level_center,
        level_halfwidth=float(halfwidth),
        sigma_loc=float(sigma_loc),
    )


def _period_min_d(time: np.ndarray, event: EventRecord) -> float:
    finite = time[np.isfinite(time)]
    duration_d = event.duration_h / HOURS_PER_DAY
    if finite.size == 0:
        return 2.0 * duration_d
    span = max(event.t0 - float(finite.min()), float(finite.max()) - event.t0)
    return min(max(span + 0.5 * duration_d, 2.0 * duration_d), 0.5 * PERIOD_MAX_D)


@dataclass(frozen=True)
class _Priors:
    t0_center: float
    t0_halfwidth: float
    depth_max: float
    k_max: float
    fwhm_lo: float
    fwhm_hi: float
    level_center: float
    level_halfwidth: float
    lnp_lo: float
    lnp_hi: float
    rho_mu: float
    rho_sigma: float
    rho_branch: int
    rho_lo: float
    rho_hi: float
    u1: float
    u2: float
    ld_sigma: float


def _build_priors(
    window: _Window,
    event: EventRecord,
    target: TargetRecord,
    cfg: SoloConfig,
    time: np.ndarray,
    ld: tuple[float, float],
) -> _Priors:
    duration_d = event.duration_h / HOURS_PER_DAY
    depth_ref = max(abs(event.depth_ppm) * 1e-6, DEPTH_MAX_FLOOR / DEPTH_RANGE_FACTOR)
    depth_max = min(DEPTH_RANGE_FACTOR * depth_ref, 1.0)
    fwhm_lo = max(FWHM_MIN_DURATIONS * duration_d, window.cadence_d)
    fwhm_hi = max(FWHM_MAX_DURATIONS * duration_d, 2.0 * fwhm_lo)
    mu, sigma, rho_branch = _rho_prior_branch(target, cfg)
    rho_lo = RHO_MIN_FRAC * mu
    rho_hi = mu + RHO_SIGMA_SPAN * sigma
    p_lo = _period_min_d(time, event)
    return _Priors(
        t0_center=float(event.t0),
        t0_halfwidth=T0_HALF_DURATIONS * duration_d,
        depth_max=depth_max,
        k_max=min(1.0, K_MAX_FACTOR * math.sqrt(depth_max)),
        fwhm_lo=fwhm_lo,
        fwhm_hi=fwhm_hi,
        level_center=window.level_center,
        level_halfwidth=window.level_halfwidth,
        lnp_lo=math.log(p_lo),
        lnp_hi=math.log(PERIOD_MAX_D),
        rho_mu=mu,
        rho_sigma=sigma,
        rho_branch=rho_branch,
        rho_lo=rho_lo,
        rho_hi=rho_hi,
        u1=ld[0],
        u2=ld[1],
        ld_sigma=cfg.evidence.ld_prior_sigma,
    )


def _uniform(u: float, lo: float, hi: float) -> float:
    return lo + (hi - lo) * u


def _gauss_ppf(u: float, mu: float, sigma: float) -> float:
    return mu + sigma * float(ndtri(min(max(u, U_EPS), 1.0 - U_EPS)))


def _make_loglike(
    window: _Window,
) -> Any:
    y = window.y
    inv_sigma = 1.0 / window.sigma
    norm = -float(np.sum(np.log(window.sigma))) - 0.5 * y.size * math.log(2.0 * math.pi)

    def loglike(model: np.ndarray | float) -> float:
        r = (y - model) * inv_sigma
        return norm - 0.5 * float(np.dot(r, r))

    return loglike


def _flat_model(window: _Window, pr: _Priors) -> tuple[Any, Any, int]:
    loglike = _make_loglike(window)

    def prior_transform(u: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _uniform(
                    u[0], pr.level_center - pr.level_halfwidth, pr.level_center + pr.level_halfwidth
                )
            ]
        )

    def logl(x: np.ndarray) -> float:
        return loglike(x[0])

    return logl, prior_transform, 1


def _dip_model(window: _Window, pr: _Priors, kind: str) -> tuple[Any, Any, int]:
    loglike = _make_loglike(window)
    t = window.t
    ln_lo, ln_hi = math.log(pr.fwhm_lo), math.log(pr.fwhm_hi)

    def prior_transform(u: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _uniform(u[0], pr.t0_center - pr.t0_halfwidth, pr.t0_center + pr.t0_halfwidth),
                pr.depth_max * u[1],
                math.exp(_uniform(u[2], ln_lo, ln_hi)),
                _uniform(
                    u[3], pr.level_center - pr.level_halfwidth, pr.level_center + pr.level_halfwidth
                ),
            ]
        )

    def logl(x: np.ndarray) -> float:
        t0, depth, fwhm, level = x
        dt = t - t0
        if kind == "v":
            profile = np.clip(1.0 - np.abs(dt) / fwhm, 0.0, 1.0)
        else:
            sig = fwhm / GAUSS_FWHM_TO_SIGMA
            profile = np.exp(-0.5 * (dt / sig) ** 2)
        return loglike(level * (1.0 - depth * profile))

    return logl, prior_transform, 4


def _semi_major_axis(rho: Any, period: Any) -> Any:
    return np.cbrt(G_CGS * rho * (period * SECONDS_PER_DAY) ** 2 / (3.0 * math.pi))


def _duration_days(k: Any, b: Any, rho: Any, period: Any) -> Any:
    a = _semi_major_axis(rho, period)
    sini = np.sqrt(np.clip(1.0 - (b / a) ** 2, 1e-12, None))
    arg = np.sqrt(np.clip((1.0 + k) ** 2 - b**2, 0.0, None)) / (a * sini)
    return period / math.pi * np.arcsin(np.clip(arg, 0.0, 1.0))


def _transit_flux(
    t: np.ndarray,
    t0: float,
    k: float,
    b: float,
    a: float,
    period: float,
    u1: float,
    u2: float,
    *,
    use_core: bool = True,
) -> np.ndarray:
    flux = np.ones(t.size)
    reach = 1.0 + k
    if b >= reach or a <= reach:
        return flux
    cos_i = b / a
    arg = math.sqrt(reach**2 - b**2) / (a * math.sqrt(1.0 - cos_i**2))
    half_d = period / (2.0 * math.pi) * math.asin(min(arg, 1.0))
    margin = 1.02 * half_d + 1e-9
    lo = int(np.searchsorted(t, t0 - margin, side="left"))
    hi = int(np.searchsorted(t, t0 + margin, side="right"))
    if hi <= lo:
        return flux
    seg = t[lo:hi]
    if use_core and _batman_quadratic_ld is not None:
        phase = (2.0 * math.pi / period) * (seg - t0)
        cos_phase = np.cos(phase)
        z = a * np.sqrt(np.sin(phase) ** 2 + (cos_i * cos_phase) ** 2)
        z[cos_phase <= 0.0] = np.inf
        flux[lo:hi] = _batman_quadratic_ld._quadratic_ld(z, k, u1, u2, 1)
        return flux
    params = batman.TransitParams()
    params.t0 = t0
    params.per = period
    params.rp = k
    params.a = a
    params.inc = math.degrees(math.acos(cos_i))
    params.ecc = 0.0
    params.w = 90.0
    params.u = [u1, u2]
    params.limb_dark = "quadratic"
    flux[lo:hi] = batman.TransitModel(params, seg).light_curve(params)
    return flux


def _transit_model(window: _Window, pr: _Priors) -> tuple[Any, Any, int]:
    loglike = _make_loglike(window)
    t = window.t
    rho_cdf_lo = float(ndtr((pr.rho_lo - pr.rho_mu) / pr.rho_sigma))
    rho_cdf_hi = float(ndtr((pr.rho_hi - pr.rho_mu) / pr.rho_sigma))

    def prior_transform(u: np.ndarray) -> np.ndarray:
        k = pr.k_max * u[1]
        rho_u = rho_cdf_lo + u[3] * (rho_cdf_hi - rho_cdf_lo)
        return np.array(
            [
                _uniform(u[0], pr.t0_center - pr.t0_halfwidth, pr.t0_center + pr.t0_halfwidth),
                k,
                (1.0 + k) * u[2],
                _gauss_ppf(rho_u, pr.rho_mu, pr.rho_sigma),
                _uniform(u[4], pr.lnp_lo, pr.lnp_hi),
                _gauss_ppf(u[5], pr.u1, pr.ld_sigma),
                _gauss_ppf(u[6], pr.u2, pr.ld_sigma),
                _uniform(
                    u[7], pr.level_center - pr.level_halfwidth, pr.level_center + pr.level_halfwidth
                ),
            ]
        )

    def logl(x: np.ndarray) -> float:
        t0, k, b, rho, ln_p, u1, u2, level = x
        period = math.exp(ln_p)
        a = float(_semi_major_axis(rho, period))
        return loglike(level * _transit_flux(t, t0, max(k, 1e-8), b, a, period, u1, u2))

    return logl, prior_transform, 8


class _BudgetExceeded(_EvidenceError):
    pass


@dataclass
class _Budget:
    deadline: float
    max_calls: int
    calls: int = 0

    def wrap(self, logl: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], float]:
        def guarded(x: np.ndarray) -> float:
            self.calls += 1
            if self.calls > self.max_calls or perf_counter() > self.deadline:
                raise _BudgetExceeded("level-2 evidence budget exceeded")
            return logl(x)

        return guarded


def _run_nested(
    logl: Any,
    prior_transform: Any,
    ndim: int,
    nlive: int,
    dlogz: float,
    seed: np.random.SeedSequence,
) -> Any:
    import dynesty

    sampler = dynesty.NestedSampler(
        logl,
        prior_transform,
        ndim,
        nlive=max(nlive, 2 * ndim + 1),
        sample="rwalk",
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(dlogz=dlogz, print_progress=False)
    return sampler.results


def _weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]
) -> list[float]:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = np.cumsum(w)
    cdf = (cdf - 0.5 * w) / cdf[-1]
    return [float(np.interp(q, cdf, v)) for q in qs]


def _posterior_summary(results: Any) -> dict[str, float]:
    logwt = np.asarray(results.logwt, dtype=np.float64)
    weights = np.exp(logwt - logwt.max())
    weights /= weights.sum()
    samples = np.asarray(results.samples, dtype=np.float64)
    k, b, rho, ln_p = samples[:, 1], samples[:, 2], samples[:, 3], samples[:, 4]
    period = np.exp(ln_p)
    duration_h = HOURS_PER_DAY * _duration_days(k, b, rho, period)
    k_lo, k_med, k_hi = _weighted_quantiles(k, weights, QUANTILES)
    return {
        "k_median": k_med,
        "k_lo": k_lo,
        "k_hi": k_hi,
        "b_median": _weighted_quantiles(b, weights, (0.5,))[0],
        "duration_h_median": _weighted_quantiles(duration_h, weights, (0.5,))[0],
        "period_d_median": _weighted_quantiles(period, weights, (0.5,))[0],
    }


def _model_seeds(seed: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(int(seed)).spawn(len(MODEL_NAMES))


def _level2_core(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    event: EventRecord,
    target: TargetRecord,
    cfg: SoloConfig,
    *,
    seed: int,
    nlive: int,
    dlogz: float,
    ld: tuple[float, float],
    ld_is_approx: bool,
    budget_s: float = LEVEL2_BUDGET_S,
    max_calls: int = LEVEL2_MAX_CALLS,
) -> dict[str, float]:
    n_points = 0
    started = perf_counter()
    budget = _Budget(deadline=started + budget_s, max_calls=max_calls)
    logz: dict[str, float] = {}
    try:
        t_all = np.asarray(time, dtype=np.float64)
        window = _prepare_window(t_all, flux, flux_err, event, cfg)
        n_points = int(window.t.size)
        pr = _build_priors(window, event, target, cfg, t_all, ld)
        builders = {
            "transit": lambda: _transit_model(window, pr),
            "v": lambda: _dip_model(window, pr, "v"),
            "gauss": lambda: _dip_model(window, pr, "gauss"),
            "flat": lambda: _flat_model(window, pr),
        }
        seeds = _model_seeds(seed)
        errs: list[float] = []
        summary: dict[str, float] = {}
        for name, ss in zip(MODEL_NAMES, seeds, strict=True):
            logl, prior_transform, ndim = builders[name]()
            results = _run_nested(budget.wrap(logl), prior_transform, ndim, nlive, dlogz, ss)
            logz[name] = float(results.logz[-1])
            errs.append(float(results.logzerr[-1]))
            if name == "transit":
                summary = _posterior_summary(results)
        logz_err = float(np.nanmax(errs)) if errs else float("nan")
        values = [*logz.values(), logz_err, *summary.values()]
        if not all(math.isfinite(v) for v in values):
            raise _EvidenceError("non-finite evidence", n_points)
        log.debug(
            "level-2 evidence",
            event_id=event.event_id,
            n_points=n_points,
            nlive=nlive,
            n_calls=budget.calls,
            elapsed_s=round(perf_counter() - started, 2),
        )
    except _BudgetExceeded:
        elapsed = perf_counter() - started
        log.warning(
            "level-2 evidence budget exceeded",
            event_id=event.event_id,
            n_calls=budget.calls,
            elapsed_s=round(elapsed, 1),
            models_completed=len(logz),
        )
        partial = {f"logz_{name}": value for name, value in logz.items()}
        return {
            "failed": 1.0,
            "budget_exceeded": 1.0,
            "n_points": float(n_points),
            "n_calls": float(budget.calls),
            "elapsed_s": float(elapsed),
            "models_completed": float(len(logz)),
            **partial,
        }
    except _EvidenceError as exc:
        log.debug("level-2 evidence skipped", event_id=event.event_id, reason=str(exc))
        return {"failed": 1.0, "n_points": float(exc.n_points or n_points)}
    except Exception as exc:
        log.warning(
            "level-2 evidence failed",
            event_id=event.event_id,
            error=repr(exc)[:200],
            exc_info=True,
        )
        return {"failed": 1.0, "n_points": float(n_points)}
    out: dict[str, float] = {
        "logz_transit": logz["transit"],
        "logz_v": logz["v"],
        "logz_gauss": logz["gauss"],
        "logz_flat": logz["flat"],
        "logz_err": logz_err,
        "lnbf_transit_flat": logz["transit"] - logz["flat"],
        "lnbf_transit_v": logz["transit"] - logz["v"],
        "lnbf_transit_gauss": logz["transit"] - logz["gauss"],
    }
    out.update(summary)
    out.update(
        {
            "u1": float(ld[0]),
            "u2": float(ld[1]),
            "ld_is_approx": 1.0 if ld_is_approx else 0.0,
            "n_points": float(n_points),
            "n_calls": float(budget.calls),
            "n_window_points": float(window.n_window),
            "bin_factor": float(window.bin_factor),
            "nlive": float(nlive),
            "dlogz": float(dlogz),
            "sigma_ppm": float(window.sigma_loc * 1e6),
            "err_scale": window.err_scale,
            "rho_prior_cgs": pr.rho_mu,
            "rho_prior_sigma_cgs": pr.rho_sigma,
            "rho_prior_branch": float(pr.rho_branch),
            "prior_t0_halfwidth_d": pr.t0_halfwidth,
            "prior_depth_max_ppm": pr.depth_max * 1e6,
            "prior_k_max": pr.k_max,
            "prior_fwhm_min_h": pr.fwhm_lo * HOURS_PER_DAY,
            "prior_fwhm_max_h": pr.fwhm_hi * HOURS_PER_DAY,
            "prior_period_min_d": math.exp(pr.lnp_lo),
            "prior_period_max_d": math.exp(pr.lnp_hi),
            "prior_level_center": pr.level_center,
            "prior_level_halfwidth_ppm": pr.level_halfwidth * 1e6,
            "prior_ld_sigma": pr.ld_sigma,
        }
    )
    return out


def level2_evidence(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None,
    event: EventRecord,
    target: TargetRecord,
    cfg: SoloConfig,
    *,
    seed: int,
    nlive: int | None = None,
    dlogz: float | None = None,
    ld: tuple[float, float] | None = None,
    budget_s: float | None = None,
    max_calls: int | None = None,
) -> dict[str, float]:
    if ld is None:
        u1, u2, source = limb_darkening(target.teff_k, target.logg, cfg)
        pair, approx = (u1, u2), source != "claret2017"
    else:
        pair, approx = (float(ld[0]), float(ld[1])), False
    return _level2_core(
        time,
        flux,
        flux_err,
        event,
        target,
        cfg,
        seed=seed,
        nlive=int(nlive if nlive is not None else cfg.evidence.nlive),
        dlogz=float(dlogz if dlogz is not None else cfg.evidence.dlogz),
        ld=pair,
        ld_is_approx=approx,
        budget_s=float(budget_s if budget_s is not None else LEVEL2_BUDGET_S),
        max_calls=int(max_calls if max_calls is not None else LEVEL2_MAX_CALLS),
    )


def select_detrend(event: EventRecord, detrends: list[DetrendRecord]) -> DetrendRecord:
    if not detrends:
        raise ValueError("no detrend records supplied")
    for det in detrends:
        if det.scale_band_h == event.scale_band_h:
            return det
    return detrends[-1]


def _event_seed(seed: int, event_id: str) -> int:
    ss = np.random.SeedSequence([int(seed), zlib.crc32(event_id.encode("utf-8"))])
    return int(ss.generate_state(1)[0])


def attach_level2(
    events: list[EventRecord],
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    target: TargetRecord,
    cfg: SoloConfig,
    *,
    seed: int,
    budget_s: float | None = None,
    max_calls: int | None = None,
) -> list[EventRecord]:
    if not events:
        return []
    for det in detrends:
        if det.flux_flat.shape != lc.time.shape or det.usable.shape != lc.time.shape:
            raise ValueError("detrend record arrays must match the light-curve cadence grid")
    u1, u2, source = limb_darkening(target.teff_k, target.logg, cfg)
    approx = source != "claret2017"
    nlive, dlogz = cfg.evidence.nlive, cfg.evidence.dlogz
    budget = float(budget_s if budget_s is not None else LEVEL2_BUDGET_S)
    cap = int(max_calls if max_calls is not None else LEVEL2_MAX_CALLS)
    out: list[EventRecord] = []
    for ev in events:
        det = select_detrend(ev, detrends)
        mask = det.usable & np.isfinite(det.flux_flat) & np.isfinite(det.trend) & (det.trend > 0)
        if not bool(mask.any()):
            out.append(ev.model_copy(update={"level2_evidence": {"failed": 1.0}}))
            continue
        err = lc.flux_err[mask] / det.trend[mask]
        evidence = _level2_core(
            lc.time[mask],
            det.flux_flat[mask],
            err,
            ev,
            target,
            cfg,
            seed=_event_seed(seed, ev.event_id),
            nlive=nlive,
            dlogz=dlogz,
            ld=(u1, u2),
            ld_is_approx=approx,
            budget_s=budget,
            max_calls=cap,
        )
        out.append(ev.model_copy(update={"level2_evidence": evidence}))
    return out
