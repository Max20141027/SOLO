from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.timeseries import BoxLeastSquares

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord
from solo.stages.s3_search.evidence import limb_darkening, radius_only_mass, select_detrend

__all__ = ["attach_periodic", "periodic_comparison"]

log = get_logger(__name__)

PeriodicResult = dict[str, float | bool | str | None]

HOURS_PER_DAY = 24.0
SECONDS_PER_DAY = 86400.0
MAD_TO_SIGMA = 1.4826
G_CGS = 6.6743e-8
R_SUN_CM = 6.957e10
M_SUN_G = 1.98841e33

MIN_POINTS = 100
BIN_TARGET_S = 600.0
OBSERVED_COVERAGE_FRAC = 0.5
MIN_OBSERVED_POINTS = 2
DIP_DEPTH_FRACTION = 0.5
DIP_MIN_SNR = 2.0
EPOCH_REF_INNER_DURATIONS = 0.75
EPOCH_REF_OUTER_DURATIONS = 3.0
EPOCH_REF_MIN_POINTS = 20
MATCH_DURATION_RATIO = (0.2, 3.0)
MATCH_DEPTH_RATIO = (0.25, 4.0)
MATCH_MIN_PERIOD_TOLERANCES = 4.0
GRID_RADIUS_SHRINK = 0.8
GRID_RADIUS_ATTEMPTS = 12
GRID_FALLBACK_MARKER = "defaults to R_star=1"
GRID_FALLBACK_MAX_FRAC = 0.75
MAX_LOGGED_TLS_WARNINGS = 5
TLS_R_STAR_MIN = 0.13
TLS_R_STAR_MAX = 3.5
TLS_M_STAR_MIN = 0.1
TLS_M_STAR_MAX = 1.0
RADIUS_FALLBACK_RSUN = 1.0
MASS_FALLBACK_MSUN = 1.0
BLS_DURATIONS_H = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
BLS_FREQUENCY_FACTOR = 2.0
BLS_MAX_PERIODS = 200_000


class _PeriodicError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Search:
    tls_period: float
    tls_sde: float
    tls_t0: float
    tls_duration_h: float
    tls_depth_ppm: float
    transit_times: np.ndarray
    n_observed: int
    n_covered: int
    grid_fallback: bool
    bls_period: float | None
    bls_snr: float | None
    n_points: int


@dataclass(frozen=True)
class _StellarPriors:
    r_star: float
    r_min: float
    r_max: float
    m_star: float
    m_min: float
    m_max: float


def _positive(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) and x > 0.0 else None


def _stellar_priors(target: TargetRecord) -> _StellarPriors:
    radius = _positive(target.radius_rsun)
    mass = _positive(target.mass_msun)
    logg = _positive(target.logg)
    if mass is None and radius is not None and logg is not None:
        mass = 10.0**logg * (radius * R_SUN_CM) ** 2 / G_CGS / M_SUN_G
    if mass is None and radius is not None:
        mass = radius_only_mass(radius)
    r_star = radius if radius is not None else RADIUS_FALLBACK_RSUN
    m_star = mass if mass is not None else MASS_FALLBACK_MSUN
    return _StellarPriors(
        r_star=r_star,
        r_min=min(TLS_R_STAR_MIN, 0.5 * r_star),
        r_max=max(TLS_R_STAR_MAX, 1.5 * r_star),
        m_star=m_star,
        m_min=min(TLS_M_STAR_MIN, 0.5 * m_star),
        m_max=max(TLS_M_STAR_MAX, 1.5 * m_star),
    )


def _clean_arrays(
    time: np.ndarray, flux: np.ndarray, usable: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    u = np.asarray(usable, dtype=bool)
    if t.shape != y.shape or t.shape != u.shape or t.ndim != 1:
        raise _PeriodicError("time, flux and usable must be matching one-dimensional arrays")
    ok = u & np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if t.size < MIN_POINTS:
        raise _PeriodicError(f"too few usable points ({t.size})")
    if np.any(np.diff(t) <= 0.0):
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
        keep = np.concatenate([[True], np.diff(t) > 0.0])
        t, y = t[keep], y[keep]
    level = float(np.median(y))
    if not level > 0.0:
        raise _PeriodicError("non-positive median flux")
    return t, y / level


def _bin_lightcurve(
    t: np.ndarray, y: np.ndarray, width_d: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.floor((t - t[0]) / width_d).astype(np.int64)
    _, inverse, counts = np.unique(idx, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    tb = np.bincount(inverse, weights=t, minlength=counts.size) / counts
    yb = np.bincount(inverse, weights=y, minlength=counts.size) / counts
    return tb, yb, counts.astype(np.float64)


def _needed_points(duration_d: float, cadence_d: float) -> float:
    expected = duration_d / cadence_d if cadence_d > 0.0 else float(MIN_OBSERVED_POINTS)
    return max(float(MIN_OBSERVED_POINTS), OBSERVED_COVERAGE_FRAC * expected)


def _epoch_dips(
    transit_times: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    duration_d: float,
    period_d: float,
    cadence_d: float,
    fallback_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(transit_times.size)
    covered = np.zeros(n, dtype=bool)
    depth = np.zeros(n)
    snr = np.zeros(n)
    if n == 0 or not duration_d > 0.0:
        return covered, depth, snr
    half = 0.5 * duration_d
    needed = _needed_points(duration_d, cadence_d)
    inner = EPOCH_REF_INNER_DURATIONS * duration_d
    outer = min(EPOCH_REF_OUTER_DURATIONS * duration_d, period_d - half)
    global_level = float(np.median(y))
    for i, tc in enumerate(transit_times):
        lo = int(np.searchsorted(t, tc - half, side="left"))
        hi = int(np.searchsorted(t, tc + half, side="right"))
        n_in = hi - lo
        if n_in < needed:
            continue
        covered[i] = True
        level, sigma = global_level, fallback_sigma
        if outer > inner:
            a = int(np.searchsorted(t, tc - outer, side="left"))
            b = int(np.searchsorted(t, tc - inner, side="right"))
            c = int(np.searchsorted(t, tc + inner, side="left"))
            d = int(np.searchsorted(t, tc + outer, side="right"))
            ref = np.concatenate([y[a:b], y[c:d]])
            if ref.size >= EPOCH_REF_MIN_POINTS:
                centre = float(np.median(ref))
                spread = MAD_TO_SIGMA * float(np.median(np.abs(ref - centre)))
                if math.isfinite(spread) and spread > 0.0:
                    level, sigma = centre, spread
        depth[i] = level - float(np.mean(y[lo:hi]))
        snr[i] = depth[i] / (sigma / math.sqrt(n_in))
    return covered, depth, snr


def _count_dip_epochs(
    transit_times: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    duration_d: float,
    period_d: float,
    cadence_d: float,
    depth: float,
    sigma: float,
) -> tuple[int, int]:
    covered, epoch_depth, epoch_snr = _epoch_dips(
        transit_times, t, y, duration_d, period_d, cadence_d, sigma
    )
    n_covered = int(np.count_nonzero(covered))
    if not depth > 0.0:
        return n_covered, 0
    present = covered & (epoch_depth >= DIP_DEPTH_FRACTION * depth) & (epoch_snr >= DIP_MIN_SNR)
    return n_covered, int(np.count_nonzero(present))


def _grid_radius(stellar: _StellarPriors, baseline: float, cfg: SoloConfig) -> float:
    from transitleastsquares.grid import period_grid

    radius = stellar.r_star
    for _ in range(GRID_RADIUS_ATTEMPTS):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            period_grid(
                radius,
                stellar.m_star,
                baseline,
                period_min=cfg.periodic.period_min_d,
                period_max=baseline,
                oversampling_factor=cfg.periodic.oversampling_factor,
                n_transits_min=1,
            )
        if not any(GRID_FALLBACK_MARKER in str(w.message) for w in caught):
            return radius
        radius *= GRID_RADIUS_SHRINK
    return radius


def _run_tls(
    t: np.ndarray,
    y: np.ndarray,
    dy: np.ndarray,
    ld: tuple[float, float],
    stellar: _StellarPriors,
    cfg: SoloConfig,
    n_threads: int,
) -> Any:
    from transitleastsquares import transitleastsquares

    baseline = float(t.max() - t.min())
    if not baseline > cfg.periodic.period_min_d:
        raise _PeriodicError("baseline shorter than the minimum period")
    grid_radius = _grid_radius(stellar, baseline, cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = transitleastsquares(t, y, dy, verbose=False)
        results = model.power(
            period_min=cfg.periodic.period_min_d,
            period_max=baseline,
            n_transits_min=1,
            oversampling_factor=cfg.periodic.oversampling_factor,
            duration_grid_step=cfg.periodic.duration_grid_step,
            use_threads=max(1, int(n_threads)),
            show_progress_bar=False,
            verbose=False,
            u=[float(ld[0]), float(ld[1])],
            R_star=grid_radius,
            R_star_min=stellar.r_min,
            R_star_max=stellar.r_max,
            M_star=stellar.m_star,
            M_star_min=stellar.m_min,
            M_star_max=stellar.m_max,
        )
    for message in list(dict.fromkeys(str(w.message) for w in caught))[:MAX_LOGGED_TLS_WARNINGS]:
        log.debug("transit least squares warning", message=message[:200])
    return results


def _run_bls(
    t: np.ndarray, y: np.ndarray, dy: np.ndarray, cfg: SoloConfig
) -> tuple[float | None, float | None]:
    baseline = float(t.max() - t.min())
    period_min = cfg.periodic.period_min_d
    durations = np.array([d / HOURS_PER_DAY for d in BLS_DURATIONS_H])
    durations = durations[durations < 0.9 * period_min]
    if durations.size == 0 or not baseline > period_min:
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BoxLeastSquares(t, y, dy)
            periods = model.autoperiod(
                durations,
                minimum_period=period_min,
                maximum_period=baseline,
                frequency_factor=BLS_FREQUENCY_FACTOR,
            )
            if periods.size > BLS_MAX_PERIODS:
                periods = periods[:: math.ceil(periods.size / BLS_MAX_PERIODS)]
            result = model.power(periods, durations, objective="snr")
        power = np.asarray(result.power, dtype=np.float64)
        if not np.any(np.isfinite(power)):
            return None, None
        best = int(np.nanargmax(power))
        return float(result.period[best]), float(power[best])
    except (ValueError, RuntimeError) as exc:
        log.warning("box least squares cross-check failed", error=str(exc)[:200])
        return None, None


def _search(
    time: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray,
    target: TargetRecord,
    cfg: SoloConfig,
    n_threads: int,
) -> _Search:
    t_full, y_full = _clean_arrays(time, flux, usable)
    sigma = MAD_TO_SIGMA * float(np.median(np.abs(y_full - np.median(y_full))))
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise _PeriodicError("degenerate scatter")
    cadence_d = float(np.median(np.diff(t_full)))
    width_d = max(BIN_TARGET_S / SECONDS_PER_DAY, cadence_d)
    if width_d > cadence_d * 1.5:
        t, y, counts = _bin_lightcurve(t_full, y_full, width_d)
    else:
        t, y, counts = t_full, y_full, np.ones(t_full.size)
    if t.size < MIN_POINTS // 2:
        raise _PeriodicError(f"too few points after binning ({t.size})")
    dy = sigma / np.sqrt(counts)
    u1, u2, _ = limb_darkening(target.teff_k, target.logg, cfg)
    stellar = _stellar_priors(target)
    results = _run_tls(t, y, dy, (u1, u2), stellar, cfg, n_threads)
    period = float(results.period)
    if not (math.isfinite(period) and math.isfinite(float(results.SDE))):
        raise _PeriodicError("no transit model could be fitted")
    duration_d = float(results.duration)
    transit_times = np.atleast_1d(np.asarray(results.transit_times, dtype=np.float64))
    transit_times = transit_times[np.isfinite(transit_times)]
    tls_depth = 1.0 - float(results.depth)
    n_covered, n_dips = _count_dip_epochs(
        transit_times, t_full, y_full, duration_d, period, cadence_d, tls_depth, sigma
    )
    bls_period, bls_snr = _run_bls(t, y, dy, cfg)
    return _Search(
        tls_period=period,
        tls_sde=float(results.SDE),
        tls_t0=float(results.T0),
        tls_duration_h=duration_d * HOURS_PER_DAY,
        tls_depth_ppm=tls_depth * 1e6,
        transit_times=transit_times,
        n_observed=n_dips,
        n_covered=n_covered,
        grid_fallback=_used_fallback_grid(results, float(t_full.max() - t_full.min())),
        bls_period=bls_period,
        bls_snr=bls_snr,
        n_points=int(t_full.size),
    )


def _used_fallback_grid(results: Any, baseline: float) -> bool:
    periods = getattr(results, "periods", None)
    if periods is None:
        return False
    grid = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    grid = grid[np.isfinite(grid)]
    return bool(grid.size > 0 and float(grid.max()) < GRID_FALLBACK_MAX_FRAC * baseline)


def _failure(message: str) -> PeriodicResult:
    return {"would_detect": False, "failed": True, "reason": f"failed: {message[:120]}"}


def _ratio(numerator: float, denominator: float) -> float | None:
    if not (math.isfinite(numerator) and math.isfinite(denominator) and denominator > 0.0):
        return None
    return numerator / denominator


def _ratio_ok(ratio: float | None, bounds: tuple[float, float]) -> bool:
    return ratio is not None and bounds[0] <= ratio <= bounds[1]


def _match_event(search: _Search, event: EventRecord, cfg: SoloConfig) -> PeriodicResult:
    tolerance_d = cfg.periodic.match_tolerance_durations * event.duration_h / HOURS_PER_DAY
    offset_d = (
        float(np.min(np.abs(search.transit_times - event.t0)))
        if search.transit_times.size > 0
        else None
    )
    duration_ratio = _ratio(event.duration_h, search.tls_duration_h)
    depth_ratio = _ratio(abs(event.depth_ppm), search.tls_depth_ppm)
    chance = min(1.0, 2.0 * tolerance_d / search.tls_period) if search.tls_period > 0.0 else 1.0
    if offset_d is None:
        status = "no-transit-times"
    elif offset_d > tolerance_d:
        status = "offset"
    elif search.tls_period < MATCH_MIN_PERIOD_TOLERANCES * tolerance_d:
        status = "period-too-short"
    elif not _ratio_ok(duration_ratio, MATCH_DURATION_RATIO):
        status = "duration-mismatch"
    elif not _ratio_ok(depth_ratio, MATCH_DEPTH_RATIO):
        status = "depth-mismatch"
    else:
        status = "ok"
    return {
        "event_in_solution": status == "ok",
        "event_match": status,
        "event_offset_h": None if offset_d is None else offset_d * HOURS_PER_DAY,
        "event_duration_ratio": duration_ratio,
        "event_depth_ratio": depth_ratio,
        "event_chance_match_prob": chance,
    }


def _compare(search: _Search, event: EventRecord, cfg: SoloConfig) -> PeriodicResult:
    match = _match_event(search, event, cfg)
    in_solution = bool(match["event_in_solution"])
    sde_ok = bool(search.tls_sde >= cfg.periodic.sde_threshold)
    enough = bool(search.n_observed >= cfg.periodic.min_transits)
    if not sde_ok:
        reason = "sde-below-threshold"
    elif not in_solution:
        reason = "event-not-in-solution"
    elif not enough:
        reason = "too-few-transits"
    else:
        reason = "periodic-detectable"
    return {
        "tls_period": search.tls_period,
        "tls_sde": search.tls_sde,
        "tls_t0": search.tls_t0,
        "tls_duration_h": search.tls_duration_h,
        "tls_depth_ppm": search.tls_depth_ppm,
        "tls_n_transits_observed": float(search.n_observed),
        "tls_n_epochs_covered": float(search.n_covered),
        "tls_grid_fallback": search.grid_fallback,
        "bls_period": search.bls_period,
        "bls_snr": search.bls_snr,
        **match,
        "sde_above_threshold": sde_ok,
        "enough_transits": enough,
        "would_detect": sde_ok and in_solution and enough,
        "reason": reason,
        "failed": False,
        "n_points": float(search.n_points),
    }


def _safe_search(
    time: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray,
    target: TargetRecord,
    cfg: SoloConfig,
    n_threads: int,
) -> _Search | PeriodicResult:
    try:
        return _search(time, flux, usable, target, cfg, n_threads)
    except _PeriodicError as exc:
        log.debug("periodic search skipped", reason=str(exc))
        return _failure(str(exc))
    except Exception as exc:
        log.warning(
            "periodic search failed", error=repr(exc)[:200], tic_id=target.tic_id, exc_info=True
        )
        return _failure(f"{type(exc).__name__}: {exc}")


def periodic_comparison(
    time: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray,
    event: EventRecord,
    target: TargetRecord,
    cfg: SoloConfig,
    *,
    n_threads: int = 1,
) -> PeriodicResult:
    found = _safe_search(time, flux, usable, target, cfg, n_threads)
    if isinstance(found, dict):
        return found
    return _compare(found, event, cfg)


def attach_periodic(
    events: list[EventRecord],
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    target: TargetRecord,
    cfg: SoloConfig,
    *,
    n_threads: int = 1,
) -> list[EventRecord]:
    if not events:
        return []
    for det in detrends:
        if det.flux_flat.shape != lc.time.shape or det.usable.shape != lc.time.shape:
            raise ValueError("detrend record arrays must match the light-curve cadence grid")
    searches: dict[int, _Search | PeriodicResult] = {}
    out: list[EventRecord] = []
    for ev in events:
        det = select_detrend(ev, detrends)
        key = id(det)
        if key not in searches:
            searches[key] = _safe_search(lc.time, det.flux_flat, det.usable, target, cfg, n_threads)
        found = searches[key]
        periodic = dict(found) if isinstance(found, dict) else _compare(found, ev, cfg)
        out.append(ev.model_copy(update={"periodic": periodic}))
    return out
