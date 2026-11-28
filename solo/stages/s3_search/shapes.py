from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord
from solo.stages.s3_search.matched_filter import MAD_TO_SIGMA
from solo.stages.s3_search.templates import HOURS_PER_DAY, template_from_event

log = get_logger(__name__)

PPM = 1.0e6

_MIN_NOISE_POINTS = 10

_MIN_STEP_SEGMENT = 5

_MIN_FIT_POINTS = 2 * _MIN_STEP_SEGMENT

_FRAC_MIN = 0.02

_FRAC_MAX = 0.5

_U_FRAC_MAX = 0.35

_OFFSET_BOUND = 1.0

_DENOM_TOL = 1.0e-9

_DIFF_STEP = 1.0e-3

_FIT_TOL = 1.0e-6

_FWHM_PER_SIGMA = 2.355

_START_OFFSETS = (-0.15, 0.0, 0.15)

_START_WIDTHS = (0.6, 1.0, 1.6, 2.4)

_START_SIGMAS = (0.5, 0.75, 1.0, 1.5)

_START_FRACS = (0.05, 0.25, 0.5)

_TRAP_STARTS = 2

_ADJACENT_CADENCES = 1.5

_EDGE_GAP_CADENCES = 2.5

_EDGE_MAX_CANDIDATES = 3

_EDGE_COARSE_GRID = 32

_EDGE_FINE_GRID = 24

_EDGE_MIN_CADENCES = 3.0

_EDGE_K = 4

_NUMERIC_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


@dataclass
class _Window:
    t: np.ndarray
    x: np.ndarray
    yc: np.ndarray
    n: int
    t_ref: float
    dur_d: float
    sigma: float
    sigma_white: float
    cadence_x: float
    span_x: float
    offset0: float
    yss: float


@dataclass
class _Fit:
    chi2: float
    k: int
    params: np.ndarray
    amp: float


@dataclass(frozen=True)
class _Edge:
    t: float
    side: int


@dataclass(frozen=True)
class _Zone:
    win_lo: float
    win_hi: float
    quiet_lo: float
    quiet_hi: float
    offset0: float
    dur_d: float


def _zone(event: EventRecord, cfg: SoloConfig) -> _Zone:
    tpl = template_from_event(event, cfg)
    lo, hi = tpl.support_d
    dur_d = event.duration_h / HOURS_PER_DAY
    pad = (cfg.shapes.window_durations - 0.5) * dur_d
    offset0 = 0.0
    if tpl.family == "comet":
        grid = np.linspace(lo, hi, 512)
        p = tpl.profile(grid)
        total = float(p.sum())
        if total > 0.0:
            offset0 = float((grid * p).sum() / total) / dur_d
    return _Zone(
        win_lo=event.t0 + lo - pad,
        win_hi=event.t0 + hi + pad,
        quiet_lo=event.t0 + lo - 0.5 * dur_d,
        quiet_hi=event.t0 + hi + 0.5 * dur_d,
        offset0=offset0,
        dur_d=dur_d,
    )


def _mad_sigma(v: np.ndarray) -> float:
    if v.size == 0:
        return 0.0
    return float(MAD_TO_SIGMA * np.median(np.abs(v - np.median(v))))


def _usable_sigma(sigma: float) -> bool:
    return math.isfinite(sigma) and sigma > 0.0


def _white_sigma(t: np.ndarray, y: np.ndarray, cadence: float) -> float:
    if t.size < 3 or not cadence > 0.0:
        return 0.0
    adjacent = np.diff(t) <= _ADJACENT_CADENCES * cadence
    d = np.diff(y)[adjacent]
    if d.size < _MIN_NOISE_POINTS:
        return 0.0
    return _mad_sigma(d) / math.sqrt(2.0)


def _prepare(
    time: np.ndarray, flux: np.ndarray, usable: np.ndarray, event: EventRecord, cfg: SoloConfig
) -> tuple[_Window | None, int]:
    zone = _zone(event, cfg)
    keep = (time >= zone.win_lo) & (time <= zone.win_hi) & usable
    t = time[keep]
    y = 1.0 - flux[keep]
    finite = np.isfinite(t) & np.isfinite(y)
    if not finite.all():
        t, y = t[finite], y[finite]
    n = int(t.size)
    if n < max(cfg.shapes.min_points, _MIN_FIT_POINTS):
        log.debug("shape fit skipped: too few cadences", event_id=event.event_id, n_points=n)
        return None, n
    if bool(np.any(np.diff(t) < 0.0)):
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
    quiet = (t < zone.quiet_lo) | (t > zone.quiet_hi)
    sigma = _mad_sigma(y[quiet]) if int(quiet.sum()) >= _MIN_NOISE_POINTS else 0.0
    if not _usable_sigma(sigma):
        sigma = _mad_sigma(y)
    if not _usable_sigma(sigma):
        log.debug("shape fit skipped: no usable noise level", event_id=event.event_id, n_points=n)
        return None, n
    x = (t - event.t0) / zone.dur_d
    cadence_d = float(np.median(np.diff(t)))
    window = _Window(
        t=t,
        x=x,
        yc=(y - y.mean()) / sigma,
        n=n,
        t_ref=float(event.t0),
        dur_d=zone.dur_d,
        sigma=float(sigma),
        sigma_white=_white_sigma(t, y, cadence_d),
        cadence_x=cadence_d / zone.dur_d,
        span_x=float(x[-1] - x[0]),
        offset0=zone.offset0,
        yss=0.0,
    )
    window.yss = float(window.yc @ window.yc)
    return window, n


def _project(shape: np.ndarray, w: _Window) -> tuple[np.ndarray, float]:
    mean = float(shape.sum()) / w.n
    denom = float(shape @ shape) - w.n * mean * mean
    num = float(w.yc @ shape)
    amp = num / denom if denom > _DENOM_TOL and num > 0.0 else 0.0
    return w.yc - amp * (shape - mean), amp


def _chi2_of(shape: np.ndarray, w: _Window) -> float:
    r, _ = _project(shape, w)
    return float(r @ r)


def _refine(
    build: Callable[[np.ndarray], np.ndarray],
    w: _Window,
    x0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_nfev: int,
) -> _Fit | None:
    def residual(p: np.ndarray) -> np.ndarray:
        return _project(build(p), w)[0]

    try:
        res = least_squares(
            residual,
            np.clip(x0, lower + 1e-9, upper - 1e-9),
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            diff_step=_DIFF_STEP,
            ftol=_FIT_TOL,
            xtol=_FIT_TOL,
            gtol=_FIT_TOL,
            max_nfev=max_nfev,
        )
    except _NUMERIC_ERRORS:
        return None
    params = np.asarray(res.x, dtype=np.float64)
    if not bool(np.all(np.isfinite(params))):
        return None
    if res.status == 0:
        log.debug("shape fit stopped at the evaluation limit", max_nfev=max_nfev)
    r, amp = _project(build(params), w)
    return _Fit(chi2=float(r @ r), k=len(params) + 2, params=params, amp=amp)


def _trap_shape(x: np.ndarray, u: float, width: float, frac: float) -> np.ndarray:
    return np.clip((0.5 * width - np.abs(x - u)) / (frac * width), 0.0, 1.0)


def _gauss_shape(x: np.ndarray, u: float, sigma: float) -> np.ndarray:
    z = (x - u) / sigma
    return np.exp(-0.5 * z * z)


def _width_bounds(w: _Window) -> tuple[float, float]:
    lo = max(0.25, 2.0 * w.cadence_x)
    return lo, max(min(4.0, 0.95 * w.span_x), 1.5 * lo)


def _fit_dip(
    w: _Window,
    free_frac: bool,
    start_frac: float,
    max_nfev: int,
    *,
    frac_max: float = _FRAC_MAX,
    seed: _Fit | None = None,
    n_starts: int = _TRAP_STARTS,
) -> _Fit | None:
    w_lo, w_hi = _width_bounds(w)
    if free_frac:
        frac_starts = [f for f in _START_FRACS if f <= frac_max]
        fracs = tuple(dict.fromkeys((*frac_starts, min(max(start_frac, _FRAC_MIN), frac_max))))
    else:
        fracs = (_FRAC_MAX,)
    best_per_frac: dict[float, tuple[float, float, float]] = {}
    for frac in fracs:
        best_chi2 = math.inf
        for du in _START_OFFSETS:
            for wf in _START_WIDTHS:
                width = min(max(wf, w_lo), w_hi)
                c2 = _chi2_of(_trap_shape(w.x, w.offset0 + du, width, frac), w)
                if c2 < best_chi2:
                    best_chi2 = c2
                    best_per_frac[frac] = (best_chi2, w.offset0 + du, math.log(width))
    ranked = sorted(best_per_frac.items(), key=lambda kv: kv[1][0])[:n_starts]
    starts = [(frac, u, ln_w) for frac, (_, u, ln_w) in ranked]
    if seed is not None:
        seed_frac = min(max(float(seed.params[2]), _FRAC_MIN), frac_max) if free_frac else _FRAC_MAX
        starts.append((seed_frac, float(seed.params[0]), float(seed.params[1])))

    def build(p: np.ndarray) -> np.ndarray:
        frac = float(p[2]) if free_frac else _FRAC_MAX
        return _trap_shape(w.x, float(p[0]), math.exp(float(p[1])), frac)

    lower = [w.offset0 - _OFFSET_BOUND, math.log(w_lo)]
    upper = [w.offset0 + _OFFSET_BOUND, math.log(w_hi)]
    if free_frac:
        lower.append(_FRAC_MIN)
        upper.append(frac_max)
    best_fit: _Fit | None = None
    for frac, u, ln_w in starts:
        x0 = [u, ln_w, frac] if free_frac else [u, ln_w]
        fit = _refine(build, w, np.array(x0), np.array(lower), np.array(upper), max_nfev)
        if fit is not None and (best_fit is None or fit.chi2 < best_fit.chi2):
            best_fit = fit
    if best_fit is not None and not free_frac:
        best_fit.params = np.array([best_fit.params[0], best_fit.params[1], _FRAC_MAX])
    return best_fit


def _fit_gaussian(w: _Window, max_nfev: int) -> _Fit | None:
    s_lo = max(0.5 * w.cadence_x, 0.05)
    s_hi = max(1.5, 1.5 * s_lo)
    best: tuple[float, float] | None = None
    best_chi2 = math.inf
    for du in _START_OFFSETS:
        for sf in _START_SIGMAS:
            sigma = min(max(sf / _FWHM_PER_SIGMA, s_lo), s_hi)
            c2 = _chi2_of(_gauss_shape(w.x, w.offset0 + du, sigma), w)
            if c2 < best_chi2:
                best_chi2, best = c2, (w.offset0 + du, math.log(sigma))
    if best is None:
        return None

    def build(p: np.ndarray) -> np.ndarray:
        return _gauss_shape(w.x, float(p[0]), math.exp(float(p[1])))

    return _refine(
        build,
        w,
        np.array(best),
        np.array([w.offset0 - _OFFSET_BOUND, math.log(s_lo)]),
        np.array([w.offset0 + _OFFSET_BOUND, math.log(s_hi)]),
        max_nfev,
    )


def _fit_flat(w: _Window) -> _Fit:
    return _Fit(chi2=w.yss, k=1, params=np.zeros(0), amp=0.0)


def _fit_ramp(w: _Window) -> _Fit:
    xc = w.t - float(w.t.mean())
    sxx = float(xc @ xc)
    slope = float(xc @ w.yc) / sxx if sxx > 0.0 else 0.0
    return _Fit(chi2=max(w.yss - slope * slope * sxx, 0.0), k=2, params=np.zeros(0), amp=slope)


def _fit_step(w: _Window) -> _Fit | None:
    m = max(_MIN_STEP_SEGMENT, w.n // 10)
    if w.n < 2 * m:
        return None
    cs = np.cumsum(w.yc)
    left = np.arange(m, w.n - m + 1)
    s_left = cs[left - 1]
    gain = s_left * s_left * (1.0 / left + 1.0 / (w.n - left))
    j = int(np.argmax(gain))
    i = int(left[j])
    amp = -float(s_left[j]) / (w.n - i) - float(s_left[j]) / i
    t_step = 0.5 * float(w.t[i - 1] + w.t[i])
    return _Fit(chi2=max(w.yss - float(gain[j]), 0.0), k=3, params=np.array([t_step]), amp=amp)


def _edge_scan(
    w: _Window, edge: _Edge, lengths: np.ndarray, exponential: bool
) -> tuple[np.ndarray, np.ndarray]:
    d = edge.side * (w.t - edge.t)
    inside = d >= 0.0
    ratio = d[inside][None, :] / lengths[:, None]
    shapes = np.exp(-ratio) if exponential else np.clip(1.0 - ratio, 0.0, 1.0)
    total = shapes.sum(axis=1)
    denom = (shapes * shapes).sum(axis=1) - total * total / w.n
    num = shapes @ w.yc[inside]
    good = (denom > _DENOM_TOL) & (num > 0.0)
    amp = np.where(good, num / np.where(good, denom, 1.0), 0.0)
    chi2 = np.maximum(w.yss - amp * num, 0.0)
    return chi2, amp


def _window_edges(
    time: np.ndarray, flux: np.ndarray, usable: np.ndarray, w: _Window
) -> list[_Edge]:
    cadence_d = w.cadence_x * w.dur_d
    ok = usable & np.isfinite(time) & np.isfinite(flux)
    tt = time[ok]
    if tt.size == 0 or not cadence_d > 0.0:
        return []
    if bool(np.any(np.diff(tt) < 0.0)):
        tt = np.sort(tt)
    lo, hi = float(w.t[0]), float(w.t[-1])
    i0 = max(int(np.searchsorted(tt, lo, side="left")) - 1, 0)
    i1 = min(int(np.searchsorted(tt, hi, side="right")) + 1, int(tt.size))
    seg = tt[i0:i1]
    edges: list[_Edge] = []
    if i0 == 0 and lo <= float(tt[0]) <= hi:
        edges.append(_Edge(float(tt[0]), 1))
    if i1 == tt.size and lo <= float(tt[-1]) <= hi:
        edges.append(_Edge(float(tt[-1]), -1))
    threshold = _EDGE_GAP_CADENCES * cadence_d
    for j in np.flatnonzero(np.diff(seg) > threshold):
        before, after = float(seg[j]), float(seg[j + 1])
        if lo <= before <= hi:
            edges.append(_Edge(before, -1))
        if lo <= after <= hi:
            edges.append(_Edge(after, 1))
    edges.sort(key=lambda e: abs(e.t - w.t_ref))
    return edges[:_EDGE_MAX_CANDIDATES]


def _fit_edge_one(w: _Window, edge: _Edge, exponential: bool) -> _Fit:
    cadence_d = w.cadence_x * w.dur_d
    l_lo = _EDGE_MIN_CADENCES * cadence_d
    l_hi = max(float(w.t[-1] - w.t[0]), 2.0 * l_lo)
    coarse = np.geomspace(l_lo, l_hi, _EDGE_COARSE_GRID)
    chi2, _ = _edge_scan(w, edge, coarse, exponential)
    j = int(np.argmin(chi2))
    fine = np.geomspace(
        float(coarse[max(j - 1, 0)]), float(coarse[min(j + 1, coarse.size - 1)]), _EDGE_FINE_GRID
    )
    chi2_f, amp_f = _edge_scan(w, edge, fine, exponential)
    i = int(np.argmin(chi2_f))
    return _Fit(
        chi2=float(chi2_f[i]), k=_EDGE_K, params=np.array([math.log(fine[i])]), amp=float(amp_f[i])
    )


def _fit_edge_ramp(w: _Window, edges: list[_Edge]) -> _Fit | None:
    best: _Fit | None = None
    best_edge: _Edge | None = None
    best_exponential = False
    for edge in edges:
        for exponential in (False, True):
            fit = _fit_edge_one(w, edge, exponential)
            if best is None or fit.chi2 < best.chi2:
                best, best_edge, best_exponential = fit, edge, exponential
    if best is None or best_edge is None:
        return None
    best.params = np.array(
        [best_edge.t, float(best_edge.side), float(best_exponential), best.params[0]]
    )
    return best


def _reduced_scale(fits: dict[str, _Fit], w: _Window) -> float:
    if not _usable_sigma(w.sigma_white):
        return 1.0
    reds = [fit.chi2 / (w.n - fit.k) for fit in fits.values() if w.n > fit.k]
    best = min(reds) if reds else 1.0
    floor = (w.sigma_white / w.sigma) ** 2
    red = max(min(best, 1.0), floor)
    return red if math.isfinite(red) and red > 0.0 else 1.0


def _failed(n: int) -> dict[str, float]:
    return {"n_points": float(n), "failed": 1.0}


def fit_shapes(
    time: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray,
    event: EventRecord,
    cfg: SoloConfig,
) -> dict[str, float]:
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool)
    if time.shape != flux.shape or time.shape != usable.shape:
        raise ValueError("time, flux and usable must have the same shape")
    w, n = _prepare(time, flux, usable, event, cfg)
    if w is None:
        return _failed(n)
    max_nfev = cfg.shapes.max_nfev
    try:
        trap = _fit_dip(w, True, event.ingress_frac, max_nfev)
        v = _fit_dip(w, False, _FRAC_MAX, max_nfev)
        if trap is not None and float(trap.params[2]) <= _U_FRAC_MAX:
            u: _Fit | None = _Fit(chi2=trap.chi2, k=trap.k, params=trap.params.copy(), amp=trap.amp)
        else:
            u = _fit_dip(
                w, True, event.ingress_frac, max_nfev, frac_max=_U_FRAC_MAX, seed=trap, n_starts=1
            )
        gauss = _fit_gaussian(w, max_nfev)
        step = _fit_step(w)
        edges = _window_edges(time, flux, usable, w)
        edge_ramp = _fit_edge_ramp(w, edges) if edges else None
    except _NUMERIC_ERRORS as exc:
        log.warning("shape fit failed", event_id=event.event_id, error=str(exc))
        return _failed(n)
    if trap is None or v is None or u is None or gauss is None or step is None:
        log.debug("shape fit failed: no solution for a model", event_id=event.event_id)
        return _failed(n)
    for alt in (v, u):
        if alt.chi2 < trap.chi2:
            trap = _Fit(chi2=alt.chi2, k=trap.k, params=alt.params.copy(), amp=alt.amp)
    fits = {
        "trap": trap,
        "v": v,
        "u": u,
        "gauss": gauss,
        "flat": _fit_flat(w),
        "step": step,
        "ramp": _fit_ramp(w),
    }
    if edge_ramp is not None:
        fits["edge_ramp"] = edge_ramp
    red = _reduced_scale(fits, w)
    ln_n = math.log(w.n)
    dur_h = w.dur_d * HOURS_PER_DAY
    ppm = w.sigma * PPM
    out: dict[str, float] = {
        "n_points": float(w.n),
        "sigma_ppm": ppm * math.sqrt(red),
        "sigma_levels_ppm": ppm,
        "sigma_white_ppm": w.sigma_white * PPM,
        "n_edges": float(len(edges)),
    }
    for name, fit in fits.items():
        chi2 = fit.chi2 / red
        out[f"chi2_{name}"] = chi2
        out[f"bic_{name}"] = chi2 + fit.k * ln_n
        out[f"k_{name}"] = float(fit.k)
    out["trap_t0"] = w.t_ref + float(trap.params[0]) * w.dur_d
    out["trap_depth_ppm"] = trap.amp * ppm
    out["trap_duration_h"] = math.exp(float(trap.params[1])) * dur_h
    out["trap_ingress_frac"] = float(trap.params[2])
    out["v_t0"] = w.t_ref + float(v.params[0]) * w.dur_d
    out["v_depth_ppm"] = v.amp * ppm
    out["v_duration_h"] = math.exp(float(v.params[1])) * dur_h
    out["u_t0"] = w.t_ref + float(u.params[0]) * w.dur_d
    out["u_depth_ppm"] = u.amp * ppm
    out["u_duration_h"] = math.exp(float(u.params[1])) * dur_h
    out["u_ingress_frac"] = float(u.params[2])
    out["gauss_t0"] = w.t_ref + float(gauss.params[0]) * w.dur_d
    out["gauss_depth_ppm"] = gauss.amp * ppm
    out["gauss_sigma_h"] = math.exp(float(gauss.params[1])) * dur_h
    out["step_t0"] = float(step.params[0])
    out["step_amp_ppm"] = step.amp * ppm
    out["ramp_slope_ppm_per_d"] = fits["ramp"].amp * ppm
    if edge_ramp is not None:
        out["edge_ramp_t_edge"] = float(edge_ramp.params[0])
        out["edge_ramp_side"] = float(edge_ramp.params[1])
        out["edge_ramp_exponential"] = float(edge_ramp.params[2])
        out["edge_ramp_length_h"] = math.exp(float(edge_ramp.params[3])) * HOURS_PER_DAY
        out["edge_ramp_amp_ppm"] = edge_ramp.amp * ppm
    for name in ("v", "gauss", "flat", "step", "ramp", "edge_ramp"):
        if name in fits:
            out[f"dbic_{name}_trap"] = out[f"bic_{name}"] - out["bic_trap"]
    out["dbic_u_v"] = out["bic_u"] - out["bic_v"]
    if not all(math.isfinite(val) for val in out.values()):
        log.debug("shape fit failed: non-finite output", event_id=event.event_id)
        return _failed(w.n)
    return out


def _select_detrend(event: EventRecord, detrends: list[DetrendRecord]) -> DetrendRecord:
    for det in detrends:
        if det.scale_band_h == event.scale_band_h:
            return det
    if len(detrends) > 1:
        log.warning(
            "no detrend matches the event scale band, using the last one",
            event_id=event.event_id,
            scale_band_h=event.scale_band_h,
            n_detrends=len(detrends),
        )
    return detrends[-1]


def attach_level1(
    events: list[EventRecord],
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    cfg: SoloConfig,
) -> list[EventRecord]:
    if not events:
        return []
    if not detrends:
        raise ValueError("attach_level1 needs at least one detrend record")
    out: list[EventRecord] = []
    for event in events:
        det = _select_detrend(event, detrends)
        shapes = fit_shapes(lc.time, det.flux_flat, det.usable, event, cfg)
        out.append(event.model_copy(update={"level1_shape": shapes}))
    return out
