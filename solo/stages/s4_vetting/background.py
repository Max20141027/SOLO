from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from solo.config import SapConcordanceVetConfig
from solo.logging import get_logger
from solo.models import EventRecord
from solo.models.vetting import MetricValue, VettingResult, VettingStatus

log = get_logger(__name__)

__all__ = [
    "TEST_BKG_EXCURSION",
    "TEST_SAP_CONCORDANCE",
    "TEST_VERSION",
    "Excursion",
    "LightCurveColumns",
    "SeriesFit",
    "WideFit",
    "background_rows",
    "bkg_excursion",
    "measure_excursion",
    "read_light_curve_columns",
    "sap_concordance",
    "wide_fit",
]

TIER = 0
TEST_VERSION = "1"

TEST_BKG_EXCURSION = "bkg_excursion"
TEST_SAP_CONCORDANCE = "sap_concordance"

PPM = 1.0e6

BIN_H = 1.0
GAP_H = 1.0
MIN_OUTER_H = 12.0
EXTRA_OUTER_H = 8.0
MIN_SIDE_H = 2.0
MIN_SIDE_BINS = 3
MIN_BIN_FILL = 0.6
MIN_WINDOW_CADENCES = 5
MIN_WINDOW_FILL = 0.5
CLIP_SIGMA = 3.5
CLIP_MAX_DROP = 3
CLIP_MIN_KEEP = 4

Z_FAIL = 5.0
R_FAIL_LO = 0.5
R_FAIL_HI = 2.0
Z_PARTIAL = 3.0
R_PARTIAL_LO = 0.25
Z_DOMINANT = 5.0
DOMINANCE_RATIO = 2.0
LOW_POWER_R_UPPER = 0.5

CONC_Z_PDC_MIN = 3.0
CONC_FAIL_FRACTION = 0.5
CONC_Z_FAIL = 4.5
CONC_PARTIAL_FRACTION = 0.7
CONC_Z_PARTIAL = 3.0

EDGE_GAP_D = 0.5
NULL_STEPS_PER_SPAN = 4.0
NULL_MIN_STEP_D = 0.5
NULL_CLEAR_DURATIONS = 2.0
NULL_MIN_WINDOWS = 8
MAD_TO_SIGMA = 1.4826
EDGE_NEAR_H = 24.0
EDGE_SWING_FACTOR = 20.0

Metrics = dict[str, MetricValue]


def _num(x: float | None) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _result(
    event: EventRecord,
    test: str,
    status: VettingStatus,
    *,
    metrics: Metrics | None = None,
    thresholds: Metrics | None = None,
    note: str = "",
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=test,
        status=status,
        metrics=metrics or {},
        thresholds=thresholds or {},
        note=note,
        test_version=TEST_VERSION,
    )


def _not_run(
    event: EventRecord, test: str, note: str, thresholds: Metrics | None = None
) -> VettingResult:
    return _result(event, test, "not_run", thresholds=thresholds, note=note)


def _timing_ok(event: EventRecord) -> bool:
    return math.isfinite(event.t0) and math.isfinite(event.duration_h) and event.duration_h > 0.0


@dataclass(frozen=True)
class _Layout:
    status: str
    cad_d: float
    window: np.ndarray
    nwin: int
    tw: float
    duration_h: float
    bins: tuple[np.ndarray, ...]
    bin_t: np.ndarray
    nside: int


@dataclass(frozen=True)
class SeriesFit:
    delta: float
    sigma: float
    z: float
    baseline: float
    nbins: int


@dataclass(frozen=True)
class Excursion:
    status: str
    nside: int
    nbins: int
    nwin: int
    cad_d: float
    fits: Mapping[str, SeriesFit]


def _median_cadence(time: np.ndarray) -> float:
    if time.size < 2:
        return 0.0
    dt = np.diff(time)
    dt = dt[dt > 0.0]
    return float(np.median(dt)) if dt.size else 0.0


def _empty_layout(status: str, cad: float, window: np.ndarray, nwin: int, dur_h: float) -> _Layout:
    return _Layout(status, cad, window, nwin, math.nan, dur_h, (), np.empty(0), 0)


def _side_bins(
    time: np.ndarray, lo: float, hi: float, cad: float
) -> tuple[list[np.ndarray], list[float]]:
    sel = np.flatnonzero((time >= lo) & (time <= hi))
    if sel.size < MIN_SIDE_H / 24.0 / cad:
        return [], []
    bin_d = BIN_H / 24.0
    index = np.floor((time[sel] - lo) / bin_d).astype(np.int64)
    n_full = math.floor((hi - lo) / bin_d + 1e-9)
    need = MIN_BIN_FILL * bin_d / cad
    members: list[np.ndarray] = []
    centers: list[float] = []
    for k in range(n_full):
        m = sel[index == k]
        if m.size >= need:
            members.append(m)
            centers.append(float(np.mean(time[m])))
    if len(members) < MIN_SIDE_BINS:
        return [], []
    return members, centers


def _outer_h(duration_h: float) -> float:
    return max(MIN_OUTER_H, duration_h / 2.0 + GAP_H + EXTRA_OUTER_H)


def _layout(time: np.ndarray, t0: float, duration_h: float) -> _Layout:
    cad = _median_cadence(time)
    half = duration_h / 48.0
    window = np.abs(time - t0) <= half
    nwin = int(window.sum())
    if cad <= 0.0:
        return _empty_layout("window_gap", cad, window, nwin, duration_h)
    if nwin < max(MIN_WINDOW_CADENCES, MIN_WINDOW_FILL * (duration_h / 24.0) / cad):
        return _empty_layout("window_gap", cad, window, nwin, duration_h)
    inner = half + GAP_H / 24.0
    outer = _outer_h(duration_h) / 24.0
    members: list[np.ndarray] = []
    centers: list[float] = []
    nside = 0
    for lo, hi in ((t0 - outer, t0 - inner), (t0 + inner, t0 + outer)):
        m, c = _side_bins(time, lo, hi, cad)
        if m:
            nside += 1
            members.extend(m)
            centers.extend(c)
    if nside == 0:
        return _empty_layout("baseline_gap", cad, window, nwin, duration_h)
    return _Layout(
        "ok",
        cad,
        window,
        nwin,
        float(np.mean(time[window])),
        duration_h,
        tuple(members),
        np.asarray(centers, dtype=np.float64),
        nside,
    )


def _solve(
    t: np.ndarray, v: np.ndarray, keep: np.ndarray, two_sided: bool, tw: float
) -> tuple[float, float, float, np.ndarray]:
    n = int(keep.sum())
    tk, vk = t[keep], v[keep]
    vbar = float(np.mean(vk))
    if two_sided:
        tbar = float(np.mean(tk))
        sxx = float(np.sum((tk - tbar) ** 2))
        slope = float(np.sum((tk - tbar) * (vk - vbar)) / sxx) if sxx > 0.0 else 0.0
        model = vbar + slope * (t - tbar)
        base = vbar + slope * (tw - tbar)
        lev = 1.0 / n + ((tw - tbar) ** 2 / sxx if sxx > 0.0 else 0.0)
        dof = n - 2
    else:
        model = np.full_like(v, vbar)
        base = vbar
        lev = 1.0 / n
        dof = n - 1
    res = v - model
    sd = math.sqrt(float(np.sum(res[keep] ** 2)) / max(dof, 1))
    return base, sd, lev, res


def _fit(layout: _Layout, y: np.ndarray) -> SeriesFit:
    v = np.array([float(np.mean(y[m])) for m in layout.bins])
    t = layout.bin_t
    two_sided = layout.nside == 2
    n = v.size
    keep = np.ones(n, dtype=bool)
    base, sd, lev, res = _solve(t, v, keep, two_sided, layout.tw)
    drop = np.abs(res) > CLIP_SIGMA * sd
    n_drop = int(drop.sum())
    if 1 <= n_drop <= CLIP_MAX_DROP and n - n_drop >= max(CLIP_MIN_KEEP, n - CLIP_MAX_DROP):
        keep = ~drop
        base, sd, lev, res = _solve(t, v, keep, two_sided, layout.tw)
    delta = float(np.mean(y[layout.window])) - base
    nwb = max(layout.duration_h / BIN_H, 1.0)
    sigma = sd * math.sqrt(1.0 / nwb + lev)
    sigma = max(sigma, 1e-9 * (abs(base) + 1.0))
    return SeriesFit(delta, sigma, delta / sigma, base, int(keep.sum()))


def measure_excursion(
    time: np.ndarray, series: Mapping[str, np.ndarray], t0: float, duration_h: float
) -> Excursion:
    t = np.asarray(time, dtype=np.float64)
    lay = _layout(t, t0, duration_h)
    if lay.status != "ok":
        return Excursion(lay.status, 0, 0, lay.nwin, lay.cad_d, {})
    fitted = {name: _fit(lay, np.asarray(y, dtype=np.float64)) for name, y in series.items()}
    nbins = min(f.nbins for f in fitted.values()) if fitted else 0
    return Excursion("ok", lay.nside, nbins, lay.nwin, lay.cad_d, fitted)


def _usable_index(
    time: np.ndarray, columns: Sequence[np.ndarray], quality: np.ndarray | None
) -> np.ndarray:
    ok = np.isfinite(time)
    for c in columns:
        ok &= np.isfinite(c)
    if quality is not None:
        ok &= np.asarray(quality) == 0
    idx = np.flatnonzero(ok)
    return idx[np.argsort(time[idx], kind="stable")]


def _as_float(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def _thresholds_bkg() -> Metrics:
    return {
        "bin_h": BIN_H,
        "gap_h": GAP_H,
        "min_outer_h": MIN_OUTER_H,
        "extra_outer_h": EXTRA_OUTER_H,
        "z_fail": Z_FAIL,
        "r_fail_lo": R_FAIL_LO,
        "r_fail_hi": R_FAIL_HI,
        "z_partial": Z_PARTIAL,
        "r_partial_lo": R_PARTIAL_LO,
        "z_dominant": Z_DOMINANT,
        "dominance_ratio": DOMINANCE_RATIO,
        "edge_gap_d": EDGE_GAP_D,
        "edge_near_h": EDGE_NEAR_H,
        "edge_swing_factor": EDGE_SWING_FACTOR,
    }


def _edge_margin_h(time: np.ndarray, t0: float, duration_h: float) -> tuple[float, str]:
    gaps = np.flatnonzero(np.diff(time) > EDGE_GAP_D)
    starts = np.concatenate(([time[0]], time[gaps + 1]))
    ends = np.concatenate((time[gaps], [time[-1]]))
    d_start = float(np.min(np.abs(starts - t0)))
    d_end = float(np.min(np.abs(ends - t0)))
    outer = _outer_h(duration_h)
    if d_start <= d_end:
        return d_start * 24.0 - outer, "start"
    return d_end * 24.0 - outer, "end"


def _eps(x: float, signed: bool = False) -> str:
    body = f"{abs(x):.0f}" if abs(x) >= 10.0 else f"{abs(x):.2g}"
    if not signed:
        return body
    return ("-" if x < 0.0 else "+") + body


def _bkg_note(reason: str, dflux: float, dbkg: float, zbkg: float, sbkg: float) -> str:
    word, verb = ("rise", "up") if dbkg > 0.0 else ("drop", "down")
    moved = _eps(dbkg, signed=True)
    dip = _eps(dflux)
    sigma = f"{zbkg:+.1f} sigma"
    if reason == "bkg_mirror":
        return (
            f"the dip mirrors a {word} in the sky-background estimate: the background went "
            f"{verb} by {_eps(dbkg)} e/s while the flux went down by {dip} e/s, "
            f"so the star itself did not dim"
        )
    if reason == "partial_mirror":
        return (
            f"part of the dip may mirror a {word} in the sky-background estimate: the "
            f"background went {verb} by {_eps(dbkg)} e/s ({sigma}) while the flux "
            f"went down by {dip} e/s, so a star-centred dip is not confirmed"
        )
    if reason in ("bkg_dominated_pos", "bkg_dominated_neg"):
        return (
            f"the sky-background estimate moved by {moved} e/s ({sigma}) during the event, "
            f"{abs(dbkg) / abs(dflux):.1f} times the {dip} e/s flux dip, "
            f"so the dip cannot be trusted at this level"
        )
    if reason == "edge_ramp":
        return (
            f"the event is within {EDGE_NEAR_H:.0f} h of an orbit start, orbit end or data gap "
            f"where the sky background ramps: it moved by {moved} +/- {_eps(sbkg)} e/s "
            f"against a flux dip of only {dip} e/s, so the dip cannot be separated "
            f"from the background ramp"
        )
    if reason == "no_sap_dip_bkg_moves":
        return (
            f"SAP flux shows no dip ({_eps(dflux, signed=True)} e/s) but the sky-background "
            f"estimate moved by {moved} e/s ({sigma}), so the event is not a star-centred dip"
        )
    return ""


def _classify(dflux: float, dbkg: float, zbkg: float) -> tuple[VettingStatus, str]:
    if dflux < 0.0:
        r = dbkg / (-dflux)
        if zbkg >= Z_FAIL and R_FAIL_LO <= r <= R_FAIL_HI:
            return "fail", "bkg_mirror"
        if zbkg >= Z_PARTIAL and R_PARTIAL_LO <= r <= R_FAIL_HI:
            return "uncertain", "partial_mirror"
        if abs(zbkg) >= Z_DOMINANT and abs(dbkg) > DOMINANCE_RATIO * abs(dflux):
            return "uncertain", "bkg_dominated_pos" if dbkg > 0.0 else "bkg_dominated_neg"
        return "pass", "clean"
    if abs(zbkg) >= Z_DOMINANT:
        return "uncertain", "no_sap_dip_bkg_moves"
    return "pass", "no_sap_dip"


def bkg_excursion(
    event: EventRecord,
    time: np.ndarray,
    sap_flux: np.ndarray | None,
    sap_bkg: np.ndarray | None,
    quality: np.ndarray | None = None,
) -> VettingResult:
    thr = _thresholds_bkg()
    if not _timing_ok(event):
        return _not_run(event, TEST_BKG_EXCURSION, "event time or duration invalid", thr)
    if sap_flux is None or time is None:
        return _not_run(event, TEST_BKG_EXCURSION, "SAP_FLUX is not available", thr)
    if sap_bkg is None:
        return _not_run(event, TEST_BKG_EXCURSION, "SAP_BKG column is not available", thr)
    t_all, f_all, b_all = _as_float(time), _as_float(sap_flux), _as_float(sap_bkg)
    idx = _usable_index(t_all, [f_all], quality)
    if idx.size == 0:
        return _not_run(event, TEST_BKG_EXCURSION, "no usable cadences", thr)
    idx_b = idx[np.isfinite(b_all[idx])]
    if idx_b.size == 0:
        return _result(
            event,
            TEST_BKG_EXCURSION,
            "uncertain",
            metrics={"reason": "no_bkg"},
            thresholds=thr,
            note="the SAP_BKG sky-background estimate has no finite values, so a background "
            "artifact cannot be excluded",
        )
    t, f, b = t_all[idx_b], f_all[idx_b], b_all[idx_b]
    exc = measure_excursion(t, {"flux": f, "bkg": b, "raw": f + b}, event.t0, event.duration_h)
    if exc.status != "ok":
        what = "event window" if exc.status == "window_gap" else "baseline either side"
        return _result(
            event,
            TEST_BKG_EXCURSION,
            "uncertain",
            metrics={"reason": exc.status, "nwin": exc.nwin},
            thresholds=thr,
            note=f"too few good cadences in the {what} to test the sky background "
            f"({exc.status.replace('_', ' ')})",
        )
    ff, fb, fr = exc.fits["flux"], exc.fits["bkg"], exc.fits["raw"]
    dflux, dbkg = ff.delta, fb.delta
    verdict, reason = _classify(dflux, dbkg, fb.z)
    edge_margin, edge_kind = _edge_margin_h(t, event.t0, event.duration_h)
    swing = (abs(dbkg) + 2.0 * fb.sigma) / abs(dflux) if dflux != 0.0 else math.inf
    if (
        verdict == "pass"
        and dflux < 0.0
        and edge_margin <= EDGE_NEAR_H
        and swing > EDGE_SWING_FACTOR
    ):
        verdict, reason = "uncertain", "edge_ramp"
    r: float | None = None
    r_err: float | None = None
    r_up: float | None = None
    r_min: float | None = None
    if dflux < 0.0:
        r = dbkg / (-dflux)
        r_err = fb.sigma / abs(dflux)
        r_up = (dbkg + 2.0 * fb.sigma) / (-dflux)
        r_min = 5.0 * fb.sigma / (-dflux)
    metrics: Metrics = {
        "dFLUX": _num(dflux),
        "sFLUX": _num(ff.sigma),
        "dBKG": _num(dbkg),
        "sBKG": _num(fb.sigma),
        "dRAW": _num(fr.delta),
        "sRAW": _num(fr.sigma),
        "zBKG": _num(fb.z),
        "zFLUX": _num(ff.z),
        "zRAW": _num(fr.z),
        "r": _num(r),
        "r_err": _num(r_err),
        "r_upper95": _num(r_up),
        "min_detectable_r_5sig": _num(r_min),
        "mirror_excluded_2sig": None if r_up is None else bool(r_up < LOW_POWER_R_UPPER),
        "nside": exc.nside,
        "nbins": exc.nbins,
        "nwin": exc.nwin,
        "flux_med": _num(float(np.median(f))),
        "bkg_med": _num(float(np.median(b))),
        "edge_margin_h": _num(edge_margin),
        "edge_kind": edge_kind,
        "bkg_swing_ratio": _num(swing),
        "reason": reason,
    }
    if verdict == "pass":
        note = _pass_note(dflux, dbkg, fb.sigma, r_up, reason)
    else:
        note = _bkg_note(reason, dflux, dbkg, fb.z, fb.sigma)
    return _result(event, TEST_BKG_EXCURSION, verdict, metrics=metrics, thresholds=thr, note=note)


def _pass_note(dflux: float, dbkg: float, sbkg: float, r_up: float | None, reason: str) -> str:
    base = (
        f"the sky-background estimate changed by {_eps(dbkg, signed=True)} +/- {_eps(sbkg)} e/s "
        f"across the event while SAP flux changed by {_eps(dflux, signed=True)} e/s"
    )
    if reason == "no_sap_dip":
        return base + "; the SAP flux shows no dip here and the background is quiet"
    if r_up is not None and r_up >= LOW_POWER_R_UPPER:
        return (
            base + f"; no mirror seen, but the background is too noisy to exclude one "
            f"(mirror ratio below {r_up:.2g} at 2 sigma)"
        )
    return base + "; no sign of a background artifact"


def _thresholds_conc(cfg: SapConcordanceVetConfig | None = None) -> Metrics:
    out: Metrics = {
        "bin_h": BIN_H,
        "gap_h": GAP_H,
        "min_outer_h": MIN_OUTER_H,
        "extra_outer_h": EXTRA_OUTER_H,
        "z_pdcsap_min": CONC_Z_PDC_MIN,
        "fail_fraction": CONC_FAIL_FRACTION,
        "z_fail": CONC_Z_FAIL,
        "partial_fraction": CONC_PARTIAL_FRACTION,
        "z_partial": CONC_Z_PARTIAL,
        "strict": cfg is not None and cfg.strict,
    }
    if cfg is not None:
        out.update(
            {
                "wide_span_d": cfg.wide_span_d,
                "wide_span_durations": cfg.wide_span_durations,
                "wide_baseline_degree": cfg.wide_baseline_degree,
                "wide_fail_fraction": cfg.wide_fail_fraction,
                "wide_fail_sigma": cfg.wide_fail_sigma,
                "model_fail_fraction": cfg.model_fail_fraction,
                "model_fail_sigma": cfg.model_fail_sigma,
                "model_fail_max_fraction": cfg.model_fail_max_fraction,
                "empirical_floor": cfg.empirical_floor,
                "local_ratio_guard": cfg.local_ratio_guard,
                "common_mode_ratio": cfg.common_mode_ratio,
                "common_mode_sigma": cfg.common_mode_sigma,
            }
        )
    return out


def _deficit_z(fraction: float, d_pdc: float, s_pdc: float, d_sap: float, s_sap: float) -> float:
    return (fraction * d_pdc - d_sap) / math.hypot(s_sap, fraction * s_pdc)


@dataclass(frozen=True)
class WideFit:
    depth: float
    depth_sigma: float
    depth_with_step: float
    depth_with_step_sigma: float
    step: float
    step_sigma: float
    n_bins: int
    n_in: int
    n_before: int
    n_after: int
    level: float
    empirical_sigma: float = math.nan
    null_n: int = 0

    @property
    def ambiguity(self) -> float:
        return abs(self.step) / 2.0

    @property
    def sigma(self) -> float:
        return math.hypot(self.depth_with_step_sigma, self.ambiguity)

    @property
    def floor_plain(self) -> float:
        if math.isfinite(self.empirical_sigma):
            return max(self.depth_with_step_sigma, self.empirical_sigma)
        return self.depth_with_step_sigma

    @property
    def floor_sigma(self) -> float:
        return math.hypot(self.floor_plain, self.ambiguity)


def _wide_bins(
    time: np.ndarray, values: np.ndarray, t0: float, span_d: float, cad: float
) -> tuple[np.ndarray, np.ndarray]:
    bin_d = BIN_H / 24.0
    sel = np.flatnonzero((np.abs(time - t0) <= span_d) & np.isfinite(values))
    if sel.size == 0:
        return np.empty(0), np.empty(0)
    index = np.floor((time[sel] - (t0 - span_d)) / bin_d).astype(np.int64)
    n_bins = int(index.max()) + 1
    counts = np.bincount(index, minlength=n_bins).astype(np.float64)
    need = MIN_BIN_FILL * bin_d / cad if cad > 0.0 else 1.0
    keep = counts >= max(need, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        centres = np.bincount(index, weights=time[sel], minlength=n_bins) / np.maximum(counts, 1.0)
        means = np.bincount(index, weights=values[sel], minlength=n_bins) / np.maximum(counts, 1.0)
    return centres[keep], means[keep]


def _solve_wide(
    design: np.ndarray, y: np.ndarray, fit: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coef, *_ = np.linalg.lstsq(design[fit], y[fit], rcond=None)
    residual = y - design @ coef
    dof = max(int(fit.sum()) - design.shape[1], 1)
    scatter = float(np.sum(residual[fit] ** 2)) / dof
    gram = np.linalg.pinv(design[fit].T @ design[fit])
    errors = np.sqrt(np.maximum(np.diag(gram) * scatter, 0.0))
    return coef, errors


def _box_fit(
    tb: np.ndarray, yb: np.ndarray, t0: float, half: float, degree: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
    tau = tb - t0
    inside = np.abs(tau) <= half
    gap = (np.abs(tau) > half) & (np.abs(tau) <= half + GAP_H / 24.0)
    before = tau < -half
    after = tau > half
    n_in, n_before, n_after = int(inside.sum()), int(before.sum()), int(after.sum())
    if n_in < 1 or n_before < MIN_SIDE_BINS or n_after < MIN_SIDE_BINS:
        return None
    fit = ~gap
    box = inside.astype(np.float64)
    step = np.where(before, -0.5, np.where(after, 0.5, 0.0))
    baseline = [np.ones(tb.size)] + [tau**power for power in range(1, max(degree, 1) + 1)]
    plain = np.column_stack([*baseline, box])
    joint = np.column_stack([*baseline, box, step])
    coef_p, err_p = _solve_wide(plain, yb, fit)
    coef_j, err_j = _solve_wide(joint, yb, fit)
    return coef_p, err_p, coef_j, err_j, (int(fit.sum()), n_in, n_before, n_after)


def _null_scatter(
    time: np.ndarray,
    values: np.ndarray,
    t0: float,
    half: float,
    span_d: float,
    cad: float,
    degree: int,
    k: int,
) -> tuple[float, int]:
    if time.size == 0:
        return math.nan, 0
    step = max(span_d / NULL_STEPS_PER_SPAN, NULL_MIN_STEP_D)
    clear = max(span_d, NULL_CLEAR_DURATIONS * 2.0 * half)
    found: list[float] = []
    for centre in np.arange(float(time[0]) + span_d, float(time[-1]) - span_d, step):
        if abs(centre - t0) < clear:
            continue
        tb, yb = _wide_bins(time, values, centre, span_d, cad)
        if tb.size < 2 * MIN_SIDE_BINS + 1:
            continue
        fitted = _box_fit(tb, yb, centre, half, degree)
        if fitted is None:
            continue
        found.append(float(-fitted[2][k]))
    if len(found) < NULL_MIN_WINDOWS:
        return math.nan, len(found)
    sample = np.asarray(found)
    centre_value = float(np.median(sample))
    return MAD_TO_SIGMA * float(np.median(np.abs(sample - centre_value))), len(found)


def wide_fit(
    time: np.ndarray,
    values: np.ndarray,
    t0: float,
    duration_h: float,
    span_d: float,
    level: float | None = None,
    degree: int = 1,
    null: bool = False,
) -> WideFit | None:
    cad = _median_cadence(time)
    tb, yb = _wide_bins(time, values, t0, span_d, cad)
    if tb.size < 2 * MIN_SIDE_BINS + 1:
        return None
    half = duration_h / 48.0
    fitted = _box_fit(tb, yb, t0, half, degree)
    if fitted is None:
        return None
    coef_p, err_p, coef_j, err_j, (n_fit, n_in, n_before, n_after) = fitted
    k = max(degree, 1) + 1
    if level is None:
        level = float(coef_p[0]) if coef_p[0] != 0.0 else 1.0
    scale = PPM / abs(level)
    empirical, null_n = (
        _null_scatter(time, values, t0, half, span_d, cad, degree, k) if null else (math.nan, 0)
    )
    return WideFit(
        depth=float(-coef_p[k]) * scale,
        depth_sigma=float(err_p[k]) * scale,
        depth_with_step=float(-coef_j[k]) * scale,
        depth_with_step_sigma=float(err_j[k]) * scale,
        step=float(coef_j[k + 1]) * scale,
        step_sigma=float(err_j[k + 1]) * scale,
        n_bins=n_fit,
        n_in=n_in,
        n_before=n_before,
        n_after=n_after,
        level=float(level),
        empirical_sigma=empirical * scale if math.isfinite(empirical) else math.nan,
        null_n=null_n,
    )


def _pdc_in_sap_units(pdc: WideFit, sap: WideFit, flfrc: float) -> float:
    return pdc.depth * pdc.level * flfrc / sap.level


def _model_fraction(
    model: WideFit | None, pdc: WideFit | None, sap: WideFit | None, flfrc: float
) -> tuple[float, float]:
    if model is None or pdc is None or sap is None or not pdc.depth > 0.0:
        return math.nan, math.nan
    dip = _pdc_in_sap_units(pdc, sap, flfrc)
    if not dip > 0.0:
        return math.nan, math.nan
    return -model.depth_with_step / dip, model.floor_plain / dip


def _wide_metrics(
    sap: WideFit | None, pdc: WideFit | None, model: WideFit | None, scale: float, flfrc: float
) -> Metrics:
    if sap is None or pdc is None:
        return {"wide_status": "unavailable"}
    fraction, fraction_sigma = _model_fraction(model, pdc, sap, flfrc)
    return {
        "wide_status": "ok",
        "wide_depth_sap_ppm": _num(sap.depth / scale),
        "wide_depth_sap_step_ppm": _num(sap.depth_with_step / scale),
        "wide_sigma_sap_step_ppm": _num(sap.depth_with_step_sigma / scale),
        "wide_depth_pdcsap_ppm": _num(pdc.depth),
        "wide_sigma_pdcsap_ppm": _num(pdc.depth_sigma),
        "wide_step_sap_ppm": _num(sap.step / scale),
        "wide_step_sap_sigma_ppm": _num(sap.step_sigma / scale),
        "wide_step_pdcsap_ppm": _num(pdc.step),
        "wide_step_pdcsap_sigma_ppm": _num(pdc.step_sigma),
        "wide_sigma_sap_ambiguity_ppm": _num(sap.sigma / scale),
        "pdc_model_step_ppm": None if model is None else _num(model.step),
        "pdc_model_bump_ambiguity_sigma_ppm": None if model is None else _num(model.sigma),
        "wide_n_bins": sap.n_bins,
        "wide_ratio": _num(sap.depth_with_step / scale / pdc.depth) if pdc.depth > 0.0 else None,
        "pdc_model_bump_ppm": None if model is None else _num(-model.depth_with_step),
        "pdc_model_bump_sigma_ppm": None if model is None else _num(model.depth_with_step_sigma),
        "pdc_model_bump_empirical_sigma_ppm": None
        if model is None
        else _num(model.empirical_sigma),
        "wide_sigma_sap_empirical_ppm": _num(sap.empirical_sigma / scale),
        "wide_null_n": None if model is None else model.null_n,
        "pdc_model_fraction": _num(fraction),
        "pdc_model_fraction_sigma": _num(fraction_sigma),
    }


def _strict_status(
    cfg: SapConcordanceVetConfig,
    sap: WideFit | None,
    pdc: WideFit | None,
    model: WideFit | None,
    scale: float,
    flfrc: float,
    local_ratio: float | None,
    local_z_sap: float,
) -> tuple[VettingStatus | None, str, Metrics]:
    extra: Metrics = {}
    if sap is None or pdc is None or not pdc.depth_sigma > 0.0:
        return None, "", extra
    z_pdc_wide = pdc.depth / pdc.depth_sigma
    ds, ss = sap.depth_with_step / scale, sap.depth_with_step_sigma / scale
    wide_ratio = ds / pdc.depth if pdc.depth > 0.0 else math.nan
    wide_z_sap = ds / ss if ss > 0.0 else 0.0
    raw_half = math.isfinite(wide_ratio) and wide_ratio >= 1.0 - cfg.model_fail_fraction
    raw_seen = (
        (
            local_ratio is not None
            and local_ratio >= cfg.local_ratio_guard
            and local_z_sap >= CONC_Z_PDC_MIN
        )
        or (
            math.isfinite(wide_ratio)
            and wide_ratio >= cfg.local_ratio_guard
            and wide_z_sap >= CONC_Z_PDC_MIN
        )
        or raw_half
    )
    extra["raw_dip_seen"] = raw_seen
    extra["raw_dip_half"] = raw_half
    z_fail = _deficit_z(cfg.wide_fail_fraction, pdc.depth, pdc.depth_sigma, ds, ss)
    z_fail_plain = _deficit_z(
        cfg.wide_fail_fraction, pdc.depth, pdc.depth_sigma, ds, sap.floor_plain / scale
    )
    z_fail_floor = _deficit_z(
        cfg.wide_fail_fraction, pdc.depth, pdc.depth_sigma, ds, sap.floor_sigma / scale
    )
    extra.update(
        {
            "wide_z_pdcsap": _num(z_pdc_wide),
            "wide_z_deficit": _num(z_fail),
            "wide_z_deficit_empirical": _num(z_fail_floor),
        }
    )
    fraction, fraction_sigma = _model_fraction(model, pdc, sap, flfrc)
    bump_z = math.nan
    bump_z_plain = math.nan
    bump_z_floor = math.nan
    common_z = math.nan
    if model is not None and model.depth_with_step_sigma > 0.0:
        bump_z = -model.depth_with_step / model.depth_with_step_sigma
        bump_z_plain = -model.depth_with_step / model.floor_plain
        bump_z_floor = -model.depth_with_step / model.floor_sigma
    if math.isfinite(fraction) and fraction_sigma > 0.0:
        common_z = ((1.0 - cfg.common_mode_ratio) - fraction) / fraction_sigma
    extra["pdc_model_bump_z"] = _num(bump_z)
    extra["pdc_model_bump_z_empirical"] = _num(bump_z_floor)
    extra["z_common_mode"] = _num(common_z)
    if z_pdc_wide < CONC_Z_PDC_MIN:
        return None, "", extra
    made = (
        math.isfinite(fraction)
        and fraction >= cfg.model_fail_fraction
        and bump_z >= cfg.model_fail_sigma
    )
    absent = z_fail >= cfg.wide_fail_sigma
    removed_bump = made and fraction > cfg.model_fail_max_fraction
    if raw_seen:
        if made:
            return "uncertain", "pdc_made_contradicted", extra
        if absent:
            return "uncertain", "sap_absent_contradicted", extra
    elif removed_bump:
        return "uncertain", "pdc_removed_bump", extra
    elif made and (not cfg.empirical_floor or bump_z_floor >= cfg.model_fail_sigma):
        return "fail", "pdc_made", extra
    elif absent and (not cfg.empirical_floor or z_fail_floor >= cfg.wide_fail_sigma):
        return "fail", "sap_absent_wide", extra
    if made:
        if cfg.empirical_floor and bump_z_plain >= cfg.model_fail_sigma:
            return "uncertain", "pdc_made_ambiguous", extra
        return "uncertain", "pdc_made_ordinary", extra
    if absent:
        if cfg.empirical_floor and z_fail_plain >= cfg.wide_fail_sigma:
            return "uncertain", "sap_absent_ambiguous", extra
        return "uncertain", "sap_absent_ordinary", extra
    if common_z >= cfg.common_mode_sigma:
        return "uncertain", "common_mode", extra
    return None, "", extra


def sap_concordance(
    event: EventRecord,
    time: np.ndarray,
    sap_flux: np.ndarray | None,
    pdcsap_flux: np.ndarray | None,
    quality: np.ndarray | None = None,
    crowdsap: float | None = None,
    cfg: SapConcordanceVetConfig | None = None,
    flfrcsap: float | None = None,
) -> VettingResult:
    thr = _thresholds_conc(cfg)
    if not _timing_ok(event):
        return _not_run(event, TEST_SAP_CONCORDANCE, "event time or duration invalid", thr)
    if sap_flux is None:
        return _not_run(event, TEST_SAP_CONCORDANCE, "SAP_FLUX is not available", thr)
    if pdcsap_flux is None:
        return _not_run(event, TEST_SAP_CONCORDANCE, "PDCSAP_FLUX is not available", thr)
    t_all, s_all, p_all = _as_float(time), _as_float(sap_flux), _as_float(pdcsap_flux)
    idx = _usable_index(t_all, [s_all, p_all], quality)
    if idx.size == 0:
        return _not_run(event, TEST_SAP_CONCORDANCE, "no cadences with both SAP and PDCSAP", thr)
    crowd = crowdsap if crowdsap is not None and math.isfinite(crowdsap) and crowdsap > 0 else None
    t, s, p = t_all[idx], s_all[idx], p_all[idx]
    exc = measure_excursion(t, {"sap": s, "pdc": p}, event.t0, event.duration_h)
    if exc.status != "ok":
        what = "event window" if exc.status == "window_gap" else "baseline either side"
        return _result(
            event,
            TEST_SAP_CONCORDANCE,
            "uncertain",
            metrics={"reason": exc.status, "nwin": exc.nwin},
            thresholds=thr,
            note=f"too few good cadences in the {what} to compare SAP and PDCSAP depths "
            f"({exc.status.replace('_', ' ')})",
        )
    fs, fp = exc.fits["sap"], exc.fits["pdc"]
    scale = crowd if crowd is not None else 1.0
    d_sap = -fs.delta / (fs.baseline * scale) * PPM
    s_sap = fs.sigma / (abs(fs.baseline) * scale) * PPM
    d_pdc = -fp.delta / fp.baseline * PPM
    s_pdc = fp.sigma / abs(fp.baseline) * PPM
    z_pdc = d_pdc / s_pdc
    z_sap = d_sap / s_sap
    ratio = d_sap / d_pdc if d_pdc > 0.0 else None
    z_fail = _deficit_z(CONC_FAIL_FRACTION, d_pdc, s_pdc, d_sap, s_sap)
    z_partial = _deficit_z(CONC_PARTIAL_FRACTION, d_pdc, s_pdc, d_sap, s_sap)
    status: VettingStatus
    if z_pdc < CONC_Z_PDC_MIN:
        status, reason = "uncertain", "pdcsap_dip_weak"
    elif z_fail >= CONC_Z_FAIL:
        status, reason = "fail", "sap_absent"
    elif z_partial >= CONC_Z_PARTIAL:
        status, reason = "uncertain", "sap_shallow"
    else:
        status, reason = "pass", "concordant"
    metrics: Metrics = {
        "depth_sap_ppm": _num(d_sap),
        "depth_pdcsap_ppm": _num(d_pdc),
        "sigma_sap_ppm": _num(s_sap),
        "sigma_pdcsap_ppm": _num(s_pdc),
        "ratio": _num(ratio),
        "z_sap": _num(z_sap),
        "z_pdcsap": _num(z_pdc),
        "z_deficit_fail": _num(z_fail),
        "z_deficit_partial": _num(z_partial),
        "crowdsap": crowd,
        "nside": exc.nside,
        "nbins": exc.nbins,
        "nwin": exc.nwin,
    }
    wide_sap: WideFit | None = None
    wide_pdc: WideFit | None = None
    wide_model: WideFit | None = None
    if cfg is not None:
        flfrc = (
            flfrcsap if flfrcsap is not None and math.isfinite(flfrcsap) and flfrcsap > 0 else 1.0
        )
        span = max(cfg.wide_span_d, cfg.wide_span_durations * event.duration_h / 24.0)
        degree = cfg.wide_baseline_degree
        null = cfg.strict and cfg.empirical_floor and crowd is not None
        wide_sap = wide_fit(t, s, event.t0, event.duration_h, span, degree=degree, null=null)
        wide_pdc = wide_fit(t, p, event.t0, event.duration_h, span, degree=degree)
        if wide_sap is not None:
            wide_model = wide_fit(
                t,
                s - flfrc * p,
                event.t0,
                event.duration_h,
                span,
                level=wide_sap.level,
                degree=degree,
                null=null,
            )
        metrics["wide_span_d"] = span
        metrics["flfrcsap"] = flfrcsap
        metrics.update(_wide_metrics(wide_sap, wide_pdc, wide_model, scale, flfrc))
        if cfg.strict and status != "fail" and crowd is not None:
            strict_status, strict_reason, extra = _strict_status(
                cfg, wide_sap, wide_pdc, wide_model, scale, flfrc, ratio, z_sap
            )
            metrics.update(extra)
            if strict_status == "fail" or (strict_status is not None and status == "pass"):
                status, reason = strict_status, strict_reason
    metrics["reason"] = reason
    note = _conc_note(reason, d_sap, s_sap, d_pdc, s_pdc, ratio, z_pdc, crowd is None, metrics)
    return _result(event, TEST_SAP_CONCORDANCE, status, metrics=metrics, thresholds=thr, note=note)


def _conc_note(
    reason: str,
    d_sap: float,
    s_sap: float,
    d_pdc: float,
    s_pdc: float,
    ratio: float | None,
    z_pdc: float,
    uncorrected: bool,
    metrics: Metrics | None = None,
) -> str:
    depths = (
        f"PDCSAP shows a {d_pdc:.0f} +/- {s_pdc:.0f} ppm dip but the raw SAP flux shows "
        f"{d_sap:.0f} +/- {s_sap:.0f} ppm"
    )
    tail = "; SAP depth not corrected for crowding (CROWDSAP unavailable)" if uncorrected else ""
    found = metrics or {}
    if reason == "sap_absent":
        return (
            f"{depths}, so the dip was introduced by the PDC correction and the star itself did "
            f"not dim by that much" + tail
        )
    if reason == "sap_absent_wide":
        return (
            f"over a wide baseline PDCSAP shows a {_metric(found, 'wide_depth_pdcsap_ppm'):.0f} ppm "
            f"dip but the raw SAP flux, once its {_metric(found, 'wide_step_sap_ppm'):+.0f} ppm "
            f"level change across the event is allowed for, shows only "
            f"{_metric(found, 'wide_depth_sap_step_ppm'):.0f} +/- "
            f"{_metric(found, 'wide_sigma_sap_step_ppm'):.0f} ppm, so the dip was made by the PDC "
            f"correction and is not in the raw light" + tail
        )
    if reason == "pdc_made":
        return (
            f"{_metric(found, 'pdc_model_fraction'):.0%} of the PDCSAP dip is a bump in the PDC "
            f"correction itself (raw minus corrected flux rises by "
            f"{_metric(found, 'pdc_model_bump_ppm'):.0f} +/- "
            f"{_metric(found, 'pdc_model_bump_sigma_ppm'):.0f} ppm across the event), so the "
            f"dip was made by the systematics correction and is not in the raw light" + tail
        )
    if reason == "pdc_removed_bump":
        return (
            f"the PDC correction removed a feature of "
            f"{_metric(found, 'pdc_model_bump_ppm'):.0f} +/- "
            f"{_metric(found, 'pdc_model_bump_sigma_ppm'):.0f} ppm at the event, "
            f"{_metric(found, 'pdc_model_fraction'):.1f} times the PDCSAP dip, so the raw flux had a "
            f"brightening there that the correction took out and the dip underneath can be neither "
            f"confirmed nor shown to be an artifact" + tail
        )
    if reason == "pdc_made_ordinary":
        return (
            f"{_metric(found, 'pdc_model_fraction'):.0%} of the PDCSAP dip is a bump in the PDC "
            f"correction ({_metric(found, 'pdc_model_bump_ppm'):.0f} ppm), but this star's "
            f"correction shows bumps of that size elsewhere too (scatter "
            f"{_metric(found, 'pdc_model_bump_empirical_sigma_ppm'):.0f} ppm over "
            f"{_metric(found, 'wide_null_n'):.0f} other windows), so the dip cannot be trusted "
            f"but is not shown to be an artifact" + tail
        )
    if reason == "pdc_made_ambiguous":
        return (
            f"{_metric(found, 'pdc_model_fraction'):.0%} of the PDCSAP dip is a bump in the PDC "
            f"correction ({_metric(found, 'pdc_model_bump_ppm'):.0f} ppm), but the correction "
            f"also changes level by {_metric(found, 'pdc_model_step_ppm'):+.0f} ppm across the "
            f"event and a level change can masquerade as a box of up to half its size, so the "
            f"dip cannot be trusted but is not shown to be an artifact" + tail
        )
    if reason == "sap_absent_ambiguous":
        return (
            f"over a wide baseline the raw SAP flux shows only "
            f"{_metric(found, 'wide_depth_sap_step_ppm'):.0f} ppm of the "
            f"{_metric(found, 'wide_depth_pdcsap_ppm'):.0f} ppm PDCSAP dip, but the raw flux "
            f"changes level by {_metric(found, 'wide_step_sap_ppm'):+.0f} ppm across the event "
            f"and a level change can masquerade as a box of up to half its size, so the raw "
            f"light neither confirms nor excludes the dip" + tail
        )
    if reason in ("pdc_made_contradicted", "sap_absent_contradicted"):
        return (
            f"over a wide baseline the PDC correction or the raw flux suggests the dip is partly "
            f"made by the correction, but close to the event the raw SAP flux shows the dip at "
            f"{(ratio if ratio is not None else 0.0):.0%} of the PDCSAP depth, so the two views "
            f"disagree and the dip is neither confirmed nor shown to be an artifact" + tail
        )
    if reason == "sap_absent_ordinary":
        return (
            f"over a wide baseline the raw SAP flux shows only "
            f"{_metric(found, 'wide_depth_sap_step_ppm'):.0f} ppm of the "
            f"{_metric(found, 'wide_depth_pdcsap_ppm'):.0f} ppm PDCSAP dip, but the raw flux of "
            f"this star wanders by {_metric(found, 'wide_sigma_sap_empirical_ppm'):.0f} ppm on "
            f"that scale, so the raw light neither confirms nor excludes the dip" + tail
        )
    if reason == "common_mode":
        removed = -_metric(found, "pdc_model_fraction")
        return (
            f"the PDC correction removed a dip of {removed:.0%} of the PDCSAP depth from the raw "
            f"flux (raw SAP dip {d_sap:.0f} +/- {s_sap:.0f} ppm against PDCSAP "
            f"{d_pdc:.0f} +/- {s_pdc:.0f} ppm), which marks a detector-wide systematic that PDC "
            f"only partly removed rather than the star dimming" + tail
        )
    if reason == "sap_shallow":
        return f"{depths}, so the SAP flux only partly confirms the dip" + tail
    if reason == "pdcsap_dip_weak":
        return (
            f"the local-baseline measurement finds only {d_pdc:.0f} +/- {s_pdc:.0f} ppm "
            f"({z_pdc:.1f} sigma) in PDCSAP, too weak to compare with SAP" + tail
        )
    shown = "n/a" if ratio is None else f"{ratio:.2f}"
    return (
        f"the dip is present in both products: {d_sap:.0f} +/- {s_sap:.0f} ppm in SAP and "
        f"{d_pdc:.0f} +/- {s_pdc:.0f} ppm in PDCSAP (ratio {shown})" + tail
    )


def _metric(metrics: Metrics, key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return math.nan
    return float(value)


@dataclass(frozen=True)
class LightCurveColumns:
    time: np.ndarray | None
    sap: np.ndarray | None
    pdcsap: np.ndarray | None
    bkg: np.ndarray | None
    quality: np.ndarray | None
    crowdsap: float | None
    flfrcsap: float | None = None
    pos_corr1: np.ndarray | None = None
    pos_corr2: np.ndarray | None = None


_Columns = LightCurveColumns


def _column(data: Any, name: str) -> np.ndarray | None:
    if name not in data.names:
        return None
    return np.asarray(data[name])


def _float_column(data: Any, name: str) -> np.ndarray | None:
    column = _column(data, name)
    return None if column is None else np.array(column, dtype=np.float64)


def _header_number(header: Any, key: str) -> float | None:
    value = header.get(key)
    return _num(value) if isinstance(value, int | float) else None


def read_light_curve_columns(path: Path) -> LightCurveColumns:
    with fits.open(path, memmap=False) as hdul:
        try:
            hdu = hdul["LIGHTCURVE"]
        except KeyError:
            hdu = hdul[1]
        data = hdu.data
        header = hdu.header
        quality = _column(data, "QUALITY")
        return LightCurveColumns(
            _float_column(data, "TIME"),
            _float_column(data, "SAP_FLUX"),
            _float_column(data, "PDCSAP_FLUX"),
            _float_column(data, "SAP_BKG"),
            None if quality is None else np.array(quality),
            _header_number(header, "CROWDSAP"),
            _header_number(header, "FLFRCSAP"),
            _float_column(data, "POS_CORR1"),
            _float_column(data, "POS_CORR2"),
        )


_read_columns = read_light_curve_columns


def _not_run_rows(events: Sequence[EventRecord], note: str) -> list[VettingResult]:
    rows: list[VettingResult] = []
    for event in events:
        rows.append(_not_run(event, TEST_BKG_EXCURSION, note, _thresholds_bkg()))
        rows.append(_not_run(event, TEST_SAP_CONCORDANCE, note, _thresholds_conc()))
    return rows


def background_rows(
    events: Sequence[EventRecord],
    path: Path | str | None,
    cfg: SapConcordanceVetConfig | None = None,
) -> list[VettingResult]:
    if not events:
        return []
    if path is None or not Path(path).is_file():
        return _not_run_rows(events, "SPOC light-curve file is missing")
    try:
        cols = _read_columns(Path(path))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        log.warning("background.read_failed", path=str(path), error=str(exc))
        return _not_run_rows(events, f"SPOC light-curve file could not be read ({exc})")
    if cols.time is None:
        return _not_run_rows(events, "TIME column is missing from the light-curve file")
    if cols.quality is None:
        return _not_run_rows(events, "QUALITY column is missing from the light-curve file")
    rows: list[VettingResult] = []
    for event in events:
        if cols.sap is None:
            rows.append(
                _not_run(event, TEST_BKG_EXCURSION, "SAP_FLUX column is missing", _thresholds_bkg())
            )
        else:
            rows.append(bkg_excursion(event, cols.time, cols.sap, cols.bkg, cols.quality))
        rows.append(
            sap_concordance(
                event,
                cols.time,
                cols.sap,
                cols.pdcsap,
                cols.quality,
                cols.crowdsap,
                cfg,
                cols.flfrcsap,
            )
        )
    return rows
