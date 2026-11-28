from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from solo.config import FluxRecoveryVetConfig
from solo.models import EventRecord
from solo.models.vetting import MetricValue, VettingResult, VettingStatus
from solo.stages.s4_vetting.ensemble import Ensemble

__all__ = ["TEST_FLUX_RECOVERY", "TEST_VERSION", "flux_recovery", "recovery_rows"]

TIER = 0
TEST_VERSION = "1"
TEST_FLUX_RECOVERY = "flux_recovery"

HOURS_PER_DAY = 24.0
PPM = 1.0e6
MAD_TO_SIGMA = 1.4826
MIN_SEGMENT_BINS = 2

Metrics = dict[str, MetricValue]


@dataclass(frozen=True)
class Level:
    offset: float
    sigma: float
    null_median: float
    null_sigma: float
    n_null: int
    fill_before: float
    fill_after: float

    @property
    def excess(self) -> float:
        return self.offset - self.null_median

    @property
    def z(self) -> float:
        scale = math.hypot(self.sigma, self.null_sigma)
        if not (math.isfinite(self.excess) and math.isfinite(scale) and scale > 0.0):
            return math.nan
        return self.excess / scale


class _Sums:
    def __init__(self, time: np.ndarray, values: np.ndarray) -> None:
        ok = np.isfinite(values)
        self.time = time
        self.total = np.concatenate(([0.0], np.cumsum(np.where(ok, values, 0.0))))
        self.square = np.concatenate(([0.0], np.cumsum(np.where(ok, values * values, 0.0))))
        self.count = np.concatenate(([0], np.cumsum(ok.astype(np.int64))))

    def segment(self, lo: float, hi: float) -> tuple[float, float, int]:
        a = int(np.searchsorted(self.time, lo))
        b = int(np.searchsorted(self.time, hi, side="right"))
        n = int(self.count[b] - self.count[a])
        if n < MIN_SEGMENT_BINS:
            return math.nan, math.nan, n
        mean = float(self.total[b] - self.total[a]) / n
        var = max(float(self.square[b] - self.square[a]) / n - mean * mean, 0.0) * n / (n - 1)
        return mean, math.sqrt(var / n), n


def _offset(
    sums: _Sums, t1: float, t4: float, gap_d: float, base_d: float
) -> tuple[float, float, int, int]:
    before = sums.segment(t1 - gap_d - base_d, t1 - gap_d)
    after = sums.segment(t4 + gap_d, t4 + gap_d + base_d)
    if not (math.isfinite(before[0]) and math.isfinite(after[0])):
        return math.nan, math.nan, before[2], after[2]
    return after[0] - before[0], math.hypot(before[1], after[1]), before[2], after[2]


def measure_level(
    time: np.ndarray,
    values: np.ndarray,
    t0: float,
    duration_h: float,
    bin_d: float,
    cfg: FluxRecoveryVetConfig,
) -> Level:
    sums = _Sums(time, values)
    gap_d = cfg.gap_h / HOURS_PER_DAY
    dur_d = duration_h / HOURS_PER_DAY
    half = dur_d / 2.0
    base_d = max(cfg.min_baseline_d, dur_d)
    offset, sigma, n_before, n_after = _offset(sums, t0 - half, t0 + half, gap_d, base_d)
    expected = max(base_d / bin_d, 1.0)
    t_lo, t_hi = float(time[0]), float(time[-1])
    clear = 2.0 * base_d + half + gap_d
    found: list[float] = []
    for centre in np.arange(
        t_lo + base_d + gap_d + half, t_hi - base_d - gap_d - half, cfg.null_step_d
    ):
        if abs(centre - t0) < clear:
            continue
        other, _, a, b = _offset(sums, centre - half, centre + half, gap_d, base_d)
        if math.isfinite(other) and a >= cfg.fill_min * expected and b >= cfg.fill_min * expected:
            found.append(other)
    if len(found) >= cfg.null_min_windows:
        sample = np.asarray(found)
        null_median = float(np.median(sample))
        null_sigma = MAD_TO_SIGMA * float(np.median(np.abs(sample - null_median)))
    else:
        null_median, null_sigma = math.nan, math.nan
    return Level(
        offset, sigma, null_median, null_sigma, len(found), n_before / expected, n_after / expected
    )


def _thresholds(cfg: FluxRecoveryVetConfig) -> Metrics:
    return {
        "min_baseline_d": cfg.min_baseline_d,
        "gap_h": cfg.gap_h,
        "fill_min": cfg.fill_min,
        "fraction": cfg.fraction,
        "fail_sigma": cfg.fail_sigma,
        "uncertain_sigma": cfg.uncertain_sigma,
        "null_min_windows": cfg.null_min_windows,
    }


def _clean(value: object) -> MetricValue:
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def _result(
    event: EventRecord, status: VettingStatus, metrics: Metrics, thresholds: Metrics, note: str
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=TEST_FLUX_RECOVERY,
        status=status,
        metrics={k: _clean(v) for k, v in metrics.items()},
        thresholds=thresholds,
        note=note,
        test_version=TEST_VERSION,
    )


def _metrics(name: str, level: Level, depth_ppm: float) -> Metrics:
    fraction = -level.excess / depth_ppm if depth_ppm > 0.0 else math.nan
    return {
        f"{name}_offset_ppm": level.offset,
        f"{name}_sigma_ppm": level.sigma,
        f"{name}_null_median_ppm": level.null_median,
        f"{name}_null_sigma_ppm": level.null_sigma,
        f"{name}_n_null": level.n_null,
        f"{name}_excess_ppm": level.excess,
        f"{name}_fraction": fraction,
        f"{name}_z": level.z,
    }


def _judge(level: Level, depth_ppm: float, cfg: FluxRecoveryVetConfig) -> tuple[bool, bool, bool]:
    z = level.z
    if not math.isfinite(z) or depth_ppm <= 0.0:
        return False, False, False
    fraction = -level.excess / depth_ppm
    strong = fraction >= cfg.fraction and z <= -cfg.fail_sigma
    weak = fraction >= cfg.fraction and z <= -cfg.uncertain_sigma
    return True, strong, weak


def _hours(value_d: float) -> float:
    return value_d * HOURS_PER_DAY


def flux_recovery(
    event: EventRecord,
    time: np.ndarray,
    pdc: np.ndarray,
    sap_relative: np.ndarray,
    bin_d: float,
    cfg: FluxRecoveryVetConfig,
) -> VettingResult:
    thr = _thresholds(cfg)
    if not (math.isfinite(event.t0) and math.isfinite(event.duration_h) and event.duration_h > 0.0):
        return _result(event, "not_run", {}, thr, "event time or duration invalid")
    depth = float(event.depth_ppm)
    corrected = measure_level(time, pdc, event.t0, event.duration_h, bin_d, cfg)
    raw = measure_level(time, sap_relative, event.t0, event.duration_h, bin_d, cfg)
    base_d = max(cfg.min_baseline_d, event.duration_h / HOURS_PER_DAY)
    metrics: Metrics = {
        "baseline_h": _hours(base_d),
        "fill_before": corrected.fill_before,
        "fill_after": corrected.fill_after,
        **_metrics("pdcsap", corrected, depth),
        **_metrics("sap", raw, depth),
    }
    observed = corrected.fill_before >= cfg.fill_min and corrected.fill_after >= cfg.fill_min
    usable_c, strong_c, weak_c = _judge(corrected, depth, cfg)
    usable_r, strong_r, weak_r = _judge(raw, depth, cfg)
    hours = _hours(base_d)
    if not observed:
        status: VettingStatus = "uncertain"
        reason = "egress_unobserved"
        note = (
            f"the light curve covers only {corrected.fill_before:.0%} of the {hours:.0f} h before "
            f"the dip and {corrected.fill_after:.0%} of the {hours:.0f} h after it (at least "
            f"{cfg.fill_min:.0%} of each is needed), so whether the star returned to its previous "
            f"level cannot be judged"
        )
    elif usable_c and usable_r and strong_c and strong_r:
        status, reason = "fail", "no_recovery"
        note = (
            f"after the dip the star stays {-corrected.excess:.0f} ppm "
            f"({-corrected.excess / depth:.0%} of the dip) below its level before it in the "
            f"corrected flux and {-raw.excess:.0f} ppm ({-raw.excess / depth:.0%}) in the raw "
            f"flux relative to the detector, over the {hours:.0f} h after it ({-corrected.z:.1f} "
            f"and {-raw.z:.1f} sigma against this star's own level changes), so the dip never "
            f"ended: a transit returns to its previous brightness, a level change does not"
        )
    elif not (usable_c and usable_r):
        status, reason = "uncertain", "no_null"
        note = (
            f"too few comparison windows in this star's light curve ({corrected.n_null} corrected, "
            f"{raw.n_null} raw; {cfg.null_min_windows} needed) to judge whether the level change "
            f"across the dip is unusual"
        )
    elif weak_c or weak_r:
        status, reason = "uncertain", "partial_recovery"
        which = "corrected" if weak_c else "raw"
        level = corrected if weak_c else raw
        note = (
            f"after the dip the {which} flux stays {-level.excess:.0f} ppm "
            f"({-level.excess / depth:.0%} of the dip) below its level before it over the next "
            f"{hours:.0f} h ({-level.z:.1f} sigma), so the dip may not have ended; not clear "
            f"enough in both the corrected and the raw flux to call it a level change"
        )
    else:
        status, reason = "pass", "recovered"
        note = (
            f"the star returned to its previous level after the dip: the corrected flux sits "
            f"{corrected.excess:+.0f} ppm and the raw flux {raw.excess:+.0f} ppm from the level "
            f"before it over the {hours:.0f} h after it, against a dip of {depth:.0f} ppm"
        )
    metrics["reason"] = reason
    return _result(event, status, metrics, thr, note)


def _reference(ensemble: Ensemble, camera: int, ccd: int, cfg: FluxRecoveryVetConfig) -> np.ndarray:
    members = ensemble.ccd_members(camera, ccd)
    quiet = members[
        (ensemble.tmag[members] < cfg.quiet_tmag)
        & (ensemble.crowdsap[members] > cfg.quiet_crowdsap)
    ]
    chosen = quiet if quiet.size >= cfg.min_quiet_stars else members
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty time bins: NaN is right
        return np.nanmedian(ensemble.sap[chosen], axis=0)


def recovery_rows(
    events: Sequence[EventRecord], ensemble: Ensemble | None, cfg: FluxRecoveryVetConfig
) -> dict[str, VettingResult]:
    thr = _thresholds(cfg)
    out: dict[str, VettingResult] = {}
    if not cfg.enabled:
        for event in events:
            out[event.event_id] = _result(
                event, "not_run", {}, thr, "the flux-recovery check is switched off"
            )
        return out
    if ensemble is None:
        for event in events:
            out[event.event_id] = _result(
                event, "not_run", {}, thr, "the sector ensemble of light curves is unavailable"
            )
        return out
    references: dict[tuple[int, int], np.ndarray] = {}
    series: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    time = ensemble.time
    bin_d = float(ensemble.bin_d)
    for event in events:
        own = ensemble.index_of(event.tic_id)
        if own is None:
            out[event.event_id] = _result(
                event, "not_run", {}, thr, "the star is not in the sector ensemble"
            )
            continue
        if event.tic_id not in series:
            key = (int(ensemble.camera[own]), int(ensemble.ccd[own]))
            if key not in references:
                references[key] = _reference(ensemble, key[0], key[1], cfg)
            pdc = (ensemble.pdc[own] - 1.0) * PPM
            sap = (ensemble.sap[own] - references[key]) * PPM
            series[event.tic_id] = (pdc, sap)
        pdc, sap = series[event.tic_id]
        out[event.event_id] = flux_recovery(event, time, pdc, sap, bin_d, cfg)
    return out
