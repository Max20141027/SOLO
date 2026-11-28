from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from solo.config import CodipVetConfig
from solo.logging import get_logger
from solo.models import EventRecord
from solo.models.vetting import MetricValue, VettingResult, VettingStatus
from solo.stages.s4_vetting.ensemble import (
    MAD_TO_SIGMA,
    MIN_BIN_FILL,
    Ensemble,
    box_statistic,
    flank_offset,
)

log = get_logger(__name__)

__all__ = ["TEST_CODIP", "TEST_VERSION", "codip_rows"]

TIER = 0
TEST_VERSION = "1"
TEST_CODIP = "codip"
HOURS_PER_DAY = 24.0
PPM = 1.0e6
GAP_BINS = 2
MIN_FLANK_BINS = 6
MIN_VALID_FRACTION = 0.5
MIN_LOCAL_STARS = 5
LOCAL_MAX_CROWDING = 0.2
MIN_NULL_BINS = 50
DEG_PER_RAD = 180.0 / math.pi

Metrics = dict[str, MetricValue]


@dataclass(frozen=True)
class _Group:
    camera: int
    ccd: int
    width: int
    members: np.ndarray
    stat_sap: np.ndarray
    z_sap: np.ndarray
    stat_pdc: np.ndarray
    z_pdc: np.ndarray
    valid: np.ndarray
    frac_pdc: np.ndarray
    frac_abs: np.ndarray
    frac_sap: np.ndarray
    null_bins: np.ndarray


def _num(x: float | None) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _thresholds(cfg: CodipVetConfig) -> Metrics:
    return {
        "z_sigma": cfg.z_sigma,
        "min_stars": cfg.min_stars,
        "flank_cap_bins": cfg.flank_cap_bins,
        "null_percentile": cfg.null_percentile,
        "uncertain_fraction": cfg.uncertain_fraction,
        "sap_uncertain_fraction": cfg.sap_uncertain_fraction,
        "local_stars": cfg.local_stars,
        "local_radius_deg": cfg.local_radius_deg,
        "local_fail_ratio": cfg.local_fail_ratio,
        "local_fail_sigma": cfg.local_fail_sigma,
        "local_uncertain_sigma": cfg.local_uncertain_sigma,
        "local_fail_at_edge": cfg.local_fail_at_edge,
    }


def _result(
    event: EventRecord, status: VettingStatus, metrics: Metrics, thresholds: Metrics, note: str
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=TEST_CODIP,
        status=status,
        metrics={k: _clean(v) for k, v in metrics.items()},
        thresholds=thresholds,
        note=note,
        test_version=TEST_VERSION,
    )


def _clean(value: object) -> MetricValue:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return _num(float(value))
    return str(value)


def _width_bins(duration_h: float, bin_d: float) -> int:
    return max(1, round(duration_h / HOURS_PER_DAY / bin_d))


def _fractions(z: np.ndarray, valid: np.ndarray, sigma: float, both: bool) -> np.ndarray:
    hit = (np.abs(z) >= sigma) if both else (z >= sigma)
    hit &= valid
    count = valid.sum(axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, hit.sum(axis=0) / np.maximum(count, 1.0), np.nan)


def _flank(width: int, cfg: CodipVetConfig) -> int:
    return int(min(max(MIN_FLANK_BINS, width), cfg.flank_cap_bins))


def _interior(coverage: np.ndarray, width: int, flank: int) -> np.ndarray:
    offset = flank_offset(width, GAP_BINS, flank)
    half = flank // 2
    covered = (coverage >= MIN_VALID_FRACTION).astype(np.int64)
    csum = np.concatenate(([0], np.cumsum(covered)))
    n = coverage.size
    idx = np.arange(n)
    out = np.ones(n, dtype=bool)
    for centre in (idx - offset, idx + offset):
        lo, hi = centre - half, centre - half + flank
        inside = (lo >= 0) & (hi <= n)
        lo_c, hi_c = np.clip(lo, 0, n), np.clip(hi, 0, n)
        filled = csum[hi_c] - csum[lo_c]
        out &= inside & (filled >= MIN_BIN_FILL * flank)
    return out


def _group(ensemble: Ensemble, camera: int, ccd: int, width: int, cfg: CodipVetConfig) -> _Group:
    members = ensemble.ccd_members(camera, ccd)
    flank = _flank(width, cfg)
    stat_sap, z_sap = box_statistic(ensemble.sap[members], width, GAP_BINS, flank)
    stat_pdc, z_pdc = box_statistic(ensemble.pdc[members], width, GAP_BINS, flank)
    valid = np.isfinite(z_pdc) & np.isfinite(z_sap)
    frac_pdc = _fractions(z_pdc, valid, cfg.z_sigma, both=False)
    frac_abs = _fractions(z_pdc, valid, cfg.z_sigma, both=True)
    frac_sap = _fractions(z_sap, valid, cfg.z_sigma, both=False)
    coverage = np.isfinite(ensemble.pdc[members]).mean(axis=0)
    enough = valid.sum(axis=0) >= MIN_VALID_FRACTION * max(members.size, 1)
    enough &= _interior(coverage, width, flank)
    return _Group(
        camera,
        ccd,
        width,
        members,
        stat_sap,
        z_sap,
        stat_pdc,
        z_pdc,
        valid,
        frac_pdc,
        frac_abs,
        frac_sap,
        np.flatnonzero(enough),
    )


def _null(values: np.ndarray, bins: np.ndarray, percentile: float) -> tuple[float, float]:
    sample = values[bins]
    sample = sample[np.isfinite(sample)]
    if sample.size < MIN_NULL_BINS:
        return math.nan, math.nan
    return float(np.median(sample)), float(np.percentile(sample, percentile))


def _without(fraction: float, n_valid: int, own_hit: bool) -> float:
    if not math.isfinite(fraction) or n_valid <= 1:
        return math.nan
    return (fraction * n_valid - (1.0 if own_hit else 0.0)) / (n_valid - 1)


def _separation_deg(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    r0, d0 = math.radians(ra0), math.radians(dec0)
    r, d = np.radians(ra), np.radians(dec)
    a = np.sin((d - d0) / 2.0) ** 2 + math.cos(d0) * np.cos(d) * np.sin((r - r0) / 2.0) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))) * DEG_PER_RAD


def _local(
    group: _Group, ensemble: Ensemble, own: int, j: int, cfg: CodipVetConfig
) -> dict[str, float | int]:
    out: dict[str, float | int] = {"local_n": 0}
    ra0, dec0 = float(ensemble.ra_deg[own]), float(ensemble.dec_deg[own])
    if not (math.isfinite(ra0) and math.isfinite(dec0)):
        return out
    members = group.members
    sep = _separation_deg(ra0, dec0, ensemble.ra_deg[members], ensemble.dec_deg[members])
    crowd = ensemble.crowdsap[members]
    usable = (
        (members != own)
        & np.isfinite(sep)
        & (sep <= cfg.local_radius_deg)
        & group.valid[:, j]
        & (~np.isfinite(crowd) | (crowd >= 1.0 - LOCAL_MAX_CROWDING))
    )
    order = np.flatnonzero(usable)
    order = order[np.argsort(sep[order], kind="stable")][: cfg.local_stars]
    n = int(order.size)
    out["local_n"] = n
    if n < MIN_LOCAL_STARS:
        return out
    out["local_max_sep_deg"] = float(sep[order].max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        series_pdc = np.nanmedian(group.stat_pdc[order], axis=0)
        series_sap = np.nanmedian(group.stat_sap[order], axis=0)
    for name, series in (("pdc", series_pdc), ("sap", series_sap)):
        finite = series[group.null_bins]
        finite = finite[np.isfinite(finite)]
        value = float(series[j]) if np.isfinite(series[j]) else math.nan
        out[f"local_median_depth_{name}_ppm"] = value * PPM
        if finite.size >= MIN_NULL_BINS and math.isfinite(value):
            centre = float(np.median(finite))
            spread = MAD_TO_SIGMA * float(np.median(np.abs(finite - centre)))
            out[f"local_z_{name}"] = (value - centre) / spread if spread > 0.0 else math.nan
    out["local_frac_pdc"] = float(np.mean(group.z_pdc[order, j] >= cfg.z_sigma))
    return out


def _two_sided(values: np.ndarray, j: int, width: int, flank: int) -> bool:
    offset = flank_offset(width, GAP_BINS, flank)
    half = flank // 2
    n = values.size
    for centre in (j - offset, j + offset):
        lo, hi = centre - half, centre - half + flank
        if lo < 0 or hi > n:
            return False
        if int(np.isfinite(values[lo:hi]).sum()) < MIN_BIN_FILL * flank:
            return False
    return True


def _decide(
    m: dict[str, float | int | str | None], cfg: CodipVetConfig
) -> tuple[VettingStatus, str]:
    status, reason = _decide_shared(m, cfg)
    if status == "pass" or m.get("two_sided", True):
        return status, reason
    if reason == "local" and cfg.local_fail_at_edge:
        return status, reason
    return "uncertain", "edge"


def _decide_shared(
    m: dict[str, float | int | str | None], cfg: CodipVetConfig
) -> tuple[VettingStatus, str]:
    frac_abs = float(m.get("frac_pdc_abs") or 0.0)
    null_high = m.get("null_high_pdc_abs")
    frac_sap = float(m.get("frac_sap") or 0.0)
    ratio_pdc = m.get("local_ratio_pdc")
    ratio_sap = m.get("local_ratio_sap")
    z_local_pdc = float(m.get("local_z_pdc") or 0.0)
    z_local_sap = float(m.get("local_z_sap") or 0.0)
    local_strong = (
        isinstance(ratio_pdc, float)
        and ratio_pdc >= cfg.local_fail_ratio
        and z_local_pdc >= cfg.local_fail_sigma
    )
    local_weak = (
        isinstance(ratio_pdc, float)
        and ratio_pdc >= cfg.local_fail_ratio
        and z_local_pdc >= cfg.local_uncertain_sigma
    ) or (
        isinstance(ratio_sap, float)
        and ratio_sap >= cfg.local_fail_ratio
        and z_local_sap >= cfg.local_fail_sigma
    )
    if local_strong:
        return "fail", "local"
    elevated = (
        isinstance(null_high, float)
        and frac_abs >= cfg.uncertain_fraction
        and frac_abs >= null_high
    )
    if elevated:
        return "uncertain", "ccd_elevated"
    if local_weak:
        return "uncertain", "local_partial"
    if frac_sap >= cfg.sap_uncertain_fraction:
        return "uncertain", "sap_common_mode"
    return "pass", "clean"


def _note(reason: str, m: Mapping[str, float | int | str | None]) -> str:
    n = int(m.get("n_stars") or 0)
    frac_abs = float(m.get("frac_pdc_abs") or 0.0)
    null_abs = m.get("null_median_pdc_abs")
    null_text = f"{float(null_abs):.1%}" if isinstance(null_abs, float) else "n/a"
    frac_sap = float(m.get("frac_sap") or 0.0)
    local_n = int(m.get("local_n") or 0)
    ratio = m.get("local_ratio_sap")
    ratio_text = f"{float(ratio):.0%}" if isinstance(ratio, float) else "n/a"
    base = (
        f"{frac_abs:.1%} of the {n} other stars on camera {m.get('camera')} CCD {m.get('ccd')} "
        f"show a significant same-length feature at this time in PDCSAP (usual {null_text}), "
        f"{frac_sap:.0%} dip in the raw SAP flux"
    )
    if reason == "local":
        return (
            f"{base}; the {local_n} nearest uncrowded stars dip by {ratio_text} of the target's "
            f"raw depth at the same time, so the dip belongs to that region of the detector"
        )
    if reason == "edge":
        return (
            f"{base}; the box touches a data edge where many stars ramp, so the shared feature "
            f"cannot be separated from the edge systematics"
        )
    if reason == "ccd_elevated":
        return (
            f"{base}; that share is above the sector's 99th percentile, so a detector-wide "
            f"systematic is not excluded"
        )
    if reason == "local_partial":
        return (
            f"{base}; the {local_n} nearest stars show a same-time dip of {ratio_text} of the "
            f"target's depth in one product, so a regional systematic is not excluded"
        )
    if reason == "sap_common_mode":
        return (
            f"{base}; the raw flux of most stars dips at this moment (a pointing or detector "
            f"episode), so a detector-wide systematic is not excluded"
        )
    return f"{base}; no sign that other stars share the dip"


def codip_rows(
    events: Sequence[EventRecord], ensemble: Ensemble | None, cfg: CodipVetConfig
) -> dict[str, VettingResult]:
    thr = _thresholds(cfg)
    out: dict[str, VettingResult] = {}
    if not cfg.enabled:
        for event in events:
            out[event.event_id] = _result(
                event, "not_run", {}, thr, "the same-detector co-dip check is switched off"
            )
        return out
    if ensemble is None:
        for event in events:
            out[event.event_id] = _result(
                event, "not_run", {}, thr, "the sector ensemble of light curves is unavailable"
            )
        return out
    grouped: dict[tuple[int, int, int], list[tuple[EventRecord, int]]] = {}
    for event in events:
        own = ensemble.index_of(event.tic_id)
        if (
            own is None
            or not math.isfinite(event.t0)
            or not math.isfinite(event.duration_h)
            or event.duration_h <= 0.0
        ):
            note = (
                "the star is not in the sector ensemble"
                if own is None
                else "event time or duration invalid"
            )
            out[event.event_id] = _result(event, "not_run", {}, thr, note)
            continue
        camera, ccd = int(ensemble.camera[own]), int(ensemble.ccd[own])
        width = _width_bins(event.duration_h, ensemble.bin_d)
        grouped.setdefault((camera, ccd, width), []).append((event, own))
    for (camera, ccd, width), members in sorted(grouped.items()):
        group = _group(ensemble, camera, ccd, width, cfg)
        for event, own in members:
            out[event.event_id] = _one(event, ensemble, group, own, cfg, thr)
        del group
    return out


def _one(
    event: EventRecord,
    ensemble: Ensemble,
    group: _Group,
    own: int,
    cfg: CodipVetConfig,
    thr: Metrics,
) -> VettingResult:
    j = int(np.argmin(np.abs(ensemble.time - event.t0)))
    row = int(np.flatnonzero(group.members == own)[0])
    n_valid = int(group.valid[:, j].sum())
    metrics: dict[str, float | int | str | None] = {
        "camera": group.camera,
        "ccd": group.ccd,
        "width_bins": group.width,
        "bin_btjd": float(ensemble.time[j]),
        "n_stars": n_valid - (1 if group.valid[row, j] else 0),
        "n_ccd": int(group.members.size),
    }
    if n_valid - 1 < cfg.min_stars:
        metrics["reason"] = "too_few_stars"
        return _result(
            event,
            "not_run",
            metrics,
            thr,
            f"only {n_valid - 1} other stars on camera {group.camera} CCD {group.ccd} have a "
            f"usable measurement at this time",
        )
    own_valid = bool(group.valid[row, j])
    z_own_pdc = float(group.z_pdc[row, j]) if own_valid else math.nan
    z_own_sap = float(group.z_sap[row, j]) if own_valid else math.nan
    hits = {
        "frac_pdc": (group.frac_pdc, own_valid and z_own_pdc >= cfg.z_sigma, False),
        "frac_pdc_abs": (group.frac_abs, own_valid and abs(z_own_pdc) >= cfg.z_sigma, True),
        "frac_sap": (group.frac_sap, own_valid and z_own_sap >= cfg.z_sigma, False),
    }
    flank = _flank(group.width, cfg)
    reach = flank_offset(group.width, GAP_BINS, flank) + flank
    null_bins = group.null_bins[np.abs(group.null_bins - j) > reach]
    for name, (series, own_hit, _) in hits.items():
        value = _without(float(series[j]), n_valid, own_hit)
        metrics[name] = value
        centre, high = _null(series, null_bins, cfg.null_percentile)
        metrics[f"null_median_{name.removeprefix('frac_')}"] = _num(centre)
        metrics[f"null_high_{name.removeprefix('frac_')}"] = _num(high)
        floor = max(centre, 1.0 / max(n_valid - 1, 1)) if math.isfinite(centre) else math.nan
        metrics[f"excess_{name.removeprefix('frac_')}"] = (
            value / floor if math.isfinite(value) and math.isfinite(floor) and floor > 0 else None
        )
    metrics["two_sided"] = _two_sided(
        np.asarray(ensemble.pdc[own], dtype=np.float64), j, group.width, _flank(group.width, cfg)
    )
    metrics["own_z_pdc"] = _num(z_own_pdc)
    metrics["own_z_sap"] = _num(z_own_sap)
    own_depth_pdc = float(group.stat_pdc[row, j]) * PPM if own_valid else math.nan
    own_depth_sap = float(group.stat_sap[row, j]) * PPM if own_valid else math.nan
    metrics["own_depth_pdc_ppm"] = _num(own_depth_pdc)
    metrics["own_depth_sap_ppm"] = _num(own_depth_sap)
    local = _local(group, ensemble, own, j, cfg)
    metrics.update(local)
    for name, own_depth in (("pdc", own_depth_pdc), ("sap", own_depth_sap)):
        depth = local.get(f"local_median_depth_{name}_ppm")
        reference = own_depth if math.isfinite(own_depth) and own_depth > 0 else event.depth_ppm
        metrics[f"local_ratio_{name}"] = (
            float(depth) / reference
            if isinstance(depth, float) and math.isfinite(depth) and reference > 0
            else None
        )
    status, reason = _decide(metrics, cfg)
    metrics["reason"] = reason
    return _result(event, status, metrics, thr, _note(reason, metrics))
