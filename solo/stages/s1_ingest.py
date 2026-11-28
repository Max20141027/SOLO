from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from scipy.ndimage import median_filter

from solo.config import SoloConfig
from solo.models.lightcurve import Interval, IntervalKind, LightCurveRecord

__all__ = [
    "HEADER_KEYS",
    "clean",
    "dilution_state_for",
    "ingest_file",
    "intervals_from_mask",
    "median_cadence_d",
]


def _logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _logger(__name__)

HEADER_KEYS: tuple[str, ...] = (
    "TICID",
    "SECTOR",
    "CAMERA",
    "CCD",
    "TESSMAG",
    "TEFF",
    "RADIUS",
    "LOGG",
    "CROWDSAP",
    "FLFRCSAP",
    "EXPOSURE",
    "TIMEDEL",
)

SECONDS_PER_DAY = 86400.0
MAD_TO_SIGMA = 1.4826
_BIN_EDGE_EPS = 1e-6
_MIN_MEDIAN_WINDOW = 3

MetaValue = float | int | str | None
DilutionState = Literal["crowding_corrected", "uncorrected", "unknown"]
_DILUTION_STATES: tuple[str, ...] = ("crowding_corrected", "uncorrected", "unknown")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    padded = np.concatenate(([False], m, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def median_cadence_d(time: np.ndarray) -> float:
    t = np.asarray(time, dtype=np.float64)
    t = t[np.isfinite(t)]
    if t.size < 2:
        return 0.0
    dt = np.diff(np.sort(t))
    dt = dt[dt > 0]
    return float(np.median(dt)) if dt.size else 0.0


def intervals_from_mask(
    time: np.ndarray, mask: np.ndarray, kind: IntervalKind, pad_cadences: int = 0
) -> list[Interval]:
    t = np.asarray(time, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if t.shape != m.shape:
        raise ValueError(f"time has shape {t.shape} but mask has shape {m.shape}")
    if pad_cadences < 0:
        raise ValueError("pad_cadences must be >= 0")
    runs = _runs(m)
    if not runs:
        return []
    pad_d = pad_cadences * median_cadence_d(t) if pad_cadences else 0.0
    t_lo, t_hi = float(t[0]), float(t[-1])
    spans: list[tuple[float, float]] = []
    for first, last in runs:
        start = max(t_lo, float(t[first]) - pad_d)
        end = min(t_hi, float(t[last]) + pad_d)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return [Interval(start=s, end=e, kind=kind) for s, e in spans]


def _gaps(time: np.ndarray, usable: np.ndarray, gap_mark_d: float) -> list[Interval]:
    tu = time[usable]
    if tu.size < 2:
        return []
    dt = np.diff(tu)
    idx = np.flatnonzero(dt > gap_mark_d)
    return [Interval(start=float(tu[i]), end=float(tu[i + 1]), kind="gap") for i in idx]


def _segments(time: np.ndarray, usable: np.ndarray, gap_min_d: float) -> list[Interval]:
    tu = time[usable]
    if tu.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(tu) > gap_min_d)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [tu.size - 1]))
    return [
        Interval(start=float(tu[s]), end=float(tu[e]), kind="segment")
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
    ]


def _segment_index(time: np.ndarray, segments: list[Interval]) -> np.ndarray:
    if len(segments) <= 1:
        return np.zeros(time.size, dtype=np.int64)
    starts = np.array([s.start for s in segments])
    ends = np.array([s.end for s in segments])
    boundaries = 0.5 * (ends[:-1] + starts[1:])
    return np.searchsorted(boundaries, time, side="right").astype(np.int64)


def _window_cadences(window_h: float, cadence_s: float) -> int:
    w = round(window_h * 3600.0 / cadence_s)
    if w % 2 == 0:
        w += 1
    return max(w, _MIN_MEDIAN_WINDOW)


def _meta_value(v: Any) -> MetaValue:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, str):
        return v
    if type(v).__name__ == "Undefined":
        return None
    return str(v)


def _clean_meta(meta: dict[str, Any] | None) -> dict[str, MetaValue]:
    return {str(k): _meta_value(v) for k, v in (meta or {}).items()}


def _sha256_file(path: Path) -> str:
    try:
        from solo.data.cache import sha256_file
    except ImportError:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    return str(sha256_file(path))


def dilution_state_for(flux_column: str) -> str:
    col = flux_column.lower()
    if col == "pdcsap_flux":
        return "crowding_corrected"
    if col == "sap_flux":
        return "uncorrected"
    return "unknown"


def _clip_upward(
    flux: np.ndarray,
    usable: np.ndarray,
    seg_idx: np.ndarray,
    n_segments: int,
    *,
    window: int,
    sigma_upper: float,
) -> np.ndarray:
    clip = np.zeros(flux.size, dtype=bool)
    for k in range(n_segments):
        idx = np.flatnonzero(usable & (seg_idx == k))
        if idx.size == 0:
            continue
        f = flux[idx]
        running = median_filter(f, size=window, mode="reflect")
        r = f - running
        sigma = MAD_TO_SIGMA * float(np.median(np.abs(r - np.median(r))))
        if not np.isfinite(sigma) or sigma <= 0.0:
            continue
        clip[idx[r > sigma_upper * sigma]] = True
    return clip


def _bin_to_cadence(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    quality: np.ndarray,
    usable: np.ndarray,
    clip: np.ndarray,
    bin_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bin_d = bin_s / SECONDS_PER_DAY
    idx = np.floor((time - time[0]) / bin_d + _BIN_EDGE_EPS).astype(np.int64)
    _, inv = np.unique(idx, return_inverse=True)
    inv = inv.reshape(-1)
    nb = int(inv.max()) + 1
    n_all = np.bincount(inv, minlength=nb).astype(np.float64)
    n_use = np.bincount(inv, weights=usable.astype(np.float64), minlength=nb)
    fsum = np.bincount(inv, weights=np.where(usable, flux, 0.0), minlength=nb)
    esum2 = np.bincount(inv, weights=np.where(usable, flux_err**2, 0.0), minlength=nb)
    tsum_use = np.bincount(inv, weights=np.where(usable, time, 0.0), minlength=nb)
    tsum_all = np.bincount(inv, weights=time, minlength=nb)
    has = n_use > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        flux_b = np.where(has, fsum / n_use, np.nan)
        err_b = np.where(has, np.sqrt(esum2) / n_use, np.nan)
        time_b = np.where(has, tsum_use / n_use, tsum_all / n_all)
    starts = np.flatnonzero(np.concatenate(([True], np.diff(inv) != 0)))
    quality_b = np.bitwise_or.reduceat(quality.astype(np.int64), starts).astype(np.int32)
    clip_b = np.bincount(inv, weights=clip.astype(np.float64), minlength=nb) > 0
    return time_b, flux_b, err_b, quality_b, has, clip_b


def clean(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    quality: np.ndarray,
    *,
    cfg: SoloConfig,
    tic_id: int,
    sector: int,
    author: str,
    cadence_s: float,
    flux_column: str,
    dilution_state: str,
    source_file: str = "",
    source_sha256: str = "",
    meta: dict | None = None,
) -> LightCurveRecord:
    time = np.asarray(time, dtype=np.float64)
    flux = np.array(flux, dtype=np.float64, copy=True)
    flux_err = np.array(flux_err, dtype=np.float64, copy=True)
    quality = np.asarray(quality).astype(np.int64)
    n_in = time.size
    for name, arr in (("flux", flux), ("flux_err", flux_err), ("quality", quality)):
        if arr.shape != time.shape:
            raise ValueError(f"{name} has shape {arr.shape}, expected {time.shape}")
    if cadence_s <= 0:
        raise ValueError(f"cadence_s must be positive, got {cadence_s}")

    if dilution_state not in _DILUTION_STATES:
        raise ValueError(
            f"dilution_state must be one of {_DILUTION_STATES}, got {dilution_state!r}"
        )

    finite_t = np.isfinite(time)
    if not finite_t.all():
        time, flux, flux_err, quality = (
            time[finite_t],
            flux[finite_t],
            flux_err[finite_t],
            quality[finite_t],
        )
    n_dropped = n_in - time.size
    if time.size and np.any(np.diff(time) < 0):
        log.warning(f"TIC {tic_id} S{sector}: time not sorted; sorting (stable)")
        order = np.argsort(time, kind="stable")
        time, flux, flux_err, quality = time[order], flux[order], flux_err[order], quality[order]
    if time.size and np.any(np.diff(time) == 0):
        raise ValueError(f"TIC {tic_id} S{sector}: duplicate timestamps in the light curve")

    bitmask = int(cfg.ingest.quality_bitmask)
    ing = cfg.ingest
    gap_mark_d = ing.gap_mark_h / 24.0
    gap_min_d = ing.gap_min_h / 24.0

    usable = np.isfinite(flux) & np.isfinite(flux_err) & (flux_err > 0) & ((quality & bitmask) == 0)

    dump_mask = (quality & ing.dump_bits) != 0
    stray_mask = (quality & ing.straylight_bits) != 0

    segments = _segments(time, usable, gap_min_d)
    clip = np.zeros(time.size, dtype=bool)
    if segments:
        seg_idx = _segment_index(time, segments)
        for k in range(len(segments)):
            in_seg = seg_idx == k
            med = float(np.median(flux[in_seg & usable]))
            if not np.isfinite(med) or med <= 0.0:
                log.warning(
                    f"TIC {tic_id} S{sector}: segment {k} has median flux {med}; marking unusable"
                )
                usable[in_seg] = False
                continue
            flux[in_seg] /= med
            flux_err[in_seg] /= med
        clip = _clip_upward(
            flux,
            usable,
            seg_idx,
            len(segments),
            window=_window_cadences(ing.clip_window_h, cadence_s),
            sigma_upper=ing.sigma_upper,
        )
        usable &= ~clip
    else:
        log.warning(f"TIC {tic_id} S{sector}: no usable cadences; nothing normalized or clipped")

    out_cadence_s = float(cadence_s)
    if cadence_s < 60.0 and ing.bin_fast_cadence and time.size:
        target_s = float(cfg.data.cadence_s)
        if target_s > cadence_s:
            time, flux, flux_err, quality, has_usable, clip = _bin_to_cadence(
                time, flux, flux_err, quality, usable, clip, target_s
            )
            usable = has_usable & np.isfinite(flux) & (flux_err > 0) & ~clip
            dump_mask = (quality & ing.dump_bits) != 0
            stray_mask = (quality & ing.straylight_bits) != 0
            out_cadence_s = target_s
            log.info(
                f"TIC {tic_id} S{sector}: binned {cadence_s:.0f}-s cadence to {target_s:.0f} s"
                f" ({n_in} -> {time.size} cadences)"
            )

    rec = LightCurveRecord(
        tic_id=int(tic_id),
        sector=int(sector),
        author=str(author),
        cadence_s=out_cadence_s,
        flux_column=str(flux_column),
        dilution_state=cast(DilutionState, dilution_state),
        time=time,
        flux=flux,
        flux_err=flux_err,
        quality=quality.astype(np.int32),
        usable=usable,
        segments=_segments(time, usable, gap_min_d),
        gaps=_gaps(time, usable, gap_mark_d),
        dumps=intervals_from_mask(time, dump_mask, "dump", pad_cadences=1),
        straylight=intervals_from_mask(time, stray_mask, "straylight", pad_cadences=1),
        clipped=intervals_from_mask(time, clip, "clipped"),
        source_file=source_file,
        source_sha256=source_sha256,
        quality_bitmask_applied=bitmask,
        meta=_clean_meta(meta),
    )
    log.info(
        f"TIC {tic_id} S{sector}: {rec.time.size} cadences ({n_in} read, {n_dropped} non-finite "
        f"times dropped), {rec.n_usable} usable, {len(rec.segments)} segments, "
        f"{len(rec.gaps)} gaps, {len(rec.dumps)} dumps, {len(rec.clipped)} clipped runs"
    )
    return rec


def _column_values(col: Any, dtype: type, fill: float | int) -> np.ndarray:
    v = getattr(col, "value", col)
    if hasattr(v, "filled"):
        v = v.filled(fill)
    return np.asarray(v, dtype=dtype)


def ingest_file(path: Path, cfg: SoloConfig) -> LightCurveRecord:
    import lightkurve as lk

    path = Path(path)
    flux_column = cfg.data.flux_column
    lc = lk.read(str(path), quality_bitmask="none", flux_column=flux_column)
    time = _column_values(lc.time, np.float64, np.nan)
    flux = _column_values(lc.flux, np.float64, np.nan)
    flux_err = _column_values(lc.flux_err, np.float64, np.nan)
    quality = _column_values(lc.quality, np.int64, 0)

    header = dict(lc.meta)
    meta: dict[str, MetaValue] = {k: _meta_value(header.get(k)) for k in HEADER_KEYS}
    tic_raw = meta.get("TICID")
    if tic_raw is None:
        tic_raw = _meta_value(header.get("TARGETID"))
    if tic_raw is None:
        raise ValueError(f"{path}: no TICID/TARGETID header; cannot identify the target")
    sector_raw = meta.get("SECTOR")
    if sector_raw is None:
        raise ValueError(f"{path}: no SECTOR header")
    tic_id, sector = int(tic_raw), int(sector_raw)

    cadence_d = median_cadence_d(time)
    if cadence_d <= 0:
        timedel = meta.get("TIMEDEL")
        if not isinstance(timedel, (int, float)) or timedel <= 0:
            raise ValueError(f"{path}: cannot determine the cadence (fewer than two cadences)")
        cadence_d = float(timedel)
    cadence_s = round(cadence_d * SECONDS_PER_DAY, 1)

    author = str(header.get("AUTHOR") or "unknown")
    return clean(
        time,
        flux,
        flux_err,
        quality,
        cfg=cfg,
        tic_id=tic_id,
        sector=sector,
        author=author,
        cadence_s=cadence_s,
        flux_column=flux_column,
        dilution_state=dilution_state_for(flux_column),
        source_file=str(path),
        source_sha256=_sha256_file(path),
        meta=meta,
    )
