from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "BIN_H",
    "ENSEMBLE_NAME",
    "ENSEMBLE_VERSION",
    "Ensemble",
    "StarFile",
    "box_statistic",
    "build_ensemble",
    "flank_offset",
    "read_ensemble",
    "star_files_from_run",
    "time_range_from_stars",
    "write_ensemble",
]

ENSEMBLE_NAME = "s4_ensemble.npz"
ENSEMBLE_VERSION = 1
BIN_H = 0.5
HOURS_PER_DAY = 24.0
MIN_BIN_FILL = 0.5
JITTER_WINDOW_H = 1.0
MAD_TO_SIGMA = 1.4826
MIN_STAR_CADENCES = 100
READ_THREADS = 6
CHUNK_FILES = 64
PROGRESS_EVERY = 1000
COLUMNS = ("TIME", "SAP_FLUX", "PDCSAP_FLUX", "SAP_BKG", "QUALITY", "POS_CORR1", "POS_CORR2")


@dataclass(frozen=True)
class StarFile:
    tic_id: int
    camera: int
    ccd: int
    path: Path
    tmag: float = math.nan
    ra_deg: float = math.nan
    dec_deg: float = math.nan


@dataclass
class Ensemble:
    sector: int
    bin_d: float
    time: np.ndarray
    tic_id: np.ndarray
    camera: np.ndarray
    ccd: np.ndarray
    tmag: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    crowdsap: np.ndarray
    flfrcsap: np.ndarray
    sap: np.ndarray
    pdc: np.ndarray
    bkg: np.ndarray
    jitter: np.ndarray
    quality_bitmask: int
    version: int = ENSEMBLE_VERSION

    @property
    def n_stars(self) -> int:
        return int(self.tic_id.size)

    def index_of(self, tic_id: int) -> int | None:
        hits = np.flatnonzero(self.tic_id == int(tic_id))
        return int(hits[0]) if hits.size else None

    def ccd_members(self, camera: int, ccd: int) -> np.ndarray:
        return np.flatnonzero((self.camera == int(camera)) & (self.ccd == int(ccd)))


@dataclass
class _Read:
    tic_id: int
    time: np.ndarray
    sap: np.ndarray
    pdc: np.ndarray
    bkg: np.ndarray
    pos: np.ndarray
    good: np.ndarray
    crowdsap: float
    flfrcsap: float


def _header_float(header: Any, key: str) -> float:
    value = header.get(key)
    if isinstance(value, int | float) and math.isfinite(float(value)):
        return float(value)
    return math.nan


def _read_file(star: StarFile, bitmask: int) -> _Read | None:
    try:
        with fits.open(star.path, memmap=False) as hdul:
            hdu = hdul[1]
            data = hdu.data
            names = set(data.names)
            if not {"TIME", "SAP_FLUX", "PDCSAP_FLUX", "QUALITY"} <= names:
                return None
            time = np.asarray(data["TIME"], dtype=np.float64)
            sap = np.asarray(data["SAP_FLUX"], dtype=np.float64)
            pdc = np.asarray(data["PDCSAP_FLUX"], dtype=np.float64)
            bkg = (
                np.asarray(data["SAP_BKG"], dtype=np.float64)
                if "SAP_BKG" in names
                else np.full(time.shape, np.nan)
            )
            quality = np.asarray(data["QUALITY"]).astype(np.int64)
            pos = np.full((2, time.size), np.nan)
            for axis, name in enumerate(("POS_CORR1", "POS_CORR2")):
                if name in names:
                    pos[axis] = np.asarray(data[name], dtype=np.float64)
            crowd = _header_float(hdu.header, "CROWDSAP")
            flfrc = _header_float(hdu.header, "FLFRCSAP")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        log.warning("ensemble.read_failed", tic_id=star.tic_id, error=str(exc))
        return None
    good = np.isfinite(time) & ((quality & bitmask) == 0)
    if int((good & np.isfinite(pdc)).sum()) < MIN_STAR_CADENCES:
        return None
    return _Read(star.tic_id, time, sap, pdc, bkg, pos, good, crowd, flfrc)


def _bin_mean(index: np.ndarray, values: np.ndarray, n_bins: int, need: float) -> np.ndarray:
    finite = np.isfinite(values)
    counts = np.bincount(index[finite], minlength=n_bins).astype(np.float64)
    total = np.bincount(index[finite], weights=values[finite], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts >= need, total / np.maximum(counts, 1.0), np.nan)
    return np.asarray(mean, dtype=np.float64)


def _normalised(values: np.ndarray, good: np.ndarray) -> np.ndarray:
    selected = values[good & np.isfinite(values)]
    if selected.size == 0:
        return np.full(values.shape, np.nan)
    median = float(np.median(selected))
    if not (math.isfinite(median) and median > 0.0):
        return np.full(values.shape, np.nan)
    return values / median


def _high_pass_rms(time: np.ndarray, series: np.ndarray, window_d: float) -> np.ndarray:
    out = np.full(series.shape, np.nan)
    finite = np.isfinite(series) & np.isfinite(time)
    if int(finite.sum()) < 3:
        return out
    t, y = time[finite], series[finite]
    half = 0.5 * window_d
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")
    csum = np.concatenate(([0.0], np.cumsum(y)))
    csq = np.concatenate(([0.0], np.cumsum(y * y)))
    count = (hi - lo).astype(np.float64)
    mean = (csum[hi] - csum[lo]) / count
    var = (csq[hi] - csq[lo]) / count - mean * mean
    out[finite] = np.sqrt(np.maximum(var, 0.0))
    return out


def _grid(time_range: tuple[float, float]) -> tuple[float, int]:
    bin_d = BIN_H / HOURS_PER_DAY
    start, end = float(time_range[0]), float(time_range[1])
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        raise ValueError(f"time range {time_range} is not usable")
    origin = math.floor(start / bin_d) * bin_d
    n_bins = math.ceil((end - origin) / bin_d) + 1
    return origin, n_bins


def time_range_from_stars(stars: pd.DataFrame) -> tuple[float, float]:
    if not {"t_start", "t_end"} <= set(stars.columns):
        raise ValueError("star table lacks t_start and t_end")
    start = pd.to_numeric(stars["t_start"], errors="coerce").min()
    end = pd.to_numeric(stars["t_end"], errors="coerce").max()
    if pd.isna(start) or pd.isna(end):
        raise ValueError("star table has no finite t_start and t_end")
    return float(start), float(end)


def _chunks(items: Sequence[StarFile], size: int) -> Iterator[Sequence[StarFile]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _bin_star(
    read: _Read, origin: float, bin_d: float, n_bins: int, need: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    index = np.floor((read.time - origin) / bin_d + 1e-9)
    index = np.where(np.isfinite(index), index, -1).astype(np.int64)
    use = read.good & (index >= 0) & (index < n_bins)
    index = np.clip(index, 0, n_bins - 1)
    time_use = np.where(use, read.time, np.nan)
    sap = _bin_mean(index, np.where(use, _normalised(read.sap, use), np.nan), n_bins, need)
    pdc = _bin_mean(index, np.where(use, _normalised(read.pdc, use), np.nan), n_bins, need)
    bkg = _bin_mean(index, np.where(use, read.bkg, np.nan), n_bins, need)
    window_d = JITTER_WINDOW_H / HOURS_PER_DAY
    wobble = np.hypot(
        _high_pass_rms(time_use, np.where(use, read.pos[0], np.nan), window_d),
        _high_pass_rms(time_use, np.where(use, read.pos[1], np.nan), window_d),
    )
    return sap, pdc, bkg, _bin_mean(index, wobble, n_bins, 1.0)


def build_ensemble(
    sector: int,
    files: Sequence[StarFile],
    quality_bitmask: int,
    *,
    time_range: tuple[float, float],
    threads: int = READ_THREADS,
    progress: Callable[[int, int], None] | None = None,
) -> Ensemble:
    if not files:
        raise ValueError("no star files supplied")
    origin, n_bins = _grid(time_range)
    bin_d = BIN_H / HOURS_PER_DAY
    n = len(files)
    sap = np.full((n, n_bins), np.nan, dtype=np.float32)
    pdc = np.full((n, n_bins), np.nan, dtype=np.float32)
    bkg = np.full((n, n_bins), np.nan, dtype=np.float32)
    jitter_rows = np.full((n, n_bins), np.nan, dtype=np.float32)
    crowd = np.full(n, np.nan)
    flfrc = np.full(n, np.nan)
    kept = np.zeros(n, dtype=bool)
    need: float | None = None
    done = 0
    reported = 0
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for chunk_start, chunk in zip(
            range(0, n, CHUNK_FILES), _chunks(files, CHUNK_FILES), strict=False
        ):
            reads = list(pool.map(lambda f: _read_file(f, quality_bitmask), chunk))
            for offset, read in enumerate(reads):
                done += 1
                if read is None:
                    continue
                if need is None:
                    need = max(1.0, MIN_BIN_FILL * bin_d / _median_cadence([read]))
                row = chunk_start + offset
                sap[row], pdc[row], bkg[row], jitter_rows[row] = _bin_star(
                    read, origin, bin_d, n_bins, need
                )
                crowd[row] = read.crowdsap
                flfrc[row] = read.flfrcsap
                kept[row] = True
            reads.clear()
            # Files are read CHUNK_FILES at a time, so `done` jumps in steps; report each
            # time it crosses a multiple of PROGRESS_EVERY (not only on an exact multiple,
            # which with chunks of 64 first happened at 8,000).
            if progress is not None and (done // PROGRESS_EVERY > reported or done == n):
                reported = done // PROGRESS_EVERY
                progress(done, n)
    if not kept.any():
        raise ValueError(f"no readable light curves among {n} files")
    keep = np.flatnonzero(kept)
    chosen = [files[int(i)] for i in keep]
    camera = np.array([f.camera for f in chosen], dtype=np.int64)
    ccd = np.array([f.ccd for f in chosen], dtype=np.int64)
    jitter = _ccd_jitter(camera, ccd, jitter_rows[keep])
    return Ensemble(
        sector=int(sector),
        bin_d=bin_d,
        time=origin + (np.arange(n_bins) + 0.5) * bin_d,
        tic_id=np.array([f.tic_id for f in chosen], dtype=np.int64),
        camera=camera,
        ccd=ccd,
        tmag=np.array([f.tmag for f in chosen], dtype=np.float64),
        ra_deg=np.array([f.ra_deg for f in chosen], dtype=np.float64),
        dec_deg=np.array([f.dec_deg for f in chosen], dtype=np.float64),
        crowdsap=crowd[keep],
        flfrcsap=flfrc[keep],
        sap=sap[keep],
        pdc=pdc[keep],
        bkg=bkg[keep],
        jitter=jitter,
        quality_bitmask=int(quality_bitmask),
    )


def _median_cadence(reads: Sequence[_Read | None]) -> float:
    for r in reads:
        if r is None:
            continue
        t = r.time[r.good]
        if t.size > 2:
            dt = np.diff(t)
            dt = dt[dt > 0]
            if dt.size:
                return float(np.median(dt))
    return 120.0 / 86400.0


def _ccd_jitter(camera: np.ndarray, ccd: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = np.full((4, 4, rows.shape[1]), np.nan, dtype=np.float32)
    for cam in range(1, 5):
        for chip in range(1, 5):
            members = np.flatnonzero((camera == cam) & (ccd == chip))
            if members.size == 0:
                continue
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # empty time bins: NaN is right
                out[cam - 1, chip - 1] = np.nanmedian(rows[members], axis=0)
    return out


def write_ensemble(ensemble: Ensemble, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        version=np.array([ensemble.version]),
        sector=np.array([ensemble.sector]),
        bin_d=np.array([ensemble.bin_d]),
        quality_bitmask=np.array([ensemble.quality_bitmask]),
        time=ensemble.time,
        tic_id=ensemble.tic_id,
        camera=ensemble.camera,
        ccd=ensemble.ccd,
        tmag=ensemble.tmag,
        ra_deg=ensemble.ra_deg,
        dec_deg=ensemble.dec_deg,
        crowdsap=ensemble.crowdsap,
        flfrcsap=ensemble.flfrcsap,
        sap=ensemble.sap,
        pdc=ensemble.pdc,
        bkg=ensemble.bkg,
        jitter=ensemble.jitter,
    )
    tmp.replace(path)


def read_ensemble(path: Path) -> Ensemble:
    with np.load(path) as data:
        version = int(data["version"][0])
        if version != ENSEMBLE_VERSION:
            raise ValueError(f"{path}: ensemble version {version} != {ENSEMBLE_VERSION}")
        return Ensemble(
            sector=int(data["sector"][0]),
            bin_d=float(data["bin_d"][0]),
            time=data["time"],
            tic_id=data["tic_id"],
            camera=data["camera"],
            ccd=data["ccd"],
            tmag=data["tmag"],
            ra_deg=data["ra_deg"],
            dec_deg=data["dec_deg"],
            crowdsap=data["crowdsap"],
            flfrcsap=data["flfrcsap"],
            sap=data["sap"],
            pdc=data["pdc"],
            bkg=data["bkg"],
            jitter=data["jitter"],
            quality_bitmask=int(data["quality_bitmask"][0]),
            version=version,
        )


def _window_sums(values: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    csum = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(filled, axis=1)], axis=1)
    ccount = np.concatenate(
        [np.zeros((values.shape[0], 1)), np.cumsum(finite.astype(np.float64), axis=1)], axis=1
    )
    n = values.shape[1]
    lo = np.arange(n) - width // 2
    hi = lo + width
    lo_c = np.clip(lo, 0, n)
    hi_c = np.clip(hi, 0, n)
    total = csum[:, hi_c] - csum[:, lo_c]
    count = ccount[:, hi_c] - ccount[:, lo_c]
    return total, count


def flank_offset(width: int, gap: int, flank: int) -> int:
    return (width + 1) // 2 + gap + (flank + 1) // 2


def box_statistic(
    values: np.ndarray, duration_bins: int, gap_bins: int, flank_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis]
    width = max(1, int(duration_bins))
    flank = max(1, int(flank_bins))
    gap = max(0, int(gap_bins))
    in_total, in_count = _window_sums(matrix, width)
    flank_total, flank_count = _window_sums(matrix, flank)
    offset = flank_offset(width, gap, flank)
    n = matrix.shape[1]
    idx = np.arange(n)
    left = np.clip(idx - offset, 0, n - 1)
    right = np.clip(idx + offset, 0, n - 1)
    left_ok = (idx - offset) >= 0
    right_ok = (idx + offset) < n
    lt, lc = flank_total[:, left], flank_count[:, left]
    rt, rc = flank_total[:, right], flank_count[:, right]
    need_in = MIN_BIN_FILL * width
    need_fl = MIN_BIN_FILL * flank
    with np.errstate(invalid="ignore", divide="ignore"):
        in_mean = np.where(in_count >= need_in, in_total / np.maximum(in_count, 1.0), np.nan)
        l_mean = np.where(left_ok & (lc >= need_fl), lt / np.maximum(lc, 1.0), np.nan)
        r_mean = np.where(right_ok & (rc >= need_fl), rt / np.maximum(rc, 1.0), np.nan)
    both = np.isfinite(l_mean) & np.isfinite(r_mean)
    base = np.where(both, 0.5 * (l_mean + r_mean), np.where(np.isfinite(l_mean), l_mean, r_mean))
    stat = base - in_mean
    # Stars with no data in a stretch give all-NaN rows; numpy warns about each one
    # (warnings.warn, which np.errstate does not cover). The NaN result is what we want.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stat, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(stat - med), axis=1, keepdims=True)
    sigma = MAD_TO_SIGMA * mad
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sigma > 0.0, (stat - med) / sigma, np.nan)
    return stat, z


def star_files_from_run(stars: pd.DataFrame, manifest: pd.DataFrame, sector: int) -> list[StarFile]:
    paths: dict[int, str] = {}
    if not manifest.empty and {"tic_id", "sector", "path"} <= set(manifest.columns):
        subset = manifest[manifest["sector"] == int(sector)]
        for record in subset.to_dict("records"):
            tic = record.get("tic_id")
            if tic is not None and not pd.isna(tic):
                paths[int(tic)] = str(record["path"])
    out: list[StarFile] = []
    for record in stars.to_dict("records"):
        tic = int(record["tic_id"])
        path = paths.get(tic)
        camera, ccd = record.get("camera"), record.get("ccd")
        if path is None or camera is None or ccd is None or pd.isna(camera) or pd.isna(ccd):
            continue
        out.append(
            StarFile(
                tic_id=tic,
                camera=int(camera),
                ccd=int(ccd),
                path=Path(path),
                tmag=_number(record.get("tmag")),
                ra_deg=_number(record.get("ra_deg")),
                dec_deg=_number(record.get("dec_deg")),
            )
        )
    return out


def _number(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def ensemble_summary(ensemble: Ensemble) -> Mapping[str, Any]:
    return {
        "sector": ensemble.sector,
        "n_stars": ensemble.n_stars,
        "n_bins": int(ensemble.time.size),
        "bin_h": ensemble.bin_d * HOURS_PER_DAY,
        "span_d": float(ensemble.time[-1] - ensemble.time[0]) if ensemble.time.size else 0.0,
    }
