from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solo.config import SoloConfig
from solo.data.tpf import TpfData, read_tpf
from solo.inject.hosts import DEFAULT_MAX_RADIUS_RSUN, DEFAULT_TMAG_BINS, tmag_bin_label
from solo.inject.model import REARTH_PER_RSUN, TransitShape, inject_file
from solo.io.records import read_events
from solo.io.rundir import RunDir
from solo.logging import get_logger
from solo.models import EventRecord, VettingResult

log = get_logger(__name__)

__all__ = [
    "PIXEL_TESTS",
    "inject_tpf",
    "pick_time",
    "pixel_hosts",
    "pixel_rows",
    "run_pixel_injections",
    "tpf_files",
]

PIXEL_TESTS = ("centroid", "pixel_blur")
HOURS_PER_DAY = 24.0
EDGE_D = 1.0
MIN_GAP_D = 2.0
MAX_TRIES = 200
PSF_SIGMA_RANGE_PX = (0.5, 2.0)
TPF_TIC = re.compile(r"-(\d{16})-")

SourcesFor = Callable[[Any], pd.DataFrame | None]


def _pixel_profile(tpf: TpfData, level: np.ndarray, sigma_px: float | None) -> np.ndarray:
    from scipy.special import erf

    from solo.stages.s4_vetting.centroid import target_pixel

    col, row = target_pixel(tpf)
    n_rows, n_cols = level.shape
    if sigma_px is None:
        rr, cc = np.mgrid[0:n_rows, 0:n_cols]
        weight = np.where(tpf.aperture, np.clip(level, 0.0, None), 0.0)
        total = float(weight.sum())
        if total > 0.0:
            spread = float((weight * ((cc - col) ** 2 + (rr - row) ** 2)).sum() / (2.0 * total))
            sigma_px = math.sqrt(spread) if spread > 0.0 else PSF_SIGMA_RANGE_PX[0]
        else:
            sigma_px = PSF_SIGMA_RANGE_PX[0]
    sigma = min(max(float(sigma_px), PSF_SIGMA_RANGE_PX[0]), PSF_SIGMA_RANGE_PX[1])
    scale = sigma * math.sqrt(2.0)

    def edges(n: int, centre: float) -> np.ndarray:
        bounds = np.arange(n + 1, dtype=np.float64) - 0.5
        return 0.5 * np.diff(erf((bounds - centre) / scale))

    return np.outer(edges(n_rows, row), edges(n_cols, col))


def inject_tpf(
    tpf: TpfData,
    model: np.ndarray,
    crowdsap: float,
    *,
    profile: str = "gaussian",
    sigma_px: float | None = None,
) -> TpfData:
    loss = 1.0 - np.asarray(model, dtype=np.float64)
    with np.errstate(all="ignore"):
        level = np.nanmedian(tpf.flux, axis=0)
    level = np.where(np.isfinite(level), level, 0.0)
    target_in_aperture = float(np.where(tpf.aperture, level, 0.0).sum()) * float(crowdsap)
    if profile == "aperture":
        share = np.where(tpf.aperture, level, 0.0) * float(crowdsap)
    else:
        shape = _pixel_profile(tpf, level, sigma_px)
        inside = float(np.where(tpf.aperture, shape, 0.0).sum())
        share = shape * (target_in_aperture / inside) if inside > 0.0 else np.zeros_like(level)
    flux = tpf.flux - loss[:, None, None] * share[None, :, :]
    return replace(tpf, flux=flux)


def tpf_files(data_root: Path, sector: int) -> dict[int, Path]:
    directory = Path(data_root) / "cache" / "tpf" / f"s{int(sector):04d}"
    out: dict[int, Path] = {}
    if not directory.is_dir():
        return out
    for path in directory.glob("*_tp.fits"):
        match = TPF_TIC.search(path.name)
        if match is not None:
            out[int(match.group(1))] = path
    return out


def _bin(tmag: float, bins: Sequence[tuple[float, float]]) -> str | None:
    if not math.isfinite(tmag):
        return None
    for low, high in bins:
        if low <= tmag < high:
            return tmag_bin_label(low, high)
    return None


def pixel_hosts(
    runs: Sequence[RunDir],
    data_root: Path,
    *,
    max_radius_rsun: float = DEFAULT_MAX_RADIUS_RSUN,
    tmag_bins: Sequence[tuple[float, float]] = DEFAULT_TMAG_BINS,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for run in runs:
        stars = pd.read_parquet(run.stars_path)
        stars = stars[(stars["status"] == "ok") & (stars["radius_rsun"] > 0)]
        stars = stars[stars["radius_rsun"] <= max_radius_rsun].copy()
        sector = int(stars["sector"].iloc[0]) if len(stars) else 0
        tpfs = tpf_files(data_root, sector)
        stars = stars[stars["tic_id"].isin(tpfs)].copy()
        stars["tpf"] = [str(tpfs[int(t)]) for t in stars["tic_id"]]
        subset = pd.read_parquet(run.manifest_subset_path, columns=["tic_id", "path"])
        paths = dict(zip(subset["tic_id"].astype(int), subset["path"], strict=True))
        stars["file"] = [paths.get(int(t), "") for t in stars["tic_id"]]
        stars["tmag_bin"] = [_bin(float(v), tmag_bins) for v in stars["tmag"].fillna(np.nan)]
        events = [e for e in read_events(run.events_path) if e.above_threshold]
        own: dict[int, list[float]] = {}
        for event in events:
            own.setdefault(int(event.tic_id), []).append(float(event.t0))
        stars["event_times"] = [own.get(int(t), []) for t in stars["tic_id"]]
        stars["source_run"] = run.run_id
        stars = stars[(stars["file"] != "") & stars["tmag_bin"].notna()]
        frames.append(stars)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def pick_time(
    rng: np.random.Generator,
    start: float,
    end: float,
    avoid: Sequence[float],
    min_gap_d: float = MIN_GAP_D,
) -> float | None:
    low, high = start + EDGE_D, end - EDGE_D
    if not high > low:
        return None
    for _ in range(MAX_TRIES):
        t0 = float(rng.uniform(low, high))
        if all(abs(t0 - t) >= min_gap_d for t in avoid):
            return t0
    return None


def pixel_rows(
    event: EventRecord,
    products: Any,
    tpf: TpfData,
    sources: pd.DataFrame | None,
    cfg: SoloConfig,
    seed: int,
) -> dict[str, VettingResult]:
    from solo.stages.s4_vetting.context import VetContext, detrend_for_event
    from solo.stages.s4_vetting.tier2 import centroid, pixel_blur

    ctx = VetContext(
        event=event,
        lc=products.lc,
        det=detrend_for_event(event, products.detrends),
        target=products.target,
        cfg=cfg,
        star_events=list(products.events),
        detrends=products.detrends,
    )
    return {
        "centroid": centroid(ctx, tpf, sources, seed=seed),
        "pixel_blur": pixel_blur(ctx, tpf, seed=seed),
    }


def _record(rows: dict[str, VettingResult]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for test in PIXEL_TESTS:
        row = rows.get(test)
        out[f"status_{test}"] = row.status if row is not None else "missing"
        out[f"note_{test}"] = (row.note if row is not None else "")[:300]
    return out


def run_pixel_injections(
    hosts: pd.DataFrame,
    cfg: SoloConfig,
    scratch: Path,
    *,
    radii_rearth: Sequence[float],
    durations_h: Sequence[float],
    impact: float,
    per_cell: int,
    seed: int,
    limb: Callable[[float | None], tuple[float, float, str]],
    sources_for: SourcesFor,
) -> pd.DataFrame:
    from solo.inject.model import transit_model
    from solo.sector import analyze_star

    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    tpf_cache: dict[str, TpfData] = {}
    for rp in radii_rearth:
        for t14 in durations_h:
            picks = rng.choice(len(hosts), size=per_cell, replace=len(hosts) < per_cell)
            for draw, index in enumerate(picks):
                host = hosts.iloc[int(index)]
                t0 = pick_time(
                    rng, float(host["t_start"]), float(host["t_end"]), host["event_times"]
                )
                base: dict[str, Any] = {
                    "rp_rearth": float(rp),
                    "t14_h": float(t14),
                    "b": float(impact),
                    "draw": draw,
                    "tic_id": int(host["tic_id"]),
                    "sector": int(host["sector"]),
                    "tmag": float(host["tmag"]),
                    "tmag_bin": host["tmag_bin"],
                    "radius_rsun": float(host["radius_rsun"]),
                }
                if t0 is None:
                    out.append({**base, "error": "no clean time"})
                    continue
                teff = float(host["teff_k"]) if pd.notna(host["teff_k"]) else None
                u1, u2, _ = limb(teff)
                k = float(rp) * REARTH_PER_RSUN / float(host["radius_rsun"])
                shape = TransitShape(t0=t0, k=k, b=float(impact), t14_h=float(t14), u1=u1, u2=u2)
                try:
                    injected = inject_file(Path(str(host["file"])), scratch, shape, 0)
                    products = analyze_star(scratch, cfg, level1=True)
                    half = 0.5 * float(t14) / HOURS_PER_DAY
                    hits = [
                        e for e in products.events if e.above_threshold and abs(e.t0 - t0) <= half
                    ]
                    record: dict[str, Any] = {
                        **base,
                        "t0": t0,
                        "depth_injected_ppm": injected.depth_max * 1.0e6,
                        "recovered": bool(hits),
                        "error": "",
                    }
                    if hits:
                        event = max(hits, key=lambda e: e.snr_emp)
                        key = str(host["tpf"])
                        if key not in tpf_cache:
                            tpf_cache.clear()
                            tpf_cache[key] = read_tpf(Path(key))
                        tpf = tpf_cache[key]
                        model = transit_model(tpf.time, shape)
                        fake = inject_tpf(tpf, model, injected.crowdsap)
                        rows = pixel_rows(
                            event, products, fake, sources_for(products.target), cfg, seed + draw
                        )
                        record.update({"event_snr": event.snr_emp, **_record(rows)})
                    out.append(record)
                except Exception as exc:
                    log.warning("inject.pixel_failed", tic_id=int(host["tic_id"]), error=repr(exc))
                    out.append({**base, "t0": t0, "error": f"{type(exc).__name__}: {exc}"[:500]})
    return pd.DataFrame(out)
