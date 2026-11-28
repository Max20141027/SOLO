from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from solo.config import SoloConfig
from solo.data.mast import fetch_lightcurve, list_lightcurve_products
from solo.io.records import save_detrend, save_lightcurve
from solo.models import DetrendRecord, EventRecord
from solo.plotting import plot_lightcurve_with_events
from solo.stages.s1_ingest import ingest_file
from solo.stages.s2_detrend import band_index_for_duration, search_with_iteration

if TYPE_CHECKING:
    from solo.data.cache import Manifest
    from solo.io.rundir import RunDir

__all__ = ["SPOC_AUTHOR", "StarResult", "available_sectors", "figure_name", "run_single_star"]


class _KwargsLogger:
    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _emit(self, level: int, event: str, exc_info: bool = False, **fields: Any) -> None:
        extra = " ".join(f"{k}={v!r}" for k, v in fields.items())
        self._logger.log(level, f"{event} {extra}" if extra else event, exc_info=exc_info)

    def debug(self, event: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self._emit(logging.INFO, event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit(logging.WARNING, event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, **fields)

    def exception(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, exc_info=True, **fields)


def _logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return _KwargsLogger(logging.getLogger(name))
    return get_logger(name)


log = _logger(__name__)

SPOC_AUTHOR = "SPOC"


@dataclass
class StarResult:
    tic_id: int
    sector: int
    lc_path: Path
    detrend_paths: list[Path]
    events: list[EventRecord]
    figure_path: Path | None
    source_path: Path | None = field(default=None)
    n_iterations: int = 1
    converged: bool = True


def figure_name(tic_id: int, sector: int) -> str:
    return f"TIC{tic_id}_S{sector}"


def available_sectors(tic_id: int, cfg: SoloConfig) -> list[int]:
    products = list_lightcurve_products(
        tic_id, authors=[SPOC_AUTHOR], cadence_s=int(cfg.data.cadence_s)
    )
    sectors = {
        int(p.sector)
        for p in products
        if p.available
        and p.author == SPOC_AUTHOR
        and round(float(p.cadence_s)) == int(cfg.data.cadence_s)
    }
    return sorted(sectors)


def run_single_star(
    tic_id: int,
    sectors: list[int] | None,
    cfg: SoloConfig,
    run_dir: RunDir,
    manifest: Manifest,
    *,
    run_id: str,
    make_figure: bool = True,
) -> list[StarResult]:
    if sectors is None:
        sectors = available_sectors(tic_id, cfg)
        log.info("resolved sectors from MAST", tic_id=tic_id, sectors=sectors, run_id=run_id)
    if not sectors:
        raise ValueError(
            f"TIC {tic_id}: no {SPOC_AUTHOR} light curves at {cfg.data.cadence_s} s cadence"
        )

    results: list[StarResult] = []
    for sector in sectors:
        try:
            results.append(
                _run_sector(
                    tic_id,
                    int(sector),
                    cfg,
                    run_dir,
                    manifest,
                    run_id=run_id,
                    make_figure=make_figure,
                )
            )
        except Exception:
            log.exception("sector failed", tic_id=tic_id, sector=sector, run_id=run_id)
            raise
    return results


def _run_sector(
    tic_id: int,
    sector: int,
    cfg: SoloConfig,
    run_dir: RunDir,
    manifest: Manifest,
    *,
    run_id: str,
    make_figure: bool,
) -> StarResult:
    t_start = time.perf_counter()
    log.info("fetching light curve", tic_id=tic_id, sector=sector, run_id=run_id)
    fits_path, entry = fetch_lightcurve(tic_id, sector, cfg, manifest)
    log.info(
        "light curve on disk",
        tic_id=tic_id,
        sector=sector,
        path=str(fits_path),
        author=entry.author,
        sha256=entry.sha256[:12],
        source=entry.source,
    )

    lc = ingest_file(Path(fits_path), cfg)
    lc_path = run_dir.lc_path(tic_id, sector)
    save_lightcurve(lc, lc_path)
    log.info(
        "ingested",
        tic_id=tic_id,
        sector=sector,
        n_cadences=int(lc.time.size),
        n_usable=lc.n_usable,
        n_segments=len(lc.segments),
        n_gaps=len(lc.gaps),
        n_dumps=len(lc.dumps),
        n_clipped=len(lc.clipped),
        path=str(lc_path),
    )

    result = search_with_iteration(lc, cfg, run_id=run_id)
    detrend_paths: list[Path] = []
    for band_idx, det in enumerate(result.detrends):
        det_path = run_dir.detrend_path(tic_id, sector, band_idx, det.iteration)
        save_detrend(det, det_path)
        detrend_paths.append(det_path)
        log.info(
            "detrended",
            tic_id=tic_id,
            sector=sector,
            band=det.scale_band_h,
            iteration=det.iteration,
            method=det.method,
            window_d=det.params.get("window_d"),
            point_scatter_ppm=round(float(det.point_scatter_ppm), 1),
            cdpp_ppm={k: round(float(v), 1) for k, v in det.cdpp_ppm.items()},
            red_noise_beta=det.red_noise_beta,
            path=str(det_path),
        )

    events = result.events
    n_above = sum(1 for e in events if e.above_threshold)
    log.info(
        "searched",
        tic_id=tic_id,
        sector=sector,
        n_events=len(events),
        n_above_threshold=n_above,
        n_iterations=result.n_iterations,
        converged=result.converged,
        snr_threshold=cfg.search.snr_threshold,
        best_snr_emp=max((round(float(e.snr_emp), 2) for e in events), default=None),
    )

    figure_path: Path | None = None
    if make_figure:
        primary_det = _primary_detrend(result.detrends, events, cfg)
        figure_path = plot_lightcurve_with_events(
            lc,
            primary_det,
            events,
            run_dir.figure_path(figure_name(tic_id, sector)),
            title=(
                f"TIC {tic_id}  Sector {sector}  ({lc.author}, {lc.flux_column})   run {run_id}"
            ),
        )
        log.info("figure written", tic_id=tic_id, sector=sector, path=str(figure_path))

    log.info(
        "sector done",
        tic_id=tic_id,
        sector=sector,
        n_iterations=result.n_iterations,
        converged=result.converged,
        elapsed_s=round(time.perf_counter() - t_start, 2),
    )
    return StarResult(
        tic_id=tic_id,
        sector=sector,
        lc_path=lc_path,
        detrend_paths=detrend_paths,
        events=events,
        figure_path=figure_path,
        source_path=Path(fits_path),
        n_iterations=result.n_iterations,
        converged=result.converged,
    )


def _primary_detrend(
    detrends: list[DetrendRecord], events: list[EventRecord], cfg: SoloConfig
) -> DetrendRecord:
    if len(detrends) == 1:
        return detrends[0]
    top = min(events, key=lambda e: e.rank_in_star, default=None)
    if top is None:
        return detrends[-1]
    band_idx = band_index_for_duration(top.duration_h, cfg)
    return detrends[min(band_idx, len(detrends) - 1)]
