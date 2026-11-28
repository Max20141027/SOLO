from __future__ import annotations

import json
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from solo.data.tables import SOURCE_NAMES
from solo.io.rundir import RunDir
from solo.stages.s4_vetting.binaries import load_exclusions
from solo.stages.s4_vetting.ensemble import ENSEMBLE_NAME, Ensemble, read_ensemble, write_ensemble

__all__ = [
    "DEFAULT_MAX_RADIUS_RSUN",
    "DEFAULT_TMAG_BINS",
    "HOST_COLUMNS",
    "NOISY",
    "QUIET",
    "HostPool",
    "ensemble_subset",
    "ensemble_subset_name",
    "known_tic_ids",
    "lead_tic_ids",
    "select_hosts",
    "tmag_bin_label",
    "write_ensemble_subsets",
]

KNOWN_DIR_NAME = "vet_known"
LEADS_NAME = "vet_leads.json"
QUIET = "quiet"
NOISY = "noisy"
DEFAULT_MAX_RADIUS_RSUN = 3.0
DEFAULT_TMAG_BINS: tuple[tuple[float, float], ...] = (
    (6.0, 8.0),
    (8.0, 10.0),
    (10.0, 12.0),
    (12.0, 14.0),
)
HOST_COLUMNS = (
    "tic_id",
    "sector",
    "source_run",
    "tmag",
    "tmag_bin",
    "radius_rsun",
    "teff_k",
    "camera",
    "ccd",
    "crowdsap",
    "cdpp_1h_ppm",
    "t_start",
    "t_end",
    "file",
    "host_kind",
    "n_above",
)


@dataclass
class HostPool:
    hosts: pd.DataFrame
    excluded: dict[str, dict[str, int]] = field(default_factory=dict)


def tmag_bin_label(low: float, high: float) -> str:
    return f"{low:g}-{high:g}"


def _bin_of(tmag: float, bins: Sequence[tuple[float, float]]) -> str | None:
    if not math.isfinite(tmag):
        return None
    for low, high in bins:
        if low <= tmag < high:
            return tmag_bin_label(low, high)
    return None


def known_tic_ids(run_root: Path) -> set[int]:
    directory = Path(run_root) / KNOWN_DIR_NAME
    if not directory.is_dir():
        raise FileNotFoundError(
            f"{directory} is missing: the source run has no stored catalogue tables, so "
            "known planet and binary hosts cannot be left out"
        )
    found: set[int] = set()
    for name in SOURCE_NAMES:
        path = directory / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing")
        frame = pd.read_parquet(path, columns=["tic_id"])
        values = pd.to_numeric(frame["tic_id"], errors="coerce").dropna()
        found.update(int(v) for v in values)
    return found


def _star_files(run: RunDir, stars: pd.DataFrame, data_root: Path) -> pd.Series:
    subset_path = run.manifest_subset_path
    paths: dict[int, str] = {}
    if subset_path.is_file():
        subset = pd.read_parquet(subset_path)
        if {"tic_id", "path"} <= set(subset.columns):
            for tic, path in zip(subset["tic_id"], subset["path"], strict=True):
                if not pd.isna(tic) and isinstance(path, str) and path:
                    paths[int(tic)] = path
    out: list[str] = []
    for tic, sector, name in zip(stars["tic_id"], stars["sector"], stars["file_name"], strict=True):
        given = paths.get(int(tic))
        if given is None and isinstance(name, str) and name:
            given = str(data_root / "cache" / "bulk" / f"s{int(sector):04d}" / name)
        out.append(given or "")
    return pd.Series(out, index=stars.index, dtype="object")


def _count(excluded: dict[str, int], name: str, mask: pd.Series) -> None:
    excluded[name] = excluded.get(name, 0) + int(mask.sum())


def lead_tic_ids(data_root: Path) -> set[int]:
    found: set[int] = set()
    for path in sorted((Path(data_root) / "runs").glob(f"*/{LEADS_NAME}")):
        leads = json.loads(path.read_text(encoding="utf-8"))
        for event_id, lead in leads.items():
            tic = lead.get("tic_id") if isinstance(lead, dict) else None
            found.add(int(tic) if tic is not None else int(str(event_id).split("-")[0]))
    return found


def _kind_rule(kind: str, stars: pd.DataFrame) -> tuple[str, pd.Series]:
    if kind == QUIET:
        return "event_above_threshold", stars["n_above"].fillna(1) > 0
    if kind == NOISY:
        return "no_event_above_threshold", ~(stars["n_above"] > 0)
    raise ValueError(f"unknown host kind {kind!r}")


def select_hosts(
    runs: Sequence[RunDir],
    data_root: Path,
    *,
    max_radius_rsun: float = DEFAULT_MAX_RADIUS_RSUN,
    tmag_bins: Sequence[tuple[float, float]] = DEFAULT_TMAG_BINS,
    check_files: bool = True,
    kinds: Sequence[str] = (QUIET,),
    skip_tics: Collection[int] = (),
) -> HostPool:
    exclusions = set(load_exclusions(data_root))
    skipped = {int(tic) for tic in skip_tics}
    frames: list[pd.DataFrame] = []
    excluded: dict[str, dict[str, int]] = {}
    for run in runs:
        stars = pd.read_parquet(run.stars_path)
        stars = stars.copy()
        stars["source_run"] = run.run_id
        known = known_tic_ids(run.root)
        stars["file"] = _star_files(run, stars, data_root)
        stars["tmag_bin"] = [_bin_of(float(v), tmag_bins) for v in stars["tmag"].fillna(np.nan)]
        present = (
            stars["file"].map(lambda p: bool(p) and Path(p).is_file()) if check_files else None
        )
        for kind in kinds:
            counts: dict[str, int] = {"stars": len(stars)}
            rules = [
                ("not_searched", stars["status"] != "ok"),
                _kind_rule(kind, stars),
                ("known_planet_candidate_or_binary_host", stars["tic_id"].isin(known)),
                ("exclusion_list", stars["tic_id"].isin(exclusions)),
                ("left_out_by_hand", stars["tic_id"].isin(skipped)),
                ("no_star_radius", ~(stars["radius_rsun"] > 0)),
                ("larger_than_max_radius", stars["radius_rsun"] > max_radius_rsun),
                ("outside_brightness_bins", stars["tmag_bin"].isna()),
                ("no_light_curve_file", stars["file"] == ""),
            ]
            keep = pd.Series(True, index=stars.index)
            for name, mask in rules:
                hit = keep & mask.fillna(True).astype(bool)
                _count(counts, name, hit)
                keep &= ~hit
            if present is not None:
                hit = keep & ~present
                _count(counts, "light_curve_file_missing", hit)
                keep &= ~hit
            chosen = stars.loc[keep, [c for c in HOST_COLUMNS if c in stars.columns]].copy()
            chosen["host_kind"] = kind
            counts["hosts"] = len(chosen)
            excluded[run.run_id if kind == QUIET else f"{run.run_id}:{kind}"] = counts
            frames.append(chosen)
    hosts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOST_COLUMNS)
    for name in HOST_COLUMNS:
        if name not in hosts.columns:
            hosts[name] = np.nan
    hosts = hosts[list(HOST_COLUMNS)].reset_index(drop=True)
    return HostPool(hosts=hosts, excluded=excluded)


def ensemble_subset_name(sector: int, camera: int, ccd: int) -> str:
    return f"ensemble_s{int(sector):04d}_c{int(camera)}_d{int(ccd)}.npz"


def ensemble_subset(ensemble: Ensemble, camera: int, ccd: int) -> Ensemble:
    rows = ensemble.ccd_members(camera, ccd)
    return Ensemble(
        sector=ensemble.sector,
        bin_d=ensemble.bin_d,
        time=ensemble.time,
        tic_id=ensemble.tic_id[rows],
        camera=ensemble.camera[rows],
        ccd=ensemble.ccd[rows],
        tmag=ensemble.tmag[rows],
        ra_deg=ensemble.ra_deg[rows],
        dec_deg=ensemble.dec_deg[rows],
        crowdsap=ensemble.crowdsap[rows],
        flfrcsap=ensemble.flfrcsap[rows],
        sap=ensemble.sap[rows],
        pdc=ensemble.pdc[rows],
        bkg=ensemble.bkg[rows],
        jitter=ensemble.jitter,
        quality_bitmask=ensemble.quality_bitmask,
        version=ensemble.version,
    )


def write_ensemble_subsets(run: RunDir, hosts: pd.DataFrame, directory: Path) -> list[Path]:
    mine = hosts[hosts["source_run"] == run.run_id]
    pairs = sorted(
        {(int(c), int(d)) for c, d in zip(mine["camera"], mine["ccd"], strict=True) if c > 0}
    )
    if not pairs:
        return []
    source = run.root / ENSEMBLE_NAME
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} is missing: the co-dip and flux-recovery checks need the sector ensemble"
        )
    ensemble = read_ensemble(source)
    written: list[Path] = []
    for camera, ccd in pairs:
        path = Path(directory) / ensemble_subset_name(ensemble.sector, camera, ccd)
        if not path.is_file():
            write_ensemble(ensemble_subset(ensemble, camera, ccd), path)
        written.append(path)
    del ensemble
    return written
