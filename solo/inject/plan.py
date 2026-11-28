from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from solo.inject.hosts import DEFAULT_TMAG_BINS, QUIET, tmag_bin_label
from solo.inject.model import REARTH_PER_RSUN

__all__ = [
    "DEFAULT_DURATIONS_H",
    "DEFAULT_IMPACTS",
    "DEFAULT_RADII_REARTH",
    "GridSpec",
    "LimbDarkening",
    "build_plan",
    "cells",
]

DEFAULT_RADII_REARTH: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0)
DEFAULT_DURATIONS_H: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0, 24.0)
DEFAULT_IMPACTS: tuple[float, ...] = (0.0, 0.5, 0.8)
LD_TEFF_STEP_K = 50.0

LimbDarkening = Callable[[float | None], tuple[float, float, str]]


@dataclass(frozen=True)
class GridSpec:
    radii_rearth: tuple[float, ...] = DEFAULT_RADII_REARTH
    durations_h: tuple[float, ...] = DEFAULT_DURATIONS_H
    tmag_bins: tuple[tuple[float, float], ...] = DEFAULT_TMAG_BINS
    impacts: tuple[float, ...] = DEFAULT_IMPACTS
    per_cell: int = 100
    seed: int = 20261020
    edge_margin_d: float = 0.0
    host_kinds: tuple[str, ...] = (QUIET,)

    @property
    def n_cells(self) -> int:
        return (
            len(self.radii_rearth) * len(self.durations_h) * len(self.tmag_bins) * len(self.impacts)
        )

    @property
    def n_injections(self) -> int:
        return self.n_cells * self.per_cell * len(self.host_kinds)

    def as_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["n_cells"] = self.n_cells
        out["n_injections"] = self.n_injections
        return out


def cells(spec: GridSpec) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for low, high in spec.tmag_bins:
        for rp in spec.radii_rearth:
            for t14 in spec.durations_h:
                for b in spec.impacts:
                    out.append(
                        {
                            "cell_id": len(out),
                            "tmag_bin": tmag_bin_label(low, high),
                            "rp_rearth": float(rp),
                            "t14_h": float(t14),
                            "b": float(b),
                        }
                    )
    return out


def _ld_cache(limb: LimbDarkening) -> Callable[[float], tuple[float, float, str]]:
    memo: dict[int, tuple[float, float, str]] = {}

    def lookup(teff: float) -> tuple[float, float, str]:
        key = round(teff / LD_TEFF_STEP_K) if math.isfinite(teff) else -1
        if key not in memo:
            memo[key] = limb(None if key < 0 else key * LD_TEFF_STEP_K)
        return memo[key]

    return lookup


def build_plan(hosts: pd.DataFrame, spec: GridSpec, limb: LimbDarkening) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    lookup = _ld_cache(limb)
    kinds = hosts["host_kind"] if "host_kind" in hosts.columns else QUIET
    labelled = hosts.assign(host_kind=kinds)
    pools = {
        (str(kind), str(label)): frame.reset_index(drop=True)
        for (kind, label), frame in labelled.groupby(["host_kind", "tmag_bin"])
    }
    rows: list[dict[str, object]] = []
    for kind, cell in [(kind, cell) for kind in spec.host_kinds for cell in cells(spec)]:
        pool = pools.get((kind, str(cell["tmag_bin"])))
        if pool is None or pool.empty:
            raise ValueError(f"no {kind} host stars in brightness bin {cell['tmag_bin']}")
        replace = len(pool) < spec.per_cell
        picks = rng.choice(len(pool), size=spec.per_cell, replace=replace)
        for draw, index in enumerate(picks):
            host = pool.iloc[int(index)]
            start = float(host["t_start"]) + spec.edge_margin_d
            end = float(host["t_end"]) - spec.edge_margin_d
            t0 = float(rng.uniform(start, end)) if end > start else float(host["t_start"])
            radius = float(host["radius_rsun"])
            k = float(str(cell["rp_rearth"])) * REARTH_PER_RSUN / radius
            u1, u2, ld_source = lookup(
                float(host["teff_k"]) if pd.notna(host["teff_k"]) else math.nan
            )
            rows.append(
                {
                    "injection_id": len(rows),
                    **cell,
                    "host_kind": kind,
                    "draw": draw,
                    "tic_id": int(host["tic_id"]),
                    "sector": int(host["sector"]),
                    "source_run": str(host["source_run"]),
                    "file": str(host["file"]),
                    "tmag": float(host["tmag"]),
                    "radius_rsun": radius,
                    "teff_k": float(host["teff_k"]) if pd.notna(host["teff_k"]) else math.nan,
                    "camera": int(host["camera"]),
                    "ccd": int(host["ccd"]),
                    "t0": t0,
                    "k": k,
                    "u1": float(u1),
                    "u2": float(u2),
                    "ld_source": ld_source,
                }
            )
    return pd.DataFrame(rows)


def group_by_host(plan: pd.DataFrame) -> Sequence[tuple[int, int, pd.DataFrame]]:
    return [
        (int(str(key[0])), int(str(key[1])), part)
        for key, part in plan.groupby(["tic_id", "sector"], sort=True)
    ]
