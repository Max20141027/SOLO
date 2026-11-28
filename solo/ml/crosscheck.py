from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

__all__ = [
    "CATALOGUE_TABLES",
    "QLP_DEFAULTS",
    "catalogue_tags",
    "independent_depth",
    "qlp_path",
    "qlp_verdict",
]

MAST_FILE = "https://mast.stsci.edu/api/v0.1/Download/file"
TIMEOUT = (10.0, 60.0)
CATALOGUE_TABLES = ("toi", "ctoi", "eb", "nea")
QLP_DEFAULTS = {"enabled": True, "min_score": 0.9, "max_dips": 80, "max_ratio": 0.3, "min_snr": 5.0}
HOURS_PER_DAY = 24.0


def catalogue_tags(root: Path) -> dict[int, str]:
    tags: dict[int, list[str]] = {}
    folder = Path(root) / "vet_known"
    for name in CATALOGUE_TABLES:
        path = folder / f"{name}.parquet"
        if not path.is_file():
            continue
        try:
            df = pd.read_parquet(path)
        except Exception:
            continue
        if "tic_id" not in df.columns:
            continue
        for _, r in df.iterrows():
            tic = pd.to_numeric(r["tic_id"], errors="coerce")
            if not np.isfinite(tic):
                continue
            if name == "toi":
                label = f"TOI-{r.get('toi')} {r.get('tfopwg_disposition') or ''}".strip()
            elif name == "ctoi":
                label = f"CTOI {r.get('ctoi')}"
            elif name == "eb":
                label = "TESS eclipsing binary"
            else:
                label = f"known planet {r.get('pl_name')}"
            tags.setdefault(int(tic), [])
            if label not in tags[int(tic)]:
                tags[int(tic)].append(label)
    return {k: "; ".join(v) for k, v in tags.items()}


def qlp_path(cache: Path, tic: int, sector: int) -> Path | None:
    folder = Path(cache) / "hlsp_qlp" / f"s{sector:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    pad = f"{tic:016d}"
    groups = "/".join(pad[i : i + 4] for i in range(0, 16, 4))
    for version in ("v01", "v02"):
        name = f"hlsp_qlp_tess_ffi_s{sector:04d}-{pad}_tess_{version}_llc.fits"
        local = folder / name
        if local.is_file() and local.stat().st_size > 0:
            return local
        missing = folder / (name + ".missing")
        if missing.is_file():
            continue
        uri = f"mast:HLSP/qlp/s{sector:04d}/{groups}/{name}"
        try:
            r = requests.get(MAST_FILE, params={"uri": uri}, timeout=TIMEOUT)
        except requests.RequestException:
            return None
        if r.status_code == 200 and r.content[:6] == b"SIMPLE":
            tmp = local.with_name(f"{local.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(r.content)
            tmp.replace(local)
            return local
        if r.status_code == 404:
            missing.write_text("")
    return None


def independent_depth(
    path: Path,
    t0: float,
    duration_h: float,
    columns: tuple[str, ...] = ("SAP_FLUX", "DET_FLUX", "KSPSAP_FLUX"),
) -> tuple[float, float, int]:
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        names = d.names
        col = next((c for c in columns if c in names), None)
        if col is None:
            return float("nan"), float("nan"), 0
        t = np.asarray(d["TIME"], dtype=np.float64)
        y = np.asarray(d[col], dtype=np.float64)
        q = (
            np.asarray(d["QUALITY"], dtype=np.int64)
            if "QUALITY" in names
            else np.zeros(len(t), np.int64)
        )
    ok = np.isfinite(t) & np.isfinite(y) & (q == 0)
    t, y = t[ok], y[ok]
    if t.size < 50:
        return float("nan"), float("nan"), 0
    y = y / np.median(y) - 1.0
    dur = duration_h / HOURS_PER_DAY

    def depth_at(c: float) -> tuple[float, int]:
        inn = np.abs(t - c) < 0.4 * dur
        side = (np.abs(t - c) > 0.75 * dur) & (np.abs(t - c) < 0.75 * dur + 0.75)
        if inn.sum() < 3 or side.sum() < 6:
            return float("nan"), int(inn.sum())
        return float(np.median(y[side]) - np.median(y[inn])), int(inn.sum())

    at, n_in = depth_at(t0)
    grid = np.arange(t.min() + 0.75, t.max() - 0.75, 0.02)
    vals = np.array([depth_at(c)[0] for c in grid])
    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return at, float("nan"), n_in
    sigma = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
    return at, sigma, n_in


def qlp_verdict(spoc: float, qlp: tuple[float, float, int], settings: dict[str, Any]) -> str:
    depth, sigma, n_in = qlp
    if not (
        np.isfinite(depth) and np.isfinite(sigma) and sigma > 0 and n_in >= 3 and np.isfinite(spoc)
    ):
        return "unavailable"
    if spoc <= 0:
        return "no dip in SPOC box"
    if spoc / sigma < float(settings["min_snr"]):
        return "too noisy"
    if depth < float(settings["max_ratio"]) * spoc:
        return "does not see it"
    return "confirms" if depth >= 0.5 * spoc else "partly sees it"
