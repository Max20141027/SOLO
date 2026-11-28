from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from solo.config import SoloConfig, load_config
from solo.data.clients import GaiaClient, gaia_adql
from solo.inject.pixels import PIXEL_TESTS, pixel_hosts, pixel_rows, run_pixel_injections, tpf_files
from solo.io.records import read_events
from solo.io.rundir import RunDir
from solo.logging import configure_logging
from solo.stages.s4_vetting.tier1 import PM_MARGIN_ARCSEC

SNR_BINS = (7.0, 15.0, 30.0, 1.0e9)
SNR_LABELS = ("7-15", "15-30", "30+")
PLANET_DISPOSITIONS = frozenset({"CP", "KP"})


def _sources_for(cfg: SoloConfig, allow_queries: bool) -> Callable[[Any], pd.DataFrame | None]:
    client = GaiaClient(cfg)
    settings = cfg.vetting.neighbours
    radius = settings.radius_px * settings.pixel_arcsec + PM_MARGIN_ARCSEC

    def lookup(target: Any) -> pd.DataFrame | None:
        if target.ra_deg is None or target.dec_deg is None:
            return None
        adql = gaia_adql(float(target.ra_deg), float(target.dec_deg), radius)
        if not allow_queries and not client.cache_path(adql).is_file():
            return None
        try:
            return client.cone(float(target.ra_deg), float(target.dec_deg), radius)
        except Exception:
            return None

    return lookup


def _limb(cfg: SoloConfig) -> Callable[[float | None], tuple[float, float, str]]:
    from solo.stages.s3_search.evidence import limb_darkening

    return lambda teff: limb_darkening(teff, None, cfg)


def pass_rates(frame: pd.DataFrame, snr_column: str) -> pd.DataFrame:
    if frame.empty or snr_column not in frame.columns:
        return pd.DataFrame()
    usable = frame[frame[snr_column].notna()].copy()
    usable["snr_bin"] = pd.cut(usable[snr_column], bins=list(SNR_BINS), labels=list(SNR_LABELS))
    rows: list[dict[str, Any]] = []
    for test in PIXEL_TESTS:
        column = f"status_{test}"
        if column not in usable.columns:
            continue
        for label, part in usable.groupby("snr_bin", observed=False):
            counts = part[column].value_counts().to_dict()
            n = len(part)
            rows.append(
                {
                    "test": test,
                    "snr_bin": str(label),
                    "n": n,
                    **{
                        f"n_{k}": int(counts.get(k, 0))
                        for k in ("pass", "uncertain", "fail", "not_run")
                    },
                    "fail_fraction": (counts.get("fail", 0) / n) if n else np.nan,
                    "pass_fraction": (counts.get("pass", 0) / n) if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _known_planets(runs: list[RunDir], cfg: SoloConfig, sources_for: Any) -> pd.DataFrame:
    from solo.sector import analyze_star

    out: list[dict[str, Any]] = []
    for run in runs:
        verdicts = pd.read_parquet(run.verdicts_path)
        known_ids = set(verdicts.loc[verdicts["verdict"] == "known", "event_id"])
        toi = pd.read_parquet(run.root / "vet_known" / "toi.parquet")
        nea = pd.read_parquet(run.root / "vet_known" / "nea.parquet")
        planets = set(nea["tic_id"].dropna().astype(int))
        planets |= set(
            toi.loc[toi["tfopwg_disposition"].isin(PLANET_DISPOSITIONS), "tic_id"]
            .dropna()
            .astype(int)
        )
        events = [
            e
            for e in read_events(run.events_path)
            if e.event_id in known_ids and e.tic_id in planets
        ]
        if not events:
            continue
        tpfs = tpf_files(cfg.data.root, events[0].sector)
        subset = pd.read_parquet(run.manifest_subset_path, columns=["tic_id", "path"])
        paths = dict(zip(subset["tic_id"].astype(int), subset["path"], strict=True))
        for event in events:
            tpf_path, lc_path = tpfs.get(event.tic_id), paths.get(event.tic_id)
            if tpf_path is None or not lc_path:
                continue
            record: dict[str, Any] = {
                "run": run.run_id,
                "event_id": event.event_id,
                "tic_id": event.tic_id,
                "sector": event.sector,
                "snr": event.snr_emp,
                "depth_ppm": event.depth_ppm,
                "duration_h": event.duration_h,
            }
            try:
                from solo.data.tpf import read_tpf

                products = analyze_star(Path(lc_path), cfg, level1=True)
                match = [e for e in products.events if abs(e.t0 - event.t0) < 0.05]
                if not match:
                    out.append({**record, "error": "event not rebuilt"})
                    continue
                rows = pixel_rows(
                    match[0],
                    products,
                    read_tpf(tpf_path),
                    sources_for(products.target),
                    cfg,
                    cfg.compute.seed,
                )
                for test in PIXEL_TESTS:
                    record[f"status_{test}"] = rows[test].status
                    record[f"note_{test}"] = rows[test].note[:300]
                out.append({**record, "error": ""})
            except Exception as exc:
                out.append({**record, "error": f"{type(exc).__name__}: {exc}"[:500]})
            print(record["event_id"], record.get("status_centroid"), flush=True)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pixel-check pass rates on known planets and fakes."
    )
    parser.add_argument("mode", choices=("known", "inject"))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs", default="s2_v7,s94_v7,s95_v7,s96_v7")
    parser.add_argument("--radii", default="2,4,8,15")
    parser.add_argument("--durations", default="2,8")
    parser.add_argument("--impact", type=float, default=0.0)
    parser.add_argument("--per-cell", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--allow-gaia-queries", action="store_true")
    args = parser.parse_args(argv)
    configure_logging(level="WARNING")
    cfg = load_config(overrides={"data": {"data_dir": str(args.data_dir), "fetch_missing": False}})
    os.environ["SOLO_DATA_DIR"] = str(args.data_dir)
    runs = [
        RunDir.open(cfg.data.root, name.strip()) for name in args.runs.split(",") if name.strip()
    ]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sources_for = _sources_for(cfg, args.allow_gaia_queries)
    if args.mode == "known":
        frame = _known_planets(runs, cfg, sources_for)
        frame.to_csv(out / "known_planet_pixels.csv", index=False)
        clean = frame[frame["error"].fillna("") == ""] if "error" in frame else frame
        rates = pass_rates(pd.DataFrame(clean), "snr")
        rates.to_csv(out / "known_planet_pixel_pass_rates.csv", index=False)
    else:
        hosts = pixel_hosts(runs, cfg.data.root)
        frame = run_pixel_injections(
            hosts,
            cfg,
            out / "scratch.fits",
            radii_rearth=[float(v) for v in args.radii.split(",")],
            durations_h=[float(v) for v in args.durations.split(",")],
            impact=args.impact,
            per_cell=args.per_cell,
            seed=args.seed,
            limb=_limb(cfg),
            sources_for=sources_for,
        )
        frame.to_csv(out / "pixel_injections.csv", index=False)
        found = (
            frame[frame["recovered"].fillna(False).astype(bool)] if "recovered" in frame else frame
        )
        rates = pass_rates(pd.DataFrame(found), "event_snr")
        rates.to_csv(out / "pixel_injection_pass_rates.csv", index=False)
    summary = {"mode": args.mode, "rows": len(frame), "rates": rates.to_dict("records")}
    (out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
