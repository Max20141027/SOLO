"""A made-up example run so the app can be tried (and tested) without real data.

Every star here is invented: the TIC numbers start at 9 000 000 001, which is
outside the real TIC range used by TESS targets, and every dip is synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

import solo
from solo.io.records import save_lightcurve, write_events
from solo.io.rundir import RunDir
from solo.io.vetting import write_verdicts, write_vetting
from solo.models import EventRecord, Interval, LightCurveRecord, Verdict, VettingResult

__all__ = ["DEMO_RUN_ID", "DEMO_SECTOR", "make_demo_run"]

DEMO_RUN_ID = "demo_example"
DEMO_SECTOR = 1
_FIRST_TIC = 9_000_000_001
# (depth ppm, duration h, verdict, failed test or None)
_DIPS: tuple[tuple[float, float, str, str | None], ...] = (
    (9000.0, 5.5, "survivor", None),
    (3200.0, 4.0, "survivor", None),
    (1500.0, 7.0, "rejected", "shape"),
    (6000.0, 2.5, "rejected", "centroid"),
    (800.0, 3.0, "rejected", "systematics_window"),
    (2500.0, 6.0, "survivor", None),
)
_TESTS: tuple[tuple[int, str], ...] = (
    (0, "systematics_window"),
    (0, "shape"),
    (0, "depth_radius"),
    (0, "secondary"),
    (1, "known_object"),
    (1, "neighbours"),
    (1, "asteroid"),
    (2, "centroid"),
    (2, "pixel_blur"),
)


def _light_curve(rng: np.random.Generator, tic: int, t0: float, depth: float, dur_h: float):
    time = np.arange(1325.3, 1353.2, 2.0 / 60 / 24)
    gap = (time > 1338.5) & (time < 1339.6)
    time = time[~gap]
    noise = 400e-6 + 200e-6 * rng.random()
    flux = 1.0 + rng.normal(0.0, noise, time.size)
    flux += 0.002 * np.sin(2 * np.pi * (time - time[0]) / (3 + 5 * rng.random()))
    half = dur_h / 48.0
    edge = 0.15 * dur_h / 24.0
    a = np.abs(time - t0)
    shape = np.clip((half - a) / edge, 0.0, 1.0)
    flux -= depth * 1e-6 * shape
    flux *= 12_000.0
    return LightCurveRecord(
        tic_id=tic,
        sector=DEMO_SECTOR,
        author="DEMO",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(time.size, noise * 12_000.0),
        quality=np.zeros(time.size, dtype=np.int32),
        usable=np.ones(time.size, dtype=bool),
        gaps=[Interval(start=1338.5, end=1339.6, kind="gap", note="made-up data download gap")],
        source_file="demo",
    )


def make_demo_run(data_root: Path, *, seed: int = 7) -> RunDir:
    """Write the example run under ``data_root/runs/demo_example`` and return it."""
    rng = np.random.default_rng(seed)
    rd = RunDir.create(Path(data_root), DEMO_RUN_ID)
    events: list[EventRecord] = []
    tests: list[VettingResult] = []
    verdicts: list[Verdict] = []
    stars = []
    for i, (depth, dur, verdict, failed) in enumerate(_DIPS):
        tic = _FIRST_TIC + i
        t0 = float(1327.0 + 24.0 * rng.random())
        if 1338.0 < t0 < 1340.0:
            t0 += 3.0
        save_lightcurve(_light_curve(rng, tic, t0, depth, dur), rd.lc_path(tic, DEMO_SECTOR))
        err = depth / (8 + 10 * rng.random())
        event_id = f"{tic}-S{DEMO_SECTOR:03d}-01"
        events.append(
            EventRecord(
                event_id=event_id,
                tic_id=tic,
                sector=DEMO_SECTOR,
                run_id=DEMO_RUN_ID,
                t0=t0,
                duration_h=dur,
                depth_ppm=depth,
                depth_err_ppm=err,
                snr_white=depth / err * 1.1,
                snr_emp=depth / err,
                dlogl=(depth / err) ** 2 / 2,
                template_family="trapezoid",
                ingress_frac=0.15,
                coverage_frac=1.0,
                rank_in_star=1,
            )
        )
        stopped = False
        for tier, test in _TESTS:
            status: Literal["pass", "fail", "not_run"] = (
                "not_run" if stopped else "fail" if test == failed else "pass"
            )
            stopped = stopped or status == "fail"
            tests.append(
                VettingResult(
                    event_id=event_id,
                    tic_id=tic,
                    sector=DEMO_SECTOR,
                    tier=tier,
                    test=test,
                    status=status,
                    metrics={} if status == "not_run" else {"value": round(float(rng.random()), 3)},
                    note="skipped: an earlier check failed"
                    if status == "not_run"
                    else "made-up example",
                )
            )
        verdicts.append(
            Verdict(
                event_id=event_id,
                tic_id=tic,
                sector=DEMO_SECTOR,
                verdict=verdict,  # type: ignore[arg-type]
                stopped_at=failed,
                n_fail=0 if failed is None else 1,
                reasons=[] if failed is None else [f"{failed} failed (example)"],
            )
        )
        stars.append(
            {
                "tic_id": tic,
                "sector": DEMO_SECTOR,
                "tmag": round(8.5 + 3 * float(rng.random()), 2),
                "teff_k": round(4800 + 1500 * float(rng.random())),
                "radius_rsun": round(0.7 + 0.8 * float(rng.random()), 2),
                "status": "ok",
            }
        )
    write_events(events, rd.events_path, run_id=DEMO_RUN_ID)
    write_events(events, rd.enriched_events_path, run_id=DEMO_RUN_ID)
    write_vetting(tests, rd.vetting_path)
    write_verdicts(verdicts, rd.verdicts_path)
    pd.DataFrame(stars).to_parquet(rd.stars_path, index=False)
    n_surv = sum(1 for v in verdicts if v.verdict == "survivor")
    summary = {
        "run_id": DEMO_RUN_ID,
        "sector": DEMO_SECTOR,
        "demo": True,
        "vetted": True,
        "n_raw_events": len(events),
        "n_targets": len(stars),
        "n_processed": len(stars),
        "n_survivors": n_surv,
        "n_rejected": len(events) - n_surv,
        "n_known": 0,
    }
    rd.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "run_id": DEMO_RUN_ID,
        "created_at": "2026-01-01T00:00:00Z",
        "command": "solo app --demo",
        "config_hash": "demo00000000",
        "solo_version": solo.__version__,
        "seed": seed,
        "status": "done",
    }
    rd.provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    (rd.root / "vet_run.json").write_text(
        json.dumps({"rules_tag": "demo", "rules_version": 0}) + "\n", encoding="utf-8"
    )
    return rd
