from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from solo.config import SoloConfig
from solo.data.asteroids_local import (
    CONES_NAME,
    HITS_NAME,
    Cone,
    compute_cones,
    latest_mpcorb,
    read_mpcorb,
    tess_ephemeris,
)
from solo.data.tables import BJD_OFFSET
from solo.io.atomic import atomic_write_text
from solo.io.rundir import RunDir
from solo.logging import get_logger
from solo.models import EventRecord
from solo.stages.s4_vetting.tier1 import _asteroid_epochs

log = get_logger(__name__)

__all__ = ["SUMMARY_NAME", "TIER1_JOB", "plan_cones", "precompute_asteroids"]

TIER1_JOB = "vet_t1"
SUMMARY_NAME = "asteroids_local.json"
HOURS_PER_DAY = 24.0


def _number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def plan_cones(run_dir: RunDir, cfg: SoloConfig) -> list[Cone]:
    path = run_dir.jobs_path
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run solo vet up to the tier-1 stage first")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        payloads = [
            json.loads(row[0])
            for row in connection.execute(
                "SELECT payload_json FROM items WHERE job_id = ?", (TIER1_JOB,)
            )
        ]
    finally:
        connection.close()
    if not payloads:
        raise ValueError(f"run {run_dir.run_id} has no tier-1 vetting items yet")
    settings = cfg.vetting.asteroid
    cones: list[Cone] = []
    for payload in payloads:
        star = payload.get("star", {})
        ra, dec = _number(star.get("ra_deg")), _number(star.get("dec_deg"))
        if ra is None or dec is None:
            continue
        wanted = set(payload.get("event_ids", []))
        for raw in payload.get("events", []):
            event = EventRecord.model_validate(raw)
            if event.event_id not in wanted or not event.duration_h > 0.0:
                continue
            offsets_h, _ = _asteroid_epochs(event.duration_h, settings.n_epochs)
            for offset_h in offsets_h:
                epoch = float(event.t0 + float(offset_h) / HOURS_PER_DAY + BJD_OFFSET)
                cones.append(Cone(ra, dec, epoch, settings.radius_arcsec))
    return cones


def precompute_asteroids(
    run_dir: RunDir, cfg: SoloConfig, mpcorb: Path | None = None
) -> dict[str, Any]:
    started = time.perf_counter()
    cones = plan_cones(run_dir, cfg)
    if not cones:
        raise ValueError(f"run {run_dir.run_id}: no events need an asteroid check")
    source = Path(mpcorb) if mpcorb is not None else latest_mpcorb(cfg.data.root)
    orbits = read_mpcorb(source)
    epochs = [cone.epoch_jd for cone in cones]
    ephemeris = tess_ephemeris(min(epochs), max(epochs))
    cone_frame, hits = compute_cones(cones, orbits, ephemeris)
    cone_frame.to_parquet(run_dir.root / CONES_NAME, index=False)
    hits.to_parquet(run_dir.root / HITS_NAME, index=False)
    summary = {
        "run_id": run_dir.run_id,
        "orbit_file": source.name,
        "n_orbits": len(orbits),
        "n_cones": len(cones),
        "n_hits": len(hits),
        "n_cones_with_hits": int(hits["cone"].nunique()) if len(hits) else 0,
        "radius_arcsec": cfg.vetting.asteroid.radius_arcsec,
        "observer": "TESS (JPL Horizons -95, heliocentric ecliptic vectors)",
        "seconds": round(time.perf_counter() - started, 1),
    }
    atomic_write_text(run_dir.root / SUMMARY_NAME, json.dumps(summary, indent=1))
    log.info("asteroids.precomputed", **summary)
    return summary
