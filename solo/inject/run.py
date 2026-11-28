from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from solo.config import SoloConfig
from solo.inject.hosts import DEFAULT_MAX_RADIUS_RSUN, select_hosts, write_ensemble_subsets
from solo.inject.plan import GridSpec, LimbDarkening, build_plan, group_by_host
from solo.inject.worker import ENSEMBLE_DIR, SCRATCH_DIR
from solo.io.atomic import atomic_write_text
from solo.io.records import events_table
from solo.io.rundir import RunDir
from solo.io.vetting import verdicts_table, vetting_table
from solo.jobs import JobItem, JobRunner, JobSummary
from solo.logging import get_logger
from solo.models import EventRecord, Verdict, VettingResult
from solo.provenance import git_state

log = get_logger(__name__)

__all__ = [
    "CONFIG_NAME",
    "FAKE_EVENTS_NAME",
    "FAKE_VERDICTS_NAME",
    "FAKE_VETTING_NAME",
    "HOSTS_NAME",
    "JOB_ID",
    "PLAN_NAME",
    "RESULTS_NAME",
    "STATE_NAME",
    "InjectionStateMismatch",
    "collect_injections",
    "prepare_injection",
    "read_state",
    "run_injection",
]

JOB_ID = "inject"
STAGE = "inject"
WORKER = "solo.inject.worker:inject_host"
STATE_NAME = "inject.json"
HOSTS_NAME = "hosts.parquet"
PLAN_NAME = "plan.parquet"
RESULTS_NAME = "injections.parquet"
FAKE_EVENTS_NAME = "fake_s4_events.parquet"
FAKE_VETTING_NAME = "fake_s4_vetting.parquet"
FAKE_VERDICTS_NAME = "fake_s4_verdicts.parquet"
CONFIG_NAME = "config.yaml"
JOBS_NAME = "jobs.sqlite"
STATE_VERSION = 1
FULL_KEY = "full"
FLUSH_ROWS = 20_000


class InjectionStateMismatch(RuntimeError):
    pass


def read_state(out_dir: Path) -> dict[str, Any]:
    path = Path(out_dir) / STATE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: prepare the injection run first")
    state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return state


def _default_limb(cfg: SoloConfig) -> LimbDarkening:
    from solo.stages.s3_search.evidence import limb_darkening

    def limb(teff: float | None) -> tuple[float, float, str]:
        return limb_darkening(teff, None, cfg)

    return limb


def _rules_version() -> int:
    from solo.vet import VET_RULES_VERSION

    return int(VET_RULES_VERSION)


def _fingerprint(
    spec: GridSpec, sources: Sequence[str], max_radius_rsun: float, skip_tics: Collection[int]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "grid": spec.as_dict(),
        "source_runs": list(sources),
        "max_radius_rsun": float(max_radius_rsun),
    }
    if skip_tics:
        out["skip_tics"] = sorted(int(tic) for tic in skip_tics)
    return out


def prepare_injection(
    out_dir: Path,
    sources: Sequence[str],
    cfg: SoloConfig,
    spec: GridSpec,
    *,
    max_radius_rsun: float = DEFAULT_MAX_RADIUS_RSUN,
    limb: LimbDarkening | None = None,
    check_files: bool = True,
    skip_tics: Collection[int] = (),
) -> dict[str, Any]:
    out = Path(out_dir)
    wanted = json.loads(json.dumps(_fingerprint(spec, sources, max_radius_rsun, skip_tics)))
    state_path = out / STATE_NAME
    if state_path.is_file():
        state = read_state(out)
        if state.get("fingerprint") != wanted:
            raise InjectionStateMismatch(
                f"{out} was prepared with a different grid or host choice; use a new folder"
            )
        return state
    out.mkdir(parents=True, exist_ok=True)
    root = cfg.data.root
    runs = [RunDir.open(root, name) for name in sources]
    pool = select_hosts(
        runs,
        root,
        max_radius_rsun=max_radius_rsun,
        check_files=check_files,
        kinds=spec.host_kinds,
        skip_tics=skip_tics,
    )
    if pool.hosts.empty:
        raise ValueError("no host stars passed the planet-free rules")
    plan = build_plan(pool.hosts, spec, limb or _default_limb(cfg))
    sectors: dict[str, str] = {}
    for run in runs:
        write_ensemble_subsets(run, pool.hosts, out / ENSEMBLE_DIR)
        sector = pool.hosts.loc[pool.hosts["source_run"] == run.run_id, "sector"]
        if not sector.empty:
            sectors[str(int(sector.iloc[0]))] = str(run.root)
    pool.hosts.to_parquet(out / HOSTS_NAME, index=False)
    plan.to_parquet(out / PLAN_NAME, index=False)
    atomic_write_text(out / CONFIG_NAME, cfg.to_yaml())
    sha, dirty = git_state()
    per_bin = pool.hosts.groupby("tmag_bin").size().to_dict()
    labels = pool.hosts["host_kind"].astype(str) + " " + pool.hosts["tmag_bin"].astype(str)
    per_kind = labels.value_counts().to_dict()
    state = {
        "state_version": STATE_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "fingerprint": wanted,
        "rules_version": _rules_version(),
        "git_sha": sha,
        "git_dirty": dirty,
        "config_hash": cfg.hash(),
        "run_roots": sectors,
        "n_hosts": len(pool.hosts),
        "hosts_per_bin": {str(k): int(v) for k, v in per_bin.items()},
        "hosts_per_kind_and_bin": {str(k): int(v) for k, v in sorted(per_kind.items())},
        "excluded": pool.excluded,
        "n_injections": len(plan),
        "n_unique_hosts_used": int(plan[["tic_id", "sector"]].drop_duplicates().shape[0]),
    }
    atomic_write_text(state_path, json.dumps(state, indent=1, default=str))
    log.info("inject.prepared", out_dir=str(out), n_injections=len(plan), n_hosts=len(pool.hosts))
    return state


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _item_order(item: JobItem) -> tuple[int, int, int, int]:
    first = item.payload["injections"][0]
    return (item.sector, int(first["camera"]), int(first["ccd"]), item.tic_id)


def _items(plan: pd.DataFrame) -> list[JobItem]:
    keep = [
        "injection_id",
        "tic_id",
        "file",
        "t0",
        "k",
        "b",
        "t14_h",
        "u1",
        "u2",
        "sector",
        "camera",
        "ccd",
        "radius_rsun",
        "tmag",
    ]
    order = plan.sort_values(["sector", "camera", "ccd", "tic_id", "injection_id"])
    items: list[JobItem] = []
    for tic, sector, part in group_by_host(order):
        rows = [{k: _clean(v) for k, v in rec.items()} for rec in part[keep].to_dict("records")]
        items.append(JobItem(tic_id=tic, sector=sector, payload={"injections": rows}))
    items.sort(key=_item_order)
    return items


def run_injection(
    out_dir: Path,
    *,
    workers: int,
    limit: int | None = None,
    progress: Callable[[JobSummary], None] | None = None,
    progress_every_s: float = 60.0,
) -> JobSummary:
    out = Path(out_dir)
    state = read_state(out)
    plan = pd.read_parquet(out / PLAN_NAME)
    (out / SCRATCH_DIR).mkdir(parents=True, exist_ok=True)
    params = {
        "config_path": str(out / CONFIG_NAME),
        "out_dir": str(out),
        "run_roots": dict(state["run_roots"]),
    }
    with JobRunner(out / JOBS_NAME, workers=workers, max_attempts=2) as runner:
        runner.submit(STAGE, _items(plan), WORKER, params, job_id=JOB_ID)
        summary = runner.resume(
            JOB_ID, progress=progress, progress_every_s=progress_every_s, limit=limit
        )
    collect_injections(out)
    return summary


class _FullWriter:
    def __init__(self, out: Path) -> None:
        self.paths = {
            "events": out / FAKE_EVENTS_NAME,
            "vetting": out / FAKE_VETTING_NAME,
            "verdicts": out / FAKE_VERDICTS_NAME,
        }
        self.events: list[EventRecord] = []
        self.event_ids: list[int] = []
        self.vetting: list[VettingResult] = []
        self.vetting_ids: list[int] = []
        self.verdicts: list[Verdict] = []
        self.writers: dict[str, pq.ParquetWriter] = {}

    def add(self, injection_id: int, full: dict[str, Any]) -> None:
        self.events.append(EventRecord.model_validate(full["event"]))
        self.event_ids.append(injection_id)
        self.verdicts.append(Verdict.model_validate(full["verdict"]))
        for raw in full["vetting"]:
            self.vetting.append(VettingResult.model_validate(raw))
            self.vetting_ids.append(injection_id)
        if len(self.vetting) >= FLUSH_ROWS:
            self.flush()

    def _tables(self) -> dict[str, pa.Table]:
        from solo.inject.vetting import FAKE_RUN_ID

        events = events_table(self.events).replace_schema_metadata(
            {b"schema_version": b"1", b"run_id": FAKE_RUN_ID.encode("utf-8")}
        )
        return {
            "events": events.append_column("injection_id", pa.array(self.event_ids, pa.int64())),
            "vetting": vetting_table(self.vetting).append_column(
                "injection_id", pa.array(self.vetting_ids, pa.int64())
            ),
            "verdicts": verdicts_table(self.verdicts).append_column(
                "injection_id", pa.array(self.event_ids, pa.int64())
            ),
        }

    def flush(self) -> None:
        for name, table in self._tables().items():
            writer = self.writers.get(name)
            if writer is None:
                tmp = self.paths[name].with_name(self.paths[name].name + ".tmp")
                writer = pq.ParquetWriter(str(tmp), table.schema)
                self.writers[name] = writer
            if table.num_rows:
                writer.write_table(table)
        self.events, self.event_ids, self.verdicts = [], [], []
        self.vetting, self.vetting_ids = [], []

    def close(self) -> None:
        self.flush()
        for name, writer in self.writers.items():
            writer.close()
            path = self.paths[name]
            os.replace(path.with_name(path.name + ".tmp"), path)


def collect_injections(out_dir: Path) -> pd.DataFrame:
    out = Path(out_dir)
    state = read_state(out)
    plan = pd.read_parquet(out / PLAN_NAME)
    rows: list[dict[str, Any]] = []
    full = _FullWriter(out)
    with JobRunner(out / JOBS_NAME, workers=1) as runner:
        for _, _, result in runner.results(JOB_ID):
            for record in result.get("injections", []):
                detail = record.pop(FULL_KEY, None)
                if detail is not None:
                    full.add(int(record["injection_id"]), detail)
                rows.append(record)
    full.close()
    results = pd.DataFrame(rows)
    if results.empty:
        results = pd.DataFrame({"injection_id": pd.Series(dtype="int64")})
    merged = plan.merge(results, on="injection_id", how="inner")
    merged["rules_version"] = int(state["rules_version"])
    merged["git_sha"] = str(state.get("git_sha") or "")
    merged.to_parquet(out / RESULTS_NAME, index=False)
    return merged
