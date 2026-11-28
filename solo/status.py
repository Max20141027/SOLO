from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from solo.io.rundir import RunDir
from solo.sector import english_duration

__all__ = ["RunStatus", "job_names", "run_status", "status_report", "status_sentences"]

RATE_WINDOW_MIN = 10.0
HEARTBEAT_FRESH_S = 60.0
MIN_STARS_FOR_RATE = 5


@dataclass(frozen=True)
class RunStatus:
    run_id: str
    job_id: str
    job_status: str
    total: int
    done: int
    failed: int
    running: int
    pending: int
    stars_per_min: float | None
    eta_min: float | None
    last_finished_s_ago: float | None
    active: bool


def _connect(run_dir: RunDir) -> sqlite3.Connection:
    uri = f"file:{run_dir.jobs_path.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=30.0)


def run_status(
    run_dir: RunDir, *, job_id: str | None = None, now: float | None = None
) -> RunStatus:
    clock = time.time() if now is None else now
    con = _connect(run_dir)
    try:
        job = con.execute(
            "SELECT job_id, status FROM jobs WHERE job_id = ? OR ? IS NULL "
            "ORDER BY created_at LIMIT 1",
            (job_id, job_id),
        ).fetchone()
        if job is None:
            raise LookupError(f"run {run_dir.run_id} has no job database entries")
        name, job_status = str(job[0]), str(job[1])
        counts = dict(
            con.execute(
                "SELECT state, COUNT(*) FROM items WHERE job_id = ? GROUP BY state", (name,)
            ).fetchall()
        )
        since = (
            datetime.fromtimestamp(clock, UTC) - timedelta(minutes=RATE_WINDOW_MIN)
        ).isoformat()
        recent = con.execute(
            "SELECT COUNT(*), MIN(finished_at), MAX(finished_at) FROM items "
            "WHERE job_id = ? AND state = 'done' AND finished_at >= ?",
            (name, since),
        ).fetchone()
        last = con.execute(
            "SELECT MAX(finished_at) FROM items WHERE job_id = ? AND state = 'done'", (name,)
        ).fetchone()[0]
        run = con.execute(
            "SELECT heartbeat_at, ended_at FROM job_runs WHERE job_id = ? "
            "ORDER BY started_at DESC LIMIT 1",
            (name,),
        ).fetchone()
    finally:
        con.close()
    done = int(counts.get("done", 0)) + int(counts.get("skipped", 0))
    failed = int(counts.get("failed", 0))
    running = int(counts.get("running", 0))
    pending = int(counts.get("pending", 0))
    total = done + failed + running + pending
    rate: float | None = None
    n_recent = int(recent[0] or 0)
    if n_recent >= MIN_STARS_FOR_RATE and recent[1] and recent[2]:
        first = datetime.fromisoformat(str(recent[1])).timestamp()
        latest = datetime.fromisoformat(str(recent[2])).timestamp()
        span_min = max((latest - first) / 60.0, 1.0 / 60.0)
        rate = n_recent / span_min
    eta = (pending + running) / rate if rate and (pending + running) else None
    ago = None
    if last:
        ago = max(0.0, clock - datetime.fromisoformat(str(last)).timestamp())
    active = bool(
        run is not None
        and run[1] is None
        and run[0] is not None
        and clock - float(run[0]) <= HEARTBEAT_FRESH_S
    )
    return RunStatus(
        run_id=run_dir.run_id,
        job_id=name,
        job_status=job_status,
        total=total,
        done=done,
        failed=failed,
        running=running,
        pending=pending,
        stars_per_min=rate,
        eta_min=eta,
        last_finished_s_ago=ago,
        active=active,
    )


def job_names(run_dir: RunDir) -> list[str]:
    con = _connect(run_dir)
    try:
        return [str(r[0]) for r in con.execute("SELECT job_id FROM jobs ORDER BY created_at")]
    finally:
        con.close()


def status_report(
    run_dir: RunDir,
    *,
    sector_hint: str = "",
    vet_hint: str = "",
    clock: datetime | None = None,
    now: float | None = None,
) -> list[str]:
    from solo.vet import STAGE_ORDER, STAGE_TITLES

    stamp = (clock or datetime.now()).strftime("%H:%M")
    lines = [f"[{stamp}] Run {run_dir.run_id}:"]
    names = job_names(run_dir)
    if not names:
        raise LookupError(f"run {run_dir.run_id} has no job database entries")
    ordered = [n for n in names if n not in STAGE_ORDER] + [n for n in STAGE_ORDER if n in names]
    for name in ordered:
        status = run_status(run_dir, job_id=name, now=now)
        if name in STAGE_TITLES:
            position = STAGE_ORDER.index(name) + 1
            label = f"Vetting step {position} ({STAGE_TITLES[name]})"
            hint = vet_hint
        else:
            label = "Search"
            hint = sector_hint
        lines.extend(status_sentences(status, resume_hint=hint, label=label))
    return lines


def status_sentences(
    status: RunStatus,
    *,
    resume_hint: str = "",
    clock: datetime | None = None,
    label: str | None = None,
) -> list[str]:
    stamp = (clock or datetime.now()).strftime("%H:%M")
    pct = int(100 * status.done / status.total) if status.total else 100
    counts = f"{status.done:,} of {status.total:,} stars done ({pct}%)."
    lines = [f"[{stamp}] Run {status.run_id}: {counts}" if label is None else f"{label}: {counts}"]
    remaining = status.pending + status.running
    if remaining == 0:
        lines.append("Every star is finished.")
    elif status.active:
        if status.stars_per_min and status.eta_min is not None:
            eta = (
                "Less than a minute left."
                if status.eta_min < 1
                else f"About {english_duration(status.eta_min)} left."
            )
            lines.append(
                f"It is running now at about {status.stars_per_min:.0f} stars per minute. {eta}"
            )
        else:
            lines.append("It is running now. Still working out how long it will take.")
    else:
        stopped = "It is not running right now."
        if status.last_finished_s_ago is not None:
            stopped += f" The last star finished {english_duration(status.last_finished_s_ago / 60.0)} ago."
        lines.append(stopped)
        if resume_hint:
            lines.append(f"To continue: {resume_hint}")
    if status.failed:
        noun = "star" if status.failed == 1 else "stars"
        lines.append(f"{status.failed:,} {noun} hit a problem and will be retried on resume.")
    else:
        lines.append("No problems so far.")
    return lines
