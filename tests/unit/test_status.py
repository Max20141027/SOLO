from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from solo import cli
from solo.cli import app
from solo.config import SoloConfig
from solo.io.rundir import RunDir
from solo.jobs import JobItem, JobRunner
from solo.status import run_status, status_report, status_sentences
from typer.testing import CliRunner

NOW = 1_800_000_000.0


def iso(seconds_ago: float) -> str:
    return datetime.fromtimestamp(NOW - seconds_ago, UTC).isoformat()


def build_run(
    root: Path,
    *,
    done: int,
    pending: int,
    failed: int = 0,
    running: int = 0,
    finish_gap_s: float = 6.0,
    heartbeat_age_s: float | None = 5.0,
    ended: bool = False,
) -> RunDir:
    run_dir = RunDir.create(root, "demo")
    total = done + pending + failed + running
    items = [JobItem(1000 + i, 2) for i in range(total)]
    with JobRunner(run_dir.jobs_path, workers=1) as runner:
        runner.submit("sector", items, "tests.unit.jobs_workers:nothing", job_id="sector")
    con = sqlite3.connect(run_dir.jobs_path)
    rows = con.execute("SELECT tic_id FROM items ORDER BY tic_id").fetchall()
    tics = [r[0] for r in rows]
    for index, tic in enumerate(tics[:done]):
        finished = iso((done - index) * finish_gap_s)
        con.execute("UPDATE items SET state='done', finished_at=? WHERE tic_id=?", (finished, tic))
    for tic in tics[done : done + failed]:
        con.execute("UPDATE items SET state='failed' WHERE tic_id=?", (tic,))
    for tic in tics[done + failed : done + failed + running]:
        con.execute("UPDATE items SET state='running' WHERE tic_id=?", (tic,))
    if heartbeat_age_s is not None:
        con.execute(
            "INSERT INTO job_runs (run_id, job_id, pid, started_at, heartbeat_at, ended_at) "
            "VALUES ('r', 'sector', 1, ?, ?, ?)",
            (NOW - 1000, NOW - heartbeat_age_s, NOW - 1 if ended else None),
        )
    con.commit()
    con.close()
    return run_dir


def test_status_reports_progress_rate_and_time_left(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=120, pending=60, running=0)
    status = run_status(run, now=NOW)
    assert (status.total, status.done, status.pending, status.failed) == (180, 120, 60, 0)
    assert status.active is True
    assert status.stars_per_min == pytest.approx(10.0, rel=0.1)
    assert status.eta_min == pytest.approx(6.0, rel=0.15)
    lines = status_sentences(status, clock=datetime(2026, 10, 7, 12, 0))
    assert lines[0] == "[12:00] Run demo: 120 of 180 stars done (66%)."
    assert lines[1].startswith("It is running now at about 10 stars per minute. About 6 min left.")
    assert lines[-1] == "No problems so far."


def test_status_says_when_the_run_is_not_running_and_how_to_continue(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=40, pending=60, heartbeat_age_s=900.0, ended=True)
    status = run_status(run, now=NOW)
    assert status.active is False
    lines = status_sentences(status, resume_hint="uv run solo sector --resume")
    assert "It is not running right now." in lines[1]
    assert "To continue: uv run solo sector --resume" in lines


def test_a_stale_heartbeat_means_not_running(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=40, pending=60, heartbeat_age_s=500.0)
    assert run_status(run, now=NOW).active is False


def test_status_reports_failures_and_completion(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=8, pending=0, failed=2, heartbeat_age_s=None)
    status = run_status(run, now=NOW)
    lines = status_sentences(status)
    assert "Every star is finished." in lines
    assert "2 stars hit a problem and will be retried on resume." in lines


def test_a_slow_start_has_no_time_estimate(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=2, pending=98)
    status = run_status(run, now=NOW)
    assert status.stars_per_min is None and status.eta_min is None
    assert "Still working out how long it will take." in status_sentences(status)[1]


def test_status_of_an_empty_database_is_an_error(tmp_path: Path) -> None:
    run = RunDir.create(tmp_path, "empty")
    with JobRunner(run.jobs_path, workers=1):
        pass
    with pytest.raises(LookupError):
        run_status(run, now=time.time())


def test_the_command_prints_plain_sentences(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = build_run(cfg.data.root, done=30, pending=10)
    sector_json = run.sector_path
    sector_json.write_text('{"sector": 2}', encoding="utf-8")
    monkeypatch.setattr(cli, "_need_drive", lambda *args, **kwargs: None)
    result = CliRunner().invoke(
        app, ["status", "--run-id", "demo", "--data-dir", str(cfg.data.root)]
    )
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert "Run demo:" in out and "Search: 30 of 40 stars done (75%)." in out


def test_the_report_lists_the_search_and_every_vetting_step(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=40, pending=0, heartbeat_age_s=None)
    with JobRunner(run.jobs_path, workers=1) as runner:
        runner.submit(
            "vet_t1",
            [JobItem(5000 + i, 2) for i in range(10)],
            "tests.unit.jobs_workers:nothing",
            job_id="vet_t1",
        )
    con = sqlite3.connect(run.jobs_path)
    con.execute(
        "UPDATE items SET state='done', finished_at=? WHERE job_id='vet_t1' AND tic_id < 5004",
        (iso(3.0),),
    )
    con.execute(
        "INSERT INTO job_runs (run_id, job_id, pid, started_at, heartbeat_at, ended_at) "
        "VALUES ('v', 'vet_t1', 2, ?, ?, NULL)",
        (NOW - 600, NOW - 4),
    )
    con.commit()
    con.close()
    with JobRunner(run.jobs_path, workers=1) as runner:
        runner.submit(
            "vet_var",
            [JobItem(5000 + i, 2) for i in range(10)],
            "tests.unit.jobs_workers:nothing",
            job_id="vet_var",
        )
    con = sqlite3.connect(run.jobs_path)
    con.execute("UPDATE items SET state='done', finished_at=? WHERE job_id='vet_var'", (iso(30.0),))
    con.commit()
    con.close()
    lines = status_report(
        run,
        sector_hint="uv run solo sector --resume",
        vet_hint="uv run solo vet --resume",
        now=NOW,
    )
    text = " ".join(lines)
    assert lines[0].endswith("Run demo:")
    assert "Search: 40 of 40 stars done (100%)." in text
    assert "Vetting step 1 (checking how steady each star is" in text
    assert "whether the dip is in the raw light and not in the sky background" in text
    assert "Vetting step 2 (checking neighbouring stars" in text
    assert text.index("Vetting step 1") < text.index("Vetting step 2")
    assert "10 of 10 stars done (100%)." in text
    assert "4 of 10 stars done (40%)." in text
    assert "It is running now" in text


def test_the_report_gives_the_vetting_resume_hint_for_a_stopped_vet(tmp_path: Path) -> None:
    run = build_run(tmp_path, done=40, pending=0, heartbeat_age_s=None)
    with JobRunner(run.jobs_path, workers=1) as runner:
        runner.submit(
            "vet_t1",
            [JobItem(5000 + i, 2) for i in range(10)],
            "tests.unit.jobs_workers:nothing",
            job_id="vet_t1",
        )
    lines = status_report(
        run, sector_hint="SECTORHINT", vet_hint="uv run solo vet --resume", now=NOW
    )
    text = " ".join(lines)
    assert "To continue: uv run solo vet --resume" in text
    assert "SECTORHINT" not in text
