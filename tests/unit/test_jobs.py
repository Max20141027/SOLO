from __future__ import annotations

import contextlib
import json
import logging
import multiprocessing
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import structlog
from solo import jobs
from solo.config import SoloConfig
from solo.jobs import JobItem, JobRunner, JobSummary
from solo.logging import configure_logging

TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

THREAD_VARS = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
ULID_PATTERN = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")


def worker(name: str) -> str:
    return f"jobs_workers:{name}"


def make_items(n: int, *, sector: int = 2, start: int = 1) -> list[JobItem]:
    return [JobItem(tic_id=start + i, sector=sector, payload={"index": i}) for i in range(n)]


def item_rows(db_path: Path, job_id: str) -> dict[tuple[int, int], tuple[str, int, str]]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT tic_id, sector, state, attempts, error FROM items WHERE job_id = ?",
            (job_id,),
        ).fetchall()
    finally:
        conn.close()
    return {(r[0], r[1]): (r[2], r[3], r[4]) for r in rows}


def job_status(db_path: Path, job_id: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        return str(
            conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()[0]
        )
    finally:
        conn.close()


def edit_db(db_path: Path, *statements: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    finally:
        conn.close()


def called_tics(directory: Path) -> list[int]:
    return [int(p.name.rsplit("_", 1)[-1]) for p in sorted(directory.glob("call_*"))]


def process_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(0x00100000, 0, pid)
        if not handle:
            return False
        try:
            return bool(kernel32.WaitForSingleObject(handle, 0) == 0x102)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_process(pid: int) -> None:
    with contextlib.suppress(OSError):
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


def wait_until(predicate: Callable[[], bool], timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def marker_pids(directory: Path, tic: int | None = None) -> set[int]:
    pids: set[int] = set()
    for path in directory.glob("pid_*"):
        _, pid, marker_tic = path.name.split("_")
        if tic is None or int(marker_tic) == tic:
            pids.add(int(pid))
    return pids


class Background:
    def __init__(self, function: Callable[[], Any]) -> None:
        self.result: Any = None
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, args=(function,), daemon=True)

    def _run(self, function: Callable[[], Any]) -> None:
        try:
            self.result = function()
        except BaseException as exc:
            self.error = exc

    def start(self) -> Background:
        self.thread.start()
        return self

    def join(self, timeout: float = 120.0) -> None:
        self.thread.join(timeout)
        assert not self.thread.is_alive()


def insert_run(db_path: Path, job_id: str, pid: int, *, age_s: float = 0.0) -> None:
    stamp = time.time() - age_s
    edit_db(
        db_path,
        "INSERT INTO job_runs (run_id, job_id, pid, started_at, heartbeat_at)"
        f" VALUES ('ghost', '{job_id}', {pid}, {stamp}, {stamp})",
    )


def run_rows(db_path: Path, job_id: str) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT run_id, pid, started_at, heartbeat_at, ended_at FROM job_runs"
            " WHERE job_id = ? ORDER BY started_at",
            (job_id,),
        ).fetchall()
    finally:
        conn.close()


@pytest.fixture
def db_path(cfg: SoloConfig) -> Path:
    return cfg.data.root / "jobs" / "jobs.sqlite"


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    level = root.level
    yield
    for handler in list(root.handlers):
        if handler.get_name() == "solo":
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)
    structlog.reset_defaults()


def test_database_is_created_in_wal_mode(db_path: Path) -> None:
    with JobRunner(db_path, workers=1):
        pass
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert {"jobs", "items"} <= tables


def test_constructor_validates_arguments(db_path: Path) -> None:
    with pytest.raises(ValueError):
        JobRunner(db_path, workers=0)
    with pytest.raises(ValueError):
        JobRunner(db_path, max_attempts=0)
    with pytest.raises(ValueError):
        JobRunner(db_path, numba_threads_per_worker=0)


def test_default_worker_count_leaves_two_cores_free(db_path: Path) -> None:
    with JobRunner(db_path) as runner:
        assert runner.workers == max(1, (os.cpu_count() or 2) - 2)


def test_closed_runner_rejects_use(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(1), worker("nothing"))
    with pytest.raises(RuntimeError):
        runner.status(job)
    runner.close()


@pytest.mark.parametrize(
    "bad", ["", "has space", "a/b", "dot.dot", "x" * 65, "café", "new\nline", "١٢"]
)
def test_invalid_job_ids_and_stage_names_are_rejected(db_path: Path, bad: str) -> None:
    with JobRunner(db_path, workers=1) as runner:
        with pytest.raises(ValueError):
            runner.submit("search", make_items(1), worker("nothing"), job_id=bad)
        with pytest.raises(ValueError):
            runner.submit(bad, make_items(1), worker("nothing"))
        with pytest.raises(ValueError):
            runner.status(bad)


@pytest.mark.parametrize("bad", ["nocolon", "pkg.mod:", ":fn", "a b:c", "pkg/mod:fn", "pkg:fn()"])
def test_invalid_worker_specs_are_rejected(db_path: Path, bad: str) -> None:
    with JobRunner(db_path, workers=1) as runner:
        with pytest.raises(ValueError):
            runner.submit("search", make_items(1), bad)


def test_valid_ids_of_maximum_length_are_accepted(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("s" * 64, make_items(1), worker("nothing"), job_id="J-" + "9" * 62)
        assert runner.status(job).stage == "s" * 64


def test_unknown_job_raises_lookup_error(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        for call in (runner.status, runner.run, runner.resume, runner.failures, runner.results):
            with pytest.raises(LookupError):
                call("missing")


def test_generated_job_id_is_a_ulid(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        first = runner.submit("search", make_items(1), worker("nothing"))
        second = runner.submit("search", make_items(1), worker("nothing"))
    assert ULID_PATTERN.fullmatch(first)
    assert ULID_PATTERN.fullmatch(second)
    assert first != second


def test_submit_is_idempotent_and_only_adds_new_items(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit(
            "search", make_items(5), worker("nothing"), {"a": 1, "b": 2}, job_id="j1"
        )
        assert job == "j1"
        assert runner.status(job).total == 5
        again = runner.submit(
            "search", make_items(5), worker("nothing"), {"b": 2, "a": 1}, job_id="j1"
        )
        assert again == "j1"
        assert runner.status(job).total == 5
        runner.submit("search", make_items(8), worker("nothing"), {"a": 1, "b": 2}, job_id="j1")
        assert runner.status(job).total == 8
        assert runner.status(job).pending == 8


def test_submit_collapses_duplicate_pairs_and_keeps_sectors_distinct(db_path: Path) -> None:
    items = [
        JobItem(5, 1, {"v": "first"}),
        JobItem(5, 1, {"v": "second"}),
        JobItem(5, 2),
        JobItem(6, 1),
    ]
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", items, worker("echo"))
        assert runner.status(job).total == 3
        runner.run(job)
        payloads = {(t, s): r["payload"] for t, s, r in runner.results(job)}
    assert payloads[(5, 1)] == {"v": "first"}
    assert payloads[(5, 2)] == {}


def test_resubmitting_with_a_different_definition_is_refused(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(2), worker("nothing"), {"a": 1}, job_id="j1")
        with pytest.raises(ValueError):
            runner.submit("other", make_items(2), worker("nothing"), {"a": 1}, job_id="j1")
        with pytest.raises(ValueError):
            runner.submit("search", make_items(2), worker("echo"), {"a": 1}, job_id="j1")
        with pytest.raises(ValueError):
            runner.submit("search", make_items(2), worker("nothing"), {"a": 2}, job_id="j1")
        assert runner.status("j1").total == 2


def test_submit_rejects_non_integer_identifiers_without_partial_writes(db_path: Path) -> None:
    items: list[Any] = [JobItem(1, 1), JobItem(2.5, 1)]
    with JobRunner(db_path, workers=1) as runner:
        with pytest.raises(TypeError):
            runner.submit("search", items, worker("nothing"), job_id="j1")
        with pytest.raises(LookupError):
            runner.status("j1")


def test_in_process_run_collects_results(db_path: Path) -> None:
    items = [JobItem(10 + i, 3, {"index": i, "nested": {"k": [i, i + 1]}}) for i in range(6)]
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", items, worker("echo"), {"scale": 2.5}, job_id="ok")
        summary = runner.run(job)
        assert isinstance(summary, JobSummary)
        assert (summary.job_id, summary.stage) == ("ok", "search")
        assert (summary.total, summary.done, summary.failed, summary.skipped) == (6, 6, 0, 0)
        assert (summary.pending, summary.running) == (0, 0)
        assert summary.elapsed_s >= 0.0
        assert runner.status(job).done == 6
        assert runner.status(job).elapsed_s >= 0.0
        rows = list(runner.results(job))
    assert [(t, s) for t, s, _ in rows] == [(10 + i, 3) for i in range(6)]
    for index, (tic, sector, result) in enumerate(rows):
        assert result["tic"] == tic and result["sector"] == sector
        assert result["payload"] == {"index": index, "nested": {"k": [index, index + 1]}}
        assert result["params"] == {"scale": 2.5}
        assert result["pid"] == os.getpid()
    assert job_status(db_path, "ok") == "complete"


def test_results_survive_reopening_the_database(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(4), worker("echo"), job_id="persist")
        runner.run("persist")
    with JobRunner(db_path, workers=1) as reopened:
        assert reopened.status("persist").done == 4
        assert [t for t, _, _ in reopened.results("persist")] == [1, 2, 3, 4]


def test_results_are_paged_in_submission_order(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "RESULT_PAGE", 3)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(10, start=100), worker("nothing"))
        runner.run(job)
        assert [t for t, _, _ in runner.results(job)] == list(range(100, 110))


def test_numpy_and_path_values_are_stored_as_json(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(1, start=8, sector=4), worker("numpy_result"))
        runner.run(job)
        ((tic, sector, result),) = list(runner.results(job))
    assert (tic, sector) == (8, 4)
    assert result["mean"] == 4.0
    assert result["count"] == 8
    assert result["values"] == [4, 5, 6]
    assert Path(result["where"]) == Path("a") / "b"


def test_none_return_is_done_with_empty_result(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("nothing"))
        summary = runner.run(job)
        assert summary.done == 3
        assert [r for _, _, r in runner.results(job)] == [{}, {}, {}]


def test_outcome_objects_control_the_final_state(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit("search", make_items(6), worker("statuses"), job_id="mixed")
        summary = runner.run(job)
        assert (summary.done, summary.skipped, summary.failed) == (2, 2, 2)
        assert [(t, r["ok"]) for t, _, r in runner.results(job)] == [(2, 2), (5, 5)]
        assert runner.failures(job) == [(1, 2, "declined by worker"), (4, 2, "declined by worker")]
    rows = item_rows(db_path, "mixed")
    assert rows[(1, 2)][:2] == ("failed", 2)
    assert rows[(3, 2)] == ("skipped", 0, "not needed")
    assert rows[(2, 2)] == ("done", 0, "")


def test_exception_is_retried_then_recorded_as_a_permanent_failure(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=3) as runner:
        job = runner.submit("search", make_items(4), worker("fail_always"), job_id="bad")
        summary = runner.run(job)
        assert (summary.done, summary.failed, summary.pending, summary.running) == (0, 4, 0, 0)
        failures = runner.failures(job)
    assert [(t, s) for t, s, _ in failures] == [(1, 2), (2, 2), (3, 2), (4, 2)]
    for tic, _, error in failures:
        assert "Traceback" in error
        assert f"ValueError: bad item {tic}" in error
    rows = item_rows(db_path, "bad")
    assert all(state == "failed" and attempts == 3 for state, attempts, _ in rows.values())
    assert job_status(db_path, "bad") == "complete"


def test_transient_failure_succeeds_on_retry(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "markers")}
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit("search", make_items(5), worker("flaky"), params, job_id="flaky")
        summary = runner.run(job)
        assert (summary.done, summary.failed) == (5, 0)
        assert runner.failures(job) == []
    rows = item_rows(db_path, "flaky")
    assert all(
        state == "done" and attempts == 1 and error == ""
        for state, attempts, error in rows.values()
    )


def test_retries_run_after_the_first_pass_over_pending_items(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "markers"), "flaky": 1}
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit("search", make_items(4), worker("fail_first_once"), params)
        runner.run(job)
    assert called_tics(tmp_path / "markers") == [1, 2, 3, 4, 1]


def test_single_attempt_budget_means_no_retry(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "markers")}
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        job = runner.submit("search", make_items(3), worker("flaky"), params)
        summary = runner.run(job)
    assert (summary.done, summary.failed) == (0, 3)


def test_long_tracebacks_are_truncated(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        job = runner.submit("search", make_items(1), worker("fail_long"))
        runner.run(job)
        ((_, _, error),) = runner.failures(job)
    assert len(error) == 4000
    assert error.rstrip().endswith("x")


def test_bad_return_values_fail_the_item(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        returned = runner.submit("search", make_items(2), worker("bad_return"), job_id="ret")
        stored = runner.submit("search", make_items(2), worker("unserialisable"), job_id="ser")
        runner.run(returned)
        runner.run(stored)
        assert all("TypeError" in e and "list" in e for _, _, e in runner.failures(returned))
        assert all("not JSON serialisable" in e for _, _, e in runner.failures(stored))


def test_unresolvable_worker_fails_items_without_crashing_the_run(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        missing_module = runner.submit("search", make_items(2), "no_such_module_xyz:fn", job_id="m")
        missing_attr = runner.submit("search", make_items(2), worker("no_such_fn"), job_id="a")
        runner.run(missing_module)
        runner.run(missing_attr)
        assert all("ModuleNotFoundError" in e for _, _, e in runner.failures(missing_module))
        assert all("no_such_fn" in e for _, _, e in runner.failures(missing_attr))


def test_limit_stops_after_that_many_items_and_resume_finishes(
    db_path: Path, tmp_path: Path
) -> None:
    params = {"dir": str(tmp_path / "calls")}
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(7), worker("count_calls"), params, job_id="lim")
        first = runner.run(job, limit=3)
        assert (first.done, first.pending, first.total) == (3, 4, 7)
        assert job_status(db_path, "lim") == "partial"
        none = runner.run(job, limit=0)
        assert (none.done, none.pending) == (3, 4)
        rest = runner.run(job)
        assert (rest.done, rest.pending) == (7, 0)
        assert job_status(db_path, "lim") == "complete"
        with pytest.raises(ValueError):
            runner.run(job, limit=-1)
    assert sorted(called_tics(tmp_path / "calls")) == [1, 2, 3, 4, 5, 6, 7]


def test_resume_after_simulated_kill_requeues_running_and_retryable_items(
    db_path: Path, tmp_path: Path
) -> None:
    params = {"dir": str(tmp_path / "calls")}
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(8), worker("count_calls"), params, job_id="kill")
        first = runner.run("kill", limit=3)
        assert (first.done, first.pending) == (3, 5)
    edit_db(
        db_path,
        "UPDATE items SET state='running' WHERE job_id='kill' AND tic_id IN (4, 5)",
        "UPDATE items SET state='failed', attempts=1, error='boom' WHERE tic_id = 6",
        "UPDATE items SET state='failed', attempts=2, error='dead' WHERE tic_id = 7",
    )
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        before = runner.status("kill")
        assert (before.done, before.running, before.failed, before.pending) == (3, 2, 2, 1)
        summary = runner.resume("kill")
        assert (summary.done, summary.failed, summary.pending, summary.running) == (7, 1, 0, 0)
        assert runner.failures("kill") == [(7, 2, "dead")]
        calls_after_resume = len(list((tmp_path / "calls").iterdir()))
        again = runner.resume("kill")
        assert (again.done, again.failed) == (7, 1)
        assert len(list((tmp_path / "calls").iterdir())) == calls_after_resume
    assert sorted(called_tics(tmp_path / "calls")) == [1, 2, 3, 4, 5, 6, 8]


def test_resume_with_a_larger_attempt_budget_retries_failed_items(
    db_path: Path, tmp_path: Path
) -> None:
    params = {"dir": str(tmp_path / "markers")}
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        runner.submit("search", make_items(4), worker("flaky"), params, job_id="budget")
        assert runner.run("budget").failed == 4
        assert runner.resume("budget").failed == 4
    with JobRunner(db_path, workers=1, max_attempts=3) as runner:
        summary = runner.resume("budget")
        assert (summary.done, summary.failed) == (4, 0)


def test_run_marks_exhausted_pending_items_as_failed(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        runner.submit("search", make_items(2), worker("nothing"), job_id="ex")
        edit_db(db_path, "UPDATE items SET attempts=2 WHERE tic_id=1")
        summary = runner.run("ex")
        assert (summary.done, summary.failed, summary.pending) == (1, 1, 0)
        ((tic, _, error),) = runner.failures("ex")
        assert tic == 1 and error == "attempt limit reached"


def test_keyboard_interrupt_returns_the_running_item_to_pending(db_path: Path) -> None:
    params = {"at": 3}
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(6), worker("interrupt_at"), params, job_id="ki")
        with pytest.raises(KeyboardInterrupt):
            runner.run(job)
        summary = runner.status(job)
        assert (summary.done, summary.pending, summary.running, summary.failed) == (2, 4, 0, 0)
    rows = item_rows(db_path, "ki")
    assert rows[(3, 2)] == ("pending", 0, "")
    assert job_status(db_path, "ki") == "partial"


def test_progress_callback_is_rate_limited_and_called_at_the_end(db_path: Path) -> None:
    seen: list[JobSummary] = []
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(6), worker("nothing"), job_id="p1")
        summary = runner.run("p1", progress=seen.append, progress_every_s=1000.0)
        assert len(seen) == 1
        assert seen[0].done == 6 and seen[0].pending == 0
        assert seen[0].done == summary.done
        seen.clear()
        runner.submit("search", make_items(6), worker("nothing"), job_id="p2")
        runner.run("p2", progress=seen.append, progress_every_s=0.0)
    assert len(seen) == 7
    assert [s.done for s in seen] == [1, 2, 3, 4, 5, 6, 6]
    assert seen[-1].pending == 0


def test_progress_every_s_must_not_be_negative(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(1), worker("nothing"), job_id="neg")
        with pytest.raises(ValueError):
            runner.run("neg", progress_every_s=-1.0)


def test_empty_job_runs_and_completes(db_path: Path) -> None:
    seen: list[JobSummary] = []
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", [], worker("nothing"), job_id="empty")
        summary = runner.run(job, progress=seen.append)
        assert (summary.total, summary.done, summary.pending) == (0, 0, 0)
        assert len(seen) == 1
    assert job_status(db_path, "empty") == "complete"


def test_init_worker_sets_every_thread_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in THREAD_VARS:
        monkeypatch.setenv(name, "9")
    jobs._init_worker(3)
    assert {os.environ[name] for name in THREAD_VARS} == {"3"}


def test_pool_run_processes_items_in_spawned_workers(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", make_items(10), worker("report_env"), job_id="pool")
        summary = runner.run(job)
        assert (summary.total, summary.done, summary.failed) == (10, 10, 0)
        rows = [r for _, _, r in runner.results(job)]
    assert {r["pid"] for r in rows}.isdisjoint({os.getpid()})
    for row in rows:
        assert (row["numba"], row["omp"], row["mkl"], row["openblas"]) == ("1", "1", "1", "1")
    assert all(name not in os.environ for name in THREAD_VARS)


def test_pool_threads_per_worker_is_forwarded(db_path: Path) -> None:
    with JobRunner(db_path, workers=2, numba_threads_per_worker=2) as runner:
        job = runner.submit("search", make_items(4), worker("report_env"))
        runner.run(job)
        rows = [r for _, _, r in runner.results(job)]
    assert {r["numba"] for r in rows} == {"2"}
    assert {r["openblas"] for r in rows} == {"2"}


def test_pool_run_records_failures_and_retries(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "markers")}
    with JobRunner(db_path, workers=2, max_attempts=2) as runner:
        flaky = runner.submit("search", make_items(6), worker("flaky"), params, job_id="f")
        bad = runner.submit("search", make_items(6), worker("fail_always"), job_id="b")
        assert runner.run(flaky).done == 6
        summary = runner.run(bad)
        assert (summary.done, summary.failed) == (0, 6)
        assert all("ValueError: bad item" in e for _, _, e in runner.failures(bad))
    assert all(a == 2 for _, a, _ in item_rows(db_path, "b").values())
    assert all(a == 1 for _, a, _ in item_rows(db_path, "f").values())


def test_pool_limit_and_resume(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "calls")}
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", make_items(12), worker("count_calls"), params, job_id="pl")
        first = runner.run(job, limit=5)
        assert first.done == 5 and first.pending == 7 and first.running == 0
        final = runner.resume(job)
        assert (final.done, final.pending) == (12, 0)
    assert len(list((tmp_path / "calls").iterdir())) == 12


def test_pool_in_flight_work_is_bounded(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    observed: list[int] = []
    original = JobRunner._claim_next

    def spy(self: JobRunner, job_id: str) -> Any:
        claim = original(self, job_id)
        if claim is not None:
            observed.append(self.status(job_id).running)
        return claim

    monkeypatch.setattr(JobRunner, "_claim_next", spy)
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", make_items(30), worker("sleeper"), {"delay": 0.05})
        summary = runner.run(job)
    assert summary.done == 30
    assert len(observed) == 30
    assert max(observed) == 2


def test_pool_survives_a_crashing_worker_process(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "markers"), "poison": 3}
    with JobRunner(db_path, workers=2, max_attempts=3) as runner:
        job = runner.submit("search", make_items(8), worker("crash_once"), params, job_id="crash")
        summary = runner.run(job)
        assert (summary.done, summary.failed, summary.pending, summary.running) == (8, 0, 0, 0)
        assert sorted(t for t, _, _ in runner.results(job)) == list(range(1, 9))
    rows = item_rows(db_path, "crash")
    assert rows[(3, 2)][1] >= 1
    assert (tmp_path / "markers" / "crashed").exists()


def test_pool_isolates_a_permanently_crashing_item(db_path: Path) -> None:
    params = {"poison": 4}
    with JobRunner(db_path, workers=2, max_attempts=2) as runner:
        job = runner.submit(
            "search", make_items(8), worker("crash_always"), params, job_id="poison"
        )
        summary = runner.run(job)
        assert (summary.done, summary.failed, summary.pending, summary.running) == (7, 1, 0, 0)
        ((tic, sector, error),) = runner.failures(job)
    assert (tic, sector) == (4, 2)
    assert "terminated abruptly" in error
    rows = item_rows(db_path, "poison")
    assert {k for k, v in rows.items() if v[0] == "failed"} == {(4, 2)}
    assert job_status(db_path, "poison") == "complete"


def test_pool_interrupt_returns_in_flight_items_to_pending(db_path: Path) -> None:
    calls: list[JobSummary] = []

    def interrupt(summary: JobSummary) -> None:
        calls.append(summary)
        if len(calls) == 2:
            raise KeyboardInterrupt

    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit(
            "search", make_items(12), worker("sleeper"), {"delay": 0.2}, job_id="pi"
        )
        with pytest.raises(KeyboardInterrupt):
            runner.run(job, progress=interrupt, progress_every_s=0.0)
        summary = runner.status(job)
        assert summary.running == 0
        assert summary.done + summary.pending == 12
        assert summary.pending >= 1
        finished = runner.run(job)
        assert (finished.done, finished.pending) == (12, 0)
    assert all(attempts == 0 for _, attempts, _ in item_rows(db_path, "pi").values())
    assert job_status(db_path, "pi") == "complete"


def test_hard_killed_parent_leaves_no_orphan_workers_and_the_job_resumes(
    db_path: Path, tmp_path: Path
) -> None:
    markers = tmp_path / "markers"
    pid_file = tmp_path / "parent.pid"
    with JobRunner(db_path, workers=1) as runner:
        runner.submit(
            "search",
            make_items(6),
            worker("pid_then_sleep"),
            {"dir": str(markers)},
            job_id="orph",
        )
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import jobs_workers; jobs_workers.child_main()",
            str(db_path),
            "orph",
            "2",
            str(pid_file),
        ],
        cwd=TESTS_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker_pids: set[int] = set()
    try:
        assert wait_until(lambda: pid_file.exists() and len(marker_pids(markers)) >= 2, 120)
        worker_pids = marker_pids(markers)
        kill_process(int(pid_file.read_text(encoding="utf-8")))
        gone = wait_until(lambda: not any(process_alive(p) for p in worker_pids), 30)
        survivors = sorted(p for p in worker_pids if process_alive(p))
        assert gone, f"orphaned workers still alive: {survivors}"
    finally:
        for pid in worker_pids:
            kill_process(pid)
        child.kill()
        child.wait(timeout=60)
    (markers / "fast").write_text("go", encoding="utf-8")
    with JobRunner(db_path, workers=2) as runner:
        assert runner.status("orph").running >= 1
        summary = runner.resume("orph")
        assert (summary.done, summary.failed, summary.pending, summary.running) == (6, 0, 0, 0)
    assert all(attempts == 0 for _, attempts, _ in item_rows(db_path, "orph").values())


def test_hung_item_times_out_is_charged_and_its_worker_is_killed(
    db_path: Path, tmp_path: Path
) -> None:
    markers = tmp_path / "markers"
    params = {"dir": str(markers), "poison": 1, "delay": 0.2}
    with JobRunner(db_path, workers=3, max_attempts=2, item_timeout_s=1.2) as runner:
        job = runner.submit("search", make_items(7), worker("hang_on"), params, job_id="hang")
        summary = runner.run(job)
        ((tic, sector, error),) = runner.failures(job)
    assert (summary.done, summary.failed, summary.pending, summary.running) == (6, 1, 0, 0)
    assert (tic, sector) == (1, 2)
    assert "timeout" in error.lower()
    rows = item_rows(db_path, "hang")
    assert rows[(1, 2)][:2] == ("failed", 2)
    assert all(rows[(t, 2)][:2] == ("done", 0) for t in range(2, 8))
    hung_pids = marker_pids(markers, tic=1)
    assert len(hung_pids) == 2
    assert wait_until(lambda: not any(process_alive(p) for p in hung_pids), 20)
    assert job_status(db_path, "hang") == "complete"


def test_item_timeout_also_covers_a_single_worker_run(db_path: Path, tmp_path: Path) -> None:
    markers = tmp_path / "markers"
    params = {"dir": str(markers), "poison": 2}
    with JobRunner(db_path, workers=1, max_attempts=1, item_timeout_s=1.0) as runner:
        job = runner.submit("search", make_items(4), worker("hang_on"), params, job_id="solo")
        summary = runner.run(job)
        failures = runner.failures(job)
    assert (summary.done, summary.failed, summary.running) == (3, 1, 0)
    assert [(t, s) for t, s, _ in failures] == [(2, 2)]
    assert "timeout" in failures[0][2].lower()
    assert wait_until(lambda: not any(process_alive(p) for p in marker_pids(markers)), 20)


@pytest.mark.parametrize("bad", [0, -1.0, 0.0])
def test_item_timeout_must_be_positive(db_path: Path, bad: float) -> None:
    with pytest.raises(ValueError):
        JobRunner(db_path, item_timeout_s=bad)


def test_a_crash_charges_only_the_item_that_was_running(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "calls"), "poison": 12, "crash_delay": 0.3, "delay": 0.1}
    with JobRunner(db_path, workers=4, max_attempts=1) as runner:
        job = runner.submit("search", make_items(24), worker("crash_after"), params, job_id="one")
        summary = runner.run(job)
    assert (summary.done, summary.failed, summary.pending, summary.running) == (23, 1, 0, 0)
    rows = item_rows(db_path, "one")
    assert {k for k, v in rows.items() if v[0] == "failed"} == {(12, 2)}
    assert sorted(called_tics(tmp_path / "calls")) == list(range(1, 25))


def test_a_crash_does_not_fail_a_retried_item_that_was_in_flight(
    db_path: Path, tmp_path: Path
) -> None:
    params = {"dir": str(tmp_path / "markers"), "retried": 1, "poison": 2, "slow": 1.2}
    with JobRunner(db_path, workers=2, max_attempts=2) as runner:
        job = runner.submit("search", make_items(2), worker("retry_is_slow"), params, job_id="r")
        summary = runner.run(job)
    assert (summary.done, summary.failed) == (1, 1)
    rows = item_rows(db_path, "r")
    assert rows[(1, 2)] == ("done", 1, "")
    assert rows[(2, 2)][0] == "failed"
    assert "terminated abruptly" in rows[(2, 2)][2]


def test_environment_wide_crashes_abort_the_run_without_failing_any_item(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "MAX_CONSECUTIVE_POOL_BREAKS", 3)
    # On Windows a pool that never finishes an item falls back to this process, where
    # this worker would end the test run itself. This test is about the abort.
    monkeypatch.setattr(jobs, "IN_PROCESS_FALLBACK", False)
    markers = tmp_path / "markers"
    markers.mkdir()
    with JobRunner(db_path, workers=2, max_attempts=1) as runner:
        job = runner.submit(
            "search",
            make_items(30),
            worker("crash_unless_ready"),
            {"dir": str(markers)},
            job_id="e",
        )
        with pytest.raises(RuntimeError, match="terminated abnormally"):
            runner.run(job)
        status = runner.status(job)
        assert (status.failed, status.running, status.pending) == (0, 0, 30)
        assert set(item_rows(db_path, "e").values()) == {("pending", 0, "")}
        (markers / "ready").write_text("ok", encoding="utf-8")
        final = runner.resume(job)
        assert (final.done, final.failed) == (30, 0)


@pytest.mark.parametrize(
    ("workers", "kind", "escaped"),
    [
        (1, "raise_surrogate", "\\udc80"),
        (1, "outcome_surrogate", "\\ud800"),
        (2, "raise_surrogate", "\\udc80"),
    ],
)
def test_lone_surrogates_in_error_text_fail_the_item_not_the_run(
    db_path: Path, workers: int, kind: str, escaped: str
) -> None:
    with JobRunner(db_path, workers=workers, max_attempts=2) as runner:
        job = runner.submit("search", make_items(5), worker(kind), {"poison": 3}, job_id="sur")
        summary = runner.run(job)
        ((tic, _, error),) = runner.failures(job)
    assert (summary.done, summary.failed, summary.pending, summary.running) == (4, 1, 0, 0)
    assert tic == 3
    assert escaped in error
    assert error.encode("utf-8")
    assert job_status(db_path, "sur") == "complete"


def test_non_string_outcome_error_fails_the_item_in_single_worker_mode(db_path: Path) -> None:
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit("search", make_items(3), worker("outcome_non_string_error"))
        summary = runner.run(job)
        failures = runner.failures(job)
    assert (summary.done, summary.failed, summary.running) == (0, 3, 0)
    assert all("TypeError" in error for _, _, error in failures)


def test_a_failing_submit_releases_the_claim(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ProcessPoolExecutor.submit

    def submit(self: ProcessPoolExecutor, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        if fn is jobs._execute:
            raise OSError("cannot start a worker")
        return original(self, fn, *args, **kwargs)

    monkeypatch.setattr(ProcessPoolExecutor, "submit", submit)
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", make_items(4), worker("nothing"), job_id="sub")
        with pytest.raises(OSError):
            runner.run(job)
        status = runner.status(job)
        assert (status.running, status.pending, status.done) == (0, 4, 0)


def test_a_failing_record_releases_the_claim_in_single_worker_mode(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: JobRunner, job_id: str, claim: Any, outcome: Any) -> str:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(JobRunner, "_record", broken)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("nothing"), job_id="rec")
        with pytest.raises(sqlite3.OperationalError):
            runner.run(job)
        status = runner.status(job)
        assert (status.running, status.pending) == (0, 3)


def test_plain_run_requeues_items_left_running_by_a_dead_run(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "calls")}
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(4), worker("count_calls"), params, job_id="left")
        edit_db(db_path, "UPDATE items SET state='running' WHERE tic_id IN (2, 3)")
        summary = runner.run("left")
        assert (summary.done, summary.running, summary.pending) == (4, 0, 0)
    assert job_status(db_path, "left") == "complete"


def test_concurrent_first_creation_of_the_database_succeeds(tmp_path: Path) -> None:
    threads_per_trial = 8
    errors: list[BaseException] = []
    for trial in range(12):
        path = tmp_path / f"race{trial}" / "jobs.sqlite"
        barrier = threading.Barrier(threads_per_trial)

        def create(path: Path = path, barrier: threading.Barrier = barrier) -> None:
            barrier.wait()
            try:
                JobRunner(path, workers=1).close()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=create) for _ in range(threads_per_trial)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
    assert errors == []


def test_failed_constructor_closes_its_connection(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"this is not a database file" * 200)
    created: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def spy(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = real_connect(*args, **kwargs)
        created.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", spy)
    with pytest.raises(sqlite3.DatabaseError):
        JobRunner(db_path)
    assert len(created) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        created[0].execute("SELECT 1")
    db_path.unlink()


def test_pool_workers_inherit_the_parent_logging_configuration(
    db_path: Path, restore_logging: None
) -> None:
    configure_logging("DEBUG", json_logs=True)
    with JobRunner(db_path, workers=2) as runner:
        job = runner.submit("search", make_items(4), worker("report_logging"), job_id="log")
        runner.run(job)
        rows = [r for _, _, r in runner.results(job)]
    assert len(rows) == 4
    for row in rows:
        assert row["handlers"] == ["solo"]
        assert row["level"] == logging.DEBUG
        assert row["json"] is True


def test_status_elapsed_is_wall_clock_and_compute_is_worker_seconds(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("nothing"), job_id="el")
        summary = runner.run(job)
        edit_db(db_path, "UPDATE items SET duration_s = 100.0 WHERE job_id = 'el'")
        status = runner.status(job)
    assert status.compute_s == pytest.approx(300.0)
    assert status.elapsed_s < 30.0
    assert abs(status.elapsed_s - summary.elapsed_s) < 0.5


def test_non_finite_results_are_stored_as_valid_json(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(1), worker("nan_result"), job_id="nan")
        runner.run(job)
        ((_, _, result),) = list(runner.results(job))
    conn = sqlite3.connect(db_path)
    try:
        raw = conn.execute("SELECT result_json FROM items WHERE job_id = 'nan'").fetchone()[0]
    finally:
        conn.close()

    def reject(token: str) -> Any:
        raise ValueError(f"non-standard JSON token {token}")

    assert json.loads(raw, parse_constant=reject) == result
    assert result == {
        "plain": None,
        "inf": None,
        "nested": {"values": [1.0, None, 2.0]},
        "array": [1.0, None, None],
        "scalar": None,
        "ok": 1.5,
    }


def test_serialisation_and_return_type_failures_are_not_retried(
    db_path: Path, tmp_path: Path
) -> None:
    params = {"dir": str(tmp_path / "calls")}
    with JobRunner(db_path, workers=1, max_attempts=3) as runner:
        job = runner.submit(
            "search", make_items(2), worker("unserialisable_counted"), params, job_id="ser"
        )
        bad = runner.submit("search", make_items(2), worker("bad_return"), job_id="ret")
        runner.run(job)
        runner.run(bad)
        assert len(runner.failures(job)) == 2
        assert len(runner.failures(bad)) == 2
    assert len(called_tics(tmp_path / "calls")) == 2
    assert {a for _, a, _ in item_rows(db_path, "ser").values()} == {3}
    assert {a for _, a, _ in item_rows(db_path, "ret").values()} == {3}


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failing_progress_callback_does_not_abort_the_run(db_path: Path, workers: int) -> None:
    calls: list[int] = []

    def broken(summary: JobSummary) -> None:
        calls.append(summary.done)
        raise RuntimeError("display closed")

    with JobRunner(db_path, workers=workers) as runner:
        job = runner.submit("search", make_items(4), worker("nothing"), job_id="cb")
        summary = runner.run(job, progress=broken, progress_every_s=0.0)
    assert (summary.done, summary.pending, summary.running) == (4, 0, 0)
    assert calls
    assert job_status(db_path, "cb") == "complete"


def test_initializer_sets_the_thread_variables_in_a_spawned_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jobs_workers

    for name in THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    with ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=jobs._init_worker,
        initargs=(5,),
    ) as pool:
        values = pool.submit(jobs_workers.initializer_probe).result(timeout=120)
    assert set(values.values()) == {"5"}


def test_a_live_run_blocks_a_second_run_and_a_resume(db_path: Path, tmp_path: Path) -> None:
    params = {"dir": str(tmp_path / "calls"), "delay": 0.25}
    with JobRunner(db_path, workers=1) as first, JobRunner(db_path, workers=1) as second:
        first.submit("search", make_items(5), worker("count_calls"), params, job_id="own")
        background = Background(lambda: first.run("own")).start()
        assert wait_until(lambda: second.is_active("own"), 30)
        with pytest.raises(jobs.JobBusyError) as info:
            second.run("own")
        assert str(os.getpid()) in str(info.value)
        with pytest.raises(jobs.JobBusyError):
            second.resume("own")
        background.join()
        assert background.error is None
        assert background.result.done == 5
        assert not second.is_active("own")
        assert second.resume("own").done == 5
    assert sorted(called_tics(tmp_path / "calls")) == [1, 2, 3, 4, 5]
    rows = run_rows(db_path, "own")
    assert len(rows) == 2
    assert all(row[4] is not None for row in rows)


def test_a_dead_owner_does_not_block_the_next_run(db_path: Path) -> None:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=60)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("nothing"), job_id="dead")
        insert_run(db_path, job, gone.pid)
        assert not runner.is_active(job)
        assert runner.run(job).done == 3
    ghost = next(row for row in run_rows(db_path, "dead") if row[0] == "ghost")
    assert ghost[4] is not None


def test_a_live_foreign_owner_blocks_until_its_heartbeat_goes_stale(db_path: Path) -> None:
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        with JobRunner(db_path, workers=1) as runner:
            job = runner.submit("search", make_items(3), worker("nothing"), job_id="foreign")
            insert_run(db_path, job, foreign.pid, age_s=1.0)
            assert runner.is_active(job)
            with pytest.raises(jobs.JobBusyError) as info:
                runner.run(job)
            assert str(foreign.pid) in str(info.value)
            assert runner.status(job).done == 0
            edit_db(db_path, "UPDATE job_runs SET heartbeat_at = heartbeat_at - 100000")
            assert not runner.is_active(job)
            assert runner.run(job).done == 3
    finally:
        foreign.kill()
        foreign.wait(timeout=60)


def test_a_leftover_run_of_this_process_is_taken_over_at_once(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("nothing"), job_id="left")
        insert_run(db_path, job, os.getpid())
        assert not runner.is_active(job)
        assert runner.run(job).done == 3


def test_a_run_that_lost_its_ownership_stops_starting_items(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "OWNER_HEARTBEAT_S", 0.05)
    params = {"dir": str(tmp_path / "calls"), "delay": 0.2}
    with JobRunner(db_path, workers=1) as runner:
        runner.submit("search", make_items(40), worker("count_calls"), params, job_id="lost")
        background = Background(lambda: runner.run("lost")).start()
        assert wait_until(lambda: len(called_tics(tmp_path / "calls")) >= 2, 30)
        edit_db(
            db_path,
            "UPDATE job_runs SET ended_at = heartbeat_at"
            " WHERE job_id = 'lost' AND ended_at IS NULL",
        )
        background.join()
        assert isinstance(background.error, jobs.JobBusyError)
        status = runner.status("lost")
        assert status.running == 0
        assert status.done < 40
    assert len(called_tics(tmp_path / "calls")) < 40


def test_a_late_record_from_a_stale_claim_cannot_overwrite_a_newer_result(
    db_path: Path,
) -> None:
    with JobRunner(db_path, workers=1) as stale, JobRunner(db_path, workers=1) as current:
        stale.submit("search", make_items(1), worker("nothing"), job_id="fence")
        old_claim = stale._claim_next("fence")
        edit_db(db_path, "UPDATE items SET state='pending' WHERE job_id='fence'")
        new_claim = current._claim_next("fence")
        assert old_claim is not None and new_claim is not None
        current._record("fence", new_claim, ("done", '{"by": "current"}', "", 0.1))
        stale._record("fence", old_claim, ("failed", "{}", "late failure", 0.2))
        ((_, _, result),) = list(current.results("fence"))
        assert result == {"by": "current"}
    assert item_rows(db_path, "fence")[(1, 2)] == ("done", 0, "")


def test_pid_probe_distinguishes_live_and_dead_processes() -> None:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout=60)
    assert jobs._pid_alive(os.getpid())
    assert not jobs._pid_alive(gone.pid)
    assert not jobs._pid_alive(0)
    assert not jobs._pid_alive(-5)


DRIVE_TEXT = "Connect the drive 'Elements' (D:) and run: uv run solo sector --sector 2 --resume"


def pause_params(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    return {"dir": str(tmp_path / "markers"), **extra}


def mark_ready(tmp_path: Path) -> None:
    directory = tmp_path / "markers"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ready").write_text("ready", encoding="utf-8")


def test_missing_drive_pauses_without_failing_items_or_charging_attempts(
    db_path: Path, tmp_path: Path
) -> None:
    params = pause_params(tmp_path, from_tic=3)
    seen: list[JobSummary] = []
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit(
            "sector", make_items(6), worker("drive_unless_ready"), params, job_id="p"
        )
        summary = runner.run(job, progress=seen.append, progress_every_s=0.0)
        assert summary.paused is True and DRIVE_TEXT in summary.pause_reason
        assert (summary.total, summary.done, summary.failed) == (6, 2, 0)
        assert (summary.pending, summary.running) == (4, 0)
        assert seen[-1].paused is True and seen[-1].pause_reason == summary.pause_reason
        assert runner.failures(job) == []
        status = runner.status(job)
        assert (status.done, status.pending, status.failed) == (2, 4, 0)
    rows = item_rows(db_path, "p")
    assert [rows[(t, 2)][0] for t in (1, 2)] == ["done", "done"]
    assert all(rows[(t, 2)][0] == "pending" and rows[(t, 2)][1] == 0 for t in (3, 4, 5, 6))
    assert DRIVE_TEXT in rows[(3, 2)][2]
    assert job_status(db_path, "p") == "partial"
    assert called_tics(tmp_path / "markers") == [1, 2]


def test_run_after_the_drive_returns_completes_the_paused_job(
    db_path: Path, tmp_path: Path
) -> None:
    params = pause_params(tmp_path, from_tic=3)
    with JobRunner(db_path, workers=1, max_attempts=2) as runner:
        job = runner.submit(
            "sector", make_items(6), worker("drive_unless_ready"), params, job_id="p"
        )
        assert runner.run(job).paused
        mark_ready(tmp_path)
        final = runner.run(job)
        assert final.paused is False and final.pause_reason == ""
        assert (final.done, final.failed, final.pending) == (6, 0, 0)
        assert sorted(r["tic"] for _, _, r in runner.results(job)) == [1, 2, 3, 4, 5, 6]
    assert job_status(db_path, "p") == "complete"
    assert all(attempts == 0 for _, attempts, _ in item_rows(db_path, "p").values())
    assert all(error == "" for _, _, error in item_rows(db_path, "p").values())


def test_resume_after_a_pause_completes_the_job(db_path: Path, tmp_path: Path) -> None:
    params = pause_params(tmp_path, from_tic=1)
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        job = runner.submit(
            "sector", make_items(4), worker("drive_unless_ready"), params, job_id="r"
        )
        first = runner.run(job)
        assert first.paused and first.done == 0 and first.failed == 0 and first.pending == 4
        mark_ready(tmp_path)
        final = runner.resume(job)
        assert (final.done, final.failed, final.paused) == (4, 0, False)


def test_pause_does_not_dispatch_more_items_after_the_first_drive_error(
    db_path: Path, tmp_path: Path
) -> None:
    params = pause_params(tmp_path, from_tic=2)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit(
            "sector", make_items(30), worker("drive_unless_ready"), params, job_id="d"
        )
        summary = runner.run(job)
    assert summary.paused and summary.done == 1 and summary.pending == 29
    assert called_tics(tmp_path / "markers") == [1]


def test_pool_pause_stops_dispatching_lets_in_flight_items_finish_and_resumes(
    db_path: Path, tmp_path: Path
) -> None:
    # The delay must outlast the helper that reports the missing drive: on some Windows PCs
    # that helper needs over a second just to load its modules, and with a 0.6 s delay the
    # other helper finished a second item before the pause arrived.
    params = pause_params(tmp_path, from_tic=1, delay=4.0)
    with JobRunner(db_path, workers=2, max_attempts=2) as runner:
        job = runner.submit("sector", make_items(8), worker("drive_then_sleep"), params, job_id="w")
        summary = runner.run(job)
        assert summary.paused is True and DRIVE_TEXT in summary.pause_reason
        assert summary.failed == 0 and summary.running == 0
        assert summary.done + summary.pending == 8 and summary.done <= 1
        assert summary.pending >= 7
        assert job_status(db_path, "w") == "partial"
        rows = item_rows(db_path, "w")
        assert all(attempts == 0 for _, attempts, _ in rows.values())
        assert rows[(1, 2)][0] == "pending"
        mark_ready(tmp_path)
        final = runner.run(job)
        assert (final.done, final.failed, final.pending, final.paused) == (8, 0, 0, False)
    assert job_status(db_path, "w") == "complete"


def test_plain_unavailable_data_root_also_pauses(db_path: Path, tmp_path: Path) -> None:
    params = pause_params(tmp_path)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit(
            "sector", make_items(3), worker("root_unavailable_unless_ready"), params, job_id="u"
        )
        summary = runner.run(job)
        assert summary.paused and "disk I/O error" in summary.pause_reason
        assert (summary.failed, summary.pending) == (0, 3)
        mark_ready(tmp_path)
        assert runner.run(job).done == 3


def test_drive_error_wrapped_in_another_exception_still_pauses(
    db_path: Path, tmp_path: Path
) -> None:
    params = pause_params(tmp_path)
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit(
            "sector", make_items(2), worker("wrapped_drive_error"), params, job_id="c"
        )
        summary = runner.run(job)
        assert summary.paused and DRIVE_TEXT in summary.pause_reason
        assert summary.failed == 0 and summary.pending == 2


def test_an_unrelated_failure_after_a_handled_drive_problem_is_still_a_failure(
    db_path: Path, tmp_path: Path
) -> None:
    params = pause_params(tmp_path)
    with JobRunner(db_path, workers=1, max_attempts=1) as runner:
        job = runner.submit(
            "sector", make_items(2), worker("hidden_drive_error"), params, job_id="h"
        )
        summary = runner.run(job)
    assert summary.paused is False and summary.failed == 2


def test_ordinary_runs_report_not_paused(db_path: Path) -> None:
    with JobRunner(db_path, workers=1) as runner:
        job = runner.submit("search", make_items(3), worker("echo"), job_id="n")
        summary = runner.run(job)
        assert summary.paused is False and summary.pause_reason == ""
        assert runner.status(job).paused is False


def test_helpers_that_never_start_fall_back_to_one_at_a_time(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug report #6: on one Windows setup every helper process died before finishing
    # anything. The job should still get done, in the main process.
    monkeypatch.setattr(jobs, "MAX_CONSECUTIVE_POOL_BREAKS", 2)
    monkeypatch.setattr(jobs, "IN_PROCESS_FALLBACK", True)
    monkeypatch.setattr(jobs, "POOL_RETRY_WAIT_S", 0.0)
    with JobRunner(db_path, workers=2, max_attempts=1) as runner:
        job = runner.submit(
            "search",
            make_items(5),
            worker("crash_outside_parent"),
            {"parent": os.getpid()},
            job_id="w",
        )
        summary = runner.run(job)
    assert (summary.done, summary.failed, summary.pending) == (5, 0, 0)


def test_helpers_that_fail_once_are_tried_again(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sector 61: Windows refused the helpers for one search but not the next, so a
    # fresh pool should be tried before dropping to one star at a time.
    monkeypatch.setattr(jobs, "POOL_RETRY_WAIT_S", 0.0)
    real = jobs._PoolRun.execute
    calls: list[int] = []

    def flaky(self: object) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise jobs._PoolUnusable("refused")
        real(self)  # type: ignore[arg-type]

    def no_serial(*_a: object, **_k: object) -> None:
        raise AssertionError("fell back to one at a time")

    monkeypatch.setattr(jobs._PoolRun, "execute", flaky)
    with JobRunner(db_path, workers=2, max_attempts=1) as runner:
        monkeypatch.setattr(runner, "_run_serial", no_serial)
        job = runner.submit("search", make_items(4), worker("echo"), {}, job_id="r")
        summary = runner.run(job)
    assert len(calls) == 2
    assert (summary.done, summary.failed, summary.pending) == (4, 0, 0)


def test_real_python_reads_the_venv_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "base"
    home.mkdir()
    exe = home / ("python.exe" if os.name == "nt" else "python3")
    exe.write_text("", encoding="utf-8")
    venv = tmp_path / "env"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text(f"home = {home}\nversion = 3.12.13\n", encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", str(home))
    assert jobs._real_python() == str(exe)


def test_one_at_a_time_tries_the_helpers_again_later(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Vet jobs 106/108 (3 Nov) fell back to one star at a time and stayed there for
    # 1.4 h until stopped. The fallback should go back to helpers once they work.
    monkeypatch.setattr(jobs, "POOL_RETRY_WAIT_S", 0.0)
    monkeypatch.setattr(jobs, "SERIAL_SPELL_S", 0.0)  # try again after every item
    real = jobs._PoolRun.execute
    calls: list[int] = []

    def refuse_at_first(self: object) -> None:
        calls.append(1)
        if len(calls) <= jobs.POOL_START_RETRIES + 2:
            raise jobs._PoolUnusable("refused")
        real(self)  # type: ignore[arg-type]

    monkeypatch.setattr(jobs._PoolRun, "execute", refuse_at_first)
    with JobRunner(db_path, workers=2, max_attempts=1) as runner:
        job = runner.submit("search", make_items(6), worker("echo"), {}, job_id="b")
        summary = runner.run(job)
    assert (summary.done, summary.failed, summary.pending) == (6, 0, 0)
    assert len(calls) == jobs.POOL_START_RETRIES + 3  # the helpers took over again
    # two items went one at a time (one per spell) before the helpers did the rest
