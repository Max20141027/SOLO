from __future__ import annotations

import contextlib
import importlib
import json
import logging
import math
import multiprocessing
import operator
import os
import random
import re
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Literal

import structlog
from ulid import ULID

from solo.logging import configure_logging, get_logger

__all__ = [
    "ItemOutcome",
    "JobBusyError",
    "JobItem",
    "JobRunner",
    "JobSummary",
    "resolve_worker",
]

log = get_logger(__name__)

ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
WORKER_PATTERN = re.compile(
    r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", re.ASCII
)
THREAD_ENV_VARS = (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
STATES = ("pending", "running", "done", "failed", "skipped")
OUTCOME_STATUSES = frozenset({"done", "failed", "skipped"})
ERROR_LIMIT = 4000
SQLITE_TIMEOUT_S = 30.0
MAX_WINDOWS_POOL_WORKERS = 61
MAX_CONSECUTIVE_POOL_BREAKS = 10
# On Windows some setups cannot start helper processes at all (bug report #6). There, a job
# whose helpers never finish a single item carries on one item at a time in this process.
IN_PROCESS_FALLBACK = os.name == "nt"
POOL_START_RETRIES = 3
POOL_RETRY_WAIT_S = 15.0
# While running one item at a time, try the helper pool again this often.
SERIAL_SPELL_S = 300.0
MIN_WAIT_S = 0.05
MAX_WAIT_S = 1.0
RESULT_PAGE = 500
OWNER_HEARTBEAT_S = 5.0
OWNER_STALE_S = 60.0
WORKER_START_TIMEOUT_S = 600.0
WIN_SYNCHRONIZE = 0x00100000
WIN_WAIT_TIMEOUT = 0x102
WIN_ERROR_ACCESS_DENIED = 5
LOG_HANDLER_NAME = "solo"
ABRUPT_EXIT_ERROR = "worker process terminated abruptly while handling this item"
TIMEOUT_ERROR = "timeout: item exceeded {limit:g} s and its worker process was terminated"

_Outcome = tuple[str, str, str, float]
_LogState = tuple[str, bool]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    stage       TEXT NOT NULL,
    worker      TEXT NOT NULL,
    params_json TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    job_id       TEXT NOT NULL REFERENCES jobs (job_id),
    tic_id       INTEGER NOT NULL,
    sector       INTEGER NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    state        TEXT NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'running', 'done', 'failed', 'skipped')),
    attempts     INTEGER NOT NULL DEFAULT 0,
    error        TEXT NOT NULL DEFAULT '',
    result_json  TEXT NOT NULL DEFAULT '{}',
    started_at   TEXT,
    finished_at  TEXT,
    duration_s   REAL,
    PRIMARY KEY (job_id, tic_id, sector)
);
CREATE INDEX IF NOT EXISTS ix_items_queue ON items (job_id, state, attempts);
CREATE TABLE IF NOT EXISTS job_runs (
    run_id       TEXT PRIMARY KEY,
    job_id       TEXT NOT NULL REFERENCES jobs (job_id),
    pid          INTEGER NOT NULL,
    started_at   REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    ended_at     REAL
);
CREATE INDEX IF NOT EXISTS ix_job_runs_open ON job_runs (job_id, ended_at);
"""

_ACTIVE_RUNS: set[str] = set()
_ACTIVE_RUNS_LOCK = threading.Lock()
_STAMP_LOCK = threading.Lock()
_LAST_STAMP = [datetime.min.replace(tzinfo=UTC)]


def _real_python() -> str | None:
    """The real python.exe behind a Windows virtual environment, or None.

    ``sys._base_executable`` is not enough: in the environment uv builds for SOLO's
    installed app it can name the launcher itself. The venv's ``pyvenv.cfg`` always
    says where the real Python lives (its ``home`` line), so read that first.
    """
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        with contextlib.suppress(OSError):
            for line in Path(sys.prefix, "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip().lower() == "home":
                    exe = Path(value.strip(), "python.exe" if os.name == "nt" else "python3")
                    if exe.is_file():
                        return str(exe)
    base = getattr(sys, "_base_executable", None)
    return base if base and os.path.isfile(base) else None


def spawn_context() -> multiprocessing.context.SpawnContext:
    """The "spawn" way of starting worker processes, made safe on Windows.

    In a virtual environment on Windows, python.exe can be a small launcher that starts
    the real Python as a second process. Worker processes started through it never get
    the handles their queue needs ("OSError: [WinError 6] The handle is invalid") and
    die at once. Python normally avoids the launcher by itself, but not in every setup
    (SOLO's installed app hit this). So start the real Python directly; the venv's
    folders reach the workers through ``sys.path`` and ``__PYVENV_LAUNCHER__``.
    """
    ctx = multiprocessing.get_context("spawn")
    base = _real_python()
    logging.getLogger("solo.jobs").debug(
        "worker python: executable=%s base=%s", sys.executable, base
    )
    if os.name == "nt" and base and os.path.normcase(base) != os.path.normcase(sys.executable):
        os.environ.setdefault("__PYVENV_LAUNCHER__", sys.executable)
        ctx.set_executable(base)
    return ctx


class JobBusyError(RuntimeError):
    pass


class _PoolUnusable(RuntimeError):
    """Helper processes never finished a single item on this computer."""


@dataclass(frozen=True)
class JobItem:
    tic_id: int
    sector: int
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemOutcome:
    status: Literal["done", "failed", "skipped"] = "done"
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class JobSummary:
    job_id: str
    stage: str
    total: int
    done: int
    failed: int
    skipped: int
    pending: int
    running: int
    elapsed_s: float
    compute_s: float = 0.0
    paused: bool = False
    pause_reason: str = ""


@dataclass(frozen=True)
class _Job:
    job_id: str
    stage: str
    worker: str
    params_json: str


@dataclass(frozen=True)
class _Claim:
    tic_id: int
    sector: int
    payload_json: str
    attempts: int
    error: str = ""
    token: str = ""


@dataclass
class _Lane:
    pool: ProcessPoolExecutor
    future: Future[Any]
    since: float
    state: Literal["booting", "ready", "busy"] = "booting"
    claim: _Claim | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _claim_stamp() -> str:
    with _STAMP_LOCK:
        stamp = datetime.now(UTC)
        if stamp <= _LAST_STAMP[0]:
            stamp = _LAST_STAMP[0] + timedelta(microseconds=1)
        _LAST_STAMP[0] = stamp
    return stamp.isoformat()


def _check_id(value: object, name: str) -> str:
    if not isinstance(value, str) or ID_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must match [A-Za-z0-9_-]{{1,64}}, got {value!r}")
    return value


def _check_worker(spec: object) -> str:
    if not isinstance(spec, str) or WORKER_PATTERN.fullmatch(spec) is None:
        raise ValueError(f"worker must look like 'package.module:function', got {spec!r}")
    return spec


def _json_default(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, str | int):
        return value
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return _json_safe(_json_default(value))


def _dumps(value: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(value, default=_json_default, sort_keys=sort_keys)


def _dumps_result(value: Any) -> str:
    return json.dumps(_json_safe(value), default=_json_default, allow_nan=False)


def _clean(value: object) -> str:
    return str(value).encode("utf-8", "backslashreplace").decode("utf-8")


def _truncate(text: str) -> str:
    if len(text) <= ERROR_LIMIT:
        return text
    return "..." + text[-(ERROR_LIMIT - 3) :]


def _text(value: object) -> str:
    return _truncate(_clean(value))


def _format_error(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc))


def resolve_worker(spec: str) -> Callable[..., Any]:
    _check_worker(spec)
    module_name, _, attribute = spec.partition(":")
    target: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"worker {spec!r} is not callable")
    return target


def _coerce(outcome: object) -> tuple[str, dict[str, Any], str]:
    if outcome is None:
        return "done", {}, ""
    if isinstance(outcome, ItemOutcome):
        if outcome.status not in OUTCOME_STATUSES:
            raise ValueError(f"invalid outcome status {outcome.status!r}")
        error = outcome.error
        if not isinstance(error, str):
            raise TypeError(f"ItemOutcome.error must be a str, got {type(error).__name__}")
        if outcome.status == "failed" and not error:
            error = "worker reported failure"
        return outcome.status, dict(outcome.result), error
    if isinstance(outcome, Mapping):
        return "done", dict(outcome), ""
    raise TypeError(f"worker returned {type(outcome).__name__}, expected ItemOutcome, dict or None")


def _pause_reason(exc: BaseException) -> str | None:
    try:
        from solo.data.cache import DataRootUnavailable
    except ImportError:
        return None
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, DataRootUnavailable):
            return _text(str(current))
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def _execute(
    worker: str, tic_id: int, sector: int, payload_json: str, params_json: str
) -> _Outcome:
    started = time.perf_counter()
    try:
        function = resolve_worker(worker)
        item = JobItem(tic_id=tic_id, sector=sector, payload=json.loads(payload_json))
        returned = function(item, json.loads(params_json))
    except Exception as exc:
        elapsed = time.perf_counter() - started
        reason = _pause_reason(exc)
        if reason is not None:
            return "paused", "{}", reason, elapsed
        return "failed", "{}", _text(_format_error(exc)), elapsed
    try:
        status, result, error = _coerce(returned)
        result_json = _dumps_result(result)
    except Exception as exc:
        return "rejected", "{}", _text(_format_error(exc)), time.perf_counter() - started
    return status, result_json, _text(error), time.perf_counter() - started


def _warm_up(worker: str) -> int:
    with contextlib.suppress(Exception):
        resolve_worker(worker)
    return os.getpid()


def _wait_for_parent(parent: BaseProcess) -> None:
    parent.join()
    os._exit(1)


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    threading.Thread(
        target=_wait_for_parent, args=(parent,), name="parent-watchdog", daemon=True
    ).start()


def _init_worker(threads: int, log_state: _LogState | None = None) -> None:
    for name in THREAD_ENV_VARS:
        os.environ[name] = str(threads)
    if log_state is not None:
        configure_logging(*log_state)
    _exit_with_parent()


def _logging_state() -> _LogState | None:
    root = logging.getLogger()
    for handler in root.handlers:
        if handler.get_name() == LOG_HANDLER_NAME:
            processors = getattr(handler.formatter, "processors", ())
            json_logs = any(isinstance(p, structlog.processors.JSONRenderer) for p in processors)
            level = logging.getLevelName(root.level)
            if level not in logging.getLevelNamesMapping():
                level = "INFO"
            return level, json_logs
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(WIN_SYNCHRONIZE, 0, pid)
        if not handle:
            return bool(ctypes.get_last_error() == WIN_ERROR_ACCESS_DENIED)
        try:
            return bool(kernel32.WaitForSingleObject(handle, 0) == WIN_WAIT_TIMEOUT)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def _thread_environment(threads: int) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in THREAD_ENV_VARS}
    for name in THREAD_ENV_VARS:
        os.environ[name] = str(threads)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _exit_codes(pool: ProcessPoolExecutor) -> list[str]:
    """How the pool's processes ended, for the log (e.g. 0xC0000005 = memory access crash)."""
    out = []
    with contextlib.suppress(Exception):
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            code = proc.exitcode
            if code is None:
                out.append("running")
            elif code < 0 or code > 255:
                out.append(f"{code} (0x{code & 0xFFFFFFFF:08X})")
            else:
                out.append(str(code))
    return out


def _stop_pool(pool: ProcessPoolExecutor, *, kill: bool) -> None:
    if not kill:
        pool.shutdown(wait=True, cancel_futures=True)
        return
    processes = getattr(pool, "_processes", None) or {}
    for process in list(processes.values()):
        with contextlib.suppress(Exception):
            process.kill()
    with contextlib.suppress(Exception):
        pool.shutdown(wait=False, cancel_futures=True)


def _item_rows(items: Iterable[JobItem]) -> list[tuple[int, int, str]]:
    rows: dict[tuple[int, int], str] = {}
    for item in items:
        key = (operator.index(item.tic_id), operator.index(item.sector))
        if key not in rows:
            rows[key] = _dumps(dict(item.payload), sort_keys=True)
    return [(tic_id, sector, payload) for (tic_id, sector), payload in rows.items()]


def _initialise_database(conn: sqlite3.Connection) -> None:
    deadline = time.monotonic() + SQLITE_TIMEOUT_S
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SCHEMA)
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(random.uniform(0.01, 0.1))


class _Lease:
    def __init__(self, runner: JobRunner, job_id: str) -> None:
        self.runner = runner
        self.job_id = job_id
        self.run_id = runner._acquire(job_id)
        self.stop = threading.Event()
        self.lost = threading.Event()
        self.thread = threading.Thread(target=self._beat, name="jobs-heartbeat", daemon=True)
        self.thread.start()

    def _beat(self) -> None:
        while not self.stop.wait(OWNER_HEARTBEAT_S):
            try:
                held = self.runner._heartbeat(self.run_id)
            except (sqlite3.Error, RuntimeError):
                log.warning("jobs.heartbeat_failed", job_id=self.job_id)
                continue
            if not held:
                self.lost.set()
                return

    def check(self) -> None:
        if self.lost.is_set():
            raise JobBusyError(
                f"job {self.job_id!r} was taken over by another process; this run stopped"
            )

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=OWNER_HEARTBEAT_S + 5.0)
        self.runner._end_run(self.run_id)


class _Tracker:
    def __init__(
        self,
        runner: JobRunner,
        job: _Job,
        callback: Callable[[JobSummary], None] | None,
        every_s: float,
    ) -> None:
        self.runner = runner
        self.job = job
        self.callback = callback
        self.every_s = every_s
        self.started = time.monotonic()
        self.last = self.started
        self.completed = 0
        self.paused = False
        self.pause_reason = ""

    def pause(self, reason: str) -> None:
        if self.paused:
            return
        self.paused = True
        self.pause_reason = reason
        log.warning("jobs.run.paused", job_id=self.job.job_id, reason=reason)

    def _stamped(self, summary: JobSummary) -> JobSummary:
        summary.paused = self.paused
        summary.pause_reason = self.pause_reason
        return summary

    def tick(self) -> None:
        now = time.monotonic()
        if now - self.last >= self.every_s:
            self._report(self._stamped(self.runner._summary(self.job, now - self.started)), now)

    def finish(self) -> JobSummary:
        now = time.monotonic()
        summary = self._stamped(
            self.runner._summary(self.job, now - self.started, with_compute=True)
        )
        remaining = summary.pending + summary.running
        complete = remaining == 0 and not self.paused
        self.runner._set_status(self.job.job_id, "complete" if complete else "partial")
        self._report(summary, now)
        return summary

    def _report(self, summary: JobSummary, now: float) -> None:
        self.last = now
        elapsed = max(now - self.started, 1e-9)
        per_min = self.completed * 60.0 / elapsed
        remaining = summary.pending + summary.running
        eta_min = round(remaining / per_min, 2) if per_min > 0 and remaining else None
        log.info(
            "jobs.progress",
            job_id=summary.job_id,
            stage=summary.stage,
            done=summary.done,
            failed=summary.failed,
            skipped=summary.skipped,
            pending=summary.pending,
            running=summary.running,
            items_per_min=round(per_min, 2),
            eta_min=eta_min,
        )
        if self.callback is not None:
            try:
                self.callback(summary)
            except Exception:
                log.exception("jobs.progress_callback_failed", job_id=summary.job_id)


class _PoolRun:
    def __init__(
        self,
        runner: JobRunner,
        job: _Job,
        tracker: _Tracker,
        limit: int | None,
        lease: _Lease,
    ) -> None:
        self.runner = runner
        self.job = job
        self.tracker = tracker
        self.limit = limit
        self.lease = lease
        self.timeout_s = runner.item_timeout_s
        self.started = 0
        self.lanes: list[_Lane] = []
        self.consecutive_breaks = 0
        self.ever_returned = False
        self.streak: dict[tuple[int, int], _Claim] = {}
        self.log_state = _logging_state()
        wait_s = min(max(tracker.every_s, MIN_WAIT_S), MAX_WAIT_S)
        if self.timeout_s is not None:
            wait_s = min(wait_s, max(MIN_WAIT_S, self.timeout_s / 4.0))
        self.wait_s = wait_s

    def execute(self) -> None:
        try:
            self._loop()
        except BaseException:
            self._abort()
            raise
        self._close()

    def _loop(self) -> None:
        while True:
            self.lease.check()
            self._spawn()
            dropped = self._dispatch()
            waiting = {lane.future: lane for lane in self.lanes if lane.state != "ready"}
            if not waiting:
                if dropped:
                    continue
                return
            done, _ = wait(list(waiting), timeout=self.wait_s, return_when=FIRST_COMPLETED)
            for future in done:
                self._complete(waiting[future])
            self._expire()
            self.tracker.tick()

    def _spawn(self) -> None:
        room = self.runner.pool_size - len(self.lanes)
        if room <= 0 or self.tracker.paused:
            return
        wanted = self.runner._claimable(self.job.job_id)
        if self.limit is not None:
            wanted = min(wanted, self.limit - self.started)
        unassigned = sum(1 for lane in self.lanes if lane.state != "busy")
        for _ in range(max(0, min(room, wanted - unassigned))):
            self.lanes.append(self._new_lane())

    def _new_lane(self) -> _Lane:
        pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=spawn_context(),
            initializer=_init_worker,
            initargs=(self.runner.numba_threads_per_worker, self.log_state),
        )
        try:
            future = pool.submit(_warm_up, self.job.worker)
        except BaseException:
            _stop_pool(pool, kill=True)
            raise
        return _Lane(pool=pool, future=future, since=time.monotonic())

    def _dispatch(self) -> bool:
        dropped = False
        for lane in list(self.lanes):
            if self.tracker.paused:
                break
            if lane.state != "ready":
                continue
            if self.limit is not None and self.started >= self.limit:
                break
            claim = self.runner._claim_next(self.job.job_id)
            if claim is None:
                break
            self.started += 1
            try:
                future = lane.pool.submit(
                    _execute,
                    self.job.worker,
                    claim.tic_id,
                    claim.sector,
                    claim.payload_json,
                    self.job.params_json,
                )
            except BrokenProcessPool:
                self.runner._release(self.job.job_id, [claim])
                self.started -= 1
                _stop_pool(lane.pool, kill=True)
                self.lanes.remove(lane)
                dropped = True
                self._broke()
                continue
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    self.runner._release(self.job.job_id, [claim])
                raise
            lane.future = future
            lane.claim = claim
            lane.since = time.monotonic()
            lane.state = "busy"
        return dropped

    def _complete(self, lane: _Lane) -> None:
        claim = lane.claim
        if claim is None:
            self._booted(lane)
        else:
            self._returned(lane, claim)

    def _booted(self, lane: _Lane) -> None:
        if lane.future.exception() is None:
            lane.state = "ready"
            return
        _stop_pool(lane.pool, kill=True)
        self.lanes.remove(lane)
        self._broke()

    def _returned(self, lane: _Lane, claim: _Claim) -> None:
        error = lane.future.exception()
        if isinstance(error, BrokenProcessPool):
            self._crashed(lane, claim)
            return
        if isinstance(error, KeyboardInterrupt):
            raise error
        self.consecutive_breaks = 0
        self.ever_returned = True
        self.streak.clear()
        if error is None:
            self._finish(claim, lane.future.result())
        else:
            self._finish(claim, ("failed", "{}", _text(_format_error(error)), 0.0))
        lane.claim = None
        lane.state = "ready"

    def _crashed(self, lane: _Lane, claim: _Claim) -> None:
        log.warning(
            "jobs.worker.exit_codes",
            job_id=self.job.job_id,
            codes=_exit_codes(lane.pool),
            tic_id=claim.tic_id,
        )
        _stop_pool(lane.pool, kill=True)
        self._finish(claim, ("failed", "{}", ABRUPT_EXIT_ERROR, 0.0))
        self.streak.setdefault((claim.tic_id, claim.sector), claim)
        self.lanes.remove(lane)
        self._broke()

    def _finish(self, claim: _Claim, outcome: _Outcome) -> None:
        state = self.runner._record(self.job.job_id, claim, outcome)
        if outcome[0] == "paused":
            self.tracker.pause(outcome[2])
        if state is not None and state != "pending":
            self.tracker.completed += 1

    def _broke(self) -> None:
        self.consecutive_breaks += 1
        log.warning(
            "jobs.worker.crashed", job_id=self.job.job_id, consecutive=self.consecutive_breaks
        )
        if self.consecutive_breaks > MAX_CONSECUTIVE_POOL_BREAKS:
            self.runner._revert(self.job.job_id, list(self.streak.values()))
            self.streak.clear()
            if not self.ever_returned and IN_PROCESS_FALLBACK:
                raise _PoolUnusable(
                    f"worker pool terminated abnormally {self.consecutive_breaks} times in a row"
                )
            raise RuntimeError(
                f"worker pool terminated abnormally {self.consecutive_breaks} times in a row"
            )

    def _expire(self) -> None:
        if self.timeout_s is None:
            return
        now = time.monotonic()
        for lane in list(self.lanes):
            if lane.future.done():
                continue
            age = now - lane.since
            if lane.state == "busy" and lane.claim is not None and age > self.timeout_s:
                self._timed_out(lane, lane.claim, self.timeout_s)
            elif lane.state == "booting" and age > WORKER_START_TIMEOUT_S:
                log.warning("jobs.worker.start_timeout", job_id=self.job.job_id)
                _stop_pool(lane.pool, kill=True)
                self.lanes.remove(lane)
                self._broke()

    def _timed_out(self, lane: _Lane, claim: _Claim, limit_s: float) -> None:
        log.warning(
            "jobs.item.timeout",
            job_id=self.job.job_id,
            tic_id=claim.tic_id,
            sector=claim.sector,
            limit_s=limit_s,
        )
        _stop_pool(lane.pool, kill=True)
        self._finish(claim, ("failed", "{}", TIMEOUT_ERROR.format(limit=limit_s), limit_s))
        self.lanes.remove(lane)

    def _close(self) -> None:
        for lane in self.lanes:
            _stop_pool(lane.pool, kill=lane.state != "ready")

    def _abort(self) -> None:
        claims = [lane.claim for lane in self.lanes if lane.claim is not None]
        for lane in self.lanes:
            _stop_pool(lane.pool, kill=True)
        if not claims:
            return
        try:
            self.runner._release(self.job.job_id, claims)
        except sqlite3.Error:
            log.exception("jobs.release_failed", job_id=self.job.job_id)


class JobRunner:
    def __init__(
        self,
        db_path: Path,
        *,
        workers: int | None = None,
        max_attempts: int = 2,
        numba_threads_per_worker: int = 1,
        item_timeout_s: float | None = None,
    ) -> None:
        if workers is not None and workers < 1:
            raise ValueError("workers must be >= 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if numba_threads_per_worker < 1:
            raise ValueError("numba_threads_per_worker must be >= 1")
        if item_timeout_s is not None and not item_timeout_s > 0:
            raise ValueError("item_timeout_s must be > 0")
        self.db_path = Path(db_path)
        self.workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 2)
        self.max_attempts = max_attempts
        self.numba_threads_per_worker = numba_threads_per_worker
        self.item_timeout_s = item_timeout_s
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        connection = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=SQLITE_TIMEOUT_S,
            isolation_level=None,
        )
        try:
            with self._lock:
                _initialise_database(connection)
        except BaseException:
            connection.close()
            raise
        self._conn: sqlite3.Connection | None = connection
        log.debug("jobs.open", path=str(self.db_path), workers=self.workers)

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError(f"job database at {self.db_path} is closed")
        return self._conn

    @property
    def pool_size(self) -> int:
        if sys.platform == "win32":
            return min(self.workers, MAX_WINDOWS_POOL_WORKERS)
        return self.workers

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> JobRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self.conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _read(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def _write(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            return self.conn.execute(sql, params).rowcount

    def _job(self, job_id: str) -> _Job:
        _check_id(job_id, "job_id")
        rows = self._read(
            "SELECT job_id, stage, worker, params_json FROM jobs WHERE job_id = ?", (job_id,)
        )
        if not rows:
            raise LookupError(f"unknown job {job_id!r}")
        return _Job(*rows[0])

    def _counts(self, job_id: str) -> dict[str, int]:
        counts = dict.fromkeys(STATES, 0)
        for state, count in self._read(
            "SELECT state, COUNT(*) FROM items WHERE job_id = ? GROUP BY state", (job_id,)
        ):
            counts[state] = int(count)
        return counts

    def _claimable(self, job_id: str) -> int:
        rows = self._read(
            "SELECT COUNT(*) FROM items WHERE job_id = ? AND state = 'pending' AND attempts < ?",
            (job_id, self.max_attempts),
        )
        return int(rows[0][0])

    def _elapsed(self, job_id: str) -> float:
        rows = self._read(
            "SELECT COALESCE(SUM(COALESCE(ended_at, heartbeat_at) - started_at), 0.0)"
            " FROM job_runs WHERE job_id = ?",
            (job_id,),
        )
        return max(0.0, float(rows[0][0]))

    def _compute(self, job_id: str) -> float:
        rows = self._read(
            "SELECT COALESCE(SUM(duration_s), 0.0) FROM items WHERE job_id = ?", (job_id,)
        )
        return float(rows[0][0])

    def _summary(self, job: _Job, elapsed_s: float, *, with_compute: bool = False) -> JobSummary:
        counts = self._counts(job.job_id)
        return JobSummary(
            job_id=job.job_id,
            stage=job.stage,
            total=sum(counts.values()),
            done=counts["done"],
            failed=counts["failed"],
            skipped=counts["skipped"],
            pending=counts["pending"],
            running=counts["running"],
            elapsed_s=elapsed_s,
            compute_s=self._compute(job.job_id) if with_compute else 0.0,
        )

    def _set_status(self, job_id: str, status: str) -> None:
        self._write("UPDATE jobs SET status = ? WHERE job_id = ?", (status, job_id))

    def _owner_alive(self, run_id: str, pid: int, heartbeat_at: float, now: float) -> bool:
        if now - heartbeat_at > OWNER_STALE_S:
            return False
        if pid == os.getpid():
            with _ACTIVE_RUNS_LOCK:
                return run_id in _ACTIVE_RUNS
        return _pid_alive(pid)

    def is_active(self, job_id: str) -> bool:
        self._job(job_id)
        now = time.time()
        rows = self._read(
            "SELECT run_id, pid, heartbeat_at FROM job_runs WHERE job_id = ? AND ended_at IS NULL",
            (job_id,),
        )
        return any(self._owner_alive(run_id, pid, beat, now) for run_id, pid, beat in rows)

    def _acquire(self, job_id: str) -> str:
        run_id = uuid.uuid4().hex
        now = time.time()
        with _ACTIVE_RUNS_LOCK:
            _ACTIVE_RUNS.add(run_id)
        try:
            with self._transaction() as conn:
                open_runs = conn.execute(
                    "SELECT run_id, pid, heartbeat_at FROM job_runs"
                    " WHERE job_id = ? AND ended_at IS NULL",
                    (job_id,),
                ).fetchall()
                for other_id, pid, beat in open_runs:
                    if self._owner_alive(other_id, pid, beat, now):
                        raise JobBusyError(
                            f"job {job_id!r} is being run by process {pid}"
                            f" (heartbeat {now - beat:.0f} s ago); wait for it to finish or stop"
                            " it first"
                        )
                conn.execute(
                    "UPDATE job_runs SET ended_at = heartbeat_at"
                    " WHERE job_id = ? AND ended_at IS NULL",
                    (job_id,),
                )
                conn.execute(
                    "INSERT INTO job_runs (run_id, job_id, pid, started_at, heartbeat_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (run_id, job_id, os.getpid(), now, now),
                )
        except BaseException:
            with _ACTIVE_RUNS_LOCK:
                _ACTIVE_RUNS.discard(run_id)
            raise
        return run_id

    def _heartbeat(self, run_id: str) -> bool:
        written = self._write(
            "UPDATE job_runs SET heartbeat_at = ? WHERE run_id = ? AND ended_at IS NULL",
            (time.time(), run_id),
        )
        return written > 0

    def _end_run(self, run_id: str) -> None:
        with _ACTIVE_RUNS_LOCK:
            _ACTIVE_RUNS.discard(run_id)
        now = time.time()
        with contextlib.suppress(sqlite3.Error, RuntimeError):
            self._write(
                "UPDATE job_runs SET ended_at = ?, heartbeat_at = ?"
                " WHERE run_id = ? AND ended_at IS NULL",
                (now, now, run_id),
            )

    @contextlib.contextmanager
    def _lease(self, job_id: str) -> Iterator[_Lease]:
        lease = _Lease(self, job_id)
        try:
            yield lease
        finally:
            lease.close()

    def _claim_next(self, job_id: str) -> _Claim | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT tic_id, sector, payload_json, attempts, error FROM items"
                " WHERE job_id = ? AND state = 'pending' AND attempts < ?"
                " ORDER BY attempts, rowid LIMIT 1",
                (job_id, self.max_attempts),
            ).fetchone()
            if row is None:
                return None
            token = _claim_stamp()
            conn.execute(
                "UPDATE items SET state = 'running', started_at = ?, finished_at = NULL"
                " WHERE job_id = ? AND tic_id = ? AND sector = ?",
                (token, job_id, row[0], row[1]),
            )
        return _Claim(
            tic_id=row[0],
            sector=row[1],
            payload_json=row[2],
            attempts=row[3],
            error=row[4],
            token=token,
        )

    def _release(self, job_id: str, claims: Iterable[_Claim]) -> None:
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE items SET state = 'pending'"
                " WHERE job_id = ? AND tic_id = ? AND sector = ?"
                " AND state = 'running' AND started_at = ?",
                [(job_id, claim.tic_id, claim.sector, claim.token) for claim in claims],
            )

    def _revert(self, job_id: str, claims: Iterable[_Claim]) -> None:
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE items SET state = 'pending', attempts = ?, error = ?"
                " WHERE job_id = ? AND tic_id = ? AND sector = ?"
                " AND state IN ('pending', 'failed') AND error = ?",
                [
                    (
                        claim.attempts,
                        claim.error,
                        job_id,
                        claim.tic_id,
                        claim.sector,
                        ABRUPT_EXIT_ERROR,
                    )
                    for claim in claims
                ],
            )

    def _record(self, job_id: str, claim: _Claim, outcome: _Outcome) -> str | None:
        status, result_json, error, duration_s = outcome
        error = _text(error)
        attempts = claim.attempts
        if status == "paused":
            state = "pending"
        elif status in ("failed", "rejected"):
            attempts += 1
            if status == "rejected":
                attempts = max(attempts, self.max_attempts)
            state = "failed" if attempts >= self.max_attempts else "pending"
        else:
            state = status
            if status == "done":
                error = ""
        written = self._write(
            "UPDATE items SET state = ?, attempts = ?, error = ?, result_json = ?,"
            " finished_at = ?, duration_s = ? WHERE job_id = ? AND tic_id = ? AND sector = ?"
            " AND state = 'running' AND started_at = ?",
            (
                state,
                attempts,
                error,
                result_json,
                _now(),
                duration_s,
                job_id,
                claim.tic_id,
                claim.sector,
                claim.token,
            ),
        )
        if written == 0:
            log.warning(
                "jobs.record.stale", job_id=job_id, tic_id=claim.tic_id, sector=claim.sector
            )
            return None
        if status in ("failed", "rejected"):
            tail = error.strip().splitlines()[-1] if error.strip() else ""
            log.warning(
                "jobs.item.failed",
                job_id=job_id,
                tic_id=claim.tic_id,
                sector=claim.sector,
                attempt=attempts,
                final=state == "failed",
                error=tail,
            )
        return state

    def submit(
        self,
        stage: str,
        items: Sequence[JobItem],
        worker: str,
        params: Mapping[str, Any] | None = None,
        *,
        job_id: str | None = None,
    ) -> str:
        _check_id(stage, "stage")
        _check_worker(worker)
        resolved_id = _check_id(job_id, "job_id") if job_id is not None else str(ULID())
        params_json = _dumps(dict(params or {}), sort_keys=True)
        rows = _item_rows(items)
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT stage, worker, params_json, status FROM jobs WHERE job_id = ?",
                (resolved_id,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO jobs (job_id, stage, worker, params_json, created_at, status)"
                    " VALUES (?, ?, ?, ?, ?, 'pending')",
                    (resolved_id, stage, worker, params_json, _now()),
                )
            else:
                differing = [
                    name
                    for name, old, new in (
                        ("stage", existing[0], stage),
                        ("worker", existing[1], worker),
                        ("params", existing[2], params_json),
                    )
                    if old != new
                ]
                if differing:
                    raise ValueError(
                        f"job {resolved_id!r} already exists with a different {', '.join(differing)}"
                    )
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO items (job_id, tic_id, sector, payload_json)"
                " VALUES (?, ?, ?, ?)",
                [(resolved_id, tic_id, sector, payload) for tic_id, sector, payload in rows],
            )
            added = conn.total_changes - before
            if added and existing is not None and existing[3] == "complete":
                conn.execute("UPDATE jobs SET status = 'pending' WHERE job_id = ?", (resolved_id,))
        log.info("jobs.submit", job_id=resolved_id, stage=stage, submitted=len(rows), added=added)
        return resolved_id

    def run(
        self,
        job_id: str,
        *,
        progress: Callable[[JobSummary], None] | None = None,
        progress_every_s: float = 30.0,
        limit: int | None = None,
    ) -> JobSummary:
        return self._run(
            job_id,
            retry_failed=False,
            progress=progress,
            progress_every_s=progress_every_s,
            limit=limit,
        )

    def resume(
        self,
        job_id: str,
        *,
        progress: Callable[[JobSummary], None] | None = None,
        progress_every_s: float = 30.0,
        limit: int | None = None,
    ) -> JobSummary:
        return self._run(
            job_id,
            retry_failed=True,
            progress=progress,
            progress_every_s=progress_every_s,
            limit=limit,
        )

    def _run(
        self,
        job_id: str,
        *,
        retry_failed: bool,
        progress: Callable[[JobSummary], None] | None,
        progress_every_s: float,
        limit: int | None,
    ) -> JobSummary:
        job = self._job(job_id)
        if limit is not None and limit < 0:
            raise ValueError("limit must be >= 0")
        if progress_every_s < 0:
            raise ValueError("progress_every_s must be >= 0")
        tracker = _Tracker(self, job, progress, progress_every_s)
        with self._lease(job_id) as lease:
            self._prepare(job_id, retry_failed=retry_failed)
            self._set_status(job_id, "running")
            log.info("jobs.run.start", job_id=job_id, stage=job.stage, workers=self.workers)
            try:
                if self.workers == 1 and self.item_timeout_s is None:
                    self._run_serial(job, tracker, limit, lease)
                else:
                    try:
                        self._run_pool_with_retries(job, tracker, limit, lease)
                    except _PoolUnusable:
                        # Some Windows setups cannot start helper processes at all. Rather
                        # than fail the whole job, do the items one at a time in this
                        # process: slower, but the work gets done. Every few minutes it
                        # tries the helpers again, because the refusal often passes, and
                        # one star at a time can take ten times as long.
                        log.warning(
                            "jobs.pool.unusable_running_in_process",
                            job_id=job_id,
                            executable=sys.executable,
                            base=_real_python(),
                        )
                        self._run_serial_then_pool(job, tracker, limit, lease)
            except BaseException:
                with contextlib.suppress(sqlite3.Error, RuntimeError):
                    self._set_status(job_id, "partial")
                raise
            summary = tracker.finish()
        log.info(
            "jobs.run.done",
            job_id=job_id,
            done=summary.done,
            failed=summary.failed,
            skipped=summary.skipped,
            pending=summary.pending,
            elapsed_s=round(summary.elapsed_s, 1),
        )
        return summary

    def _run_pool_with_retries(
        self, job: _Job, tracker: _Tracker, limit: int | None, lease: _Lease
    ) -> None:
        """Run the helper pool; if Windows refuses to start it, wait and try again.

        The refusal ("WinError 6") comes and goes: the same computer can start helpers
        for one search and not for the next. A fresh pool after a short pause usually
        works, and is far faster than falling back to one star at a time.
        """
        for attempt in range(POOL_START_RETRIES + 1):
            try:
                with _thread_environment(self.numba_threads_per_worker):
                    _PoolRun(self, job, tracker, limit, lease).execute()
                return
            except _PoolUnusable:
                if attempt == POOL_START_RETRIES:
                    raise
                log.warning(
                    "jobs.pool.retrying",
                    job_id=job.job_id,
                    attempt=attempt + 1,
                    wait_s=POOL_RETRY_WAIT_S,
                )
                time.sleep(POOL_RETRY_WAIT_S)

    def _prepare(self, job_id: str, *, retry_failed: bool) -> None:
        with self._transaction() as conn:
            leftover = conn.execute(
                "UPDATE items SET state = 'pending' WHERE job_id = ? AND state = 'running'",
                (job_id,),
            ).rowcount
            retried = 0
            if retry_failed:
                retried = conn.execute(
                    "UPDATE items SET state = 'pending'"
                    " WHERE job_id = ? AND state = 'failed' AND attempts < ?",
                    (job_id, self.max_attempts),
                ).rowcount
            conn.execute(
                "UPDATE items SET state = 'failed',"
                " error = CASE WHEN error = '' THEN 'attempt limit reached' ELSE error END"
                " WHERE job_id = ? AND state = 'pending' AND attempts >= ?",
                (job_id, self.max_attempts),
            )
        if retry_failed:
            log.info(
                "jobs.resume", job_id=job_id, requeued_running=leftover, requeued_failed=retried
            )
        elif leftover:
            log.warning("jobs.run.requeued_running", job_id=job_id, requeued_running=leftover)

    def _run_serial_then_pool(
        self, job: _Job, tracker: _Tracker, limit: int | None, lease: _Lease
    ) -> None:
        """One item at a time, trying the helper pool again every ``SERIAL_SPELL_S``."""
        if limit is not None:
            self._run_serial(job, tracker, limit, lease)
            return
        while True:
            until = time.monotonic() + SERIAL_SPELL_S
            if not self._run_serial(job, tracker, None, lease, until=until):
                return  # finished, or paused
            try:
                with _thread_environment(self.numba_threads_per_worker):
                    log.info("jobs.pool.trying_again", job_id=job.job_id)
                    _PoolRun(self, job, tracker, None, lease).execute()
            except _PoolUnusable:
                log.warning("jobs.pool.still_unusable", job_id=job.job_id)
                continue
            log.info("jobs.pool.recovered", job_id=job.job_id)
            return

    def _run_serial(
        self,
        job: _Job,
        tracker: _Tracker,
        limit: int | None,
        lease: _Lease,
        *,
        until: float | None = None,
    ) -> bool:
        """Items one at a time. True when it stopped only because ``until`` passed."""
        started = 0
        while limit is None or started < limit:
            if until is not None and started and time.monotonic() >= until:
                return True  # at least one item per spell, so the job always moves
            lease.check()
            claim = self._claim_next(job.job_id)
            if claim is None:
                return False
            started += 1
            try:
                outcome = _execute(
                    job.worker, claim.tic_id, claim.sector, claim.payload_json, job.params_json
                )
                state = self._record(job.job_id, claim, outcome)
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    self._release(job.job_id, [claim])
                raise
            if outcome[0] == "paused":
                tracker.pause(outcome[2])
                return False
            if state is not None and state != "pending":
                tracker.completed += 1
            tracker.tick()
        return False

    def status(self, job_id: str) -> JobSummary:
        job = self._job(job_id)
        return self._summary(job, self._elapsed(job_id), with_compute=True)

    def failures(self, job_id: str) -> list[tuple[int, int, str]]:
        self._job(job_id)
        rows = self._read(
            "SELECT tic_id, sector, error FROM items"
            " WHERE job_id = ? AND state = 'failed' ORDER BY rowid",
            (job_id,),
        )
        return [(int(tic_id), int(sector), str(error)) for tic_id, sector, error in rows]

    def results(self, job_id: str) -> Iterator[tuple[int, int, dict[str, Any]]]:
        self._job(job_id)
        return self._iter_results(job_id)

    def _iter_results(self, job_id: str) -> Iterator[tuple[int, int, dict[str, Any]]]:
        last = 0
        while True:
            rows = self._read(
                "SELECT rowid, tic_id, sector, result_json FROM items"
                " WHERE job_id = ? AND state = 'done' AND rowid > ? ORDER BY rowid LIMIT ?",
                (job_id, last, RESULT_PAGE),
            )
            if not rows:
                return
            for _, tic_id, sector, result_json in rows:
                yield int(tic_id), int(sector), json.loads(result_json)
            last = rows[-1][0]
