"""A small local job runner: SOLO commands started from the app, one row each in SQLite.

Jobs run as separate processes (the same `solo` commands as in a terminal), their
output goes to a log file, and a job can wait for an earlier one ("after"). At most
`max_parallel` searches run at once; checks, reports and size checks are light and
are not counted. Stopping a job is a gentle Ctrl+C (through a small
stop file the job watches), so a search saves its progress and can be continued.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from solo.app.drive import on_spinning_disk

__all__ = ["JOB_KINDS", "JobRunner", "build_args"]

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")
JOB_KINDS = ("plan", "fetch", "search", "vet", "ml", "report")
HEAVY = {"fetch", "search"}
ACTIVE = ("queued", "waiting", "running", "stopping", "pausing", "paused")
RUNNING = ("running", "stopping", "pausing")

SCHEMA = """
create table if not exists jobs (
  id integer primary key autoincrement,
  kind text not null,
  title text not null,
  params text not null,
  run_id text,
  after integer,
  status text not null,
  created text not null,
  started text,
  ended text,
  exit_code integer,
  pid integer,
  log text not null
)
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _int(p: dict[str, Any], key: str, lo: int, hi: int) -> int | None:
    v = p.get(key)
    if v in (None, ""):
        return None
    n = int(v)
    if not lo <= n <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return n


def build_args(kind: str, p: dict[str, Any], data_root: Path) -> list[str]:
    """The `solo` command line for a job. Only known options get through."""
    if kind not in JOB_KINDS:
        raise ValueError(f"unknown job kind {kind!r}")
    run_id = p.get("run_id")
    if run_id is not None and not RUN_ID_RE.match(str(run_id)):
        raise ValueError("a run name may use letters, digits, '_', '-' and '.' only")
    common = ["--data-dir", str(data_root)]
    if kind in ("plan", "fetch", "search"):
        sector = _int(p, "sector", 1, 999)
        if sector is None:
            raise ValueError("pick a sector")
        tmag = p.get("tmag_max")
        limit = _int(p, "limit", 1, 10_000_000)
        extra: list[str] = []
        if tmag not in (None, ""):
            t = float(tmag)
            if not 0 < t < 25:
                raise ValueError("faintest magnitude must be between 0 and 25")
            extra += ["--tmag-max", f"{t:g}"]
        if limit is not None:
            extra += ["--limit", str(limit)]
        if kind == "plan":
            # The app's download runs with --yes, so the size check must too: without it
            # every sector over the 2 GB ask-first limit showed as "failed".
            return ["fetch", "--sector", str(sector), *extra, "--dry-run", "--yes", *common]
        if kind == "fetch":
            return ["fetch", "--sector", str(sector), *extra, "--yes", *common]
        if not run_id:
            raise ValueError("a search needs a run name")
        args = ["sector", "--sector", str(sector), "--run-id", str(run_id), *extra]
        workers = _int(p, "workers", 1, 256)
        if workers:
            args += ["--workers", str(workers)]
        if p.get("resume"):
            args.append("--resume")
        return [*args, *common]
    if not run_id:
        raise ValueError("pick a run")
    model: list[str] = []
    if kind in ("vet", "ml") and p.get("model") not in (None, ""):
        if not MODEL_ID_RE.match(str(p["model"])):
            raise ValueError("that is not the name of a planet model")
        model = ["--model", str(p["model"])]
    if kind == "vet":
        args = ["vet", "--run-id", str(run_id)]
        tier = _int(p, "max_tier", 0, 3)
        args += ["--max-tier", str(2 if tier is None else tier)]
        workers = _int(p, "workers", 1, 256)
        if workers:
            args += ["--workers", str(workers)]
        args += ["--network-workers", str(_int(p, "network_workers", 1, 8) or 2)]
        gb = p.get("max_download_gb")
        args += ["--max-download-gb", f"{float(8 if gb in (None, '') else gb):g}"]
        if p.get("restart"):
            args.append("--restart")
        return [*args, *model, *common]
    if kind == "ml":
        workers = _int(p, "workers", 1, 256)
        return ["ml-rank", "--run-id", str(run_id), "--workers", str(workers or 4), *model, *common]
    return ["report", "--run-id", str(run_id), *common]


def _title(kind: str, p: dict[str, Any]) -> str:
    s, r = p.get("sector"), p.get("run_id")
    return {
        "plan": f"Download size, sector {s}",
        "fetch": f"Download sector {s}",
        "search": f"{'Continue search' if p.get('resume') else 'Search'} sector {s} ({r})",
        "vet": f"{'Checks again' if p.get('restart') else 'Checks'} for {r}",
        "ml": f"Planet models for {r}",
        "report": f"Report for {r}",
    }[kind]


def _console_python() -> str:
    """python.exe rather than pythonw.exe, so a job's output can be captured."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").is_file():
        return str(exe.parent / "python.exe")
    return str(exe)


def _windows() -> bool:
    return os.name == "nt"


def _job_command() -> tuple[list[str], dict[str, str]]:
    """How a job's process starts, and any extra environment it needs.

    On Windows the installed app's env\\Scripts\\python.exe is a small unsigned starter
    that Smart App Control can block. So start the real Python behind it and point it
    at the environment, the way that starter would (``__PYVENV_LAUNCHER__``).
    """
    venv_python = _console_python()
    if _windows():
        from solo.jobs import _real_python

        real = _real_python()
        if real and os.path.normcase(real) != os.path.normcase(venv_python):
            return [real, "-m", "solo.app.child"], {"__PYVENV_LAUNCHER__": venv_python}
    return [venv_python, "-m", "solo.app.child"], {}


MAX_SEARCHES = 1  # searches running at once; downloads and checks can run beside one
MAX_VETS = 1  # sets of checks running at once
# How each kind uses the data drive. On a spinning drive, writers and readers take turns:
# measured 7 Nov 2026, downloads fell from 12 MB/s to 0.25-0.64 MB/s beside a search,
# and to 0.03 MB/s beside checks, while three downloads together stayed at 13-14 MB/s.
DRIVE_USE = {"fetch": "write", "search": "read", "vet": "read"}
SEARCH_SETTLE_S = 180.0  # let a search reach its full size before judging memory
SPARE_MEMORY_GB = 6.0  # what a second search must leave free for the window and the rest


def _tree_bytes(pid: int | None) -> int:
    """Memory in use by a job and all its helper processes."""
    if not pid:
        return 0
    try:
        import psutil

        parent = psutil.Process(pid)
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                total += child.memory_info().rss
        return int(total)
    except Exception:
        return 0


def _available_bytes() -> tuple[int, int] | None:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:
        return None


def _kill_tree(pid: int) -> None:
    try:
        import psutil

        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except Exception:
        pass


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(pid) and psutil.Process(pid).status() != "zombie"
    except Exception:
        return False


class JobRunner:
    def __init__(
        self,
        home: Path,
        data_root: Callable[[], Path],
        max_parallel: Callable[[], int],
        *,
        command: list[str] | None = None,
        poll_s: float = 1.0,
    ) -> None:
        self.home = Path(home)
        self.logs = self.home / "job_logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "jobs.sqlite"
        self.data_root = data_root
        self.max_parallel = max_parallel
        if command is None:
            command, self.command_env = _job_command()
        else:
            self.command_env = {}
        self.command = command
        self.poll_s = poll_s
        self._procs: dict[int, subprocess.Popen[bytes]] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.hold = False  # True while an update is being installed: start nothing new
        self._last_search_start = float("-inf")
        # None: work it out from the data folder's drive. Tests set True or False.
        self.spinning_disk: bool | None = None
        self.drive_waiting: set[int] = set()  # queued jobs held back for the drive
        with self._db() as db:
            db.execute(SCHEMA)
            # Jobs left running when the app last closed: still alive, or stopped?
            for row in db.execute(
                "select id, pid from jobs where status in ('running','stopping')"
            ):
                if not _alive(row["pid"]):
                    db.execute(
                        "update jobs set status='stopped', ended=? where id=?", (_now(), row["id"])
                    )

    # ----- storage -------------------------------------------------------------------

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def _row(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["params"] = json.loads(d["params"])
        return d

    def list(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("select * from jobs order by id desc limit ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def get(self, job_id: int) -> dict[str, Any]:
        with self._db() as db:
            r = db.execute("select * from jobs where id=?", (job_id,)).fetchone()
        if r is None:
            raise KeyError(job_id)
        return self._row(r)

    def log_tail(self, job_id: int, max_bytes: int = 64_000) -> str:
        p = Path(self.get(job_id)["log"])
        if not p.is_file():
            return ""
        with p.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            text = f.read().decode("utf-8", errors="replace")
        return text.replace("\r\n", "\n")

    def add(self, kind: str, params: dict[str, Any], *, after: int | None = None) -> dict[str, Any]:
        build_args(kind, params, self.data_root())  # refuse bad input now, not later
        with self._lock, self._db() as db:
            cur = db.execute(
                "insert into jobs (kind,title,params,run_id,after,status,created,log) "
                "values (?,?,?,?,?,?,?,'')",
                (
                    kind,
                    _title(kind, params),
                    json.dumps(params),
                    params.get("run_id"),
                    after,
                    "waiting" if after else "queued",
                    _now(),
                ),
            )
            job_id = int(cur.lastrowid or 0)
            log = self.logs / f"job_{job_id:05d}_{kind}.log"
            db.execute("update jobs set log=? where id=?", (str(log), job_id))
        return self.get(job_id)

    def _set(self, job_id: int, **fields: Any) -> None:
        keys = ", ".join(f"{k}=?" for k in fields)
        with self._db() as db:
            db.execute(f"update jobs set {keys} where id=?", (*fields.values(), job_id))

    # ----- control -------------------------------------------------------------------

    def stop(self, job_id: int) -> dict[str, Any]:
        job = self.get(job_id)
        with self._lock:
            if job["status"] in ("queued", "waiting", "paused"):
                self._set(job_id, status="cancelled", ended=_now())
                self._cancel_followers(job_id)
            elif job["status"] == "running":
                # Gentle: like Ctrl+C, the search saves its progress and can be continued.
                self._set(job_id, status="stopping")
                self._signal_stop(job)
            elif job["status"] in ("stopping", "pausing") and job["pid"]:
                # Asked twice: end it at once.
                _kill_tree(int(job["pid"]))
        return self.get(job_id)

    def _signal_stop(self, job: dict[str, Any]) -> None:
        self._stop_file(job["id"]).touch()
        if os.name != "nt":
            proc = self._procs.get(job["id"])
            try:
                if proc is not None:
                    proc.send_signal(signal.SIGINT)
                elif job["pid"]:
                    os.kill(job["pid"], signal.SIGINT)
            except OSError:
                pass

    def pause_all(self) -> None:
        """Pause running jobs the gentle way; they continue when SOLO next starts."""
        with self._lock:
            for job in self.list(1000):
                if job["status"] == "running":
                    self._set(job["id"], status="pausing")
                    self._signal_stop(job)

    def any_running(self) -> bool:
        return any(j["status"] in RUNNING for j in self.list(1000))

    def busy_light(self) -> builtins.list[str]:
        """Checks and reports still running (an update waits for these)."""
        return [
            j["title"].lower()
            for j in self.list(1000)
            if j["status"] == "running" and j["kind"] not in HEAVY
        ]

    def resume_paused(self) -> int:
        """Queue paused jobs again: a search continues its run, checks start over."""
        n = 0
        with self._lock:
            for job in self.list(1000):
                if job["status"] != "paused":
                    continue
                p = dict(job["params"])
                if job["kind"] == "search":
                    run = p.get("run_id")
                    p["resume"] = (
                        bool(run) and (Path(self.data_root()) / "runs" / str(run)).is_dir()
                    )
                elif job["kind"] == "vet":
                    p["restart"] = True
                self._set(
                    job["id"],
                    status="queued",
                    params=json.dumps(p),
                    title=_title(job["kind"], p),
                    pid=None,
                )
                n += 1
        return n

    def _stop_file(self, job_id: int) -> Path:
        return self.logs / f"job_{job_id:05d}.stop"

    def pause_and_wait(self, wait_s: float = 60.0) -> None:
        """When SOLO closes: pause what runs (it continues next time), keep the queue."""
        self.hold = True
        self.pause_all()
        end = time.monotonic() + wait_s
        while time.monotonic() < end and any(p.poll() is None for p in self._procs.values()):
            time.sleep(0.2)
        self.tick()

    def stop_all(self, wait_s: float = 20.0) -> None:
        for job in self.list():
            if job["status"] in ACTIVE:
                self.stop(job["id"])
        end = time.monotonic() + wait_s
        while time.monotonic() < end and any(p.poll() is None for p in self._procs.values()):
            time.sleep(0.2)
        self.tick()

    def _cancel_followers(self, job_id: int) -> None:
        with self._db() as db:
            rows = db.execute(
                "select id from jobs where after=? and status='waiting'", (job_id,)
            ).fetchall()
        for r in rows:
            self._set(r["id"], status="cancelled", ended=_now())
            self._cancel_followers(r["id"])

    # ----- the loop ------------------------------------------------------------------

    def start(self) -> None:
        self.resume_paused()
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="solo-jobs", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(Exception):  # keep the runner alive
                self.tick()
            self._stop.wait(self.poll_s)

    def tick(self) -> None:
        with self._lock:
            # finished processes
            for job_id, proc in list(self._procs.items()):
                code = proc.poll()
                if code is None:
                    continue
                del self._procs[job_id]
                status = self.get(job_id)["status"]
                if status == "pausing" and code != 0:
                    final = "paused"
                elif status == "stopping" or code == 130:
                    final = "stopped"
                else:
                    final = "done" if code == 0 else "failed"
                self._set(job_id, status=final, exit_code=code, ended=_now())
                if final not in ("done", "paused"):
                    self._cancel_followers(job_id)
            jobs = self.list(1000)
            # jobs from an earlier session of the app that have since ended
            for j in jobs:
                orphan = j["status"] in RUNNING and j["id"] not in self._procs
                if orphan and not _alive(j["pid"]):
                    final = "paused" if j["status"] == "pausing" else "stopped"
                    self._set(j["id"], status=final, ended=_now())
            # waiting jobs whose earlier job finished
            done = {j["id"] for j in jobs if j["status"] == "done"}
            for j in jobs:
                if j["status"] == "waiting" and j["after"] in done:
                    self._set(j["id"], status="queued")
            if self.hold:
                return
            jobs = self.list(1000)
            heavy_running = sum(1 for j in jobs if j["status"] in RUNNING and j["kind"] in HEAVY)
            searches = [j for j in jobs if j["status"] in RUNNING and j["kind"] == "search"]
            limit = max(1, int(self.max_parallel() or 1))
            # On a spinning hard drive, downloads and searches take turns: together the
            # drive's arm thrashes and both crawl (see solo/app/drive.py).
            spinning = any(j["status"] == "queued" and j["kind"] in DRIVE_USE for j in jobs) and (
                self._spinning()
            )
            on_drive = {
                DRIVE_USE[j["kind"]]
                for j in jobs
                if j["status"] in RUNNING and j["kind"] in DRIVE_USE
            }
            vets = sum(1 for j in jobs if j["status"] in RUNNING and j["kind"] == "vet")
            waiting: set[int] = set()
            for j in sorted(jobs, key=lambda x: x["id"]):
                if j["status"] != "queued":
                    continue
                use = DRIVE_USE.get(j["kind"])
                if use is not None and spinning and on_drive - {use}:
                    waiting.add(j["id"])
                    continue
                # One set of checks at a time: two together made Windows refuse helper
                # processes (both fell back to one star at a time) and clashed on files.
                if j["kind"] == "vet":
                    if vets >= MAX_VETS:
                        continue
                    vets += 1
                if j["kind"] in HEAVY:
                    if heavy_running >= limit:
                        continue
                    # One search at a time: on a 32-thread PC two together were slower
                    # than one after the other, and filled the memory.
                    if (
                        j["kind"] == "search"
                        and searches
                        and (len(searches) >= MAX_SEARCHES or not self._room_for_search(searches))
                    ):
                        continue
                    heavy_running += 1
                if use is not None:
                    on_drive.add(use)
                if j["kind"] == "search":
                    self._last_search_start = time.monotonic()
                    searches.append(j)
                self._launch(j)
            self.drive_waiting = waiting

    def _spinning(self) -> bool:
        if self.spinning_disk is not None:
            return self.spinning_disk
        return on_spinning_disk(self.data_root())

    def _room_for_search(self, running: builtins.list[dict[str, Any]]) -> bool:
        """Whether another search fits in memory beside the ones already running.

        Each search takes about as much memory as the largest one running now. Wait
        until the newest has settled, then start another only if that much would
        still leave SPARE_MEMORY_GB free (two whole-sector searches can fill 32 GB).
        """
        if time.monotonic() - self._last_search_start < SEARCH_SETTLE_S:
            return False
        mem = _available_bytes()
        if mem is None:
            return True
        available, _total = mem
        need = max((_tree_bytes(j.get("pid")) for j in running), default=0)
        return available - need >= SPARE_MEMORY_GB * 1e9

    def _launch(self, job: dict[str, Any]) -> None:
        try:
            args = build_args(job["kind"], job["params"], self.data_root())
        except ValueError as exc:
            Path(job["log"]).write_text(f"Could not start: {exc}\n", encoding="utf-8")
            self._set(job["id"], status="failed", ended=_now())
            self._cancel_followers(job["id"])
            return
        log = Path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open("ab")
        fh.write(f"$ solo {' '.join(args)}\n".encode())
        fh.flush()
        self._stop_file(job["id"]).unlink(missing_ok=True)
        env = dict(
            os.environ,
            PYTHONUNBUFFERED="1",
            PYTHONUTF8="1",
            COLUMNS="120",
            NO_COLOR="1",
            SOLO_STOP_FILE=str(self._stop_file(job["id"])),
            **self.command_env,
        )
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined, unused-ignore]
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(
                [*self.command, *args],
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                **kwargs,
            )
        except OSError as exc:
            fh.write(f"Could not start: {exc}\n".encode())
            fh.close()
            self._set(job["id"], status="failed", ended=_now())
            return
        fh.close()
        self._procs[job["id"]] = proc
        self._set(
            job["id"], status="running", started=_now(), pid=proc.pid, ended=None, exit_code=None
        )
