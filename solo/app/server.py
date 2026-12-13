"""FastAPI server behind the SOLO app. Local only: bind it to 127.0.0.1."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from solo import __version__
from solo.app.askmodel import AskManager
from solo.app.assistant import ProgressClock, dip_brief, facts_text, job_status, run_brief
from solo.app.device import device_report
from solo.app.jobs import JobRunner
from solo.app.phase4 import (
    injection_detail,
    list_injections,
    ml_for_run,
    ml_row,
    models_status,
)
from solo.app.settings import app_home, forget_old_keys, load_settings, save_settings
from solo.app.store import MAX_POINTS, RunStore, clean
from solo.app.updater import UPDATE_REPO, UpdateManager, local_changelog
from solo.citation import DOI, DOI_URL, bibtex, citation
from solo.config import load_config
from solo.logging import ResearchLog
from solo.run_record import run_record, run_record_text

__all__ = [
    "LOCAL_HOSTS",
    "create_app",
    "default_log_path",
    "hide_stars",
    "quiet_lines",
    "web_dist_dir",
]

LOG_KINDS = ("note", "decision", "deviation", "result", "observation", "question", "rating")
RATING_WORDS = {
    1: "ruled out",
    2: "weak",
    3: "real dip, much unknown",
    4: "strong",
    5: "confirmed planet",
}


# The only names SOLO's own page uses for this computer. A request that names any other
# host comes from somewhere else (for example a web page that points its own address at
# 127.0.0.1) and is refused.
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})
_STAR_PATTERNS = (
    (re.compile(r"\bTIC[ _-]?\d{3,}", re.IGNORECASE), "TIC <hidden>"),
    (re.compile(r"\b\d{3,}-S\d{3,4}-\d{2}\b"), "<dip>"),
    (re.compile(r"\b(tic(?:_id)?[= ]+)\d{3,}", re.IGNORECASE), r"\1<hidden>"),
)


def _host_name(value: str) -> str:
    """The host part of a Host header or an Origin, without the port."""
    host = value.strip().lower()
    if "://" in host:
        host = host.split("://", 1)[1]
    host = host.split("/", 1)[0]
    if host.startswith("["):
        return host.split("]", 1)[0] + "]"
    return host.rsplit(":", 1)[0] if ":" in host else host


def quiet_lines(lines: list[str]) -> list[str]:
    """A log without two harmless things that bury the real error in a problem report.

    On Windows SOLO's log fills with an 8-line "connection was closed" trace each time
    the window drops a request, and with one FITS unit warning per file read.
    """
    out: list[str] = []
    in_trace = False
    for line in lines:
        if line.startswith("Exception in callback _ProactorBasePipeTransport"):
            in_trace = True
            continue
        if in_trace:
            if line.startswith(("handle:", "Traceback", " ", "\t")):
                continue
            in_trace = False
            if line.startswith("ConnectionResetError"):
                continue
        if line.startswith("WARNING: UnitsWarning"):
            continue
        out.append(line)
    return out


def hide_stars(text: str) -> str:
    """Star and dip numbers out of a log excerpt, so a public report can't name a lead."""
    for pattern, replacement in _STAR_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def default_log_path(data_root: Path) -> Path:
    return Path(data_root) / "research_log" / "entries.jsonl"


def web_dist_dir() -> Path:
    """Where the built web page lives (shipped inside the package)."""
    return Path(__file__).resolve().parent / "web"


class LogEntryIn(BaseModel):
    message: str = Field(default="", max_length=20_000)
    kind: str = "note"
    run_id: str | None = None
    event_id: str | None = Field(default=None, max_length=64)
    rating: int | None = Field(default=None, ge=1, le=5)


class _Context:
    """What the app is looking at now. The data folder can change from Settings."""

    def __init__(self, data_root: Path, research_log: Path | None) -> None:
        self.fixed_log = research_log
        self.example: RunStore | None = None  # the tour's made-up run, in a temporary folder
        self.set_root(data_root)

    def set_root(self, data_root: Path) -> None:
        self.real = RunStore(Path(data_root))
        self.real_log = self.fixed_log or default_log_path(Path(data_root))

    @property
    def store(self) -> RunStore:
        """Where runs are read from: the tour's example while it is showing, else the data folder."""
        return self.example or self.real

    @property
    def log_path(self) -> Path:
        if self.example is not None:
            return default_log_path(self.example.data_root)
        return self.real_log

    def start_example(self) -> None:
        if self.example is None:
            import atexit
            import shutil
            import tempfile

            from solo.app.demo import make_demo_run

            root = Path(tempfile.mkdtemp(prefix="solo_tour_"))
            atexit.register(shutil.rmtree, root, True)  # gone even if SOLO closes mid-tour
            make_demo_run(root)
            self.example = RunStore(root)

    def end_example(self) -> None:
        if self.example is not None:
            import shutil

            root, self.example = self.example.data_root, None
            shutil.rmtree(root, ignore_errors=True)


def _warm_up(ctx: _Context) -> None:
    """Read the newest runs' dip lists in the background, so the first click is quick."""
    with contextlib.suppress(Exception):
        for run in ctx.real.list_runs()[:3]:
            if run.get("has_events"):
                ctx.real.candidates_json(str(run["run_id"]))


class SettingsIn(BaseModel):
    data_dir: str | None = Field(default=None, max_length=1000)
    max_parallel: int | None = Field(default=None, ge=1, le=16)
    auto_update: bool | None = None
    tutorial_done: bool | None = None
    intro_seen: bool | None = None
    gentle: bool | None = None
    create_folder: bool = False


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    run_id: str | None = None
    event_id: str | None = None


class JobIn(BaseModel):
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    after: int | None = None


GENTLE_WORKERS = 2  # "Be gentle": two processor cores per search or check


class PipelineIn(BaseModel):
    """Download, search, checks and report for one sector, one after another."""

    sector: int = Field(ge=1, le=999)
    run_id: str = Field(max_length=64)
    workers: int | None = Field(default=None, ge=1, le=256)
    tmag_max: float | None = Field(default=None, gt=0, lt=25)
    limit: int | None = Field(default=None, ge=1)
    max_tier: int = Field(default=2, ge=0, le=3)
    download: bool = True
    model: str | None = Field(default=None, max_length=40)


DRIVE_WAIT_NOTE = (
    "Waiting for the data drive. It is a spinning hard drive, so downloads and searches or checks "
    "take turns instead of slowing each other to a crawl. This starts by itself."
)


def create_app(
    data_root: Path,
    *,
    research_log: Path | None = None,
    web_dir: Path | None = None,
    home: Path | None = None,
    demo: bool = False,
    run_jobs: bool = True,
    quit_app: Callable[[], None] | None = None,
) -> FastAPI:
    ctx = _Context(Path(data_root), research_log)
    app_dir = Path(home) if home is not None else app_home()
    # A GitHub key saved before SOLO's code was public has no use any more.
    with contextlib.suppress(OSError):
        forget_old_keys(app_dir)
    disk_floor = 50.0
    with contextlib.suppress(Exception):
        disk_floor = float(load_config(None).data.disk_floor_gb)

    def _max_parallel() -> int:
        if load_settings(app_dir).get("gentle"):
            return 1
        saved = load_settings(app_dir).get("max_parallel")
        if saved:
            return int(saved)
        try:
            return max(1, recommend_now()["sectors_at_once"])
        except Exception:
            return 1

    advice_seen: dict[str, Any] = {}

    def recommend_now() -> dict[str, Any]:
        # Looking at the computer takes a third of a second (it measures how busy the
        # processor is), and the jobs list asks every 2 seconds: reuse it for a minute.
        now = time.monotonic()
        if (
            advice_seen
            and now - advice_seen["at"] < 60
            and advice_seen["root"] == ctx.real.data_root
        ):
            return dict(advice_seen["advice"])
        advice = device_report(ctx.real.data_root, disk_floor_gb=disk_floor)["advice"]
        advice_seen.update(at=now, root=ctx.real.data_root, advice=advice)
        return dict(advice)

    runner = JobRunner(app_dir, lambda: ctx.real.data_root, _max_parallel)
    progress_clock = ProgressClock()
    updates = UpdateManager(app_dir, lambda: load_settings(app_dir), runner, quit_app=quit_app)
    if run_jobs and not demo:
        runner.start()
        updates.start()
        threading.Thread(target=_warm_up, args=(ctx,), name="solo-warm-up", daemon=True).start()
    app = FastAPI(title="SOLO", version=__version__, docs_url="/api/docs", redoc_url=None)
    # Big answers (a whole-sector dip list is several MB) go out compressed.
    app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=5)

    @app.middleware("http")
    async def this_computer_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Refuse anything that isn't SOLO's own page talking to this computer.

        The server listens on 127.0.0.1 only, but a web page open in the browser could
        still aim requests at it. Such a request either names another host, or (when it
        changes something) says which other site it comes from.
        """
        if _host_name(request.headers.get("host", "")) not in LOCAL_HOSTS:
            return PlainTextResponse("SOLO only answers on this computer.", status_code=403)
        origin = request.headers.get("origin")
        if (
            origin
            and request.method not in ("GET", "HEAD", "OPTIONS")
            and _host_name(origin) not in LOCAL_HOSTS
        ):
            return PlainTextResponse("SOLO only takes orders from its own page.", status_code=403)
        return await call_next(request)

    app.state.jobs = runner
    app.state.updates = updates
    ask = AskManager(app_dir)
    app.state.ask = ask

    def _missing(what: str) -> HTTPException:
        return HTTPException(status_code=404, detail=f"{what} not found")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "data_root": str(ctx.real.data_root),
            "demo": demo,
            "data_root_exists": ctx.real.data_root.is_dir(),
            "tour_example": ctx.example is not None,
        }

    # ----- settings, this computer, jobs ----------------------------------------------

    @app.get("/api/settings")
    def settings_get() -> dict[str, Any]:
        s = load_settings(app_dir)
        return {
            **s,
            "data_root": str(ctx.real.data_root),
            "app_home": str(app_dir),
        }

    @app.post("/api/settings")
    def settings_set(body: SettingsIn) -> dict[str, Any]:
        if demo:
            raise HTTPException(status_code=409, detail="settings can't be changed in the demo")
        values: dict[str, Any] = {}
        if body.data_dir is not None:
            p = Path(body.data_dir.strip().strip('"')).expanduser()
            if not p.is_absolute():
                raise HTTPException(status_code=422, detail="give the full path of the folder")
            if not p.is_dir() and body.create_folder:
                try:
                    p.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise HTTPException(status_code=422, detail=f"can't make {p}: {exc}") from exc
            if not p.is_dir():
                raise HTTPException(status_code=422, detail=f"there is no folder at {p}")
            values["data_dir"] = str(p)
            ctx.set_root(p)
        if "max_parallel" in body.model_fields_set:
            values["max_parallel"] = body.max_parallel
        if body.auto_update is not None:
            values["auto_update"] = body.auto_update
        for key in ("tutorial_done", "intro_seen", "gentle"):
            value = getattr(body, key)
            if value is not None:
                values[key] = value
        save_settings(values, app_dir)
        return settings_get()

    # ----- updates, changelog, downloads -----------------------------------------------------

    @app.get("/api/changelog")
    def changelog() -> dict[str, Any]:
        return {"current": __version__, "entries": local_changelog()}

    @app.get("/api/bugreport")
    def bugreport() -> dict[str, Any]:
        """What goes into a problem report, shown to the person before anything is sent."""
        import platform

        def tail(path: Path, n: int = 40) -> str:
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return ""
            return "\n".join(quiet_lines(lines)[-n:])

        logs = []
        app_log = tail(app_dir / "app.log")
        if app_log:
            logs.append(("app.log", app_log))
        job_logs = sorted((app_dir / "job_logs").glob("job_*.log"))
        if job_logs:
            logs.append((job_logs[-1].name, tail(job_logs[-1])))
        text = "\n\n".join(f"--- {name} (last lines) ---\n{body}" for name, body in logs)
        # Hide the person's own folder names (they often hold their real name).
        folders = {str(Path.home()), str(app_dir.parent), str(ctx.real.data_root)}
        for home in sorted(folders, key=len, reverse=True):  # the longest first
            if home and len(home) > 3:
                # Log lines also hold these paths with doubled or forward slashes.
                for spelling in (home, home.replace("\\", "\\\\"), home.replace("\\", "/")):
                    text = text.replace(spelling, "<folder>")
        # A report sent on GitHub is public: keep star and dip numbers out of it.
        text = hide_stars(text)
        return {
            "version": __version__,
            "system": f"{platform.system()} {platform.release()} ({platform.machine()}), "
            f"Python {platform.python_version()}",
            "log": text,
            "repo": UPDATE_REPO,
        }

    @app.get("/api/cite")
    def cite() -> dict[str, Any]:
        """How to cite SOLO: the same reference the run records and summaries carry."""
        return {
            "text": citation(),
            "bibtex": bibtex(),
            "doi": DOI,
            "url": DOI_URL,
            "version": __version__,
        }

    @app.post("/api/open")
    def open_link(body: dict[str, str]) -> dict[str, bool]:
        """Open a SOLO GitHub page in the normal browser (not inside SOLO's window)."""
        url = str(body.get("url", ""))
        own = url.startswith(f"https://github.com/{UPDATE_REPO}/") or url == DOI_URL
        if not own:
            raise HTTPException(status_code=422, detail="SOLO only opens its own GitHub pages")
        import webbrowser

        return {"opened": bool(webbrowser.open(url))}

    @app.get("/api/downloads")
    def downloads() -> dict[str, Any]:
        if demo:
            raise HTTPException(status_code=409, detail="the example has no download counts")
        try:
            return updates.downloads()
        except RuntimeError as exc:  # already a plain sentence
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"couldn't reach GitHub: {exc}") from exc

    @app.get("/api/update")
    def update_status() -> dict[str, Any]:
        return updates.status()

    @app.post("/api/update/check")
    def update_check() -> dict[str, Any]:
        # Someone pressed "Check now": an earlier "Later" no longer hides the answer.
        updates.defer(0)
        return updates.check()

    @app.post("/api/update/apply")
    def update_apply() -> dict[str, Any]:
        if demo:
            raise HTTPException(status_code=409, detail="the example can't update itself")
        try:
            return updates.apply()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/update/later")
    def update_later() -> dict[str, Any]:
        updates.defer()
        return updates.status()

    @app.post("/api/update/seen")
    def update_seen() -> dict[str, Any]:
        updates.mark_seen()
        return updates.status()

    @app.get("/api/device")
    def device() -> dict[str, Any]:
        return device_report(ctx.real.data_root, disk_floor_gb=disk_floor)

    @app.get("/api/jobs")
    def jobs() -> dict[str, Any]:
        out = runner.list()
        live: set[int] = set()
        for j in out:
            if j.get("status") == "queued" and j.get("id") in runner.drive_waiting:
                j["plain_status"] = DRIVE_WAIT_NOTE
            if j.get("status") in ("running", "stopping", "pausing"):
                tail = runner.log_tail(int(j["id"]), 32_000)
                j["plain_status"] = job_status(tail)
                if j.get("status") == "running":
                    live.add(int(j["id"]))
                    j["time_left"] = progress_clock.minutes_left(int(j["id"]), tail)
        progress_clock.forget(live)
        return {"jobs": out, "max_parallel": _max_parallel(), "demo": demo}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: int) -> dict[str, Any]:
        try:
            return {**runner.get(job_id), "output": runner.log_tail(job_id)}
        except KeyError as exc:
            raise _missing("job") from exc

    def _no_demo() -> None:
        if demo:
            raise HTTPException(
                status_code=409, detail="the demo can't start searches; open your own data folder"
            )

    @app.post("/api/jobs", status_code=201)
    def job_add(body: JobIn) -> dict[str, Any]:
        _no_demo()
        try:
            return runner.add(body.kind, body.params, after=body.after)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/jobs/pipeline", status_code=201)
    def job_pipeline(body: PipelineIn) -> list[dict[str, Any]]:
        _no_demo()
        p = body.model_dump()
        if p.get("workers") is None and load_settings(app_dir).get("gentle"):
            p["workers"] = GENTLE_WORKERS
        try:
            if (ctx.real.data_root / "runs" / body.run_id).exists():
                raise ValueError(f"there is already a run called {body.run_id}")
            if body.model is not None:
                ready = [
                    c["id"] for c in models_status(ctx.real.data_root)["choices"] if c["ready"]
                ]
                if body.model not in ready:
                    raise ValueError("that planet model is not on this computer")
            out: list[dict[str, Any]] = []
            after = None
            if body.download:
                out.append(runner.add("fetch", p))
                after = out[-1]["id"]
            out.append(runner.add("search", p, after=after))
            out.append(runner.add("vet", p, after=out[-1]["id"]))
            out.append(runner.add("report", p, after=out[-1]["id"]))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return out

    @app.post("/api/jobs/{job_id}/stop")
    def job_stop(job_id: int) -> dict[str, Any]:
        try:
            return runner.stop(job_id)
        except KeyError as exc:
            raise _missing("job") from exc

    @app.post("/api/tour/example")
    def tour_example(body: dict[str, bool]) -> dict[str, Any]:
        """A made-up run for a brand-new user's first tour, removed when the tour ends.

        Only when the tour has never been finished and there are no runs of one's own, so
        anyone who already uses SOLO never sees it. It lives in a temporary folder, never in
        the data folder.
        """
        if body.get("on"):
            settings = load_settings(app_dir)
            if not demo and not settings.get("tutorial_done") and not ctx.real.list_runs():
                ctx.start_example()
        else:
            ctx.end_example()
        return {"active": ctx.example is not None}

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return ctx.store.list_runs()

    # ----- SOLO AI: briefs, suggested review, questions ---------------------------------

    def _dip_context(
        run_id: str, event_id: str
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        try:
            cand = ctx.store.candidate(run_id, event_id)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise _missing("dip") from exc
        row = ml_row(ctx.store, run_id, event_id)
        return cand, row, dip_brief(cand, row)

    @app.get("/api/runs/{run_id}/candidates/{event_id}/brief")
    def dip_brief_api(run_id: str, event_id: str) -> dict[str, Any]:
        _, row, brief = _dip_context(run_id, event_id)
        return {**brief, "ml": row}

    @app.get("/api/runs/{run_id}/brief")
    def run_brief_api(run_id: str) -> dict[str, Any]:
        try:
            summary = ctx.store.run_summary(run_id)
            ml = ml_for_run(ctx.store, run_id)
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("run") from exc
        return {"brief": run_brief(summary, ml)}

    @app.get("/api/ai")
    def ai_status() -> dict[str, Any]:
        return ask.status()

    @app.post("/api/ai/download")
    def ai_download() -> dict[str, Any]:
        _no_demo()
        if not ask.status()["supported"]:
            raise HTTPException(status_code=409, detail=ask.status()["why_not"])
        return ask.start_download()

    @app.post("/api/ai/remove")
    def ai_remove() -> dict[str, Any]:
        _no_demo()
        ask.remove()
        return ask.status()

    @app.post("/api/ask")
    def ask_post(body: AskIn) -> dict[str, Any]:
        context = ""
        if body.run_id and body.event_id:
            cand, row, brief = _dip_context(body.run_id, body.event_id)
            context = facts_text(cand, row, brief)
        elif body.run_id:
            try:
                summary = ctx.store.run_summary(body.run_id)
                ml = ml_for_run(ctx.store, body.run_id)
            except (ValueError, FileNotFoundError) as exc:
                raise _missing("run") from exc
            context = f"Run {body.run_id}. " + " ".join(run_brief(summary, ml))
            for r in (ml.get("new") or [])[:10]:
                context += (
                    f"\nNew kept dip TIC {r.get('tic_id')}: model scores {r.get('m1_score')}/{r.get('m2_score')}, "
                    f"{r.get('duration_h')} h, {r.get('depth_ppm')} ppm, checks: {r.get('p2_verdict')}."
                )
        try:
            return {"id": ask.ask(body.question, context)}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/ask/{qid}")
    def ask_get(qid: int) -> dict[str, Any]:
        try:
            return ask.answer(qid)
        except KeyError as exc:
            raise _missing("question") from exc

    @app.get("/api/runs/{run_id}/ml")
    def run_ml(run_id: str) -> dict[str, Any]:
        try:
            out = ml_for_run(ctx.store, run_id)
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("run") from exc
        out["models"] = models_status(ctx.store.data_root)
        return out

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return models_status(ctx.store.data_root)

    @app.get("/api/injections")
    def injections() -> list[dict[str, Any]]:
        return list_injections(ctx.store.data_root)

    @app.get("/api/injections/{name}")
    def injection(name: str) -> dict[str, Any]:
        try:
            return injection_detail(ctx.store.data_root, name)
        except FileNotFoundError as exc:
            raise _missing("fake-planet test") from exc

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict[str, Any]:
        try:
            return ctx.store.run_summary(run_id)
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("run") from exc

    @app.get("/api/runs/{run_id}/candidates")
    def candidates(run_id: str, verdict: str | None = None) -> Response:
        """Every dip in a run. Big runs have tens of thousands, so the finished JSON is
        kept and sent as is; ``verdict`` sends only the dips with that result."""
        try:
            return Response(
                ctx.store.candidates_json(run_id, verdict), media_type="application/json"
            )
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("run") from exc

    @app.get("/api/runs/{run_id}/candidates_version")
    def candidates_version(run_id: str) -> dict[str, str]:
        """A short stamp that changes whenever the run's dip list would change, so the
        page can keep the list it already has instead of fetching it again."""
        try:
            return {"version": ctx.store.candidates_version(run_id)}
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("run") from exc

    @app.get("/api/runs/{run_id}/candidates/{event_id}")
    def candidate(run_id: str, event_id: str) -> dict[str, Any]:
        try:
            return ctx.store.candidate(run_id, event_id)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise _missing("candidate") from exc

    @app.get("/api/runs/{run_id}/lightcurve")
    def lightcurve(
        run_id: str,
        tic: int = Query(..., ge=1),
        sector: int = Query(..., ge=1, le=999),
        max_points: int = Query(MAX_POINTS, ge=100, le=200_000),
    ) -> dict[str, Any]:
        try:
            return ctx.store.lightcurve(run_id, tic, sector, max_points=max_points)
        except (ValueError, FileNotFoundError) as exc:
            raise _missing("light curve") from exc

    @app.get("/api/runs/{run_id}/cutout/{event_id}")
    def cutout(run_id: str, event_id: str) -> dict[str, Any]:
        try:
            return ctx.store.cutout(run_id, event_id)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise _missing("light curve") from exc

    # ----- research log: append only ------------------------------------------------

    @app.get("/api/log")
    def log_entries() -> list[dict[str, Any]]:
        entries = ResearchLog(ctx.log_path).entries()
        return [clean(e.model_dump(mode="json")) for e in entries]

    @app.post("/api/log", status_code=201)
    def log_add(entry: LogEntryIn) -> dict[str, Any]:
        if entry.kind not in LOG_KINDS:
            raise HTTPException(status_code=422, detail=f"kind must be one of {LOG_KINDS}")
        if entry.run_id is not None:
            try:
                ctx.store.run_dir(entry.run_id)
            except (ValueError, FileNotFoundError) as exc:
                raise _missing("run") from exc
        payload: dict[str, Any] = {}
        if entry.event_id is not None:
            payload["event_id"] = entry.event_id
        message = entry.message.strip()
        if entry.kind == "rating":
            if entry.rating is None or entry.event_id is None or entry.run_id is None:
                raise HTTPException(
                    status_code=422, detail="a rating needs rating, event_id and run_id"
                )
            payload["rating"] = entry.rating
            words = f"Rated {entry.event_id} {entry.rating}/5 ({RATING_WORDS[entry.rating]})"
            message = f"{words}. {message}" if message else words + "."
        elif not message:
            raise HTTPException(status_code=422, detail="the entry is empty")
        added = ResearchLog(ctx.log_path).append(
            entry.kind, message, actor="user", run_id=entry.run_id, payload=payload
        )
        return clean(added.model_dump(mode="json"))

    @app.get("/api/runs/{run_id}/ratings")
    def ratings(run_id: str) -> dict[str, Any]:
        """Latest rating per dip in this run; older ratings stay in the log."""
        out: dict[str, Any] = {}
        for e in ResearchLog(ctx.log_path).entries():
            if e.kind == "rating" and e.run_id == run_id and "event_id" in e.payload:
                out[str(e.payload["event_id"])] = {
                    "rating": e.payload.get("rating"),
                    "ts": e.ts.isoformat(),
                }
        return out

    @app.get("/api/log/export.md", response_class=PlainTextResponse)
    def log_markdown() -> PlainTextResponse:
        record = run_record_text(run_record(None), comment="> ")
        text = ResearchLog(ctx.log_path).to_markdown().replace("\n", "\n\n" + record + "\n", 1)
        stamp = datetime.now(UTC).strftime("%Y-%m-%d")
        return PlainTextResponse(
            text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="solo_research_log_{stamp}.md"'},
        )

    # ----- the web page ---------------------------------------------------------------

    dist = web_dir or web_dist_dir()
    if (dist / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def page(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise _missing("page")
            candidate = (dist / path).resolve()
            if path and candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate)
            # Never keep an old copy of the page: after an update it must load the new one.
            return FileResponse(
                dist / "index.html", headers={"Cache-Control": "no-cache, no-store"}
            )
    else:

        @app.get("/", include_in_schema=False, response_class=PlainTextResponse)
        def no_page() -> str:
            return (
                "SOLO app server is running, but the web page has not been built.\n"
                "Build it with:  cd web && npm install && npm run build\n"
                "The data API is at /api/docs\n"
            )

    return app
