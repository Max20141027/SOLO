from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from solo import __version__
from solo.config import SoloConfig, load_config

if TYPE_CHECKING:
    import pandas as pd

    from solo.data.guard import DriveStatus
    from solo.io.rundir import RunDir
    from solo.jobs import JobSummary
    from solo.models import EventRecord
    from solo.notify import Notification

__all__ = ["app", "parse_sectors"]

app = typer.Typer(
    no_args_is_help=True,
    help="SOLO: Single-transit Orbit Locator for Overlooked planets (TESS single-event search).",
)
config_app = typer.Typer(no_args_is_help=True, help="Inspect the configuration.")
log_app = typer.Typer(no_args_is_help=True, help="Append to or export the research log.")
app.add_typer(config_app, name="config")
app.add_typer(log_app, name="log")

console = Console()
err_console = Console(stderr=True)

_ACTORS = ("system", "user")

EXIT_ERROR = 1
EXIT_PARTIAL = 2
EXIT_DRIVE = 3
EXIT_INTERRUPT = 130
GB = 1.0e9
MB = 1.0e6
ASSUMED_RATE_MB_S = 1.5
SIZE_SAMPLE_MIN = 20
PLAN_MIN_BYTES = 100_000_000
FOLLOW_POLL_S = 1.0

ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config",
        "-c",
        help="YAML configuration (default: configs/default.yaml).",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
]
DataDirOption = Annotated[
    Path | None,
    typer.Option("--data-dir", help="Data root (overrides SOLO_DATA_DIR).", file_okay=False),
]
LogLevelOption = Annotated[str, typer.Option("--log-level", help="Logging level.")]
RunIdOption = Annotated[
    str, typer.Option("--run-id", help="Run identifier (a folder under <data root>/runs).")
]
LogPathOption = Annotated[
    Path | None,
    typer.Option(
        "--path",
        help="Research-log JSONL file (default: the repository's docs/research_log/entries.jsonl).",
        dir_okay=False,
    ),
]


def parse_sectors(text: str | None) -> list[int] | None:
    if text is None or text.strip().lower() in {"", "all"}:
        return None
    sectors: set[int] = set()
    for token in text.split(","):
        tok = token.strip()
        if not tok:
            continue
        value: int | None = None
        if tok.isdigit():
            try:
                value = int(tok)
            except ValueError:
                value = None
        if value is None or value <= 0:
            raise typer.BadParameter(
                f"{tok!r} is not a positive integer sector number", param_hint="--sectors"
            )
        sectors.add(value)
    if not sectors:
        raise typer.BadParameter("no sector numbers given", param_hint="--sectors")
    return sorted(sectors)


def _events_table(events: list[EventRecord], cfg: SoloConfig) -> Table:
    table = Table(
        title=f"Events (snr_emp threshold {cfg.search.snr_threshold:g}, "
        f"+{cfg.search.partial_penalty:g} for partial coverage)"
    )
    for name in (
        "sector",
        "rank",
        "t0 [BTJD]",
        "duration_h",
        "depth_ppm",
        "snr_white",
        "snr_emp",
        "coverage",
        "partial",
        "family",
        "above_threshold",
    ):
        table.add_column(name, justify="right")
    for ev in sorted(events, key=lambda e: (e.sector, e.rank_in_star)):
        above = "[green]yes[/green]" if ev.above_threshold else "[dim]no[/dim]"
        table.add_row(
            str(ev.sector),
            str(ev.rank_in_star),
            f"{ev.t0:.4f}",
            f"{ev.duration_h:.2f}",
            f"{ev.depth_ppm:.0f}",
            f"{ev.snr_white:.1f}",
            f"{ev.snr_emp:.1f}",
            f"{ev.coverage_frac:.2f}",
            "yes" if ev.partial else "no",
            ev.template_family,
            above,
        )
    return table


def _command_string(
    tic: int, sectors: str | None, config: Path | None, figure: bool, data_dir: Path | None
) -> str:
    parts = ["solo", "search", "--tic", str(tic)]
    if sectors:
        parts += ["--sectors", sectors]
    if config is not None:
        parts += ["--config", str(config)]
    if not figure:
        parts.append("--no-figure")
    if data_dir is not None:
        parts += ["--data-dir", str(data_dir)]
    return " ".join(parts)


@app.command()
def version() -> None:
    """Print the SOLO version."""
    typer.echo(__version__)


@config_app.command("show")
def config_show(config: ConfigOption = None) -> None:
    """Print every setting SOLO is using."""
    cfg = load_config(config)
    typer.echo(cfg.to_yaml(), nl=False)


@log_app.command("add")
def log_add(
    message: Annotated[str, typer.Argument(help="Entry text.")],
    kind: Annotated[
        str,
        typer.Option("--kind", "-k", help="Entry kind: note, decision, deviation, result, ..."),
    ] = "note",
    actor: Annotated[str, typer.Option(help="Who is writing: system or user.")] = "user",
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Run this entry refers to.")
    ] = None,
    path: LogPathOption = None,
) -> None:
    """Add a dated entry to the research log."""
    if actor not in _ACTORS:
        raise typer.BadParameter(f"actor must be one of {_ACTORS}", param_hint="--actor")
    from solo.logging import ResearchLog, default_research_log_path

    research_log = ResearchLog(path)
    entry = research_log.append(kind, message, actor=actor, run_id=run_id)
    target = path if path is not None else default_research_log_path()
    typer.echo(f"appended {entry.kind!r} entry at {entry.ts.isoformat()} to {target}")


@log_app.command("export")
def log_export(
    output: Annotated[
        Path | None, typer.Argument(help="Output file; printed to stdout when omitted.")
    ] = None,
    md: Annotated[bool, typer.Option("--md", help="Markdown, one section per day.")] = False,
    path: LogPathOption = None,
) -> None:
    """Print or save the research log (JSON lines, or Markdown with --md)."""
    from solo.logging import ResearchLog

    research_log = ResearchLog(path)
    if md:
        text = research_log.to_markdown()
    else:
        text = "".join(entry.model_dump_json() + "\n" for entry in research_log.entries())
    if output is None:
        typer.echo(text, nl=not text.endswith("\n"))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(f"wrote {output}")


@app.command()
def search(
    tic: Annotated[int, typer.Option("--tic", help="TIC identifier of the star.")],
    sectors: Annotated[
        str | None,
        typer.Option(
            "--sectors",
            help="Comma-separated sector list (e.g. 1,4) or 'all' (default: every SPOC sector "
            "at the configured cadence).",
        ),
    ] = None,
    config: ConfigOption = None,
    figure: Annotated[
        bool, typer.Option("--figure/--no-figure", help="Write the diagnostic figure per sector.")
    ] = True,
    data_dir: Annotated[
        Path | None,
        typer.Option(
            "--data-dir",
            help="Data root for caches and runs (overrides SOLO_DATA_DIR and the config).",
            file_okay=False,
        ),
    ] = None,
    log_level: Annotated[str, typer.Option("--log-level", help="Logging level.")] = "INFO",
    research_log: Annotated[
        Path | None,
        typer.Option(
            "--research-log",
            help="Research-log JSONL to append the run entry to (default: research_log/"
            "entries.jsonl in the data folder, the log the app shows).",
            dir_okay=False,
        ),
    ] = None,
) -> None:
    """Search one star for single dips (search only; the checks need a sector run)."""
    sector_list = parse_sectors(sectors)
    try:
        _search(
            tic=tic,
            sectors=sector_list,
            sectors_text=sectors,
            config=config,
            figure=figure,
            data_dir=data_dir,
            log_level=log_level,
            research_log_path=research_log,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        err_console.print(f"[bold red]error:[/bold red] {escape(f'{type(exc).__name__}: {exc}')}")
        raise typer.Exit(code=1) from exc


def _search(
    *,
    tic: int,
    sectors: list[int] | None,
    sectors_text: str | None,
    config: Path | None,
    figure: bool,
    data_dir: Path | None,
    log_level: str,
    research_log_path: Path | None,
) -> None:
    from solo.data.cache import Manifest
    from solo.io.records import write_events
    from solo.io.rundir import RunDir
    from solo.logging import ResearchLog, configure_logging, get_logger
    from solo.models.run import StageTiming
    from solo.pipeline import run_single_star
    from solo.provenance import make_run_record, new_run_id, write_provenance

    configure_logging(level=log_level)
    log = get_logger(__name__)

    cfg = load_config(config)
    if data_dir is not None:
        cfg.data.data_dir = Path(data_dir).expanduser().resolve()
    root = cfg.data.root
    from solo.ignore import load_ignore_list

    if tic in load_ignore_list(root):
        err_console.print(
            f"TIC {tic} is on this computer's skip list (ignore_list.local); not searched."
        )
        raise typer.Exit(code=0)
    for sub in ("cache", "runs"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    run_id = new_run_id()
    run_dir = RunDir.create(root, run_id)
    command = _command_string(tic, sectors_text, config, figure, data_dir)
    run = make_run_record(cfg, command, run_id=run_id)
    write_provenance(run, run_dir)
    console.print(f"run [bold]{run_id}[/bold]  ->  {run_dir.root}")
    console.print(f"config hash {run.config_hash[:12]}  data root {root}")
    log.info("run created", run_id=run_id, tic_id=tic, sectors=sectors, command=command)

    t_start = time.perf_counter()
    timing = StageTiming(stage="search", started_at=datetime.now(UTC), status="running")
    run.stages.append(timing)
    manifest = Manifest(root)
    try:
        results = run_single_star(
            tic, sectors, cfg, run_dir, manifest, run_id=run_id, make_figure=figure
        )
        events = [ev for res in results for ev in res.events]
        write_events(events, run_dir.events_path, run_id=run_id)
        source_paths = [res.source_path for res in results if res.source_path is not None]
        subset = manifest.subset(source_paths)
        subset.to_parquet(run_dir.manifest_subset_path, index=False)
    except Exception:
        timing.finished_at = datetime.now(UTC)
        timing.status = "failed"
        run.status = "failed"
        write_provenance(run, run_dir)
        raise
    finally:
        manifest.close()

    timing.finished_at = datetime.now(UTC)
    timing.n_items = len(results)
    timing.status = "done"
    run.status = "done"
    run.data_manifest_path = str(run_dir.manifest_subset_path)
    write_provenance(run, run_dir)
    elapsed_s = time.perf_counter() - t_start

    n_above = sum(1 for ev in events if ev.above_threshold)
    sectors_done = [res.sector for res in results]
    if events:
        console.print(_events_table(events, cfg))
    else:
        console.print("[yellow]no events found[/yellow]")
    console.print(
        f"{len(events)} event(s), {n_above} above threshold, "
        f"sectors {sectors_done}, {elapsed_s:.1f} s"
    )
    console.print(f"events: {run_dir.events_path}")
    for res in results:
        if res.figure_path is not None:
            console.print(f"figure: {res.figure_path}")

    # Without --research-log the entry goes to the data folder's log, the one the app shows.
    ResearchLog(research_log_path or root / "research_log" / "entries.jsonl").append(
        "run",
        f"solo search TIC {tic} sectors {sectors_done}: {len(events)} event(s), "
        f"{n_above} above threshold (run {run_id})",
        actor="system",
        run_id=run_id,
        payload={
            "command": command,
            "tic_id": tic,
            "sectors": sectors_done,
            "n_events": len(events),
            "n_above_threshold": n_above,
            "run_dir": str(run_dir.root),
            "config_hash": run.config_hash,
            "elapsed_s": round(elapsed_s, 2),
            "figures": [str(res.figure_path) for res in results if res.figure_path is not None],
        },
    )
    log.info("run done", run_id=run_id, n_events=len(events), elapsed_s=round(elapsed_s, 2))


def _setup(config: Path | None, data_dir: Path | None, log_level: str) -> SoloConfig:
    from solo.logging import configure_logging

    configure_logging(level=log_level)
    cfg = load_config(config)
    if data_dir is not None:
        cfg.data.data_dir = Path(data_dir).expanduser().resolve()
    return cfg


def _warn(event: str, **fields: Any) -> None:
    from solo.logging import get_logger

    get_logger(__name__).warning(event, **fields)


def _print_error(exc: BaseException) -> None:
    err_console.print(
        f"[bold red]error:[/bold red] {escape(f'{type(exc).__name__}: {exc}')}", soft_wrap=True
    )


def _print_stop(error: BaseException | str) -> None:
    err_console.print(f"[bold red]{escape(str(error))}[/bold red]", soft_wrap=True)


def _exit_for(
    cfg: SoloConfig | None, exc: BaseException, *, action: str = "", hint: str = ""
) -> typer.Exit:
    from solo.data.guard import DownloadBlocked, DriveNotConnected, as_drive_error

    if isinstance(exc, DriveNotConnected | DownloadBlocked):
        _print_stop(exc)
        return typer.Exit(code=EXIT_DRIVE)
    if cfg is not None:
        converted = as_drive_error(cfg, exc, action=action, resume_hint=hint)
        if converted is not None:
            _print_stop(converted)
            return typer.Exit(code=EXIT_DRIVE)
    _print_error(exc)
    return typer.Exit(code=EXIT_ERROR)


def _need_drive(cfg: SoloConfig, action: str, hint: str = "") -> None:
    from solo.data.guard import DriveNotConnected, require_drive

    try:
        require_drive(cfg, action=action, resume_hint=hint)
    except DriveNotConnected as exc:
        _print_stop(exc)
        raise typer.Exit(code=EXIT_DRIVE) from None


def _open_run(cfg: SoloConfig, run_id: str, hint: str = "") -> RunDir:
    from solo.io.rundir import RunDir

    _need_drive(cfg, f"open run {run_id}", hint)
    try:
        return RunDir.open(cfg.data.root, run_id)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--run-id") from exc
    except FileNotFoundError as exc:
        _print_error(exc)
        raise typer.Exit(code=EXIT_ERROR) from exc


def _need_sector_run(run_dir: RunDir, run_id: str, what: str) -> None:
    """Stop with a plain message when a run came from `solo search` (one star, search only).

    The checks and the job status read files that only a sector search writes.
    """
    made_by_search = run_dir.events_path.is_file() and not (
        run_dir.sector_path.is_file() or run_dir.tier0_path.is_file() or run_dir.jobs_path.is_file()
    )
    if not made_by_search:
        return
    _print_stop(
        f"Run {run_id} was made by `solo search`, which looks at one star and only searches. "
        f"{what} needs a sector run. For a small one, try: "
        "uv run solo fetch --sector 1 --limit 200, then "
        "uv run solo sector --sector 1 --limit 200 --run-id first_try"
    )
    raise typer.Exit(code=EXIT_ERROR)


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _gb(nbytes: float) -> str:
    return f"{nbytes / GB:.1f} GB" if nbytes >= 0.1 * GB else f"{nbytes / MB:.0f} MB"


def _duration(seconds: float) -> str:
    if seconds >= 3600.0:
        hours, rest = divmod(seconds, 3600.0)
        return f"{int(hours)} h {int(rest // 60)} min"
    if seconds >= 60.0:
        minutes, rest = divmod(seconds, 60.0)
        return f"{int(minutes)} min {int(rest)} s"
    return f"{int(seconds)} s"


def _fetch_command(
    sector: int,
    tmag_max: float | None,
    limit: int | None,
    workers: int | None,
    *,
    yes: bool,
) -> str:
    parts = ["uv run solo fetch", f"--sector {sector}"]
    if tmag_max is not None:
        parts.append(f"--tmag-max {tmag_max:g}")
    if limit is not None:
        parts.append(f"--limit {limit}")
    if workers is not None:
        parts.append(f"--workers {workers}")
    if yes:
        parts.append("--yes")
    return " ".join(parts)


@dataclass
class FetchPlan:
    sector: int
    n_selected: int = 0
    n_present: int = 0
    n_missing: int = 0
    unknown_tmag_dropped: int = 0
    bytes_per_file: int = 0
    size_source: str = ""
    estimated_bytes: int = 0
    directory: Path = field(default_factory=Path)
    status: DriveStatus | None = None
    eta_s: float = 0.0
    blocked: str | None = None
    notes: list[str] = field(default_factory=list)
    files: pd.DataFrame | None = None


def _present_files(directory: Path) -> tuple[set[str], int, int]:
    names: set[str] = set()
    total = 0
    count = 0
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith("_lc.fits"):
                    continue
                names.add(entry.name)
                try:
                    total += entry.stat().st_size
                    count += 1
                except OSError:
                    continue
    except OSError:
        pass
    return names, total, count


def _fetch_plan(
    cfg: SoloConfig,
    sector: int,
    *,
    tmag_max: float | None = None,
    limit: int | None = None,
    tics: Sequence[int] | None = None,
    refresh: bool = False,
    yes: bool = False,
) -> FetchPlan:
    from solo.data.bulk import LIGHTCURVE_BYTES, sector_file_list
    from solo.data.guard import drive_status

    status = drive_status(cfg)
    directory = cfg.data.root / "cache" / "bulk" / f"s{sector:04d}"
    plan = FetchPlan(sector=sector, directory=directory, status=status)
    if not status.connected:
        plan.blocked = "drive"
        plan.notes.append(status.reason)
        return plan
    listed = sector_file_list(sector, cfg, refresh=refresh)
    plan.files = listed
    files = listed
    if tics is not None:
        files = files[files["tic_id"].isin([int(t) for t in tics])]
    if tmag_max is not None:
        plan.unknown_tmag_dropped = int(files["tmag"].isna().sum())
        files = files[files["tmag"] <= tmag_max]
    if limit is not None:
        files = files.head(limit)
    present, present_bytes, present_count = _present_files(directory)
    names = [str(name) for name in files["file_name"]]
    plan.n_selected = len(names)
    plan.n_present = sum(1 for name in names if name in present)
    plan.n_missing = plan.n_selected - plan.n_present
    if present_count >= SIZE_SAMPLE_MIN:
        plan.bytes_per_file = int(present_bytes / present_count)
        plan.size_source = f"mean of {present_count:,} files already on disk"
    else:
        plan.bytes_per_file = LIGHTCURVE_BYTES
        plan.size_source = "typical size"
    plan.estimated_bytes = plan.n_missing * plan.bytes_per_file
    plan.eta_s = plan.estimated_bytes / (ASSUMED_RATE_MB_S * MB)
    floor = float(cfg.data.disk_floor_gb) * GB
    free = None if status.free_gb is None else status.free_gb * GB
    if floor > 0.0 and plan.estimated_bytes > 0:
        if free is None:
            plan.blocked = "disk_floor"
            plan.notes.append("the free space on the data drive cannot be determined")
        elif free - plan.estimated_bytes < floor:
            plan.blocked = "disk_floor"
            plan.notes.append(
                f"only {max(free - plan.estimated_bytes, 0.0) / GB:.1f} GB would remain free; "
                f"the floor is {floor / GB:.0f} GB (data.disk_floor_gb)"
            )
    ceiling = float(cfg.data.max_auto_download_gb) * GB
    if not yes and plan.estimated_bytes > ceiling and plan.blocked is None:
        plan.blocked = "ceiling"
        plan.notes.append(
            f"the estimate exceeds the automatic limit of {ceiling / GB:.1f} GB "
            "(data.max_auto_download_gb); rerun with --yes to confirm"
        )
    return plan


def _plan_line(plan: FetchPlan) -> str:
    label = ""
    if plan.status is not None:
        found = plan.status.expected_label or plan.status.found_label
        label = f" (drive {found})" if found else ""
    return (
        f"Sector {plan.sector}: {plan.n_missing:,} of {plan.n_selected:,} files to fetch, "
        f"about {_gb(plan.estimated_bytes)}, to {plan.directory}{label}, "
        f"about {_duration(plan.eta_s)} at an assumed {ASSUMED_RATE_MB_S:g} MB/s"
    )


def _print_plan(plan: FetchPlan, cfg: SoloConfig, *, dry_run: bool) -> None:
    title = "dry run, nothing is downloaded" if dry_run else "plan"
    console.print(f"[bold]sector {plan.sector} fetch ({title})[/bold]")
    status = plan.status
    if status is not None:
        if status.connected:
            free = "unknown" if status.free_gb is None else f"{status.free_gb:,.1f} GB"
            found = f"'{status.found_label}'" if status.found_label else "no label"
            console.print(f"drive: connected, {found}, {free} free")
        else:
            console.print(f"[bold red]drive: NOT CONNECTED[/bold red] ({escape(status.reason)})")
        expected = status.expected_label or "none set"
        console.print(f"expected drive label: {expected}")
    console.print(f"destination: {plan.directory}")
    if status is not None and not status.connected:
        for note in plan.notes:
            console.print(f"[red]{escape(note)}[/red]", soft_wrap=True)
        return
    selection = f"{plan.n_selected:,} files selected"
    if plan.unknown_tmag_dropped:
        selection += f" ({plan.unknown_tmag_dropped:,} left out for an unknown Tmag)"
    console.print(selection)
    console.print(f"already on disk: {plan.n_present:,}; to download: {plan.n_missing:,}")
    console.print(
        f"estimated size: {_gb(plan.estimated_bytes)} "
        f"({_gb(plan.bytes_per_file)} per file, {plan.size_source})"
    )
    console.print(
        f"estimated time: {_duration(plan.eta_s)} at an assumed {ASSUMED_RATE_MB_S:g} MB/s"
    )
    console.print(
        f"safeguards: disk floor {cfg.data.disk_floor_gb:g} GB, automatic limit "
        f"{cfg.data.max_auto_download_gb:g} GB per command (lifted by --yes)"
    )
    for note in plan.notes:
        console.print(f"[yellow]{escape(note)}[/yellow]", soft_wrap=True)
    verdict = "would run" if plan.blocked is None else f"would be blocked ({plan.blocked})"
    console.print(f"result: {verdict}")


@app.command()
def fetch(
    sector: Annotated[int, typer.Option("--sector", help="TESS sector number.")],
    tmag_max: Annotated[
        float | None, typer.Option("--tmag-max", help="Only targets at or brighter than this Tmag.")
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Download at most this many files, brightest first."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", help="Concurrent connections, capped by the configured maximum."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh", help="Fetch the sector script and target list again instead of the cache."
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print the files, size, destination, drive status, free space and estimated "
            "time, download nothing (the sector file list is fetched when it is not cached).",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Confirm a download above data.max_auto_download_gb (the drive and disk-floor "
            "checks always apply).",
        ),
    ] = False,
    config: ConfigOption = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Data root (overrides SOLO_DATA_DIR).", file_okay=False),
    ] = None,
    log_level: Annotated[str, typer.Option("--log-level", help="Logging level.")] = "INFO",
) -> None:
    """Download a sector's light curves (shows the size first; --dry-run only shows it)."""
    from solo.data.bulk import download_sector
    from solo.data.cache import Manifest
    from solo.data.guard import DownloadSession

    cfg = _setup(config, data_dir, log_level)
    command = _fetch_command(sector, tmag_max, limit, workers, yes=False)
    confirmed = _fetch_command(sector, tmag_max, limit, workers, yes=True)
    rerun = confirmed if yes else command
    purpose = f"Sector {sector} light curves"
    if dry_run:
        try:
            plan = _fetch_plan(
                cfg, sector, tmag_max=tmag_max, limit=limit, refresh=refresh, yes=yes
            )
        except KeyboardInterrupt:
            raise typer.Exit(code=EXIT_INTERRUPT) from None
        except Exception as exc:
            raise _exit_for(cfg, exc, action=f"plan {purpose}", hint=command) from exc
        _print_plan(plan, cfg, dry_run=True)
        raise typer.Exit(code=EXIT_DRIVE if plan.blocked is not None else 0)
    _need_drive(cfg, f"download {purpose}", rerun)
    listed = None
    plan_shown = False
    if _tables_cached(cfg, sector) and not refresh:
        try:
            plan = _fetch_plan(cfg, sector, tmag_max=tmag_max, limit=limit, yes=yes)
        except Exception as exc:
            _warn("cli.fetch_plan_unavailable", error=f"{type(exc).__name__}: {exc}")
        else:
            console.print(_plan_line(plan), soft_wrap=True)
            listed = plan.files
            plan_shown = True
    from solo.power import keep_awake

    guard = DownloadSession(cfg, purpose, explicit=yes, resume_hint=confirmed)
    try:
        with keep_awake(f"downloading {purpose}"), guard, Manifest(cfg.data.root) as manifest:
            summary = download_sector(
                sector,
                cfg,
                manifest,
                files=listed,
                limit=limit,
                tmag_max=tmag_max,
                workers=workers,
                refresh=refresh,
                guard=guard,
                resume_hint=rerun,
            )
    except KeyboardInterrupt:
        err_console.print("[yellow]interrupted; rerun the same command to resume[/yellow]")
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"download {purpose}", hint=rerun) from exc
    console.print(
        f"sector {sector}: {summary.downloaded} downloaded, {summary.skipped} already present, "
        f"{summary.failed} failed, {summary.bytes_downloaded / 1e6:.0f} MB in "
        f"{summary.elapsed_s:.0f} s"
    )
    if summary.unknown_tmag_dropped:
        err_console.print(
            f"[yellow]warning: {summary.unknown_tmag_dropped} files were left out because "
            "their Tmag is unknown (they are not in the target list); rerun without "
            "--tmag-max to fetch them[/yellow]",
            soft_wrap=True,
        )
    if summary.total == 0:
        err_console.print(
            f"[bold red]error:[/bold red] no files selected for sector {sector} "
            "(check --tmag-max and --limit)",
            soft_wrap=True,
        )
        raise typer.Exit(code=1)
    if summary.aborted:
        err_console.print(f"[bold red]{escape(summary.aborted)}[/bold red]", soft_wrap=True)
    if summary.failed:
        for name, message in summary.failures[:5]:
            err_console.print(f"  {escape(name)}: {escape(message)}", soft_wrap=True)
        if summary.failures_path is not None:
            err_console.print(
                f"failure record: {escape(str(summary.failures_path))}; rerun the same "
                "command to retry the failed files",
                soft_wrap=True,
            )
    elif summary.failures_path is not None:
        err_console.print(
            f"[yellow]earlier failures from other runs are still listed in "
            f"{escape(str(summary.failures_path))}[/yellow]",
            soft_wrap=True,
        )
    if summary.drive_error is not None or summary.blocked is not None:
        if summary.blocked == "ceiling" and not yes:
            _print_blocked_plan(cfg, sector, tmag_max, limit, confirmed, show_plan=not plan_shown)
        raise typer.Exit(code=EXIT_DRIVE)
    if summary.failed or summary.aborted:
        raise typer.Exit(code=EXIT_PARTIAL)


def _tables_cached(cfg: SoloConfig, sector: int) -> bool:
    tables = cfg.data.root / "cache" / "tables"
    try:
        return (tables / f"tesscurl_s{sector:04d}_lc.sh").is_file() and (
            tables / f"mit_targets_s{sector:04d}.csv"
        ).is_file()
    except OSError:
        return False


def _print_blocked_plan(
    cfg: SoloConfig,
    sector: int,
    tmag_max: float | None,
    limit: int | None,
    confirmed: str,
    *,
    show_plan: bool,
) -> None:
    if show_plan:
        try:
            plan = _fetch_plan(cfg, sector, tmag_max=tmag_max, limit=limit, yes=False)
        except Exception as exc:
            _warn("cli.fetch_plan_unavailable", error=f"{type(exc).__name__}: {exc}")
        else:
            console.print(_plan_line(plan), soft_wrap=True)
    err_console.print(
        f"[bold red]this download is above the automatic limit; confirm it with: "
        f"{escape(confirmed)}[/bold red]",
        soft_wrap=True,
    )


@app.command("targets")
def targets(
    sector: Annotated[int, typer.Option("--sector", min=1, help="TESS sector number.")],
    tmag_max: Annotated[
        float | None, typer.Option("--tmag-max", help="Only targets at or brighter than this Tmag.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Keep the K brightest targets.")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="Write the target list here (.parquet, otherwise CSV).", dir_okay=False
        ),
    ] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Fetch the sector tables again instead of the cache.")
    ] = False,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "INFO",
) -> None:
    """List the stars TESS watched in a sector and how many are already downloaded."""
    cfg = _setup(config, data_dir, log_level)
    try:
        frame, n_listed = _target_table(cfg, sector, tmag_max, limit, refresh)
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"list the Sector {sector} targets") from exc
    n_on_disk = int(frame["on_disk"].sum())
    console.print(
        f"sector {sector}: {n_listed:,} targets listed, {len(frame):,} selected with a "
        f"light-curve file, {n_on_disk:,} on disk, {len(frame) - n_on_disk:,} not yet fetched"
    )
    if len(frame):
        console.print(f"Tmag range {frame['tmag'].min():.2f} to {frame['tmag'].max():.2f}")
    if out is not None:
        try:
            _write_table(frame, out)
        except Exception as exc:
            raise _exit_for(cfg, exc, action=f"write {out}") from exc
        console.print(f"wrote {out}")


def _target_table(
    cfg: SoloConfig, sector: int, tmag_max: float | None, limit: int | None, refresh: bool
) -> tuple[pd.DataFrame, int]:
    from solo.data.bulk import sector_file_list, sector_target_list

    files = sector_file_list(sector, cfg, refresh=refresh)
    n_listed = len(sector_target_list(sector, cfg))
    if tmag_max is not None:
        files = files[files["tmag"] <= tmag_max]
    if limit is not None:
        files = files.head(limit)
    present, _, _ = _present_files(cfg.data.root / "cache" / "bulk" / f"s{sector:04d}")
    frame = files.rename(columns={"ra_deg": "ra", "dec_deg": "dec"}).copy()
    frame["on_disk"] = [str(name) in present for name in frame["file_name"]]
    columns = ["tic_id", "tmag", "camera", "ccd", "ra", "dec", "file_name", "on_disk"]
    return frame[columns].reset_index(drop=True), n_listed


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    from solo.io.atomic import atomic_write_text, replace_with_retry, unique_tmp_path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".parquet", ".pq"}:
        tmp = unique_tmp_path(path)
        try:
            frame.to_parquet(tmp, index=False)
            replace_with_retry(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return
    atomic_write_text(path, frame.to_csv(index=False, lineterminator="\n"))


def _sector_command(
    sector: int,
    run_id: str | None,
    tmag_max: float | None,
    limit: int | None,
    tics: Sequence[int] | None,
    workers: int | None,
    *,
    resume: bool,
) -> str:
    parts = ["uv run solo sector", f"--sector {sector}"]
    if run_id:
        parts.append(f"--run-id {run_id}")
    if tmag_max is not None:
        parts.append(f"--tmag-max {tmag_max:g}")
    if limit is not None:
        parts.append(f"--limit {limit}")
    for tic_id in tics or ():
        parts.append(f"--tic {tic_id}")
    if workers is not None:
        parts.append(f"--workers {workers}")
    if resume:
        parts.append("--resume")
    return " ".join(parts)


@app.command("sector")
def sector_command(
    sector: Annotated[int, typer.Option("--sector", min=1, help="TESS sector number.")],
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Run identifier (default: a new one).")
    ] = None,
    tmag_max: Annotated[
        float | None, typer.Option("--tmag-max", help="Only targets at or brighter than this Tmag.")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Search the K brightest targets only.")
    ] = None,
    tic: Annotated[
        list[int] | None,
        typer.Option("--tic", min=1, help="Search only this TIC (repeat for several)."),
    ] = None,
    workers: Annotated[
        int | None, typer.Option("--workers", min=1, help="Worker processes (default: cores - 2).")
    ] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue the run named by --run-id.")
    ] = False,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Search every downloaded star of a sector for single dips."""
    if resume and not run_id:
        raise typer.BadParameter("--resume needs --run-id", param_hint="--resume")
    cfg = _setup(config, data_dir, log_level)
    from solo.power import keep_awake
    from solo.sector import run_sector

    hint = _sector_command(sector, run_id, tmag_max, limit, tic, workers, resume=resume)
    if not resume:
        _need_drive(cfg, f"run the Sector {sector} search", hint)
        plan = FetchPlan(sector=sector)
        if cfg.data.fetch_missing:
            try:
                plan = _fetch_plan(cfg, sector, tmag_max=tmag_max, limit=limit, tics=tic)
            except KeyboardInterrupt:
                raise typer.Exit(code=EXIT_INTERRUPT) from None
            except Exception as exc:
                raise _exit_for(
                    cfg, exc, action=f"plan the Sector {sector} run", hint=hint
                ) from exc
        if plan.estimated_bytes > PLAN_MIN_BYTES:
            console.print(_plan_line(plan), soft_wrap=True)
            ceiling = float(cfg.data.max_auto_download_gb)
            if plan.estimated_bytes > ceiling * GB:
                console.print(
                    f"[yellow]automatic downloads are limited to {ceiling:g} GB per command; "
                    f"fetch the rest with: "
                    f"{escape(_fetch_command(sector, tmag_max, limit, None, yes=True))}[/yellow]",
                    soft_wrap=True,
                )
    console.print(
        f"Starting the Sector {sector} search. A status line appears every minute. "
        "Press Ctrl+C to stop; the run can be continued later with --resume.",
        soft_wrap=True,
    )
    try:
        with keep_awake(f"Sector {sector} search") as awake:
            if awake:
                console.print(
                    "Asking Windows not to sleep while this runs. Keep the laptop plugged in "
                    "and the lid open.",
                    soft_wrap=True,
                )
            run_dir = run_sector(
                sector,
                cfg,
                run_id=run_id,
                tmag_max=tmag_max,
                limit=limit,
                tics=tic,
                workers=workers,
                resume=resume,
                announce=lambda line: console.print(line, soft_wrap=True, markup=False),
            )
    except KeyboardInterrupt:
        err_console.print(
            "[yellow]interrupted; resume with --resume and the same --run-id[/yellow]"
        )
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"run the Sector {sector} search", hint=hint) from exc
    code = _print_sector_summary(run_dir, sector)
    if code:
        raise typer.Exit(code=code)


def _print_sector_summary(run_dir: RunDir, sector: int) -> int:
    data = _read_json_file(run_dir.sector_path)
    counts = data.get("counts") or {}
    console.print(f"run [bold]{run_dir.run_id}[/bold]  ->  {run_dir.root}")
    console.print(
        f"sector {sector}: {counts.get('n_done', 0)} done, {counts.get('n_failed', 0)} failed, "
        f"{counts.get('n_pending', 0)} pending of {counts.get('n_items', 0)} stars "
        f"({counts.get('n_no_data', 0)} without usable data)"
    )
    console.print(
        f"events: {counts.get('n_events', 0)} ({counts.get('n_above', 0)} above threshold); "
        f"inverted: {counts.get('n_inverted', 0)} ({counts.get('n_inverted_above', 0)} above); "
        f"tier-0 results: {counts.get('n_tier0', 0)}"
    )
    rate = data.get("items_per_min")
    if rate is not None:
        console.print(
            f"{rate} stars/min over {data.get('wall_s')} s on {data.get('workers')} workers"
        )
    if data.get("paused"):
        message = str(data.get("pause_reason") or "the run was paused")
        _print_stop(
            f"{message} Resume with: uv run solo sector --sector {sector} "
            f"--run-id {run_dir.run_id} --resume"
        )
        return EXIT_DRIVE
    if counts.get("n_failed", 0) or counts.get("n_pending", 0):
        err_console.print(
            "[yellow]some stars failed or are still pending; rerun with --resume[/yellow]",
            soft_wrap=True,
        )
        return EXIT_PARTIAL
    root = run_dir.root.parent.parent
    console.print(
        f"Finished searching Sector {sector}. Next step, vet the events: "
        f'uv run solo vet --run-id {run_dir.run_id} --data-dir "{root}"',
        soft_wrap=True,
        markup=False,
    )
    return 0


@app.command("vet")
def vet_command(
    run_id: RunIdOption,
    max_tier: Annotated[
        int, typer.Option("--max-tier", min=0, max=3, help="Stop after this tier (0 to 3).")
    ] = 3,
    vet_all: Annotated[
        bool, typer.Option("--vet-all", help="Keep running later tiers on rejected events.")
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers", min=1, help="CPU workers for the variability and Level-2 stages."
        ),
    ] = None,
    network_workers: Annotated[
        int, typer.Option("--network-workers", min=1, help="Workers for the network stages.")
    ] = 2,
    resume: Annotated[
        bool, typer.Option("--resume", help="Continue the unfinished stages of the run.")
    ] = False,
    max_download_gb: Annotated[
        float | None,
        typer.Option(
            "--max-download-gb",
            min=0.0,
            help="Allow up to this many GB of automatic downloads in this command "
            "(default: data.max_auto_download_gb).",
        ),
    ] = None,
    restart: Annotated[
        bool,
        typer.Option(
            "--restart",
            help="Throw away earlier vetting progress of this run and start over.",
        ),
    ] = False,
    asteroids: Annotated[
        str,
        typer.Option(
            "--asteroids",
            help="Asteroid source: skybot (web service) or local (solo asteroids results).",
        ),
    ] = "skybot",
    ml: Annotated[
        bool,
        typer.Option("--ml/--no-ml", help="Score every dip with the planet models afterwards."),
    ] = True,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Planet model that scores this run (for example base); the run remembers it.",
        ),
    ] = None,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Run the vetting checks on a sector run, then score the dips with the planet models."""
    cfg = _setup(config, data_dir, log_level)
    if asteroids not in ("skybot", "local"):
        raise typer.BadParameter("choose skybot or local", param_hint="--asteroids")
    cfg.vetting.asteroid.provider = "local" if asteroids == "local" else "skybot"
    if max_download_gb is not None:
        cfg.data.max_auto_download_gb = max_download_gb
    from solo.vet import VetProgressExists, vet_resume_hint

    flags = [f"--max-tier {max_tier}"]
    if vet_all:
        flags.append("--vet-all")
    if workers is not None:
        flags.append(f"--workers {workers}")
    flags.append(f"--network-workers {network_workers}")
    if max_download_gb is not None:
        flags.append(f"--max-download-gb {max_download_gb:g}")
    if asteroids == "local":
        flags.append("--asteroids local")
    hint = vet_resume_hint(run_id, " ".join(flags), cfg.data.root)
    run_dir = _open_run(cfg, run_id, hint)
    _need_sector_run(run_dir, run_id, "The vetting")
    _remember_model(run_dir, cfg, model)
    from solo.notify import notify
    from solo.power import keep_awake
    from solo.vet import vet_run

    console.print(
        "Starting the vetting. A status line appears every minute. Whenever something changes "
        "(and at least every five minutes) a plain summary of what has been found so far follows "
        "it; signal-to-noise means how clearly a dip stands out from the noise. "
        "Press Ctrl+C to stop; continue later with --resume.",
        soft_wrap=True,
    )
    try:
        with keep_awake(f"vetting {run_id}") as awake:
            if awake:
                console.print(
                    "Asking Windows not to sleep while this runs. Keep the laptop plugged in, "
                    "the lid open and the drive connected.",
                    soft_wrap=True,
                )
            counts = vet_run(
                run_dir,
                cfg,
                max_tier=max_tier,
                vet_all=vet_all,
                workers=workers,
                network_workers=network_workers,
                resume=resume,
                announce=lambda line: console.print(escape(line), soft_wrap=True),
                command_hint=hint,
                restart=restart,
            )
    except VetProgressExists as exc:
        _print_stop(str(exc))
        raise typer.Exit(code=EXIT_ERROR) from exc
    except KeyboardInterrupt:
        err_console.print(f"[yellow]interrupted; continue with: {escape(hint)}[/yellow]")
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        notify(
            cfg,
            "vet_crashed",
            f"Vetting of {run_id} stopped unexpectedly",
            f"{type(exc).__name__}: {str(exc)[:200]}. Continue with: {hint}",
            level="action_needed",
            run_id=run_id,
        )
        raise _exit_for(cfg, exc, action=f"vet run {run_id}", hint=hint) from exc
    code = _print_vet_counts(counts, run_dir, hint)
    if code:
        if code == EXIT_PARTIAL:
            notify(
                cfg,
                "vet_incomplete",
                f"Vetting of {run_id} finished with problems",
                f"Some stars failed or stages are unfinished. Continue with: {hint}",
                level="action_needed",
                run_id=run_id,
            )
        raise typer.Exit(code=code)
    if ml:
        _ml_rank(run_dir, cfg, workers or 1)
    promising_text = ""
    try:
        from solo.findings import final_leads_sentence
        from solo.report import promising_for_run

        promising_text = f" {final_leads_sentence(promising_for_run(run_dir, cfg))}"
        if int(counts.get("max_tier", 2)) < 2:
            promising_text += (
                " The pixel check was not run, so a lead can only earn grade A from the "
                "neighbour check."
            )
    except Exception as exc:
        _warn("cli.promising_failed", error=f"{type(exc).__name__}: {exc}")
    notify(
        cfg,
        "vet_finished",
        f"Vetting of {run_id} finished",
        f"{counts['n_events']} events: {counts['n_rejected']} rejected, "
        f"{counts['n_known']} known, {counts['n_survivors']} still standing.{promising_text} "
        f'Next: uv run solo report --run-id {run_id} --data-dir "{run_dir.root.parent.parent}"',
        run_id=run_id,
    )
    console.print(
        f"Finished vetting. Next step, build the report: uv run solo report --run-id {run_id} "
        f'--data-dir "{run_dir.root.parent.parent}"',
        soft_wrap=True,
        markup=False,
    )


def _remember_model(run_dir: RunDir, cfg: SoloConfig, model: str | None) -> None:
    if model is None:
        return
    from solo.ml.rank import model_dir, remember_run_model

    try:
        name = remember_run_model(run_dir.root, model_dir(cfg), model)
    except (ValueError, OSError) as exc:
        _print_stop(f"can't use planet model {model}: {exc}")
        raise typer.Exit(code=EXIT_ERROR) from exc
    console.print(f"This run's dips are scored with the planet model {name}.", soft_wrap=True)


def _ml_rank(run_dir: RunDir, cfg: SoloConfig, workers: int) -> dict[str, Any] | None:
    from solo.ml.rank import META_FILE, model_dir, rank_run, summary_lines

    folder = model_dir(cfg)
    if not (folder / META_FILE).is_file():
        # The model files come with SOLO; this only happens when its copy of them is damaged.
        console.print(
            f"The planet model files are missing (SOLO looks in {folder}), so the dips are "
            "not scored by them. The checks' results are complete without them.",
            soft_wrap=True,
            markup=False,
        )
        return {"skipped": "no models"}
    console.print(
        "Scoring every dip with the two planet models (model 1 reads the check results, "
        "model 2 looks at the dip's shape). A dip is dropped only when a strong check "
        "ran and failed (same dip in nearby stars, already catalogued, companion star, or other "
        "stars dipping at the same time), when both models score it below their strict cutoffs, "
        "when many other stars dip at the same moment, or when MIT's independent light curve (QLP) "
        "clearly shows no dip; any problem means the dip is kept.",
        soft_wrap=True,
    )
    try:
        result = rank_run(
            run_dir.root,
            cfg,
            workers=workers,
            say=lambda line: console.print(escape(line), soft_wrap=True),
        )
    except Exception as exc:
        _warn("cli.ml_rank_failed", error=f"{type(exc).__name__}: {exc}")
        err_console.print(
            f"[yellow]planet models could not run ({escape(type(exc).__name__)}: "
            f"{escape(str(exc)[:200])}); the checks' results are unchanged[/yellow]",
            soft_wrap=True,
        )
        return None
    for line in summary_lines(result):
        console.print(escape(line), soft_wrap=True, overflow="ignore", crop=False)
    return result


@app.command("ml-rank")
def ml_rank_command(
    run_id: RunIdOption,
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="CPU workers for cutting dip windows.")
    ] = 4,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Planet model that scores this run (for example base); the run remembers it.",
        ),
    ] = None,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Score a vetted run's dips with the two planet models."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id, f"solo ml-rank --run-id {run_id}")
    if not run_dir.vetting_path.is_file():
        _print_stop(f"run {run_id} has not been vetted yet; run solo vet first")
        raise typer.Exit(code=EXIT_ERROR)
    _remember_model(run_dir, cfg, model)
    result = _ml_rank(run_dir, cfg, workers)
    if result is None:
        raise typer.Exit(code=EXIT_PARTIAL)
    if result.get("skipped"):
        raise typer.Exit(code=EXIT_ERROR)


def _print_vet_counts(counts: dict[str, Any], run_dir: RunDir, hint: str) -> int:
    reached = int(counts.get("reached_tier", counts["max_tier"]))
    requested = (
        f" (tier {counts['max_tier']} requested)" if reached != int(counts["max_tier"]) else ""
    )
    console.print(f"run [bold]{run_dir.run_id}[/bold] vetted through tier {reached}{requested}")
    console.print(
        f"{counts['n_events']} events: {counts['n_survivors']} survivors, "
        f"{counts['n_known']} known, {counts['n_rejected']} rejected"
    )
    stages = counts.get("stages") or {}
    if stages:
        table = Table(title="Vetting stages")
        for name in ("stage", "tier", "events", "items", "done", "failed", "pending", "seconds"):
            table.add_column(name, justify="right")
        for stage, info in stages.items():
            table.add_row(
                stage,
                str(info.get("tier", "")),
                str(info.get("events", "")),
                str(info.get("items", "")),
                str(info.get("done", "")),
                str(info.get("failed", "")),
                str(info.get("pending", "")),
                str(info.get("elapsed_s", "")),
            )
        console.print(table)
    for stage, info in (counts.get("caps") or {}).items():
        if info.get("dropped"):
            console.print(
                f"[yellow]cap hit at {stage}: {info['dropped']} of {info['eligible']} eligible "
                f"events beyond the cap of {info['cap']}[/yellow]",
                soft_wrap=True,
            )
    if counts.get("not_run"):
        listed = ", ".join(f"{test} {n}" for test, n in sorted(counts["not_run"].items()))
        console.print(f"not run: {listed}")
    if counts.get("missing_tables"):
        err_console.print(
            f"[yellow]catalogue tables unavailable: {', '.join(counts['missing_tables'])}[/yellow]",
            soft_wrap=True,
        )
    console.print(f"results: {run_dir.vetting_path}")
    if counts.get("paused"):
        reason = str(counts.get("pause_reason") or "the run was paused")
        _print_stop(f"vetting paused: {reason}. Resume with: {hint}")
        return (
            EXIT_DRIVE
            if counts.get("pause_kind") in {"drive", "download_blocked"}
            else EXIT_PARTIAL
        )
    if counts.get("n_failed_items"):
        err_console.print(
            f"[yellow]{counts['n_failed_items']} star(s) failed in a stage; rerun with --resume "
            "to retry them[/yellow]",
            soft_wrap=True,
        )
        return EXIT_PARTIAL
    return 0


@app.command("calibrate")
def calibrate_command(
    run_id: RunIdOption,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "INFO",
) -> None:
    """Estimate the false-alarm rate of a run from its upside-down light curves."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id)
    from solo.calibration import calibrate

    try:
        result = calibrate(run_dir, cfg)
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"calibrate run {run_id}") from exc
    recommended = result.get("recommended_threshold")
    console.print(
        f"run [bold]{run_id}[/bold] sector {result.get('sector')}: {result['n_stars']} stars"
    )
    console.print(
        f"current threshold {result['current_threshold']:g}: {result['n_real_above_current']} real "
        f"and {result['n_inverted_above_current']} inverted events above it, "
        f"{result['fa_at_current']:.4g} false alarms per star"
    )
    target = result["target_fa_per_star"]
    if recommended is None:
        console.print(f"no threshold on the grid reaches {target:g} false alarms per star")
    else:
        console.print(f"recommended threshold {recommended:g} for {target:g} false alarms per star")
    for key, path in (result.get("files") or {}).items():
        console.print(f"{key}: {path}")


@app.command("recover")
def recover_command(
    run_id: RunIdOption,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            help="Write the recovery tables here instead of the run's recovery folder.",
            file_okay=False,
        ),
    ] = None,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "INFO",
) -> None:
    """Count how many already-known planet candidates a run found again."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id)
    from solo.recovery import recover_tois

    try:
        result = (
            recover_tois(run_dir, cfg)
            if out_dir is None
            else recover_tois(run_dir, cfg, out_dir=out_dir)
        )
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"recover TOIs for run {run_id}") from exc
    fraction = result.get("recovered_fraction")
    shown = "n/a" if fraction is None else f"{fraction:.1%}"
    console.print(
        f"run [bold]{run_id}[/bold] sector {result.get('sector')}: "
        f"{result.get('n_tois_in_sector')} TOIs in the sector, {result.get('n_transits')} transits"
    )
    console.print(
        f"recovered {result.get('n_recovered')} ({shown}); "
        f"{result.get('n_below_threshold')} more below threshold; {result.get('n_missed')} missed"
    )
    reasons = {k: v for k, v in (result.get("misses_by_reason") or {}).items() if v}
    if reasons:
        console.print("misses by reason: " + ", ".join(f"{k} {v}" for k, v in reasons.items()))
    for key, path in (result.get("files") or {}).items():
        console.print(f"{key}: {path}")


@app.command("report")
def report_command(
    run_id: RunIdOption,
    figures: Annotated[
        bool, typer.Option("--figures/--no-figures", help="Write the survivor figures.")
    ] = True,
    max_figures: Annotated[
        int, typer.Option("--max-figures", min=0, help="Figures for the top survivors.")
    ] = 20,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "INFO",
) -> None:
    """Write a run's tables, figures and run record."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id)
    from solo.report import write_report

    try:
        paths = write_report(run_dir, cfg, figures=figures, max_figures=max_figures)
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"report run {run_id}") from exc
    summary = _read_json_file(paths["summary"])
    console.print(f"run [bold]{run_id}[/bold] sector {summary.get('sector')}")
    console.print(
        f"{summary.get('n_processed')} stars searched ({summary.get('n_failed')} failed, "
        f"{summary.get('n_no_data')} without data); {summary.get('n_raw_events')} events above "
        f"SNR {summary.get('snr_threshold')}"
    )
    if summary.get("vetted"):
        kill = summary.get("kill_fraction")
        console.print(
            f"rejected {summary.get('n_rejected')}, known {summary.get('n_known')}, survivors "
            f"{summary.get('n_survivors')} ({summary.get('n_novel_survivors')} without a SPOC TCE); "
            f"kill fraction {'n/a' if kill is None else f'{kill:.1%}'}"
        )
        by_test = summary.get("n_rejected_by_test") or {}
        if by_test:
            console.print("rejected by: " + ", ".join(f"{k} {v}" for k, v in by_test.items()))
    else:
        console.print(
            "[yellow]no vetting results yet; run: uv run solo vet --run-id " + run_id + "[/yellow]"
        )
    for name, command in (("calibration", "calibrate"), ("recovery", "recover")):
        if summary.get(name) is None:
            console.print(f"{name}: not available (run: uv run solo {command} --run-id {run_id})")
    _print_promising(summary)
    for key, path in paths.items():
        console.print(f"{key}: {path}")


PROMISING_SHOWN = 5


def _print_promising(summary: dict[str, Any]) -> None:
    if not summary.get("vetted"):
        return
    n_promising = int(summary.get("n_promising") or 0)
    if n_promising == 0:
        console.print(
            "Promising candidates: none. No surviving event passed every automatic check "
            "while also being new to NASA's lists."
        )
        return
    console.print(
        f"Promising candidates: {n_promising}. These are leads, not discoveries: each needs a "
        "look at its figure and follow-up before anyone can call it a planet."
    )
    for item in (summary.get("promising") or [])[:PROMISING_SHOWN]:
        console.print(f"  {item['rank']}. {item['description']}", soft_wrap=True, markup=False)
    if n_promising > PROMISING_SHOWN:
        console.print(f"  ...and {n_promising - PROMISING_SHOWN} more in promising.csv")


@app.command("inject")
def inject_command(
    name: Annotated[
        str,
        typer.Option("--name", help="Injection run name (a folder under <data root>/injections)."),
    ],
    sources: Annotated[
        str,
        typer.Option(
            "--sources",
            help="Comma-separated names of your own finished, vetted sector runs; their "
            "planet-free stars become the hosts (for example first_try,second_try).",
        ),
    ],
    per_cell: Annotated[
        int, typer.Option("--per-cell", min=1, help="Fake planets per grid cell.")
    ] = 100,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for hosts and times.")] = (
        20261020
    ),
    max_radius_rsun: Annotated[
        float,
        typer.Option("--max-radius-rsun", min=0.1, help="Largest host star radius (Sun = 1)."),
    ] = 3.0,
    workers: Annotated[int, typer.Option("--workers", min=1, help="CPU workers.")] = 2,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Stop after this many host stars.")
    ] = None,
    prepare_only: Annotated[
        bool, typer.Option("--prepare-only", help="Choose hosts and plan, run nothing.")
    ] = False,
    radii: Annotated[
        str | None,
        typer.Option("--radii", help="Comma-separated planet sizes in Earth radii."),
    ] = None,
    host_kinds: Annotated[
        str,
        typer.Option(
            "--host-kinds",
            help="Comma-separated host kinds: quiet (no dip above the threshold), noisy (has one).",
        ),
    ] = "quiet",
    skip_tics: Annotated[
        str, typer.Option("--skip-tics", help="Comma-separated TIC ids never used as hosts.")
    ] = "",
    skip_leads: Annotated[
        bool,
        typer.Option("--skip-leads", help="Never use a star listed in any run's vet_leads.json."),
    ] = False,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            help="Output folder (default: <data root>/injections/<name>).",
            file_okay=False,
        ),
    ] = None,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Fake-planet test: hide made-up dips in real light curves and count how many SOLO finds."""
    cfg = _setup(config, data_dir, log_level)
    _need_drive(cfg, "plan the fake-planet test")
    from solo.inject.hosts import lead_tic_ids
    from solo.inject.plan import DEFAULT_RADII_REARTH, GridSpec
    from solo.inject.run import prepare_injection, run_injection
    from solo.power import keep_awake

    folder = Path(out_dir) if out_dir is not None else cfg.data.root / "injections" / name
    names = [part.strip() for part in sources.split(",") if part.strip()]
    sizes = (
        tuple(float(part) for part in radii.split(",") if part.strip())
        if radii
        else DEFAULT_RADII_REARTH
    )
    kinds = tuple(part.strip() for part in host_kinds.split(",") if part.strip())
    skipped = {int(part) for part in skip_tics.split(",") if part.strip()}
    if skip_leads:
        skipped |= lead_tic_ids(cfg.data.root)
    spec = GridSpec(radii_rearth=sizes, per_cell=per_cell, seed=seed, host_kinds=kinds)
    try:
        state = prepare_injection(
            folder, names, cfg, spec, max_radius_rsun=max_radius_rsun, skip_tics=skipped
        )
    except Exception as exc:
        raise _exit_for(cfg, exc, action="plan the fake-planet test") from exc
    bins = ", ".join(f"{k}: {v}" for k, v in sorted(state["hosts_per_bin"].items()))
    console.print(
        f"{state['n_injections']} fake planets on {state['n_unique_hosts_used']} of "
        f"{state['n_hosts']} planet-free stars ({bins}); checking rules version "
        f"{state['rules_version']}; folder {folder}",
        soft_wrap=True,
    )
    if prepare_only:
        return
    os.environ["SOLO_DATA_DIR"] = str(cfg.data.root)

    def progress(summary: JobSummary) -> None:
        console.print(
            f"{summary.done + summary.failed} of {summary.total} stars done "
            f"({summary.failed} failed), {_duration(summary.elapsed_s)} so far",
            soft_wrap=True,
        )

    try:
        with keep_awake(f"fake-planet test {name}"):
            summary = run_injection(folder, workers=workers, limit=limit, progress=progress)
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action="run the fake-planet test") from exc
    console.print(
        f"finished {summary.done} stars, {summary.failed} failed, {summary.pending} left; "
        f"results in {folder / 'injections.parquet'}",
        soft_wrap=True,
    )
    if summary.failed or summary.pending:
        raise typer.Exit(code=EXIT_PARTIAL)


@app.command("asteroids")
def asteroids_command(
    run_id: RunIdOption,
    mpcorb: Annotated[
        Path | None,
        typer.Option(
            "--mpcorb",
            help="Minor Planet Center orbit file (default: newest under cache/tables/mpcorb).",
            dir_okay=False,
        ),
    ] = None,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Work out asteroid positions for a run on this computer (needs the extra package kete)."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id)
    from solo.asteroids import precompute_asteroids

    try:
        summary = precompute_asteroids(run_dir, cfg, mpcorb)
    except KeyboardInterrupt:
        raise typer.Exit(code=EXIT_INTERRUPT) from None
    except Exception as exc:
        raise _exit_for(cfg, exc, action=f"compute asteroid positions for run {run_id}") from exc
    console.print(
        f"run [bold]{run_id}[/bold]: {summary['n_cones']} sky checks against "
        f"{summary['n_orbits']:,} asteroid orbits from {summary['orbit_file']}; "
        f"{summary['n_hits']} asteroid positions inside the cones; {summary['seconds']} s. "
        f"Now run: solo vet --run-id {run_id} --resume --asteroids local",
        soft_wrap=True,
    )


@app.command("status")
def status_command(
    run_id: RunIdOption,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Say in plain words where a run has got to."""
    cfg = _setup(config, data_dir, log_level)
    run_dir = _open_run(cfg, run_id)
    _need_sector_run(run_dir, run_id, "The status")
    from solo.status import status_report
    from solo.vet import vet_resume_hint

    sector = _read_json_file(run_dir.sector_path).get("sector")
    sector_hint = (
        f'uv run solo sector --sector {sector} --run-id {run_id} --data-dir "{cfg.data.root}" --resume'
        if sector is not None
        else ""
    )
    try:
        lines = status_report(
            run_dir,
            sector_hint=sector_hint,
            vet_hint=vet_resume_hint(run_id, root=cfg.data.root),
        )
    except LookupError as exc:
        _print_error(exc)
        raise typer.Exit(code=EXIT_ERROR) from exc
    for line in lines:
        console.print(line, soft_wrap=True, markup=False)


@app.command("drive")
def drive(
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "INFO",
) -> None:
    """Check that the data drive is connected and has room."""
    from solo.data.guard import drive_status
    from solo.notify import notifications_path

    cfg = _setup(config, data_dir, log_level)
    status = drive_status(cfg)
    if status.connected:
        console.print("[bold green]drive: connected[/bold green]")
    else:
        console.print("[bold red]drive: NOT CONNECTED[/bold red]")
        console.print(f"reason: {escape(status.reason)}", soft_wrap=True)
    console.print(f"expected label: {status.expected_label or 'none set (data.drive_label)'}")
    console.print(f"found label: {status.found_label or 'none'}")
    console.print(f"data root: {status.root}", soft_wrap=True)
    free = "unknown" if status.free_gb is None else f"{status.free_gb:,.1f} GB"
    console.print(f"free space: {free} (disk floor {cfg.data.disk_floor_gb:g} GB)")
    console.print(f"notifications: {notifications_path(cfg)}", soft_wrap=True)
    if not status.connected:
        raise typer.Exit(code=EXIT_DRIVE)


def _print_note(note: Notification) -> None:
    marker = "[bold red]![/bold red]" if note.level == "action_needed" else " "
    console.print(
        f"{escape(note.ts)} {marker} {escape(note.kind)}: {escape(note.title)}. "
        f"{escape(note.message)}",
        soft_wrap=True,
    )


@app.command("notifications")
def notifications(
    tail: Annotated[
        int, typer.Option("--tail", "-n", min=0, help="Show the last N notifications.")
    ] = 20,
    follow: Annotated[
        bool, typer.Option("--follow", "-f", help="Keep waiting for new notifications.")
    ] = False,
    config: ConfigOption = None,
    data_dir: DataDirOption = None,
    log_level: LogLevelOption = "WARNING",
) -> None:
    """Show SOLO's recent notices (use --follow to keep watching)."""
    from solo.notify import notifications_path, read_notifications

    cfg = _setup(config, data_dir, log_level)
    shown = read_notifications(cfg, tail=tail)
    if not shown and not follow:
        console.print(f"no notifications yet ({notifications_path(cfg)})", soft_wrap=True)
        return
    for note in shown:
        _print_note(note)
    if not follow:
        return
    everything = read_notifications(cfg, tail=1)
    last_id = everything[-1].id if everything else None
    try:
        while True:
            time.sleep(FOLLOW_POLL_S)
            fresh = (
                read_notifications(cfg, since_id=last_id)
                if last_id is not None
                else read_notifications(cfg)
            )
            for note in fresh:
                _print_note(note)
                last_id = note.id
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    app()


@app.command("app")
def app_command(
    data_dir: DataDirOption = None,
    config: ConfigOption = None,
    port: Annotated[int, typer.Option("--port", help="Port on this computer.")] = 8765,
    demo: Annotated[
        bool,
        typer.Option("--demo", help="Show a made-up example run instead of real data."),
    ] = False,
    browser: Annotated[
        bool, typer.Option("--browser/--no-browser", help="Open the page in a web browser.")
    ] = True,
) -> None:
    """Open the SOLO app in a browser tab (the installed program opens its own window)."""
    try:
        import uvicorn

        from solo.app.server import create_app
    except ImportError as exc:
        err_console.print(
            "[bold red]error:[/bold red] the app needs its extra parts. In the SOLO folder, "
            "install them with:\n  uv sync --extra app"
        )
        raise typer.Exit(code=EXIT_ERROR) from exc
    if demo:
        import tempfile

        from solo.app.demo import make_demo_run

        root = Path(tempfile.mkdtemp(prefix="solo_demo_"))
        make_demo_run(root)
    else:
        from solo.app.settings import load_settings

        saved = load_settings().get("data_dir")
        if data_dir is not None:
            root = Path(data_dir).expanduser().resolve()
        elif saved:
            root = Path(saved)
        else:
            root = load_config(config).data.root
    url = f"http://127.0.0.1:{port}/"
    console.print(f"SOLO app: {url}  (data: {root})")
    console.print("Only this computer can open it. Press Ctrl+C to stop.")
    if browser:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(root, demo=demo), host="127.0.0.1", port=port, log_level="warning")
