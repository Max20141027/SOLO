from __future__ import annotations

import ast
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
import typer
import yaml
from solo import __version__
from solo.cli import app, parse_sectors
from typer.testing import CliRunner

runner = CliRunner()


def test_version_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0, result.output
    assert __version__ in result.output


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "search" in result.output
    assert "version" in result.output


def test_config_show_prints_yaml_with_thresholds() -> None:
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0, result.output
    assert "snr_threshold" in result.output
    parsed = yaml.safe_load(result.output)
    assert parsed["search"]["snr_threshold"] == 7.0
    assert parsed["detrend"]["biweight"]["window_d"] == 0.5


def test_config_show_with_custom_file(tmp_path: Path) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text("search:\n  snr_threshold: 9.5\n", encoding="utf-8")
    result = runner.invoke(app, ["config", "show", "--config", str(custom)])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.output)["search"]["snr_threshold"] == 9.5


def test_parse_sectors() -> None:
    assert parse_sectors(None) is None
    assert parse_sectors("all") is None
    assert parse_sectors("") is None
    assert parse_sectors("1,4") == [1, 4]
    assert parse_sectors(" 4, 1 ,4") == [1, 4]
    with pytest.raises(Exception, match="positive integer"):
        parse_sectors("1,x")
    with pytest.raises(Exception, match="no sector"):
        parse_sectors(",")


def test_parse_sectors_rejects_unicode_digit_as_bad_parameter() -> None:
    assert "²".isdigit()
    with pytest.raises(typer.BadParameter, match="positive integer"):
        parse_sectors("1,²")
    with pytest.raises(typer.BadParameter, match="positive integer"):
        parse_sectors("०")


def test_search_rejects_bad_sectors_as_usage_error() -> None:
    result = runner.invoke(app, ["search", "--tic", "1", "--sectors", "a,b"])
    assert result.exit_code == 2, result.output
    assert "positive integer" in result.output


def test_search_rejects_unicode_digit_sectors_as_usage_error() -> None:
    result = runner.invoke(app, ["search", "--tic", "1", "--sectors", "1,²"])
    assert result.exit_code == 2, result.output
    assert "positive integer" in result.output
    assert "Traceback" not in result.output


def test_log_add_appends_one_line(tmp_path: Path) -> None:
    pytest.importorskip("solo.logging")
    log_file = tmp_path / "entries.jsonl"

    result = runner.invoke(app, ["log", "add", "--kind", "note", "hello", "--path", str(log_file)])
    assert result.exit_code == 0, result.output
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    first = json.loads(lines[0])
    assert first["kind"] == "note"
    assert first["message"] == "hello"
    assert first["ts"].endswith("Z")

    result = runner.invoke(
        app, ["log", "add", "--kind", "decision", "again", "--path", str(log_file)]
    )
    assert result.exit_code == 0, result.output
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == first
    assert json.loads(lines[1])["kind"] == "decision"


def test_log_add_rejects_unknown_actor(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["log", "add", "x", "--actor", "robot", "--path", str(tmp_path / "e.jsonl")]
    )
    assert result.exit_code == 2, result.output


def test_log_export_md_writes_markdown(tmp_path: Path) -> None:
    pytest.importorskip("solo.logging")
    log_file = tmp_path / "entries.jsonl"
    for kind, msg in (("note", "hello markdown"), ("result", "second entry")):
        result = runner.invoke(app, ["log", "add", "--kind", kind, msg, "--path", str(log_file)])
        assert result.exit_code == 0, result.output

    out = tmp_path / "export" / "log.md"
    result = runner.invoke(app, ["log", "export", "--md", str(out), "--path", str(log_file)])
    assert result.exit_code == 0, result.output
    text = out.read_text(encoding="utf-8")
    assert "#" in text
    assert "hello markdown" in text
    assert "second entry" in text

    result = runner.invoke(app, ["log", "export", "--md", "--path", str(log_file)])
    assert result.exit_code == 0, result.output
    assert "hello markdown" in result.output


_SEARCH_DEPS = (
    "solo.logging",
    "solo.provenance",
    "solo.io.rundir",
    "solo.io.records",
    "solo.data.cache",
    "solo.pipeline",
)


def _fake_event(tic_id: int, sector: int, run_id: str) -> object:
    from solo.models import EventRecord

    return EventRecord(
        event_id=f"{tic_id}-S{sector:03d}-01",
        tic_id=tic_id,
        sector=sector,
        run_id=run_id,
        t0=1331.7719,
        duration_h=3.0,
        depth_ppm=290.0,
        depth_err_ppm=30.0,
        snr_white=9.7,
        snr_emp=8.4,
        dlogl=47.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def test_search_offline_with_stubbed_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mod in _SEARCH_DEPS:
        pytest.importorskip(mod)
    import pandas as pd
    import solo.pipeline as pipeline_mod
    from solo.io.records import read_events
    from solo.logging import ResearchLog
    from solo.pipeline import StarResult
    from solo.provenance import read_provenance

    data_root = tmp_path / "data"
    monkeypatch.setenv("SOLO_DATA_DIR", str(data_root))
    seen: dict[str, object] = {}

    def fake_run_single_star(tic_id, sectors, cfg, run_dir, manifest, *, run_id, make_figure=True):
        seen.update(tic_id=tic_id, sectors=sectors, run_id=run_id, make_figure=make_figure)
        src = data_root / "cache" / "mast" / "fake_lc.fits"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"SIMPLE  = T" + b" " * 100)
        manifest.register(
            src,
            source="MAST",
            tic_id=tic_id,
            sector=sectors[0],
            author="SPOC",
            cadence_s=120.0,
            product="lc",
        )
        return [
            StarResult(
                tic_id=tic_id,
                sector=sectors[0],
                lc_path=run_dir.lc_path(tic_id, sectors[0]),
                detrend_paths=[run_dir.detrend_path(tic_id, sectors[0])],
                events=[_fake_event(tic_id, sectors[0], run_id)],  # type: ignore[list-item]
                figure_path=None,
                source_path=src,
            )
        ]

    monkeypatch.setattr(pipeline_mod, "run_single_star", fake_run_single_star)
    research_log = tmp_path / "rl.jsonl"

    result = runner.invoke(
        app,
        [
            "search",
            "--tic",
            "261136679",
            "--sectors",
            "1",
            "--no-figure",
            "--research-log",
            str(research_log),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == {
        "tic_id": 261136679,
        "sectors": [1],
        "run_id": seen["run_id"],
        "make_figure": False,
    }

    run_dirs = list((data_root / "runs").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert run_dir.name == seen["run_id"]
    for name in ("provenance.json", "config.yaml", "s3_events.parquet", "manifest_subset.parquet"):
        assert (run_dir / name).exists(), name

    events = read_events(run_dir / "s3_events.parquet")
    assert len(events) == 1
    assert events[0].run_id == run_dir.name
    assert "1 event(s), 1 above threshold" in result.output
    assert "Events (snr_emp threshold 7" in result.output

    subset = pd.read_parquet(run_dir / "manifest_subset.parquet")
    assert len(subset) == 1
    assert subset["sha256"].iloc[0]

    from solo.io.rundir import RunDir

    run = read_provenance(RunDir.open(data_root, run_dir.name))
    assert run.status == "done"
    assert run.command.startswith("solo search --tic 261136679")

    entries = ResearchLog(research_log).entries()
    assert entries[-1].kind == "run"
    assert entries[-1].run_id == run_dir.name
    assert entries[-1].payload["n_events"] == 1


def test_search_failure_prints_error_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mod in _SEARCH_DEPS:
        pytest.importorskip(mod)
    import solo.pipeline as pipeline_mod

    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path / "data"))

    def boom(*args, **kwargs):
        raise RuntimeError("MAST exploded")

    monkeypatch.setattr(pipeline_mod, "run_single_star", boom)
    result = runner.invoke(
        app,
        ["search", "--tic", "1", "--sectors", "1", "--research-log", str(tmp_path / "rl.jsonl")],
    )
    assert result.exit_code == 1
    assert "MAST exploded" in result.output + result.stderr
    assert not (tmp_path / "rl.jsonl").exists()


def test_pimen_e2e_search_invocation_passes_research_log() -> None:
    e2e_path = Path(__file__).resolve().parent.parent / "e2e" / "test_solo_search_pimen.py"
    tree = ast.parse(e2e_path.read_text(encoding="utf-8"), filename=str(e2e_path))

    invoke_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "invoke"
    ]
    search_invocations = [
        call
        for call in invoke_calls
        for arg in call.args
        if isinstance(arg, ast.List)
        and any(isinstance(elt, ast.Constant) and elt.value == "search" for elt in arg.elts)
    ]
    assert search_invocations, 'expected a CliRunner().invoke(app, ["search", ...]) call'

    for call in search_invocations:
        arg_list = next(arg for arg in call.args if isinstance(arg, ast.List))
        literal_args = [elt.value for elt in arg_list.elts if isinstance(elt, ast.Constant)]
        assert "--research-log" in literal_args, (
            "tests/e2e/test_solo_search_pimen.py invokes `solo search` without --research-log; "
            "a successful run will append to the tracked docs/research_log/entries.jsonl"
        )


class _FetchHandler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        body = self.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fetch_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    from solo.data import bulk

    _FetchHandler.routes = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FetchHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setattr(bulk, "BULK_SCRIPT_URL", f"{root}/script.sh")
    monkeypatch.setattr(bulk, "TARGET_LIST_URL", f"{root}/targets.csv")
    yield root
    httpd.shutdown()
    httpd.server_close()


def _fits_bytes() -> bytes:
    import io

    import numpy as np
    from astropy.io import fits

    table = fits.BinTableHDU.from_columns(
        [fits.Column(name="TIME", format="D", array=np.arange(40, dtype=np.float64))]
    )
    buffer = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(buffer)
    return buffer.getvalue()


def _publish(root: str, tics: list[int]) -> list[str]:
    names = [f"tess2018234235059-s0002-{t:016d}-0121-s_lc.fits" for t in tics]
    lines = [f"curl -C - -L -o {n} {root}/files/{n}" for n in names]
    _FetchHandler.routes["/script.sh"] = ("#!/bin/sh\n" + "\n".join(lines) + "\n").encode()
    rows = "\n".join(f"{t},1,1,{8.0 + i},10.0,-5.0" for i, t in enumerate(tics))
    _FetchHandler.routes["/targets.csv"] = (
        "# list\nTICID,Camera,CCD,Tmag,RA,Dec\n" + rows + "\n"
    ).encode()
    for n in names:
        _FetchHandler.routes[f"/files/{n}"] = _fits_bytes()
    return names


def _fetch(data_dir: Path, *args: str):
    return runner.invoke(app, ["fetch", "--sector", "2", "--data-dir", str(data_dir), *args])


def _text(result) -> str:
    return "".join((result.output + result.stderr).split())


def _stub_download(monkeypatch: pytest.MonkeyPatch, summary_fields: dict, seen: dict) -> None:
    from solo.data import bulk

    def fake(sector, cfg, manifest, **kwargs):
        seen.update(sector=sector, **kwargs)
        return bulk.DownloadSummary(**summary_fields)

    monkeypatch.setattr(bulk, "download_sector", fake)


def test_fetch_prints_summary_and_forwards_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    _stub_download(
        monkeypatch,
        {"total": 3, "downloaded": 2, "skipped": 1, "bytes_downloaded": 4_000_000},
        seen,
    )
    result = _fetch(
        tmp_path / "data", "--limit", "5", "--tmag-max", "9.5", "--workers", "2", "--refresh"
    )
    assert result.exit_code == 0, result.output
    assert "sector 2: 2 downloaded, 1 already present, 0 failed, 4 MB" in result.output
    assert seen["limit"] == 5 and seen["tmag_max"] == 9.5 and seen["workers"] == 2
    assert seen["refresh"] is True


def test_fetch_asks_windows_not_to_sleep_while_it_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from solo import power

    held: list[str] = []
    state = {"active": False, "during_download": False}

    @contextmanager
    def awake(reason: str = ""):
        held.append(reason)
        state["active"] = True
        try:
            yield True
        finally:
            state["active"] = False

    monkeypatch.setattr(power, "keep_awake", awake)
    from solo.data import bulk

    def fake(sector, cfg, manifest, **kwargs):
        state["during_download"] = state["active"]
        return bulk.DownloadSummary(total=1, skipped=1)

    monkeypatch.setattr(bulk, "download_sector", fake)
    result = _fetch(tmp_path / "data")
    assert result.exit_code == 0, result.output
    assert held == ["downloading Sector 2 light curves"]
    assert state["during_download"] is True and state["active"] is False


def test_fetch_refresh_defaults_to_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    _stub_download(monkeypatch, {"total": 1, "skipped": 1}, seen)
    result = _fetch(tmp_path / "data")
    assert result.exit_code == 0, result.output
    assert seen["refresh"] is False and seen["limit"] is None


@pytest.mark.parametrize("limit", ["-1", "-100", "0"])
def test_fetch_rejects_a_non_positive_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    seen: dict = {}
    _stub_download(monkeypatch, {"total": 1}, seen)
    result = _fetch(tmp_path / "data", "--limit", limit)
    assert result.exit_code == 2, result.output
    assert seen == {}


def test_fetch_failures_exit_2_and_point_to_the_failure_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "data" / "cache" / "bulk" / "s0002" / "failures.json"
    seen: dict = {}
    _stub_download(
        monkeypatch,
        {
            "total": 3,
            "downloaded": 1,
            "failed": 2,
            "failures": [("a_lc.fits", "HTTP error: 404"), ("b_lc.fits", "gave up")],
            "failures_path": record,
        },
        seen,
    )
    result = _fetch(tmp_path / "data")
    assert result.exit_code == 2, result.output
    text = _text(result)
    assert "2failed" in text
    assert "a_lc.fits" in text and "b_lc.fits" in text
    assert "".join(str(record).split()) in text


def test_fetch_mentions_failures_left_by_earlier_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "data" / "cache" / "bulk" / "s0002" / "failures.json"
    seen: dict = {}
    _stub_download(monkeypatch, {"total": 2, "skipped": 2, "failures_path": record}, seen)
    result = _fetch(tmp_path / "data", "--limit", "2")
    assert result.exit_code == 0, result.output
    text = _text(result)
    assert "earlierfailures" in text
    assert "".join(str(record).split()) in text


def test_fetch_empty_selection_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    _stub_download(monkeypatch, {"total": 0}, seen)
    result = _fetch(tmp_path / "data", "--tmag-max", "1.0")
    assert result.exit_code == 1, result.output
    assert "nofiles" in _text(result).lower()


def test_fetch_aborted_run_exits_2_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    _stub_download(
        monkeypatch,
        {"total": 50, "failed": 3, "aborted": "aborted after 3 consecutive failed files"},
        seen,
    )
    result = _fetch(tmp_path / "data")
    assert result.exit_code == 2, result.output
    assert "consecutive" in _text(result)


def test_fetch_warns_about_files_dropped_for_an_unknown_tmag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    _stub_download(monkeypatch, {"total": 4, "downloaded": 4, "unknown_tmag_dropped": 7}, seen)
    result = _fetch(tmp_path / "data", "--tmag-max", "10")
    assert result.exit_code == 0, result.output
    text = _text(result)
    assert "7files" in text and "Tmag" in text


def test_fetch_on_an_unavailable_data_root_exits_1_with_a_clear_message(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    result = _fetch(blocker / "solo_data")
    assert result.exit_code == 1, result.output
    assert "DataRootUnavailable" in _text(result)
    assert "Traceback" not in result.output + result.stderr


def test_fetch_downloads_resumes_and_reports(tmp_path: Path, fetch_server: str) -> None:
    from solo.data import bulk
    from solo.data.cache import Manifest

    names = _publish(fetch_server, [11, 22, 33])
    data = tmp_path / "data"
    first = _fetch(data, "--limit", "2", "--workers", "2")
    assert first.exit_code == 0, first.output + first.stderr
    assert "sector 2: 2 downloaded, 0 already present, 0 failed" in first.output
    directory = data / "cache" / "bulk" / "s0002"
    assert sorted(p.name for p in directory.glob("*_lc.fits")) == sorted(names[:2])
    second = _fetch(data)
    assert second.exit_code == 0, second.output + second.stderr
    assert "sector 2: 1 downloaded, 2 already present, 0 failed" in second.output
    assert not (directory / "failures.json").exists()
    with Manifest(data) as manifest:
        assert len(manifest.entries()) == 3
    assert bulk.looks_like_fits(directory / names[2])


def test_fetch_exits_nonzero_when_the_archive_returns_an_html_page(
    tmp_path: Path, fetch_server: str
) -> None:
    _FetchHandler.routes["/script.sh"] = b"<html><body>Archive maintenance</body></html>"
    _FetchHandler.routes["/targets.csv"] = b"<html>oops</html>"
    data = tmp_path / "data"
    result = _fetch(data)
    assert result.exit_code == 1, result.output + result.stderr
    assert "0 downloaded" not in result.output
    tables = data / "cache" / "tables"
    assert not list(tables.glob("*.sh")) and not list(tables.glob("*.csv"))
    _publish(fetch_server, [11])
    retry = _fetch(data)
    assert retry.exit_code == 0, retry.output + retry.stderr
    assert "1 downloaded" in retry.output


def test_fetch_exits_2_and_records_failures_for_missing_files(
    tmp_path: Path, fetch_server: str
) -> None:
    names = _publish(fetch_server, [11, 22])
    del _FetchHandler.routes[f"/files/{names[1]}"]
    data = tmp_path / "data"
    result = _fetch(data)
    assert result.exit_code == 2, result.output + result.stderr
    text = _text(result)
    assert "1downloaded" in text and "1failed" in text
    assert (data / "cache" / "bulk" / "s0002" / "failures.json").is_file()
    assert names[1] in text
