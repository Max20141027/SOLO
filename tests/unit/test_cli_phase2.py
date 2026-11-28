from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import yaml
from solo import cli
from solo.cli import app
from solo.config import SoloConfig, load_config
from solo.data import bulk, guard
from solo.data.guard import DownloadBlocked, DriveNotConnected, DriveStatus
from solo.io.rundir import RunDir
from solo.notify import notify
from typer.testing import CliRunner

runner = CliRunner()

COMMANDS = (
    "targets",
    "sector",
    "vet",
    "calibrate",
    "recover",
    "report",
    "fetch",
    "drive",
    "notifications",
)


@pytest.fixture(autouse=True)
def _isolated_guard() -> Iterator[None]:
    guard.reset_implicit_sessions()
    yield
    guard.reset_implicit_sessions()


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    data = tmp_path / "data"
    data.mkdir()
    return {"data": data, "notes": tmp_path / "notes.jsonl", "config": tmp_path / "solo.yaml"}


def write_config(paths: dict[str, Path], **sections: dict[str, Any]) -> Path:
    raw: dict[str, Any] = {
        "data": {"data_dir": str(paths["data"]), "disk_floor_gb": 0},
        "notify": {"desktop": False, "path": str(paths["notes"])},
    }
    for name, values in sections.items():
        raw.setdefault(name, {}).update(values)
    paths["config"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    return paths["config"]


def invoke(paths: dict[str, Path], *args: str, **sections: dict[str, Any]):
    config = write_config(paths, **sections)
    return runner.invoke(app, [*args, "--config", str(config), "--data-dir", str(paths["data"])])


def text(result: Any) -> str:
    return "".join((result.output + result.stderr).split())


def make_run(paths: dict[str, Path], run_id: str = "run1") -> RunDir:
    return RunDir.create(paths["data"], run_id)


def cfg_of(paths: dict[str, Path]) -> SoloConfig:
    cfg = load_config(write_config(paths))
    cfg.data.data_dir = paths["data"]
    return cfg


def disconnected(cfg: SoloConfig) -> DriveStatus:
    return DriveStatus(
        False,
        cfg.data.root,
        "Elements",
        None,
        None,
        "the data drive D: is not connected",
    )


def test_help_lists_the_new_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for name in COMMANDS:
        assert name in result.output


@pytest.mark.parametrize(
    ("command", "options"),
    [
        ("targets", ["--sector", "--tmag-max", "--limit", "--out", "--config", "--data-dir"]),
        (
            "sector",
            ["--sector", "--run-id", "--tmag-max", "--limit", "--tic", "--workers", "--resume"],
        ),
        (
            "vet",
            ["--run-id", "--max-tier", "--vet-all", "--workers", "--network-workers", "--resume"],
        ),
        ("calibrate", ["--run-id", "--config", "--log-level"]),
        ("recover", ["--run-id", "--data-dir"]),
        ("report", ["--run-id", "--figures", "--max-figures"]),
        ("fetch", ["--dry-run", "--yes", "--refresh", "--limit"]),
        ("drive", ["--config", "--data-dir"]),
        ("notifications", ["--tail", "--follow"]),
    ],
)
def test_command_help_lists_its_options(command: str, options: list[str]) -> None:
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    for option in options:
        assert option in result.output


def fake_counts(**overrides: Any) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "run_id": "run1",
        "max_tier": 3,
        "reached_tier": 3,
        "completed_stages": ["vet_var", "vet_t1", "vet_l2", "vet_t2", "vet_t3"],
        "n_events": 6,
        "n_survivors": 2,
        "n_known": 1,
        "n_rejected": 3,
        "stages": {
            "vet_var": {
                "tier": 0,
                "events": 5,
                "items": 4,
                "done": 4,
                "failed": 0,
                "pending": 0,
                "elapsed_s": 3.5,
            },
            "vet_t1": {
                "tier": 1,
                "events": 4,
                "items": 3,
                "done": 3,
                "failed": 0,
                "pending": 0,
                "elapsed_s": 12.5,
            },
        },
        "caps": {"vet_t2": {"cap": 1, "eligible": 3, "dropped": 2}},
        "not_run": {"centroid": 2},
        "n_failed_items": 0,
        "paused": False,
        "pause_kind": "",
        "pause_reason": "",
        "missing_tables": [],
        "n_missing_tier0": 0,
    }
    counts.update(overrides)
    return counts


def patch_vet(monkeypatch: pytest.MonkeyPatch, result: Any) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake(run_dir: RunDir, cfg: SoloConfig, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, run_id=run_dir.run_id, cfg=cfg)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("solo.vet.vet_run", fake)
    return seen


def test_vet_forwards_every_option_and_prints_the_counts(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    result = invoke(
        paths,
        "vet",
        "--run-id",
        "run1",
        "--max-tier",
        "1",
        "--vet-all",
        "--workers",
        "3",
        "--network-workers",
        "4",
        "--resume",
    )
    assert result.exit_code == 0, result.output + result.stderr
    assert seen["run_id"] == "run1"
    assert seen["max_tier"] == 1 and seen["vet_all"] is True and seen["resume"] is True
    assert seen["workers"] == 3 and seen["network_workers"] == 4
    assert callable(seen["announce"])
    out = text(result)
    assert "2survivors" in out and "1known" in out and "3rejected" in out
    assert "vet_var" in out and out.index("vet_var") < out.index("vet_t1")
    assert "vet_t1" in out and "caphitatvet_t2" in out and "centroid2" in out
    assert "vettedthroughtier3" in out and "requested" not in out


def test_vet_says_which_tier_was_reached_when_it_stopped_early(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    paused = {"paused": True, "pause_kind": "service", "pause_reason": "gaia is down"}
    patch_vet(monkeypatch, fake_counts(reached_tier=0, **paused))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 2
    assert "vettedthroughtier0(tier3requested)" in text(result)


def test_vet_download_allowance_is_applied_to_the_config(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    result = invoke(paths, "vet", "--run-id", "run1", "--max-download-gb", "9.5")
    assert result.exit_code == 0, result.output + result.stderr
    assert seen["cfg"].data.max_auto_download_gb == 9.5
    default = patch_vet(monkeypatch, fake_counts())
    invoke(paths, "vet", "--run-id", "run1")
    assert default["cfg"].data.max_auto_download_gb == 2.0


def test_vet_says_what_to_do_next_and_sends_a_finished_notification(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts())
    result = invoke(paths, "vet", "--run-id", "run1")
    out = text(result)
    assert "Finishedvetting." in out
    assert "report--run-idrun1" in out
    lines = [json.loads(line) for line in paths["notes"].read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["kind"] == "vet_finished"


def test_vet_resume_hint_carries_every_flag_and_the_data_directory(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    invoke(
        paths,
        "vet",
        "--run-id",
        "run1",
        "--max-tier",
        "2",
        "--workers",
        "4",
        "--network-workers",
        "3",
        "--max-download-gb",
        "10",
    )
    hint = seen["command_hint"]
    assert hint.startswith("uv run solo vet --run-id run1 --max-tier 2 --workers 4")
    assert "--network-workers 3 --max-download-gb 10" in hint
    assert f'--data-dir "{paths["data"]}"' in hint and hint.endswith("--resume")
    assert seen["restart"] is False


def test_vet_restart_flag_is_forwarded(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    invoke(paths, "vet", "--run-id", "run1", "--restart")
    assert seen["restart"] is True


def test_vet_refuses_to_throw_away_progress_unless_told_to(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.vet import VetProgressExists

    make_run(paths)
    patch_vet(monkeypatch, VetProgressExists("run run1 already has vetting progress"))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 1
    assert "alreadyhasvettingprogress" in text(result)


def test_vet_tells_the_owner_to_restart_a_run_vetted_with_older_checks(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from solo.vet import VetRulesChanged

    make_run(paths)
    message = (
        "run run1 was partly vetted with an older set of checks. Start the vetting over "
        "with: uv run solo vet --run-id run1 --restart"
    )
    patch_vet(monkeypatch, VetRulesChanged(message))
    result = invoke(paths, "vet", "--run-id", "run1", "--resume")
    assert result.exit_code == 1
    assert "olderset" in text(result) and "--restart" in result.output + result.stderr


def test_the_finished_message_says_what_a_missing_pixel_check_means_for_leads(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts(max_tier=1))
    monkeypatch.setattr("solo.report.promising_for_run", lambda run_dir, cfg: promising_frame(1))
    invoke(paths, "vet", "--run-id", "run1", "--max-tier", "1")
    message = last_note(paths)["message"]
    assert "The pixel check was not run" in message and "grade A" in message
    assert "no event could qualify" not in message


def test_vet_sends_a_notification_when_it_finishes_with_problems(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts(n_failed_items=3))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 2
    lines = [json.loads(line) for line in paths["notes"].read_text(encoding="utf-8").splitlines()]
    last = lines[-1]
    assert last["kind"] == "vet_incomplete" and last["level"] == "action_needed"
    assert "--resume" in last["message"]


def test_vet_sends_a_notification_when_it_crashes(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, RuntimeError("something odd"))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code != 0
    lines = [json.loads(line) for line in paths["notes"].read_text(encoding="utf-8").splitlines()]
    assert lines[-1]["kind"] == "vet_crashed" and "something odd" in lines[-1]["message"]
    assert "--resume" in lines[-1]["message"]


def test_vet_help_lists_the_download_allowance() -> None:
    result = runner.invoke(app, ["vet", "--help"])
    assert "--max-download-gb" in result.output


def test_vet_defaults(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 0, result.output + result.stderr
    assert seen["max_tier"] == 3 and seen["vet_all"] is False and seen["resume"] is False
    assert seen["workers"] is None and seen["network_workers"] == 2


def test_vet_announces_download_plans_through_the_console(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)

    def fake(run_dir: RunDir, cfg: SoloConfig, **kwargs: Any) -> dict[str, Any]:
        kwargs["announce"]("vet_t2: 3 target pixel file(s), about 0.1 GB")
        return fake_counts()

    monkeypatch.setattr("solo.vet.vet_run", fake)
    result = invoke(paths, "vet", "--run-id", "run1")
    assert "vet_t2:3targetpixelfile(s),about0.1GB" in text(result)


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"paused": True, "pause_kind": "drive", "pause_reason": "drive gone"}, 3),
        ({"paused": True, "pause_kind": "download_blocked", "pause_reason": "limit"}, 3),
        ({"paused": True, "pause_kind": "service", "pause_reason": "gaia is down"}, 2),
        ({"n_failed_items": 2}, 2),
        ({}, 0),
    ],
)
def test_vet_exit_codes(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], code: int
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts(**overrides))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == code, result.output + result.stderr
    if overrides.get("paused"):
        out = text(result)
        assert "uvrunsolovet--run-idrun1" in out and "--data-dir" in out and "--resume" in out
        assert "".join(overrides["pause_reason"].split()) in out


def test_vet_drive_not_connected_exits_3_with_the_message(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    error = DriveNotConnected(
        "Cannot vet: the data drive D: is not connected. Connect the drive 'Elements' (D:) and "
        "run: uv run solo vet --run-id run1 --resume",
        label="Elements",
    )
    patch_vet(monkeypatch, error)
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 3, result.output + result.stderr
    assert "Connectthedrive'Elements'(D:)" in text(result)
    assert "Traceback" not in result.output + result.stderr


def test_vet_download_blocked_exits_3(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, DownloadBlocked("ceiling", "Automatic downloads would exceed 2.0 GB"))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 3
    assert "Automaticdownloadswouldexceed2.0GB" in text(result)


def test_vet_error_exits_1_and_interrupt_exits_130(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, RuntimeError("tables are gone"))
    failed = invoke(paths, "vet", "--run-id", "run1")
    assert failed.exit_code == 1
    assert "RuntimeError" in text(failed) and "tablesaregone" in text(failed)
    patch_vet(monkeypatch, KeyboardInterrupt())
    interrupted = invoke(paths, "vet", "--run-id", "run1")
    assert interrupted.exit_code == 130
    assert "--resume" in text(interrupted)


def test_vet_converts_any_error_to_exit_3_when_the_drive_is_gone(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, OSError("disk I/O error"))
    states = iter([True, False])
    original = guard.drive_status

    def flaky(cfg: SoloConfig) -> DriveStatus:
        if next(states, False):
            return original(cfg)
        return disconnected(cfg)

    monkeypatch.setattr(guard, "drive_status", flaky)
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 3, result.output + result.stderr
    assert "Elements" in text(result)


def test_vet_rejects_bad_arguments(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    make_run(paths)
    seen = patch_vet(monkeypatch, fake_counts())
    assert invoke(paths, "vet", "--run-id", "run1", "--max-tier", "4").exit_code == 2
    assert invoke(paths, "vet", "--run-id", "run1", "--network-workers", "0").exit_code == 2
    assert invoke(paths, "vet", "--run-id", "bad/id").exit_code == 2
    assert invoke(paths, "vet").exit_code == 2
    assert seen == {}


def test_vet_unknown_run_exits_1(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    seen = patch_vet(monkeypatch, fake_counts())
    result = invoke(paths, "vet", "--run-id", "missing")
    assert result.exit_code == 1
    assert "runDirectorynotfound".lower() in text(result).lower() or "notfound" in text(result)
    assert seen == {}


def test_vet_with_the_drive_missing_exits_3_before_opening_the_run(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = patch_vet(monkeypatch, fake_counts())
    monkeypatch.setattr(guard, "drive_status", disconnected)
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 3, result.output + result.stderr
    assert "Connectthedrive'Elements'" in text(result)
    out = text(result)
    assert "uvrunsolovet--run-idrun1" in out and "--data-dir" in out and out.count("--resume")
    assert seen == {}
    notes = [json.loads(line) for line in paths["notes"].read_text(encoding="utf-8").splitlines()]
    assert [n["kind"] for n in notes] == ["drive_required"]


def patch_sector(
    monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path], **data: Any
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake(sector: int, cfg: SoloConfig, **kwargs: Any) -> RunDir:
        seen.update(kwargs, sector=sector)
        if isinstance(data.get("raises"), BaseException):
            raise data["raises"]
        run_dir = RunDir.create(cfg.data.root, kwargs.get("run_id") or "newrun")
        payload = {
            "counts": {
                "n_items": 10,
                "n_done": 9,
                "n_failed": data.get("failed", 0),
                "n_pending": data.get("pending", 0),
                "n_no_data": 1,
                "n_events": 40,
                "n_above": 5,
                "n_inverted": 30,
                "n_inverted_above": 1,
                "n_tier0": 25,
            },
            "items_per_min": 12.5,
            "wall_s": 48.0,
            "workers": 4,
            "paused": data.get("paused", False),
            "pause_reason": data.get("pause_reason", ""),
        }
        run_dir.sector_path.write_text(json.dumps(payload), encoding="utf-8")
        return run_dir

    monkeypatch.setattr("solo.sector.run_sector", fake)
    plan = cli.FetchPlan(
        sector=2, estimated_bytes=data.get("estimate", 0), n_missing=5, n_selected=9
    )
    plan.directory = paths["data"] / "cache" / "bulk" / "s0002"
    monkeypatch.setattr(cli, "_fetch_plan", lambda *a, **k: plan)
    return seen


def test_sector_forwards_options_and_prints_the_run(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = patch_sector(monkeypatch, paths)
    result = invoke(
        paths,
        "sector",
        "--sector",
        "2",
        "--run-id",
        "myrun",
        "--tmag-max",
        "9.5",
        "--limit",
        "7",
        "--tic",
        "11",
        "--tic",
        "22",
        "--workers",
        "3",
    )
    assert result.exit_code == 0, result.output + result.stderr
    assert seen["sector"] == 2 and seen["run_id"] == "myrun" and seen["tmag_max"] == 9.5
    assert seen["limit"] == 7 and seen["tics"] == [11, 22] and seen["workers"] == 3
    assert seen["resume"] is False
    out = text(result)
    assert "myrun" in out and "9done" in out and "40(5abovethreshold)" in out
    assert "12.5stars/min" in out


def test_sector_defaults_and_resume(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = patch_sector(monkeypatch, paths)
    result = invoke(paths, "sector", "--sector", "2")
    assert result.exit_code == 0, result.output + result.stderr
    assert seen["run_id"] is None and seen["tics"] is None and seen["workers"] is None
    resumed = invoke(paths, "sector", "--sector", "2", "--run-id", "myrun", "--resume")
    assert resumed.exit_code == 0, resumed.output + resumed.stderr
    assert seen["resume"] is True and seen["run_id"] == "myrun"


def test_sector_resume_needs_a_run_id(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = patch_sector(monkeypatch, paths)
    result = invoke(paths, "sector", "--sector", "2", "--resume")
    assert result.exit_code == 2
    assert "--run-id" in result.output + result.stderr
    assert seen == {}


def test_sector_prints_the_download_plan_above_100_mb_and_the_limit(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_sector(monkeypatch, paths, estimate=3_000_000_000)
    result = invoke(paths, "sector", "--sector", "2", data={"max_auto_download_gb": 1.0})
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "Sector2:5of9filestofetch,about3.0GB" in out
    assert "limitedto1GBpercommand" in out
    assert "uvrunsolofetch--sector2--yes" in out


def test_sector_prints_no_plan_for_small_fetches(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_sector(monkeypatch, paths, estimate=50_000_000)
    result = invoke(paths, "sector", "--sector", "2")
    assert "filestofetch" not in text(result)


def test_sector_skips_the_plan_when_fetching_is_off(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_sector(monkeypatch, paths)
    calls: list[int] = []
    monkeypatch.setattr(cli, "_fetch_plan", lambda *a, **k: calls.append(1))
    result = invoke(paths, "sector", "--sector", "2", data={"fetch_missing": False})
    assert result.exit_code == 0, result.output + result.stderr
    assert calls == []


@pytest.mark.parametrize(
    ("data", "code"),
    [
        ({"failed": 2}, 2),
        ({"pending": 3}, 2),
        ({"paused": True, "pause_reason": "Connect the drive 'Elements' (D:)."}, 3),
        ({}, 0),
    ],
)
def test_sector_exit_codes(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch, data: dict[str, Any], code: int
) -> None:
    patch_sector(monkeypatch, paths, **data)
    result = invoke(paths, "sector", "--sector", "2", "--run-id", "myrun")
    assert result.exit_code == code, result.output + result.stderr
    if data.get("paused"):
        assert "Connectthedrive'Elements'" in text(result)
        assert "uvrunsolosector--sector2--run-idmyrun--resume" in text(result)


def test_sector_drive_error_and_interrupt(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_sector(monkeypatch, paths, raises=DriveNotConnected("Connect the drive 'Elements' (D:)"))
    result = invoke(paths, "sector", "--sector", "2")
    assert result.exit_code == 3
    patch_sector(monkeypatch, paths, raises=KeyboardInterrupt())
    interrupted = invoke(paths, "sector", "--sector", "2")
    assert interrupted.exit_code == 130
    patch_sector(monkeypatch, paths, raises=ValueError("bad"))
    failed = invoke(paths, "sector", "--sector", "2")
    assert failed.exit_code == 1


def test_sector_with_the_drive_missing_exits_3_without_running(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = patch_sector(monkeypatch, paths)
    monkeypatch.setattr(guard, "drive_status", disconnected)
    result = invoke(
        paths,
        "sector",
        "--sector",
        "2",
        "--limit",
        "5",
        "--tic",
        "11",
        "--tic",
        "22",
        "--workers",
        "3",
    )
    assert result.exit_code == 3
    out = text(result)
    assert "Connectthedrive'Elements'" in out
    assert "uvrunsolosector--sector2--limit5--tic11--tic22--workers3" in out
    assert seen == {}


def files_frame(directory: Path, n: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tic_id": np.arange(1, n + 1, dtype="int64"),
            "sector": 2,
            "file_name": [
                f"tess2018234235059-s0002-{i:016d}-0121-s_lc.fits" for i in range(1, n + 1)
            ],
            "url": [f"http://example.invalid/{i}" for i in range(1, n + 1)],
            "camera": 1,
            "ccd": 2,
            "tmag": [7.0 + i for i in range(n)],
            "ra_deg": 10.0,
            "dec_deg": -5.0,
        }
    )


def patch_tables(monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame, n_listed: int) -> None:
    monkeypatch.setattr(bulk, "sector_file_list", lambda sector, cfg, **kw: frame.copy())
    monkeypatch.setattr(
        bulk,
        "sector_target_list",
        lambda sector, cfg, **kw: pd.DataFrame({"tic_id": range(n_listed)}),
    )


def test_targets_prints_counts_and_writes_csv_and_parquet(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frame = files_frame(paths["data"])
    directory = paths["data"] / "cache" / "bulk" / "s0002"
    directory.mkdir(parents=True)
    (directory / frame["file_name"].iloc[0]).write_bytes(b"x")
    patch_tables(monkeypatch, frame, 8)
    csv_path = tmp_path / "out" / "targets.csv"
    result = invoke(paths, "targets", "--sector", "2", "--tmag-max", "10.5", "--out", str(csv_path))
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "8targetslisted,4selectedwithalight-curvefile,1ondisk,3notyetfetched" in out
    table = pd.read_csv(csv_path)
    assert list(table.columns) == [
        "tic_id",
        "tmag",
        "camera",
        "ccd",
        "ra",
        "dec",
        "file_name",
        "on_disk",
    ]
    assert (
        len(table) == 4 and bool(table["on_disk"].iloc[0]) and not table["on_disk"].iloc[1:].any()
    )
    parquet_path = tmp_path / "out" / "targets.parquet"
    again = invoke(paths, "targets", "--sector", "2", "--limit", "2", "--out", str(parquet_path))
    assert again.exit_code == 0, again.output + again.stderr
    assert len(pd.read_parquet(parquet_path)) == 2


def test_targets_without_out_prints_only_counts(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_tables(monkeypatch, files_frame(paths["data"]), 6)
    result = invoke(paths, "targets", "--sector", "2")
    assert result.exit_code == 0, result.output + result.stderr
    assert "6targetslisted" in text(result) and "wrote" not in text(result)


def test_targets_reports_a_failing_table_fetch(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(sector: int, cfg: SoloConfig, **kw: Any) -> pd.DataFrame:
        raise bulk.BulkDownloadError("sector 2", "no network")

    monkeypatch.setattr(bulk, "sector_file_list", boom)
    result = invoke(paths, "targets", "--sector", "2")
    assert result.exit_code == 1
    assert "nonetwork" in text(result)


def fake_plan_files(
    monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path], n: int = 6
) -> pd.DataFrame:
    frame = files_frame(paths["data"], n)
    patch_tables(monkeypatch, frame, n)
    return frame


def forbid_download(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def fake(*a: Any, **k: Any) -> Any:
        calls.append(1)
        raise AssertionError("download_sector must not run")

    monkeypatch.setattr(bulk, "download_sector", fake)
    return calls


def test_fetch_dry_run_prints_the_plan_and_downloads_nothing(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan_files(monkeypatch, paths)
    calls = forbid_download(monkeypatch)
    directory = paths["data"] / "cache" / "bulk" / "s0002"
    directory.mkdir(parents=True)
    result = invoke(paths, "fetch", "--sector", "2", "--dry-run", "--limit", "5")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert calls == []
    assert "dryrun,nothingisdownloaded" in out
    assert "5filesselected" in out and "alreadyondisk:0;todownload:5" in out
    assert "estimatedsize:10MB" in out or "estimatedsize:0.0GB" in out
    assert "estimatedtime:" in out and "1.5MB/s" in out
    assert ("drive:connected" in out and "freeGB" in "".join(out.split())) or "GBfree" in out
    assert "destination:" + "".join(str(directory).split()) in out
    assert "result:wouldrun" in out
    assert not list(directory.iterdir())


def test_fetch_dry_run_uses_the_size_of_files_already_on_disk(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = fake_plan_files(monkeypatch, paths, 30)
    forbid_download(monkeypatch)
    directory = paths["data"] / "cache" / "bulk" / "s0002"
    directory.mkdir(parents=True)
    for name in frame["file_name"].iloc[:25]:
        (directory / name).write_bytes(b"x" * 3_000_000)
    result = invoke(paths, "fetch", "--sector", "2", "--dry-run")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "alreadyondisk:25;todownload:5" in out
    assert "estimatedsize:15MB(3MBperfile,meanof25filesalreadyondisk)" in out


def test_fetch_dry_run_exits_3_when_the_drive_is_not_connected(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = forbid_download(monkeypatch)
    monkeypatch.setattr(guard, "drive_status", disconnected)
    result = invoke(paths, "fetch", "--sector", "2", "--dry-run")
    assert result.exit_code == 3, result.output + result.stderr
    out = text(result)
    assert "NOTCONNECTED" in out and "Elements" in out and "D:isnotconnected" in out
    assert calls == []


def test_fetch_dry_run_flags_the_ceiling_and_yes_lifts_it(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan_files(monkeypatch, paths, 12)
    forbid_download(monkeypatch)
    blocked = invoke(
        paths, "fetch", "--sector", "2", "--dry-run", data={"max_auto_download_gb": 0.01}
    )
    assert blocked.exit_code == 3, blocked.output + blocked.stderr
    assert "--yes" in text(blocked) and "wouldbeblocked(ceiling)" in text(blocked)
    confirmed = invoke(
        paths, "fetch", "--sector", "2", "--dry-run", "--yes", data={"max_auto_download_gb": 0.01}
    )
    assert confirmed.exit_code == 0, confirmed.output + confirmed.stderr
    assert "result:wouldrun" in text(confirmed)


def test_fetch_dry_run_flags_the_disk_floor(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan_files(monkeypatch, paths, 12)
    forbid_download(monkeypatch)
    monkeypatch.delenv("SOLO_DISK_FLOOR_GB", raising=False)  # this test sets the floor by file
    result = invoke(
        paths, "fetch", "--sector", "2", "--dry-run", "--yes", data={"disk_floor_gb": 1.0e9}
    )
    assert result.exit_code == 3, result.output + result.stderr
    assert "wouldbeblocked(disk_floor)" in text(result)
    assert "data.disk_floor_gb" in text(result)


def test_fetch_with_the_drive_missing_exits_3_with_the_notification_text(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = forbid_download(monkeypatch)
    monkeypatch.setattr(guard, "drive_status", disconnected)
    result = invoke(paths, "fetch", "--sector", "2", "--limit", "5")
    assert result.exit_code == 3, result.output + result.stderr
    out = text(result)
    assert "Connectthedrive'Elements'" in out
    assert "uvrunsolofetch--sector2--limit5" in out
    assert calls == []
    notes = [json.loads(line) for line in paths["notes"].read_text(encoding="utf-8").splitlines()]
    assert notes[0]["kind"] == "drive_required"
    assert "".join(notes[0]["message"].split()) in out


def test_fetch_session_is_explicit_only_with_yes(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake(sector: int, cfg: SoloConfig, manifest: Any, **kwargs: Any) -> bulk.DownloadSummary:
        seen.append(kwargs)
        return bulk.DownloadSummary(total=2, skipped=2)

    monkeypatch.setattr(bulk, "download_sector", fake)
    plain = invoke(paths, "fetch", "--sector", "2", "--limit", "2")
    assert plain.exit_code == 0, plain.output + plain.stderr
    assert seen[0]["guard"].explicit is False
    assert seen[0]["resume_hint"] == "uv run solo fetch --sector 2 --limit 2"
    assert seen[0]["guard"].resume_hint.endswith("--yes")
    confirmed = invoke(paths, "fetch", "--sector", "2", "--limit", "2", "--yes")
    assert confirmed.exit_code == 0, confirmed.output + confirmed.stderr
    assert seen[1]["guard"].explicit is True
    assert seen[1]["resume_hint"].endswith("--yes")


def test_fetch_blocked_by_the_ceiling_prints_the_plan_and_exits_3(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(sector: int, cfg: SoloConfig, manifest: Any, **kwargs: Any) -> bulk.DownloadSummary:
        return bulk.DownloadSummary(
            total=12,
            blocked="ceiling",
            aborted="Automatic downloads for Sector 2 light curves would exceed the limit of 2.0 GB",
        )

    monkeypatch.setattr(bulk, "download_sector", fake)
    fake_plan_files(monkeypatch, paths, 12)
    result = invoke(paths, "fetch", "--sector", "2")
    assert result.exit_code == 3, result.output + result.stderr
    out = text(result)
    assert "wouldexceedthelimitof2.0GB" in out
    assert "12of12filestofetch" in out
    assert "confirmitwith:uvrunsolofetch--sector2--yes" in out


def test_fetch_drive_lost_mid_run_exits_3(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    error = DriveNotConnected(
        "Connect the drive 'Elements' (D:) and run: uv run solo fetch", label="Elements"
    )

    def fake(sector: int, cfg: SoloConfig, manifest: Any, **kwargs: Any) -> bulk.DownloadSummary:
        return bulk.DownloadSummary(total=9, downloaded=3, aborted=str(error), drive_error=error)

    monkeypatch.setattr(bulk, "download_sector", fake)
    result = invoke(paths, "fetch", "--sector", "2")
    assert result.exit_code == 3, result.output + result.stderr
    assert "sector2:3downloaded" in text(result)
    assert "Connectthedrive'Elements'(D:)" in text(result)


def test_fetch_raising_drive_error_exits_3(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(*a: Any, **k: Any) -> Any:
        raise DriveNotConnected("Connect the drive 'Elements' (D:)", label="Elements")

    monkeypatch.setattr(bulk, "download_sector", fake)
    result = invoke(paths, "fetch", "--sector", "2")
    assert result.exit_code == 3
    assert "Connectthedrive'Elements'" in text(result)


class _Handler(BaseHTTPRequestHandler):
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
def archive(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    _Handler.routes = {}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setattr(bulk, "BULK_SCRIPT_URL", f"{root}/script.sh")
    monkeypatch.setattr(bulk, "TARGET_LIST_URL", f"{root}/targets.csv")
    yield root
    httpd.shutdown()
    httpd.server_close()


def fits_bytes() -> bytes:
    from astropy.io import fits

    table = fits.BinTableHDU.from_columns(
        [fits.Column(name="TIME", format="D", array=np.arange(40, dtype=np.float64))]
    )
    buffer = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(buffer)
    return buffer.getvalue()


def publish(root: str, tics: list[int]) -> list[str]:
    names = [f"tess2018234235059-s0002-{t:016d}-0121-s_lc.fits" for t in tics]
    lines = [f"curl -C - -L -o {n} {root}/files/{n}" for n in names]
    _Handler.routes["/script.sh"] = ("#!/bin/sh\n" + "\n".join(lines) + "\n").encode()
    rows = "\n".join(f"{t},1,1,{8.0 + i},10.0,-5.0" for i, t in enumerate(tics))
    _Handler.routes["/targets.csv"] = (
        "# list\nTICID,Camera,CCD,Tmag,RA,Dec\n" + rows + "\n"
    ).encode()
    for n in names:
        _Handler.routes[f"/files/{n}"] = fits_bytes()
    return names


def test_fetch_stops_at_the_ceiling_without_yes_then_downloads_with_yes(
    paths: dict[str, Path], archive: str
) -> None:
    names = publish(archive, [11, 22, 33])
    directory = paths["data"] / "cache" / "bulk" / "s0002"
    limit = {"max_auto_download_gb": 0.005}
    dry = invoke(paths, "fetch", "--sector", "2", "--dry-run", data=limit)
    assert dry.exit_code == 3, dry.output + dry.stderr
    assert "--yes" in text(dry) and "wouldbeblocked(ceiling)" in text(dry)
    blocked = invoke(paths, "fetch", "--sector", "2", data=limit)
    assert blocked.exit_code == 3, blocked.output + blocked.stderr
    out = text(blocked)
    assert "exceedthelimit" in out and "3of3filestofetch" in out
    assert "confirmitwith:uvrunsolofetch--sector2--yes" in out
    assert not list(directory.glob("*_lc.fits"))
    kinds = [
        json.loads(line)["kind"] for line in paths["notes"].read_text(encoding="utf-8").splitlines()
    ]
    assert "download_blocked" in kinds
    confirmed = invoke(paths, "fetch", "--sector", "2", "--yes", data=limit)
    assert confirmed.exit_code == 0, confirmed.output + confirmed.stderr
    assert "sector2:3downloaded" in text(confirmed)
    assert sorted(p.name for p in directory.glob("*_lc.fits")) == sorted(names)
    kinds = [
        json.loads(line)["kind"] for line in paths["notes"].read_text(encoding="utf-8").splitlines()
    ]
    assert "download_started" in kinds and "download_finished" in kinds


def test_fetch_prints_the_plan_line_when_the_tables_are_cached(
    paths: dict[str, Path], archive: str
) -> None:
    publish(archive, [11, 22, 33])
    first = invoke(paths, "fetch", "--sector", "2", "--limit", "1")
    assert first.exit_code == 0, first.output + first.stderr
    assert "filestofetch" not in text(first)
    second = invoke(paths, "fetch", "--sector", "2")
    assert second.exit_code == 0, second.output + second.stderr
    assert "Sector2:2of3filestofetch" in text(second)
    assert "sector2:2downloaded,1alreadypresent" in text(second)


def test_drive_command_connected_and_disconnected(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    connected = invoke(paths, "drive")
    assert connected.exit_code == 0, connected.output + connected.stderr
    out = text(connected)
    assert "drive:connected" in out and "datadir".replace("dir", "root") in out
    assert "freespace:" in out and "notifications:" in out
    assert "".join(str(paths["notes"]).split()) in out
    monkeypatch.setattr(guard, "drive_status", disconnected)
    missing = invoke(paths, "drive")
    assert missing.exit_code == 3, missing.output + missing.stderr
    out = text(missing)
    assert "NOTCONNECTED" in out and "expectedlabel:Elements" in out
    assert "D:isnotconnected" in out


def test_drive_command_shows_the_found_label(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def status(cfg: SoloConfig) -> DriveStatus:
        return DriveStatus(True, cfg.data.root, "Elements", "Elements", 123.4, "")

    monkeypatch.setattr(guard, "drive_status", status)
    result = invoke(paths, "drive")
    assert result.exit_code == 0
    out = text(result)
    assert "expectedlabel:Elements" in out and "foundlabel:Elements" in out
    assert "freespace:123.4GB" in out


def test_notifications_prints_the_tail(paths: dict[str, Path]) -> None:
    cfg = cfg_of(paths)
    notify(cfg, "download_started", "Downloading Sector 2", "15,994 files to D:", level="info")
    notify(cfg, "drive_required", "Connect the drive", "Connect 'Elements'", level="action_needed")
    notify(cfg, "job_paused", "Paused", "Resume it", level="action_needed")
    result = invoke(paths, "notifications", "--tail", "2")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "drive_required" in out and "job_paused" in out and "download_started" not in out
    everything = invoke(paths, "notifications")
    assert "download_started" in text(everything)
    assert "Downloading Sector 2." in everything.output.replace(
        "\n", " "
    ) or "DownloadingSector2" in text(everything)


def test_notifications_without_a_file(paths: dict[str, Path]) -> None:
    result = invoke(paths, "notifications")
    assert result.exit_code == 0
    assert "nonotificationsyet" in text(result)


def test_notifications_follow_prints_new_entries_until_interrupted(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cfg_of(paths)
    notify(cfg, "download_started", "Old one", "before following")
    ticks: list[float] = []

    def fake_sleep(seconds: float) -> None:
        ticks.append(seconds)
        if len(ticks) == 1:
            notify(cfg, "download_finished", "New one", "while following")
            return
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", fake_sleep)
    result = invoke(paths, "notifications", "--follow", "--tail", "5")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert out.index("Oldone") < out.index("Newone")
    assert out.count("Newone") == 1 and len(ticks) == 2


def test_calibrate_forwards_and_prints_the_key_numbers(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    seen: dict[str, Any] = {}

    def fake(run_dir: RunDir, cfg: SoloConfig) -> dict[str, Any]:
        seen["run_id"] = run_dir.run_id
        return {
            "sector": 2,
            "n_stars": 15000,
            "target_fa_per_star": 0.001,
            "current_threshold": 7.0,
            "recommended_threshold": 7.5,
            "fa_at_current": 0.0023,
            "n_real_above_current": 400,
            "n_inverted_above_current": 35,
            "files": {"png": paths["data"] / "curve.png"},
        }

    monkeypatch.setattr("solo.calibration.calibrate", fake)
    result = invoke(paths, "calibrate", "--run-id", "run1")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert seen["run_id"] == "run1"
    assert "15000stars" in out and "400realand35invertedevents" in out
    assert "recommendedthreshold7.5" in out and "curve.png" in out


def test_calibrate_without_a_recommendation(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    monkeypatch.setattr(
        "solo.calibration.calibrate",
        lambda run_dir, cfg: {
            "sector": 2,
            "n_stars": 10,
            "target_fa_per_star": 0.001,
            "current_threshold": 7.0,
            "recommended_threshold": None,
            "fa_at_current": 0.1,
            "n_real_above_current": 1,
            "n_inverted_above_current": 1,
        },
    )
    result = invoke(paths, "calibrate", "--run-id", "run1")
    assert result.exit_code == 0
    assert "nothresholdonthegridreaches0.001" in text(result)


def test_calibrate_failure_exits_1(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    make_run(paths)

    def fail(run_dir: RunDir, cfg: SoloConfig) -> dict[str, Any]:
        raise ValueError("no star has status 'ok'")

    monkeypatch.setattr("solo.calibration.calibrate", fail)
    result = invoke(paths, "calibrate", "--run-id", "run1")
    assert result.exit_code == 1 and "nostarhasstatus'ok'" in text(result)


def test_recover_forwards_and_prints_the_key_numbers(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    monkeypatch.setattr(
        "solo.recovery.recover_tois",
        lambda run_dir, cfg: {
            "sector": 2,
            "n_tois_in_sector": 40,
            "n_transits": 50,
            "n_recovered": 30,
            "recovered_fraction": 0.6,
            "n_below_threshold": 5,
            "n_missed": 15,
            "misses_by_reason": {"depth_below_noise": 10, "transit_in_gap": 5, "other": 0},
            "files": {"csv": paths["data"] / "toi_recovery.csv"},
        },
    )
    result = invoke(paths, "recover", "--run-id", "run1")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "40TOIsinthesector,50transits" in out
    assert "recovered30(60.0%)" in out and "5morebelowthreshold" in out
    assert "missesbyreason:depth_below_noise10,transit_in_gap5" in out and "other0" not in out


def test_recover_prints_no_misses_line_when_nothing_was_missed(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    monkeypatch.setattr(
        "solo.recovery.recover_tois",
        lambda run_dir, cfg: {
            "sector": 2,
            "n_tois_in_sector": 5,
            "n_transits": 0,
            "n_recovered": 0,
            "recovered_fraction": None,
            "n_below_threshold": 0,
            "n_missed": 0,
            "misses_by_reason": {"depth_below_noise": 0, "other": 0},
        },
    )
    result = invoke(paths, "recover", "--run-id", "run1")
    assert result.exit_code == 0, result.output + result.stderr
    out = text(result)
    assert "recovered0(n/a)" in out and "missesbyreason" not in out


def test_recover_failure_exits_1(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    make_run(paths)

    def fail(run_dir: RunDir, cfg: SoloConfig) -> dict[str, Any]:
        raise RuntimeError("TOI table unavailable")

    monkeypatch.setattr("solo.recovery.recover_tois", fail)
    result = invoke(paths, "recover", "--run-id", "run1")
    assert result.exit_code == 1 and "TOItableunavailable" in text(result)


def test_report_forwards_options_and_prints_the_headline(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = make_run(paths)
    seen: dict[str, Any] = {}

    def fake(rd: RunDir, cfg: SoloConfig, **kwargs: Any) -> dict[str, Path]:
        seen.update(kwargs)
        summary = {
            "sector": 2,
            "n_processed": 14000,
            "n_failed": 3,
            "n_no_data": 7,
            "n_raw_events": 900,
            "snr_threshold": 7.0,
            "vetted": True,
            "n_rejected": 800,
            "n_known": 10,
            "n_survivors": 90,
            "n_novel_survivors": 60,
            "kill_fraction": 0.888,
            "n_rejected_by_test": {"shape": 500, "centroid": 300},
            "calibration": None,
            "recovery": {"n_transits": 1},
        }
        rd.summary_path.write_text(json.dumps(summary), encoding="utf-8")
        return {"summary": rd.summary_path, "survivors": rd.root / "survivors.csv"}

    monkeypatch.setattr("solo.report.write_report", fake)
    result = invoke(paths, "report", "--run-id", "run1", "--no-figures", "--max-figures", "5")
    assert result.exit_code == 0, result.output + result.stderr
    assert seen == {"figures": False, "max_figures": 5}
    out = text(result)
    assert "14000starssearched" in out and "900eventsaboveSNR7.0" in out
    assert "rejected800,known10,survivors90(60withoutaSPOCTCE)" in out
    assert "killfraction88.8%" in out and "shape500,centroid300" in out
    assert "calibration:notavailable(run:uvrunsolocalibrate--run-idrun1)" in out
    assert "recovery:notavailable" not in out
    assert "survivors:" in out and run_dir.summary_path.name in out


def test_report_without_vetting_points_to_the_vet_command(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)

    def fake(rd: RunDir, cfg: SoloConfig, **kwargs: Any) -> dict[str, Path]:
        rd.summary_path.write_text(json.dumps({"vetted": False, "sector": 2}), encoding="utf-8")
        return {"summary": rd.summary_path}

    monkeypatch.setattr("solo.report.write_report", fake)
    result = invoke(paths, "report", "--run-id", "run1")
    assert result.exit_code == 0
    assert "novettingresultsyet" in text(result) and "uvrunsolovet--run-idrun1" in text(result)


def test_report_failure_exits_1(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    make_run(paths)

    def fail(rd: RunDir, cfg: SoloConfig, **kwargs: Any) -> dict[str, Path]:
        raise FileNotFoundError("s3_events.parquet not found")

    monkeypatch.setattr("solo.report.write_report", fail)
    result = invoke(paths, "report", "--run-id", "run1")
    assert result.exit_code == 1 and "s3_events.parquetnotfound" in text(result)


@pytest.mark.parametrize("command", ["calibrate", "recover", "report"])
def test_run_commands_need_a_run_id_and_an_existing_run(
    paths: dict[str, Path], command: str
) -> None:
    assert invoke(paths, command).exit_code == 2
    result = invoke(paths, command, "--run-id", "missing")
    assert result.exit_code == 1
    assert "notfound" in text(result)


def last_note(paths: dict[str, Path]) -> dict[str, Any]:
    lines = paths["notes"].read_text(encoding="utf-8").splitlines()
    return dict(json.loads(lines[-1]))


def promising_frame(rows: int) -> Any:
    import pandas as pd

    return pd.DataFrame(
        {
            "event_id": ["9-S002-01", "8-S002-01"][:rows],
            "tic_id": [9, 8][:rows],
            "duration_h": [3.5, 2.0][:rows],
            "snr_emp": [23.0, 11.0][:rows],
            "grade": ["A", "B"][:rows],
            "description": ["a", "b"][:rows],
        }
    )


def test_the_finished_popup_names_the_number_of_leads_and_the_best_one(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts())
    monkeypatch.setattr("solo.report.promising_for_run", lambda run_dir, cfg: promising_frame(2))
    result = invoke(paths, "vet", "--run-id", "run1")
    assert result.exit_code == 0, result.output + result.stderr
    note = last_note(paths)
    assert note["kind"] == "vet_finished"
    assert (
        "2 possible leads, the best is TIC 9 (3.5-hour dip, signal-to-noise 23, grade A)."
        in note["message"]
    )
    assert "3 rejected" in note["message"] and "2 still standing" in note["message"]
    assert "Next: uv run solo report --run-id run1" in note["message"]


def test_the_finished_popup_says_plainly_when_there_are_no_leads(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts())
    monkeypatch.setattr("solo.report.promising_for_run", lambda run_dir, cfg: promising_frame(0))
    invoke(paths, "vet", "--run-id", "run1")
    assert "No possible leads." in last_note(paths)["message"]


def test_vet_tells_the_owner_that_findings_follow_the_status_line(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    make_run(paths)
    patch_vet(monkeypatch, fake_counts())
    out = text(invoke(paths, "vet", "--run-id", "run1"))
    assert "plainsummaryofwhathasbeenfoundsofar" in out
