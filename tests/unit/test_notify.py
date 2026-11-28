from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from solo import notify as notify_module
from solo.config import SoloConfig
from solo.notify import (
    TOAST_SCRIPT,
    Notification,
    notifications_path,
    notify,
    read_notifications,
)
from ulid import ULID


@pytest.fixture(autouse=True)
def _no_ambient_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(notify_module.NOTIFY_PATH_ENV, raising=False)
    monkeypatch.delenv(notify_module.NOTIFY_DESKTOP_ENV, raising=False)


@pytest.fixture
def sink(cfg: SoloConfig, tmp_path: Path) -> SoloConfig:
    cfg.notify.path = tmp_path / "state" / "notifications.jsonl"
    cfg.notify.desktop = False
    return cfg


def lines(cfg: SoloConfig) -> list[bytes]:
    return notifications_path(cfg).read_bytes().split(b"\n")[:-1]


def test_notify_appends_one_utf8_json_line_with_lf(sink: SoloConfig) -> None:
    note = notify(sink, "download_started", "Downloading", "15,994 files, 32 GB", files=15994)
    raw = notifications_path(sink).read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    assert raw.count(b"\n") == 1
    record = json.loads(raw.decode("utf-8"))
    assert record == note.as_dict()
    assert record["level"] == "info" and record["kind"] == "download_started"
    assert record["payload"] == {"files": 15994}


def test_ids_are_ulids_and_unique(sink: SoloConfig) -> None:
    ids = [notify(sink, "k", "t", "m").id for _ in range(50)]
    assert len(set(ids)) == 50
    assert all(ULID.from_str(i) for i in ids)


def test_unicode_text_round_trips(sink: SoloConfig) -> None:
    notify(sink, "k", "Laufwerk überprüfen", "café – 源")
    raw = notifications_path(sink).read_bytes()
    assert "café".encode() in raw
    (note,) = read_notifications(sink)
    assert note.title == "Laufwerk überprüfen" and note.message == "café – 源"


def test_disabled_notifications_are_a_no_op(sink: SoloConfig) -> None:
    sink.notify.enabled = False
    note = notify(sink, "k", "t", "m")
    assert isinstance(note, Notification)
    assert not notifications_path(sink).exists()
    assert read_notifications(sink) == []


def test_unknown_level_falls_back_to_info(sink: SoloConfig) -> None:
    assert notify(sink, "k", "t", "m", level="shout").level == "info"
    assert notify(sink, "k", "t", "m", level="action_needed").level == "action_needed"


def test_payload_is_made_json_safe(sink: SoloConfig, tmp_path: Path) -> None:
    notify(
        sink,
        "k",
        "t",
        "m",
        nan=float("nan"),
        path=tmp_path / "x",
        scalar=np.float64(1.5),
        count=np.int64(7),
        nested={"a": [1, (2, 3)], "b": {1, 2}},
        weird=object(),
    )
    (record,) = (json.loads(line) for line in lines(sink))
    payload = record["payload"]
    assert payload["nan"] is None
    assert payload["path"] == str(tmp_path / "x")
    assert payload["scalar"] == 1.5 and payload["count"] == 7
    assert payload["nested"]["a"] == [1, [2, 3]]
    assert sorted(payload["nested"]["b"]) == [1, 2]
    assert isinstance(payload["weird"], str)
    assert not any(isinstance(v, float) and math.isnan(v) for v in payload.values())


def test_very_long_text_is_truncated(sink: SoloConfig) -> None:
    note = notify(sink, "k", "t" * 5000, "m" * 5000)
    assert len(note.title) <= 2000 and len(note.message) <= 2000


def test_notify_never_raises_when_the_path_is_a_directory(sink: SoloConfig, tmp_path: Path) -> None:
    sink.notify.path = tmp_path
    note = notify(sink, "k", "t", "m")
    assert note.kind == "k"


def test_notify_never_raises_when_the_parent_is_a_file(sink: SoloConfig, tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    sink.notify.path = blocker / "notifications.jsonl"
    assert notify(sink, "k", "t", "m").kind == "k"
    assert read_notifications(sink) == []


def test_notify_never_raises_when_everything_fails(
    sink: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(notify_module, "_write_note", boom)
    monkeypatch.setattr(notify_module, "_show_note", boom)
    monkeypatch.setattr(notify_module, "_log_note", boom)
    assert notify(sink, "k", "t", "m").kind == "k"


def test_notify_logs_through_the_logger(sink: SoloConfig, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        notify(sink, "drive_required", "Connect", "plug it in", level="action_needed")
    assert "drive_required" in caplog.text and "plug it in" in caplog.text


def test_path_precedence_config_then_environment_then_home(
    cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(notify_module, "_scratch_root", lambda cfg: False)
    assert notifications_path(cfg) == tmp_path / "home" / ".solo" / "notifications.jsonl"
    monkeypatch.setenv(notify_module.NOTIFY_PATH_ENV, str(tmp_path / "env.jsonl"))
    assert notifications_path(cfg) == tmp_path / "env.jsonl"
    cfg.notify.path = tmp_path / "cfg.jsonl"
    assert notifications_path(cfg) == tmp_path / "cfg.jsonl"


def test_default_path_is_not_under_the_data_root(
    cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cfg.data.root not in notifications_path(cfg).parents
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "other"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert cfg.data.root not in notifications_path(cfg).parents


def test_a_data_root_inside_the_temp_directory_is_a_scratch_root(
    cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    assert notify_module._scratch_root(cfg) is True
    expected = Path(cfg.data.root).resolve().parent / "notifications.jsonl"
    assert notifications_path(cfg) == expected
    notify(cfg, "k", "t", "m")
    assert expected.is_file() and not (tmp_path / "home").exists()


def test_a_data_root_outside_the_temp_directory_is_not_a_scratch_root(
    cfg: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "somewhere_else"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert notify_module._scratch_root(cfg) is False
    assert notifications_path(cfg) == tmp_path / "home" / ".solo" / "notifications.jsonl"
    cfg.data.data_dir = tmp_path / "somewhere_else"
    assert notify_module._scratch_root(cfg) is True


def test_read_notifications_tail_and_since(sink: SoloConfig) -> None:
    made = [notify(sink, "k", f"t{i}", f"m{i}") for i in range(6)]
    assert [n.id for n in read_notifications(sink)] == [n.id for n in made]
    assert [n.title for n in read_notifications(sink, tail=2)] == ["t4", "t5"]
    assert read_notifications(sink, tail=0) == []
    after = read_notifications(sink, since_id=made[2].id)
    assert [n.title for n in after] == ["t3", "t4", "t5"]
    assert [n.title for n in read_notifications(sink, since_id=made[2].id, tail=1)] == ["t5"]
    assert read_notifications(sink, since_id=made[-1].id) == []


def test_since_id_unknown_to_the_file_compares_ids(sink: SoloConfig) -> None:
    made = [notify(sink, "k", f"t{i}", "m") for i in range(3)]
    older = "0" * 26
    assert len(read_notifications(sink, since_id=older)) == 3
    newer = "Z" * 26
    assert read_notifications(sink, since_id=newer) == []
    assert made


def test_read_skips_malformed_and_partial_lines(sink: SoloConfig) -> None:
    notify(sink, "k", "first", "m")
    path = notifications_path(sink)
    with open(path, "ab") as handle:
        handle.write(b"not json at all\n")
        handle.write(b'{"id": "x"}\n')
        handle.write(b"[1, 2, 3]\n")
        handle.write(b"\xff\xfe broken bytes\n")
        handle.write(b'{"id": "partial", "ts"')
    notify(sink, "k", "second", "m")
    assert [n.title for n in read_notifications(sink)] == ["first", "second"]


def test_reading_a_huge_file_keeps_only_the_newest_whole_lines(
    sink: SoloConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    made = [notify(sink, "k", f"t{i}", "x" * 200) for i in range(40)]
    size = notifications_path(sink).stat().st_size
    monkeypatch.setattr(notify_module, "MAX_READ_BYTES", size // 4)
    with caplog.at_level("WARNING"):
        kept = read_notifications(sink)
    assert "notify.read_truncated" in caplog.text
    assert 5 <= len(kept) < 15
    assert [n.id for n in kept] == [n.id for n in made[-len(kept) :]]
    assert [n.id for n in read_notifications(sink, tail=2)] == [made[-2].id, made[-1].id]


def test_read_without_a_file_is_empty(sink: SoloConfig) -> None:
    assert read_notifications(sink) == []
    assert read_notifications(sink, tail=3, since_id="abc") == []


def test_concurrent_threads_write_whole_lines(sink: SoloConfig) -> None:
    n_threads, per_thread = 8, 40
    text = "x" * 3000

    def work(index: int) -> None:
        for i in range(per_thread):
            notify(sink, "k", f"thread {index}", f"{i} {text}", index=index, i=i)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    raw = lines(sink)
    assert len(raw) == n_threads * per_thread
    records = [json.loads(line) for line in raw]
    seen = {(r["payload"]["index"], r["payload"]["i"]) for r in records}
    assert len(seen) == n_threads * per_thread


CHILD_PROGRAM = (
    "import sys\n"
    "from solo.config import load_config\n"
    "from solo.notify import notify\n"
    "cfg = load_config()\n"
    "cfg.notify.desktop = False\n"
    "worker = int(sys.argv[1])\n"
    "for i in range(int(sys.argv[2])):\n"
    "    notify(cfg, 'k', 'child', str(i) + ' ' + 'y' * 2500, worker=worker, i=i)\n"
)


def test_concurrent_processes_write_whole_lines(
    sink: SoloConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(notify_module.NOTIFY_PATH_ENV, str(notifications_path(sink)))
    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path / "child_data"))
    n_procs, per_proc = 4, 60
    children = [
        subprocess.Popen(
            [sys.executable, "-c", CHILD_PROGRAM, str(k), str(per_proc)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for k in range(n_procs)
    ]
    for child in children:
        assert child.wait(timeout=180) == 0
    raw = lines(sink)
    assert len(raw) == n_procs * per_proc
    records = [json.loads(line) for line in raw]
    assert {(r["payload"]["worker"], r["payload"]["i"]) for r in records} == {
        (k, i) for k in range(n_procs) for i in range(per_proc)
    }


@pytest.fixture
def desktop(sink: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    shown: list[tuple[str, str]] = []

    def launcher(title: str, message: str) -> bool:
        shown.append((title, message))
        return True

    sink.notify.desktop = True
    monkeypatch.setattr(notify_module, "_scratch_root", lambda cfg: False)
    monkeypatch.setattr(notify_module, "_is_windows", lambda: True)
    monkeypatch.setattr(notify_module, "_interactive_desktop", lambda: True)
    monkeypatch.setattr(notify_module, "_launch_toast", launcher)
    return shown


def test_desktop_sink_shows_a_toast_when_everything_allows_it(
    sink: SoloConfig, desktop: list[tuple[str, str]]
) -> None:
    notify(sink, "drive_required", "Connect the drive 'Elements'", "Plug it in")
    assert desktop == [("Connect the drive 'Elements'", "Plug it in")]
    assert len(read_notifications(sink)) == 1


def test_desktop_sink_is_skipped_when_disabled_in_the_config(
    sink: SoloConfig, desktop: list[tuple[str, str]]
) -> None:
    sink.notify.desktop = False
    notify(sink, "k", "t", "m")
    assert desktop == []


@pytest.mark.parametrize("value", ["0", "false", "No", "OFF"])
def test_desktop_sink_is_skipped_by_the_environment_switch(
    sink: SoloConfig,
    desktop: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setenv(notify_module.NOTIFY_DESKTOP_ENV, value)
    notify(sink, "k", "t", "m")
    assert desktop == []


def test_desktop_sink_is_skipped_for_a_scratch_root_unless_forced(
    sink: SoloConfig,
    desktop: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(notify_module, "_scratch_root", lambda cfg: True)
    notify(sink, "k", "t", "m")
    assert desktop == []
    monkeypatch.setenv(notify_module.NOTIFY_DESKTOP_ENV, "1")
    notify(sink, "k", "t2", "m2")
    assert desktop == [("t2", "m2")]


def test_desktop_sink_is_skipped_off_windows(
    sink: SoloConfig, desktop: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notify_module, "_is_windows", lambda: False)
    notify(sink, "k", "t", "m")
    assert desktop == []


def test_desktop_sink_is_skipped_without_an_interactive_desktop(
    sink: SoloConfig, desktop: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notify_module, "_interactive_desktop", lambda: False)
    notify(sink, "k", "t", "m")
    assert desktop == []


def test_desktop_sink_is_skipped_when_notifications_are_disabled(
    sink: SoloConfig, desktop: list[tuple[str, str]]
) -> None:
    sink.notify.enabled = False
    notify(sink, "k", "t", "m")
    assert desktop == []


def test_failing_launcher_does_not_stop_the_file_sink(
    sink: SoloConfig, desktop: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(title: str, message: str) -> bool:
        raise OSError("no shell")

    monkeypatch.setattr(notify_module, "_launch_toast", broken)
    note = notify(sink, "k", "t", "m")
    assert [n.id for n in read_notifications(sink)] == [note.id]


def test_launcher_that_reports_failure_is_tolerated(
    sink: SoloConfig, desktop: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(notify_module, "_launch_toast", lambda title, message: False)
    notify(sink, "k", "t", "m")
    assert len(read_notifications(sink)) == 1


class FakeProcess:
    def __init__(self, args: list[str], **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


def test_launcher_passes_text_through_the_environment_not_the_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeProcess] = []

    def popen(args: list[str], **kwargs: Any) -> FakeProcess:
        process = FakeProcess(args, **kwargs)
        created.append(process)
        return process

    monkeypatch.setattr(notify_module, "_powershell", lambda: "powershell.exe")
    monkeypatch.setattr(subprocess, "Popen", popen)
    title = "Title with 'quotes' and $(Get-Date)"
    message = 'Message "with" `ticks` and\nnewlines'
    assert notify_module._launch_toast(title, message) is True
    (process,) = created
    command = process.args
    assert command[0] == "powershell.exe"
    assert "-NoProfile" in command and "-NonInteractive" in command
    encoded = command[command.index("-EncodedCommand") + 1]
    import base64

    assert base64.b64decode(encoded).decode("utf-16-le") == TOAST_SCRIPT
    assert title not in TOAST_SCRIPT and "Get-Date" not in TOAST_SCRIPT
    env = process.kwargs["env"]
    assert env[notify_module.TOAST_TITLE_ENV] == title
    assert env[notify_module.TOAST_MESSAGE_ENV] == message
    assert process.kwargs["stdin"] is subprocess.DEVNULL
    assert process.kwargs.get("shell", False) is False


def test_launcher_without_powershell_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notify_module, "_powershell", lambda: None)
    assert notify_module._launch_toast("t", "m") is False


def test_launcher_truncates_long_text(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[FakeProcess] = []
    monkeypatch.setattr(notify_module, "_powershell", lambda: "powershell.exe")
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda args, **kwargs: created.append(FakeProcess(args, **kwargs)) or created[-1],
    )
    notify_module._launch_toast("t" * 1000, "m" * 5000)
    env = created[0].kwargs["env"]
    assert len(env[notify_module.TOAST_TITLE_ENV]) == notify_module.TOAST_TITLE_CHARS
    assert len(env[notify_module.TOAST_MESSAGE_ENV]) == notify_module.TOAST_MESSAGE_CHARS


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell only")
def test_toast_script_parses_without_errors(tmp_path: Path) -> None:
    executable = shutil.which("powershell")
    if executable is None:
        pytest.skip("powershell is not installed")
    script = tmp_path / "toast.ps1"
    script.write_text(TOAST_SCRIPT, encoding="utf-8", newline="\n")
    probe = (
        "$tokens = $null; $errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', "
        "[ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { $_.Message }; exit 1 }; exit 0"
    )
    result = subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", "-Command", probe],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_toast_script_reads_text_only_from_the_environment() -> None:
    assert "$env:SOLO_TOAST_TITLE" in TOAST_SCRIPT and "$env:SOLO_TOAST_MESSAGE" in TOAST_SCRIPT
    assert notify_module.TOAST_TITLE_ENV == "SOLO_TOAST_TITLE"
    assert notify_module.TOAST_MESSAGE_ENV == "SOLO_TOAST_MESSAGE"
    assert "Invoke-Expression" not in TOAST_SCRIPT and "iex " not in TOAST_SCRIPT
