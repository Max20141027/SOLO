"""SOLO's window icon and its place on the Windows taskbar."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import solo.app
from solo.app import desktop, taskbar

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")
not_windows = pytest.mark.skipif(os.name == "nt", reason="the do-nothing path of other systems")

_MAKE = r"""
param([string]$spec)
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($item in (Get-Content -LiteralPath $spec -Raw | ConvertFrom-Json)) {
  $lnk = $shell.CreateShortcut($item.path)
  $lnk.TargetPath = $item.target
  $lnk.Arguments = $item.arguments
  $lnk.WorkingDirectory = $item.folder
  $lnk.IconLocation = $item.icon + ',0'
  $lnk.Description = $item.tip
  $lnk.Save()
}
"""

_READ = r"""
param([string]$path)
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
@{ target = $lnk.TargetPath; arguments = $lnk.Arguments; folder = $lnk.WorkingDirectory;
   icon = $lnk.IconLocation; tip = $lnk.Description } | ConvertTo-Json -Compress
"""


def _powershell(tmp_path: Path, name: str, script: str, arg: str) -> str:
    file = tmp_path / name
    file.write_text(script, encoding="utf-8-sig")
    start = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    done = subprocess.run(
        [*start, "-File", str(file), arg],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout


def _install(tmp_path: Path, name: str) -> dict[str, str]:
    """A made-up installed copy: just the files a shortcut points at."""
    root = tmp_path / name
    python = root / "python" / "pythonw.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (root / "solo.ico").write_bytes(b"")
    return {"root": str(root), "python": str(python), "icon": str(root / "solo.ico")}


def _links(tmp_path: Path, folder: Path, copy: dict[str, str]) -> list[dict[str, str]]:
    folder.mkdir(parents=True, exist_ok=True)
    launcher = str(Path(copy["root"]) / "app" / "solo" / "app" / "launcher.py")
    items = [
        {
            "path": str(folder / name),
            "target": copy["python"],
            "arguments": f'-I "{launcher}"{extra}',
            "folder": copy["root"],
            "icon": copy["icon"],
            "tip": tip,
        }
        for name, extra, tip in (
            ("SOLO.lnk", "", "SOLO single-transit search"),
            ("SOLO (example stars).lnk", " --demo", "SOLO with made-up example stars"),
        )
    ]
    spec = tmp_path / f"{folder.name}.json"
    spec.write_text(json.dumps(items), encoding="utf-8")
    _powershell(tmp_path, "make.ps1", _MAKE, str(spec))
    return items


def test_the_two_ids_are_valid_and_different() -> None:
    assert taskbar.app_id(False) == taskbar.APP_ID
    assert taskbar.app_id(True) == taskbar.EXAMPLES_APP_ID != taskbar.APP_ID
    for value in (taskbar.APP_ID, taskbar.EXAMPLES_APP_ID):
        assert " " not in value and len(value) <= 128


def test_the_icon_file_ships_inside_the_package() -> None:
    icon = Path(solo.app.__file__).with_name("solo.ico")
    assert icon.is_file() and icon.read_bytes()[:4] == b"\x00\x00\x01\x00"


def test_the_window_gets_solos_icon_on_windows_only() -> None:
    icon = desktop._window_icon()
    if os.name == "nt":
        assert icon is not None and Path(icon).name == "solo.ico" and Path(icon).is_file()
    else:
        assert icon is None


def test_the_window_is_started_with_the_icon_and_the_id_is_claimed_first() -> None:
    text = Path(desktop.__file__).read_text(encoding="utf-8")
    assert "icon=_window_icon()" in text
    assert text.index("claim(args.demo, install_dir())") < text.index("_show(f")


@not_windows
def test_everything_does_nothing_off_windows(tmp_path: Path) -> None:
    assert taskbar.set_process_app_id(taskbar.APP_ID) is False
    assert taskbar.link_folders() == []
    assert taskbar.stamp_shortcuts(tmp_path, [tmp_path]) == []
    assert taskbar.link_app_id(tmp_path / "SOLO.lnk") is None
    taskbar.claim(False, tmp_path)


@windows_only
def test_shortcuts_of_this_copy_get_the_id_and_keep_everything_else(tmp_path: Path) -> None:
    mine, other = _install(tmp_path, "SOLO"), _install(tmp_path, "SOLO2")
    menu, desk = tmp_path / "menu", tmp_path / "desk"
    made = _links(tmp_path, menu, mine)
    _links(tmp_path, desk, other)
    assert taskbar.link_app_id(menu / "SOLO.lnk") is None

    changed = taskbar.stamp_shortcuts(Path(mine["root"]), [menu, desk, tmp_path / "missing"])

    assert sorted(p.name for p in changed) == ["SOLO (example stars).lnk", "SOLO.lnk"]
    assert all(p.parent == menu for p in changed)
    assert taskbar.link_app_id(menu / "SOLO.lnk") == taskbar.APP_ID
    assert taskbar.link_app_id(menu / "SOLO (example stars).lnk") == taskbar.EXAMPLES_APP_ID
    assert taskbar.link_app_id(desk / "SOLO.lnk") is None  # another copy: not ours to change
    for item in made:
        now = json.loads(_powershell(tmp_path, "read.ps1", _READ, item["path"]))
        assert now["target"].lower() == item["target"].lower()
        assert now["arguments"] == item["arguments"]
        assert now["folder"].lower() == item["folder"].lower()
        assert now["icon"].lower() == (item["icon"] + ",0").lower()
        assert now["tip"] == item["tip"]

    assert taskbar.stamp_shortcuts(Path(mine["root"]), [menu, desk]) == []  # nothing left to do


@windows_only
def test_a_broken_shortcut_file_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "SOLO.lnk").write_bytes(b"this is not a shortcut")
    assert taskbar.stamp_shortcuts(tmp_path, [tmp_path]) == []
    assert taskbar.link_app_id(tmp_path / "SOLO.lnk") is None


@windows_only
def test_the_process_can_take_the_id() -> None:
    code = (
        "import ctypes\n"
        "from solo.app.taskbar import APP_ID, set_process_app_id\n"
        "assert set_process_app_id(APP_ID)\n"
        "out = ctypes.c_wchar_p()\n"
        "get = ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID\n"
        "assert get(ctypes.byref(out)) == 0\n"
        "print(out.value)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True
    )
    assert done.stdout.strip() == taskbar.APP_ID
