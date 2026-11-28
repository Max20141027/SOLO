"""Installs a downloaded SOLO update. Run by SOLO's own Python after the app has closed.

Standard library only: it must not import SOLO, because it replaces SOLO.
Steps: wait for the app to close, swap app.new in for app (keeping app.old),
install the parts with uv, roll back to app.old if that fails, write the result,
and reopen SOLO.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def _log(home: Path, text: str) -> None:
    with (home / "update.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} {text}\n")


def _sync(root: Path, home: Path) -> int:
    env = {k: v for k, v in os.environ.items() if k.upper() != "__PYVENV_LAUNCHER__"}
    env.update(
        UV_PROJECT_ENVIRONMENT=str(root / "env"),
        UV_PYTHON_INSTALL_DIR=str(root / "python"),
        UV_PYTHON_PREFERENCE="only-managed",
        UV_NO_PROGRESS="1",
    )
    uv = root / ("uv.exe" if os.name == "nt" else "uv")
    cmd = [
        str(uv),
        "sync",
        "--project",
        str(root / "app"),
        "--frozen",
        "--no-dev",
        "--extra",
        "app",
        "--no-editable",
        "--reinstall-package",
        "solo-tess",
        "--python",
        "3.12",
    ]
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000  # no window
    with (home / "update.log").open("a", encoding="utf-8") as out:
        return subprocess.run(
            cmd, env=env, stdout=out, stderr=subprocess.STDOUT, **kwargs
        ).returncode


def _wait_for_exit(pid: int, timeout_s: float = 180) -> None:
    """Wait until the old SOLO has really closed (it may first pause its searches)."""
    if not pid:
        return
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined, unused-ignore]
        handle = k32.OpenProcess(synchronize, False, pid)
        if handle:
            k32.WaitForSingleObject(handle, int(timeout_s * 1000))
            k32.CloseHandle(handle)
        return
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.5)


def _wait_until_free(root: Path, home: Path, timeout_s: float = 180) -> None:
    """Wait until no SOLO program file is in use (a window or a job still running)."""
    scripts = root / "env" / ("Scripts" if os.name == "nt" else "bin")
    exes = list(scripts.glob("*.exe")) if os.name == "nt" else []
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        busy = []
        for exe in exes:
            try:
                with exe.open("r+b"):
                    pass
            except OSError:
                busy.append(exe.name)
        if not busy:
            return
        time.sleep(2)
    _log(home, f"still in use after {timeout_s:.0f} s: {', '.join(busy)}; moving them aside")
    # Windows lets a program file that is in use be renamed, though not deleted.
    for name in busy:
        exe = scripts / name
        with contextlib.suppress(OSError):
            exe.rename(exe.with_name(f"{name}.{int(time.time())}.old"))


def _clean_old_exes(root: Path) -> None:
    for old in (root / "env" / "Scripts").glob("*.old"):
        with contextlib.suppress(OSError):
            old.unlink()


def _move(src: Path, dst: Path, tries: int = 120) -> None:
    """Rename, retrying while Windows still has the old files open."""
    for i in range(tries):
        try:
            src.rename(dst)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(1)


def _load_launcher(root: Path):
    """SOLO's own launcher.py from the version just installed (standard library only)."""
    import importlib.util

    path = root / "app" / "solo" / "app" / "launcher.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("solo_launcher", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Shortcut command for Windows: SOLO's own Python runs launcher.py, so Smart App
# Control never has to allow the unsigned starters that each update rebuilds.
_SHORTCUT_PS = r"""
param([string]$py, [string]$launcher, [string]$ico, [string]$root)
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$pinned = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned'
$dirs = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'),
  (Join-Path $pinned 'TaskBar'), (Join-Path $pinned 'StartMenu'))
foreach ($d in $dirs) {
  foreach ($name in @('SOLO.lnk', 'SOLO (example stars).lnk')) {
    $p = Join-Path $d $name
    if (-not (Test-Path -LiteralPath $p)) { continue }
    $lnk = $shell.CreateShortcut($p)
    if (-not $lnk.TargetPath.ToLower().StartsWith($root.ToLower())) { continue }
    $demo = $lnk.Arguments -match '--demo'
    $lnk.TargetPath = $py
    $lnk.Arguments = '-I "' + $launcher + '"' + $(if ($demo) { ' --demo' } else { '' })
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = $ico + ',0'
    $lnk.Save()
    Write-Output ('shortcut updated: ' + $p)
  }
}
"""


def _fix_shortcuts(root: Path, home: Path, launcher) -> None:
    """Point SOLO's Start menu and desktop shortcuts at its own Python (Windows only)."""
    if os.name != "nt" or launcher is None:
        return
    py = launcher.base_python(root / "env", windowed=True)
    script = root / "app" / "solo" / "app" / "launcher.py"
    if py is None or not script.is_file():
        return
    ps1 = home / "fix_shortcuts.ps1"
    ps1.write_text(_SHORTCUT_PS, encoding="utf-8-sig")
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ps1),
        str(py),
        str(script),
        str(root / "solo.ico"),
        str(root),
    ]
    try:
        with (home / "update.log").open("a", encoding="utf-8") as out:
            subprocess.run(
                cmd,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=60,
                creationflags=0x08000000,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        _log(home, f"could not update the shortcuts: {exc!r}")


def _reopen(root: Path, home: Path | None = None) -> None:
    launcher = None
    try:
        launcher = _load_launcher(root)
    except Exception as exc:  # an old or broken copy: fall back to the starter
        if home is not None:
            _log(home, f"launcher not usable: {exc!r}")
    if launcher is not None:
        launcher.open_solo(root)
        return
    exe = root / "env" / ("Scripts/solo-desktop.exe" if os.name == "nt" else "bin/solo-desktop")
    if not exe.exists():
        return
    kwargs: dict = {"close_fds": True}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([str(exe)], **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--from-version", default="")
    ap.add_argument("--to-version", default="")
    ap.add_argument("--no-reopen", action="store_true")
    a = ap.parse_args(argv)
    root, home = Path(a.root), Path(a.home)
    home.mkdir(parents=True, exist_ok=True)
    result = {"from": a.from_version, "to": a.to_version, "ok": False, "at": "", "message": ""}
    _log(home, f"update {a.from_version} -> {a.to_version} starting")
    _clean_old_exes(root)
    _wait_for_exit(a.pid)
    _wait_until_free(root, home)
    time.sleep(1)
    app, new, old = root / "app", root / "app.new", root / "app.old"
    try:
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)
        _move(app, old)
        _move(new, app)
        code = _sync(root, home)
        for _ in range(2):  # a virus scanner can hold new files for a moment
            if code == 0:
                break
            _log(home, f"install attempt failed (code {code}); trying again")
            time.sleep(10)
            code = _sync(root, home)
        if code != 0:
            _log(home, f"install failed (code {code}); going back to {a.from_version}")
            shutil.rmtree(app, ignore_errors=True)
            _move(old, app)
            _sync(root, home)
            result["message"] = (
                "The update could not be installed, so SOLO went back to the version you had. "
                "Nothing was lost; it will try again later."
            )
        else:
            result["ok"] = True
            result["message"] = f"Updated from {a.from_version} to {a.to_version}."
    except Exception as exc:  # leave a working copy whatever happened
        _log(home, f"error: {exc!r}")
        if not app.exists() and old.exists():
            old.rename(app)
        result["message"] = f"The update stopped ({exc}); SOLO kept the version you had."
    result["at"] = datetime.now(UTC).isoformat(timespec="seconds")
    (home / "update_result.json").write_text(json.dumps(result), encoding="utf-8")
    _log(home, result["message"])
    if os.name == "nt":
        try:
            _fix_shortcuts(root, home, _load_launcher(root))
        except Exception as exc:
            _log(home, f"could not update the shortcuts: {exc!r}")
    if not a.no_reopen:
        _reopen(root, home)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
