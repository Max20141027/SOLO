"""Opens SOLO on Windows without the small .exe starters in env\\Scripts.

Windows Smart App Control can block those starters (they are rebuilt, unsigned,
on every update), and then SOLO cannot open at all. So the shortcuts run SOLO's
own Python directly on this file, and this file starts the desktop window with
that Python, pointed at SOLO's environment the same way the starter would.

Standard library only, and safe to run as ``pythonw.exe -I launcher.py``: it is
started before SOLO's environment is in use.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DETACHED = 0x00000008
NEW_GROUP = 0x00000200


def _windows() -> bool:
    return os.name == "nt"


def base_python(env: Path, windowed: bool = True) -> Path | None:
    """The real Python behind SOLO's environment (the ``home`` line of pyvenv.cfg)."""
    try:
        text = (env / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "home":
            home = Path(value.strip())
            names = ["pythonw.exe", "python.exe"] if windowed else ["python.exe"]
            if not _windows():
                names = ["python3", "python"]
            for name in names:
                if (home / name).is_file():
                    return home / name
    return None


def desktop_command(root: Path, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """The command and extra environment that open SOLO's window from install ``root``."""
    env = root / "env"
    if _windows():
        real = base_python(env)
        if real is not None:
            # Python reads this to find the environment's pyvenv.cfg, exactly as the
            # starter in env\Scripts would tell it. The starter file itself never runs.
            venv_exe = env / "Scripts" / real.name
            return [str(real), "-m", "solo.app.desktop", *args], {
                "__PYVENV_LAUNCHER__": str(venv_exe)
            }
        return [str(env / "Scripts" / "solo-desktop.exe"), *args], {}
    return [str(env / "bin" / "solo-desktop"), *args], {}


def open_solo(root: Path, args: list[str] | None = None) -> None:
    cmd, extra = desktop_command(root, list(args or []))
    kwargs: dict = {"close_fds": True, "env": dict(os.environ, **extra)}
    if os.name == "nt":
        kwargs["creationflags"] = DETACHED | NEW_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def main(argv: list[str] | None = None) -> int:
    # This file lives at <root>\app\solo\app\launcher.py.
    root = Path(__file__).resolve().parents[3]
    open_solo(root, sys.argv[1:] if argv is None else argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
