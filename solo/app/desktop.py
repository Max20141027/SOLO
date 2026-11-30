"""SOLO as a desktop program: its own window, no browser.

The window is drawn by the computer's own web engine (WebView2 on Windows,
WebKit on macOS) through pywebview, and talks only to a SOLO server on this
computer. If that engine is missing, SOLO opens in an app-style Edge or Chrome
window, and as a last resort in the normal browser.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

__all__ = ["main"]

PORT = 8765


def _quiet_streams(home: Path) -> None:
    """A program started from an icon has no console; send its output to a file."""
    if sys.stdout is None or sys.stderr is None:
        home.mkdir(parents=True, exist_ok=True)
        log = open(home / "app.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


def _solo_at(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return bool(json.loads(r.read()).get("ok"))
    except Exception:
        return False


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _data_root(arg: str | None) -> Path:
    from solo.app.settings import find_data_folder, load_settings, save_settings
    from solo.config import load_config

    if arg:
        return Path(arg).expanduser()
    saved = load_settings().get("data_dir")
    if saved:
        return Path(saved)
    configured = load_config(None).data.root
    if os.environ.get("SOLO_DATA_DIR") or configured.is_dir():
        return configured
    found = find_data_folder()  # first start: look for an existing SOLO_data folder
    if found is not None:
        save_settings({"data_dir": str(found)})
        return found
    return configured


def _app_browser() -> str | None:
    names = ["msedge", "chrome", "google-chrome", "chromium", "chromium-browser"]
    if os.name == "nt":
        for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES")):
            if not base:
                continue
            for rel in (
                r"Microsoft\Edge\Application\msedge.exe",
                r"Google\Chrome\Application\chrome.exe",
            ):
                p = Path(base) / rel
                if p.is_file():
                    return str(p)
    for n in names:
        found = shutil.which(n)
        if found:
            return found
    return None


def _window_icon() -> str | None:
    """SOLO's icon for the window and the taskbar button (Windows).

    Without it the window shows whatever icon is inside Python's program file, and
    SOLO's own Python has none, so Windows draws a stand-in picture.
    """
    icon = Path(__file__).with_name("solo.ico")
    return str(icon) if os.name == "nt" and icon.is_file() else None


_QUIT = threading.Event()
_WINDOW_PROC: list[subprocess.Popen[bytes]] = []


def close_windows() -> None:
    """Close SOLO's window from code (used before installing an update)."""
    _QUIT.set()
    try:
        import webview

        for w in list(webview.windows):
            w.destroy()
    except Exception:
        pass
    for p in _WINDOW_PROC:
        with contextlib.suppress(OSError):
            p.terminate()


def _show(url: str, home: Path, on_close: Callable[[], None]) -> None:
    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True  # "Save summary" and the log export
        window = webview.create_window(
            "SOLO",
            url,
            width=1440,
            height=920,
            min_size=(960, 620),
            background_color="#FAFAF8",
            text_select=True,
        )
        if window is not None:
            window.events.closed += on_close
        webview.start(private_mode=False, storage_path=str(home / "webview"), icon=_window_icon())
        return
    except Exception as exc:
        print(f"own window not available ({exc}); trying an app window", file=sys.stderr)
    exe = _app_browser()
    if exe:
        profile = home / "window-profile"
        started = time.monotonic()
        proc = subprocess.Popen(
            [exe, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1440,920"],
        )
        _WINDOW_PROC.append(proc)
        code = proc.wait()
        if code == 0 or time.monotonic() - started > 5 or _QUIT.is_set():
            on_close()
            return
        print(f"app window did not open (code {code}); using the browser", file=sys.stderr)
    import webbrowser

    webbrowser.open(url)
    _QUIT.wait()  # keep serving until SOLO is asked to close
    on_close()


def main(argv: list[str] | None = None) -> None:
    from solo.app.settings import app_home

    home = app_home()
    _quiet_streams(home)
    from solo.app.child import use_system_certificates

    use_system_certificates()
    ap = argparse.ArgumentParser(prog="solo-desktop", description="Open SOLO in its own window.")
    ap.add_argument("--demo", action="store_true", help="show made-up example stars")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    # Windows: one taskbar button for SOLO, joined with a pinned SOLO shortcut.
    from solo.app.taskbar import claim
    from solo.app.updater import install_dir

    with contextlib.suppress(Exception):
        claim(args.demo, install_dir())

    # A second click on the icon opens another window on the SOLO already running.
    if not args.demo and _solo_at(PORT):
        _show(f"http://127.0.0.1:{PORT}/", home, lambda: None)
        return

    import uvicorn

    from solo.app.server import create_app

    if args.demo:
        import tempfile

        from solo.app.demo import make_demo_run

        root = Path(tempfile.mkdtemp(prefix="solo_demo_"))
        make_demo_run(root)
    else:
        root = _data_root(args.data_dir)
    port = PORT if _port_free(PORT) and not args.demo else _free_port()
    app = create_app(root, demo=args.demo, quit_app=close_windows)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    )
    thread = threading.Thread(target=server.run, name="solo-server", daemon=True)
    thread.start()
    for _ in range(100):
        if _solo_at(port):
            break
        time.sleep(0.1)

    def on_close() -> None:
        # Closing SOLO pauses its jobs the gentle way; they continue when SOLO opens again.
        app.state.jobs.pause_and_wait()
        app.state.updates.close()
        server.should_exit = True

    _show(f"http://127.0.0.1:{port}/", home, on_close)
    thread.join(timeout=25)


if __name__ == "__main__":
    main()
