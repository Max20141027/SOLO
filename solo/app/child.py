"""Entry point for a SOLO command started by the app.

A program started from an icon has no console, so it cannot send Ctrl+C. To stop
a job the app writes a small "stop" file instead; this watcher sees it and raises
the same KeyboardInterrupt that Ctrl+C gives, so a stopped search saves its
progress and can be continued.
"""

from __future__ import annotations

import _thread
import os
import signal
import sys
import threading
import time
from pathlib import Path


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def use_system_certificates() -> None:
    """Check web certificates against the computer's own list (as browsers do).

    Python's built-in list can miss certificates that Windows trusts, for example
    behind antivirus or school networks, which shows up as CERTIFICATE_VERIFY_FAILED.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:  # fall back to Python's own list
        pass


def _watch(stop_file: Path) -> None:
    while not stop_file.exists():
        time.sleep(0.5)
    # A real SIGINT (not just a flag) also wakes a main thread that is sleeping or waiting.
    try:
        if hasattr(signal, "pthread_kill"):
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
        else:  # Windows: this also wakes a sleeping main thread
            signal.raise_signal(signal.SIGINT)
    except (AttributeError, OSError, ValueError):
        _thread.interrupt_main()


def main() -> None:
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _interrupt)
    stop = os.environ.get("SOLO_STOP_FILE")
    if stop:
        threading.Thread(target=_watch, args=(Path(stop),), daemon=True).start()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    use_system_certificates()
    from solo.cli import app

    sys.argv = ["solo", *sys.argv[1:]]
    app()


if __name__ == "__main__":
    main()
