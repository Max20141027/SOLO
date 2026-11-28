"""The SOLO app: a local web page for browsing SOLO runs on this computer.

The server only listens on this computer (127.0.0.1), needs no account and never
sends anything anywhere. It reads the run folders SOLO already writes and never
changes them; the only file it writes is the research log, and only by appending.
"""

from __future__ import annotations

__all__ = ["create_app"]


def __getattr__(name: str):  # pragma: no cover - thin lazy import
    if name == "create_app":
        from solo.app.server import create_app

        return create_app
    raise AttributeError(name)
