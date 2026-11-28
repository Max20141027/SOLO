from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ulid import ULID

from solo.config import SoloConfig
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "TOAST_SCRIPT",
    "Notification",
    "notifications_path",
    "notify",
    "read_notifications",
]

NOTIFY_PATH_ENV = "SOLO_NOTIFY_PATH"
NOTIFY_DESKTOP_ENV = "SOLO_NOTIFY_DESKTOP"
TOAST_TITLE_ENV = "SOLO_TOAST_TITLE"
TOAST_MESSAGE_ENV = "SOLO_TOAST_MESSAGE"
DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})
RECORD_START = '{"id":"'
DEFAULT_RELATIVE_PATH = Path(".solo") / "notifications.jsonl"
SCRATCH_FILE_NAME = "notifications.jsonl"
MAX_TEXT_CHARS = 2000
MAX_READ_BYTES = 16 * 1024 * 1024
MAX_PAYLOAD_DEPTH = 6
TOAST_TITLE_CHARS = 100
TOAST_MESSAGE_CHARS = 400
TOAST_REAP_S = 30.0
FILE_APPEND_DATA = 0x0004
FILE_SHARE_ALL = 0x00000007
OPEN_ALWAYS = 4
FILE_ATTRIBUTE_NORMAL = 0x80
UOI_NAME = 2
INTERACTIVE_STATION = "winsta0"

TOAST_SCRIPT = """\
$ErrorActionPreference = 'Stop'
$title = $env:SOLO_TOAST_TITLE
$message = $env:SOLO_TOAST_MESSAGE
try {
    [void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
    [void][Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime]
    $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
    $xml.LoadXml('<toast><visual><binding template="ToastGeneric"><text></text><text></text></binding></visual></toast>')
    $nodes = $xml.GetElementsByTagName('text')
    [void]$nodes.Item(0).AppendChild($xml.CreateTextNode($title))
    [void]$nodes.Item(1).AppendChild($xml.CreateTextNode($message))
    $toast = New-Object Windows.UI.Notifications.ToastNotification $xml
    $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
} catch {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $icon = New-Object System.Windows.Forms.NotifyIcon
    $icon.Icon = [System.Drawing.SystemIcons]::Information
    $icon.Visible = $true
    $icon.BalloonTipTitle = $title
    $icon.BalloonTipText = $message
    $icon.ShowBalloonTip(8000)
    Start-Sleep -Seconds 9
    $icon.Dispose()
}
"""

_WRITE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Notification:
    id: str
    ts: str
    level: Literal["info", "action_needed"]
    kind: str
    title: str
    message: str
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "level": self.level,
            "kind": self.kind,
            "title": self.title,
            "message": self.message,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Notification:
        level = raw.get("level")
        payload = raw.get("payload")
        return cls(
            id=str(raw["id"]),
            ts=str(raw["ts"]),
            level="action_needed" if level == "action_needed" else "info",
            kind=str(raw["kind"]),
            title=str(raw.get("title", "")),
            message=str(raw.get("message", "")),
            payload=dict(payload) if isinstance(payload, Mapping) else {},
        )


def _plain(value: Any, depth: int = 0) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:MAX_TEXT_CHARS]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, os.PathLike):
        return os.fspath(value)[:MAX_TEXT_CHARS]
    if depth >= MAX_PAYLOAD_DEPTH:
        return str(value)[:MAX_TEXT_CHARS]
    if isinstance(value, Mapping):
        return {str(key): _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(item, depth + 1) for item in value]
    item_method = getattr(value, "item", None)
    if callable(item_method):
        with contextlib.suppress(Exception):
            return _plain(item_method(), depth + 1)
    return str(value)[:MAX_TEXT_CHARS]


def _level(level: object) -> Literal["info", "action_needed"]:
    return "action_needed" if level == "action_needed" else "info"


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _scratch_root(cfg: SoloConfig) -> bool:
    try:
        root = Path(cfg.data.root).resolve()
        scratch = Path(tempfile.gettempdir()).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return root == scratch or scratch in root.parents


def notifications_path(cfg: SoloConfig) -> Path:
    configured = cfg.notify.path
    if configured is not None:
        return Path(configured).expanduser()
    override = os.environ.get(NOTIFY_PATH_ENV)
    if override:
        return Path(override).expanduser()
    if _scratch_root(cfg):
        return Path(cfg.data.root).resolve().parent / SCRATCH_FILE_NAME
    return Path.home() / DEFAULT_RELATIVE_PATH


def _open_append(path: Path) -> int:
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel32.CreateFileW
        create.restype = wintypes.HANDLE
        create.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        close = kernel32.CloseHandle
        close.argtypes = [wintypes.HANDLE]
        handle = create(
            str(path),
            FILE_APPEND_DATA,
            FILE_SHARE_ALL,
            None,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle is None or handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, 0)
        except BaseException:
            close(handle)
            raise
    return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)


def _append_line(path: Path, line: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK:
        descriptor = _open_append(path)
        try:
            written = os.write(descriptor, line)
        finally:
            os.close(descriptor)
    if written != len(line):
        raise OSError(f"short write to {path}: {written} of {len(line)} bytes")


def _encode(note: Notification) -> bytes:
    text = json.dumps(note.as_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def _is_windows() -> bool:
    return sys.platform == "win32"


def _desktop_enabled(cfg: SoloConfig) -> bool:
    if not cfg.notify.desktop:
        return False
    value = os.environ.get(NOTIFY_DESKTOP_ENV, "").strip().lower()
    if value in DISABLED_VALUES:
        return False
    if value not in ENABLED_VALUES and _scratch_root(cfg):
        return False
    return _is_windows()


def _interactive_desktop() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetProcessWindowStation.restype = wintypes.HANDLE
    user32.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    station = user32.GetProcessWindowStation()
    if not station:
        return False
    buffer = ctypes.create_unicode_buffer(256)
    needed = wintypes.DWORD(0)
    ok = user32.GetUserObjectInformationW(
        station, UOI_NAME, buffer, ctypes.sizeof(buffer), ctypes.byref(needed)
    )
    return bool(ok) and buffer.value.lower() == INTERACTIVE_STATION


def _powershell() -> str | None:
    found = shutil.which("powershell")
    if found:
        return found
    root = os.environ.get("SYSTEMROOT")
    if root:
        candidate = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _reap(process: subprocess.Popen[bytes]) -> None:
    try:
        process.wait(timeout=TOAST_REAP_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(Exception):
            process.wait(timeout=5.0)
    except Exception:
        return


def _launch_toast(title: str, message: str) -> bool:
    executable = _powershell()
    if executable is None:
        return False
    encoded = base64.b64encode(TOAST_SCRIPT.encode("utf-16-le")).decode("ascii")
    env = dict(os.environ)
    env[TOAST_TITLE_ENV] = title[:TOAST_TITLE_CHARS]
    env[TOAST_MESSAGE_ENV] = message[:TOAST_MESSAGE_CHARS]
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(
        [
            executable,
            "-NoProfile",
            "-NonInteractive",
            "-STA",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-EncodedCommand",
            encoded,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=flags,
        close_fds=True,
    )
    threading.Thread(target=_reap, args=(process,), name="toast-reaper", daemon=True).start()
    return True


def _log_note(note: Notification) -> None:
    fields = {"kind": note.kind, "title": note.title, "text": note.message, "id": note.id}
    if note.level == "action_needed":
        log.warning("notify", **fields)
    else:
        log.info("notify", **fields)


def _write_note(cfg: SoloConfig, note: Notification) -> None:
    path = notifications_path(cfg)
    try:
        _append_line(path, _encode(note))
    except Exception as exc:
        log.warning("notify.file_failed", path=str(path), error=f"{type(exc).__name__}: {exc}")


def _show_note(cfg: SoloConfig, note: Notification) -> None:
    try:
        if not _desktop_enabled(cfg) or not _interactive_desktop():
            return
        if not _launch_toast(note.title, note.message):
            log.debug("notify.desktop_unavailable", id=note.id)
    except Exception as exc:
        log.warning("notify.desktop_failed", error=f"{type(exc).__name__}: {exc}")


def notify(
    cfg: SoloConfig,
    kind: str,
    title: str,
    message: str,
    *,
    level: str = "info",
    **payload: Any,
) -> Notification:
    try:
        note = Notification(
            id=str(ULID()),
            ts=_timestamp(),
            level=_level(level),
            kind=str(kind),
            title=str(title)[:MAX_TEXT_CHARS],
            message=str(message)[:MAX_TEXT_CHARS],
            payload=_plain(payload),
        )
    except Exception:
        note = Notification(
            id=str(ULID()), ts=_timestamp(), level="info", kind="notify_error", title="", message=""
        )
    try:
        if not cfg.notify.enabled:
            return note
        _log_note(note)
        _write_note(cfg, note)
        _show_note(cfg, note)
    except Exception as exc:
        with contextlib.suppress(Exception):
            log.warning("notify.failed", error=f"{type(exc).__name__}: {exc}")
    return note


def _parse_text(text: str) -> Notification | None:
    try:
        record = json.loads(text)
        if not isinstance(record, dict):
            return None
        return Notification.from_dict(record)
    except (ValueError, KeyError, TypeError):
        return None


def _parse_line(raw: bytes) -> Notification | None:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    note = _parse_text(text)
    if note is not None:
        return note
    start = text.rfind(RECORD_START)
    if start > 0:
        return _parse_text(text[start:])
    return None


def _read_bounded(path: Path) -> bytes:
    size = path.stat().st_size
    with open(path, "rb") as handle:
        if size <= MAX_READ_BYTES:
            return handle.read()
        handle.seek(size - MAX_READ_BYTES)
        data = handle.read()
    log.warning("notify.read_truncated", path=str(path), size=size, kept=MAX_READ_BYTES)
    start = data.find(b"\n")
    return data[start + 1 :] if start >= 0 else b""


def read_notifications(
    cfg: SoloConfig, *, tail: int | None = None, since_id: str | None = None
) -> list[Notification]:
    path = notifications_path(cfg)
    try:
        data = _read_bounded(path)
    except FileNotFoundError:
        return []
    except OSError as exc:
        log.warning("notify.read_failed", path=str(path), error=str(exc))
        return []
    notes: list[Notification] = []
    for raw in data.split(b"\n"):
        note = _parse_line(raw)
        if note is not None:
            notes.append(note)
    if since_id is not None:
        position = next((i for i, n in enumerate(notes) if n.id == since_id), None)
        notes = [n for n in notes if n.id > since_id] if position is None else notes[position + 1 :]
    if tail is not None:
        notes = notes[-tail:] if tail > 0 else []
    return notes
