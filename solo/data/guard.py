from __future__ import annotations

import atexit
import contextlib
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, NoReturn

from solo.config import SoloConfig
from solo.data.cache import DataRootUnavailable
from solo.logging import get_logger
from solo.notify import Notification, notify

log = get_logger(__name__)

__all__ = [
    "DownloadBlocked",
    "DownloadSession",
    "DriveNotConnected",
    "DriveStatus",
    "announce_job_paused",
    "as_drive_error",
    "drive_status",
    "ensure_dir",
    "finish_implicit_sessions",
    "implicit_session",
    "require_drive",
    "reset_implicit_sessions",
    "resolve_guard",
]

GB = 1.0e9
MB = 1.0e6
NOTICE_INTERVAL_S = 60.0
IMPLICIT_PURPOSE = "data on demand"
VOLUME_LABEL_CHARS = 261
SECONDS_PER_MINUTE = 60.0
SECONDS_PER_HOUR = 3600.0

_clock: Callable[[], float] = time.monotonic
_NOTICE_LOCK = threading.Lock()
_LAST_NOTICE: dict[tuple[str, str], float] = {}
_IMPLICIT_LOCK = threading.Lock()
_IMPLICIT: dict[tuple[Any, ...], DownloadSession] = {}
_EXIT_HOOK = [False]


class DriveNotConnected(DataRootUnavailable):
    def __init__(
        self,
        message: str,
        *,
        label: str | None = None,
        root: Path | None = None,
        resume_hint: str = "",
    ) -> None:
        super().__init__(message)
        self.label = label
        self.root = Path(root) if root is not None else Path()
        self.resume_hint = resume_hint

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_drive_error, (str(self), self.label, str(self.root), self.resume_hint))


def _rebuild_drive_error(
    message: str, label: str | None, root: str, resume_hint: str
) -> DriveNotConnected:
    return DriveNotConnected(message, label=label, root=Path(root), resume_hint=resume_hint)


class DownloadBlocked(RuntimeError):
    def __init__(self, reason: Literal["ceiling", "disk_floor"], message: str = "") -> None:
        super().__init__(message or reason)
        self.reason: Literal["ceiling", "disk_floor"] = reason

    def __reduce__(self) -> tuple[Any, ...]:
        return (DownloadBlocked, (self.reason, str(self)))


@dataclass(frozen=True)
class DriveStatus:
    connected: bool
    root: Path
    expected_label: str | None
    found_label: str | None
    free_gb: float | None
    reason: str


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _clean_label(label: str | None) -> str | None:
    if label is None:
        return None
    cleaned = label.strip()
    return cleaned or None


def _supports_labels() -> bool:
    return sys.platform == "win32"


def _is_mounted(anchor: str) -> bool:
    try:
        return Path(anchor).exists()
    except OSError:
        return False


def _volume_label(anchor: str) -> str | None:
    if sys.platform != "win32":
        return None
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    buffer = ctypes.create_unicode_buffer(VOLUME_LABEL_CHARS)
    ok = kernel32.GetVolumeInformationW(
        ctypes.c_wchar_p(anchor), buffer, len(buffer), None, None, None, None, 0
    )
    if not ok:
        return None
    return str(buffer.value)


def _nearest_existing(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def _free_bytes(path: Path) -> int | None:
    try:
        return int(shutil.disk_usage(_nearest_existing(path)).free)
    except OSError:
        return None


def _free_gb(path: Path) -> float | None:
    free = _free_bytes(path)
    return None if free is None else free / GB


def drive_status(cfg: SoloConfig) -> DriveStatus:
    root = _absolute(cfg.data.root)
    anchor = root.anchor
    drive = root.drive or anchor
    expected = _clean_label(cfg.data.drive_label)
    if anchor and not _is_mounted(anchor):
        return DriveStatus(
            False, root, expected, None, None, f"the data drive {drive} is not connected"
        )
    found = _volume_label(anchor) if anchor else None
    if expected is not None and _supports_labels():
        if found is None:
            return DriveStatus(
                False,
                root,
                expected,
                None,
                None,
                f"the volume label of {drive} cannot be read (expected '{expected}')",
            )
        if found.strip().casefold() != expected.casefold():
            return DriveStatus(
                False,
                root,
                expected,
                found,
                None,
                f"the data root {root} is on {drive} ('{found}'), "
                f"not on the expected drive '{expected}'",
            )
    return DriveStatus(True, root, expected, found, _free_gb(root), "")


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _drive_error(status: DriveStatus, action: str, hint: str) -> DriveNotConnected:
    drive = status.root.drive or status.root.anchor
    label = status.expected_label
    head = f"Cannot {action}: {status.reason}." if action else f"{_sentence(status.reason)}."
    follow = f"run: {hint}" if hint else "try again."
    if status.found_label is not None and label is not None:
        tail = (
            f"Connect the drive '{label}' and set the data directory to it "
            f"(data_dir or --data-dir), then {follow}"
        )
    elif label is not None:
        tail = f"Connect the drive '{label}' ({drive}) and {follow}"
    else:
        tail = f"Connect the data drive ({drive}) and {follow}"
    return DriveNotConnected(f"{head} {tail}", label=label, root=status.root, resume_hint=hint)


def _should_announce(kind: str, key: str) -> bool:
    now = _clock()
    with _NOTICE_LOCK:
        last = _LAST_NOTICE.get((kind, key))
        if last is not None and now - last < NOTICE_INTERVAL_S:
            return False
        _LAST_NOTICE[(kind, key)] = now
    return True


def _announce_drive(
    cfg: SoloConfig, error: DriveNotConnected, action: str, found_label: str | None = None
) -> None:
    if not _should_announce("drive_required", str(error.root)):
        return
    label = error.label
    title = f"Connect the drive '{label}'" if label else "Connect the data drive"
    notify(
        cfg,
        "drive_required",
        title,
        str(error),
        level="action_needed",
        action=action,
        root=str(error.root),
        expected_label=label,
        found_label=found_label,
        resume_hint=error.resume_hint,
    )


def require_drive(
    cfg: SoloConfig, *, action: str, resume_hint: str = "", quiet: bool = False
) -> DriveStatus:
    status = drive_status(cfg)
    if status.connected:
        return status
    error = _drive_error(status, action, resume_hint)
    if quiet:
        log.debug("guard.drive_missing", action=action, reason=status.reason)
    else:
        log.warning("guard.drive_missing", action=action, reason=status.reason)
        _announce_drive(cfg, error, action, status.found_label)
    raise error


def as_drive_error(
    cfg: SoloConfig, exc: BaseException, *, action: str = "", resume_hint: str = ""
) -> DriveNotConnected | None:
    if isinstance(exc, DriveNotConnected):
        return exc
    status = drive_status(cfg)
    if status.connected:
        return None
    return _drive_error(status, action, resume_hint)


def ensure_dir(cfg: SoloConfig, path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        error = as_drive_error(cfg, exc, action=f"create {path}")
        if error is not None:
            raise error from exc
        raise
    return path


def _size(nbytes: float) -> str:
    if nbytes >= 0.1 * GB:
        return f"{nbytes / GB:.1f} GB"
    return f"{nbytes / MB:.0f} MB"


def _duration(seconds: float) -> str:
    if seconds >= SECONDS_PER_HOUR:
        hours, rest = divmod(seconds, SECONDS_PER_HOUR)
        return f"{int(hours)} h {int(rest // SECONDS_PER_MINUTE)} min"
    if seconds >= SECONDS_PER_MINUTE:
        minutes, rest = divmod(seconds, SECONDS_PER_MINUTE)
        return f"{int(minutes)} min {int(rest)} s"
    return f"{int(seconds)} s"


def _destination(cfg: SoloConfig, found_label: str | None = None) -> str:
    label = _clean_label(cfg.data.drive_label) or found_label
    suffix = f" (drive {label})" if label else ""
    return f"{_absolute(cfg.data.root)}{suffix}"


LEDGER_ENV = "SOLO_DOWNLOAD_LEDGER"
"""Folder shared by the helper processes of one command, so they spend ONE download limit.

Each process writes its own running total to ``<pid>.bytes`` in that folder; the limit is
checked against the sum. Without it each process would need its own slice of the limit,
and one helper given the big files could stop the job while the total was well under it.
"""
_LEDGER_LOCK = threading.Lock()
_PROCESS_BYTES = [0]
_LEDGER_SEEN: list[str | None] = [None]


def _ledger_dir() -> Path | None:
    value = os.environ.get(LEDGER_ENV)
    if not value:
        return None
    with _LEDGER_LOCK:
        if _LEDGER_SEEN[0] != value:  # a new command: start this process's count again
            _LEDGER_SEEN[0] = value
            _PROCESS_BYTES[0] = 0
    return Path(value)


def _ledger_add(nbytes: int) -> None:
    folder = _ledger_dir()
    if folder is None:
        return
    with _LEDGER_LOCK:
        _PROCESS_BYTES[0] += max(0, int(nbytes))
        total = _PROCESS_BYTES[0]
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f"{os.getpid()}.tmp"
            tmp.write_text(str(total), encoding="ascii")
            os.replace(tmp, folder / f"{os.getpid()}.bytes")
        except OSError as exc:
            log.warning("guard.ledger_unwritable", path=str(folder), error=str(exc))


def _ledger_total() -> int | None:
    """Bytes downloaded so far by every process of this command, or None if not shared."""
    folder = _ledger_dir()
    if folder is None:
        return None
    own = f"{os.getpid()}.bytes"
    total = 0
    with contextlib.suppress(OSError):
        for path in folder.glob("*.bytes"):
            if path.name == own:
                continue
            with contextlib.suppress(OSError, ValueError):
                total += int(path.read_text(encoding="ascii").strip() or 0)
    with _LEDGER_LOCK:
        return total + _PROCESS_BYTES[0]


class DownloadSession:
    def __init__(
        self,
        cfg: SoloConfig,
        purpose: str,
        *,
        explicit: bool,
        expected_bytes: int | None = None,
        resume_hint: str = "",
        expected_files: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.purpose = purpose
        self.explicit = explicit
        self.expected_bytes = expected_bytes
        self.expected_files = expected_files
        self.resume_hint = resume_hint
        self._lock = threading.Lock()
        self._bytes = 0
        self._files = 0
        self._started_at: float | None = None
        self._step = max(float(cfg.notify.progress_gb), 1e-6) * GB
        self._next_progress = self._step
        self._blocked: set[str] = set()
        self._halt_reason = ""
        self._refused = 0
        self._last_refusal = ""
        self._found_label: str | None = None
        self._closed = False

    @property
    def bytes_recorded(self) -> int:
        with self._lock:
            return self._bytes

    @property
    def files_recorded(self) -> int:
        with self._lock:
            return self._files

    def __enter__(self) -> DownloadSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.stopped(exc)
        self.close(exc)

    def expect(self, nbytes: int | None, files: int | None = None) -> None:
        with self._lock:
            if self._started_at is None:
                self.expected_bytes = nbytes
                self.expected_files = files

    def allow(self, nbytes: int | None = None, *, what: str = "") -> None:
        size = max(0, int(nbytes or 0))
        try:
            status = require_drive(
                self.cfg, action=f"download {self.purpose}", resume_hint=self.resume_hint
            )
        except DriveNotConnected as exc:
            self._refuse(str(exc))
            raise
        self._found_label = status.found_label
        self._check_floor(status, size)
        self._check_ceiling(size)
        self._announce_start(what)

    def record(self, nbytes: int, files: int = 1) -> None:
        progress: tuple[int, int] | None = None
        _ledger_add(nbytes)
        with self._lock:
            self._bytes += max(0, int(nbytes))
            self._files += max(0, int(files))
            if self._started_at is not None and self._bytes >= self._next_progress:
                while self._next_progress <= self._bytes:
                    self._next_progress += self._step
                progress = (self._files, self._bytes)
        if progress is not None:
            files_done, bytes_done = progress
            total = f" of about {_size(self.expected_bytes)}" if self.expected_bytes else ""
            notify(
                self.cfg,
                "download_progress",
                f"Downloading {self.purpose}",
                f"{files_done:,} files, {_size(bytes_done)}{total} so far, "
                f"to {_destination(self.cfg, self._found_label)}",
                purpose=self.purpose,
                files=files_done,
                bytes=bytes_done,
                expected_bytes=self.expected_bytes,
            )

    def stopped(self, error: BaseException) -> None:
        if isinstance(error, DriveNotConnected):
            with self._lock:
                self._halt_reason = str(error)
            _announce_drive(self.cfg, error, f"download {self.purpose}")
        elif isinstance(error, DownloadBlocked):
            with self._lock:
                self._halt_reason = str(error)
            self._notify_block(error.reason, str(error))

    def close(self, error: BaseException | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            started = self._started_at
            files = self._files
            nbytes = self._bytes
            reason = self._halt_reason
            refused = self._refused
            last_refusal = self._last_refusal
        if started is None and files == 0:
            return
        elapsed = 0.0 if started is None else max(0.0, _clock() - started)
        text = (
            f"{files:,} files, {_size(nbytes)}, in {_duration(elapsed)}, "
            f"to {_destination(self.cfg, self._found_label)}"
        )
        verb = "Finished"
        if reason:
            text += f". Stopped early: {reason}"
            verb = "Stopped"
        elif error is not None:
            text += f". Ended early: {type(error).__name__}"
            verb = "Stopped"
        elif refused:
            text += f". {refused:,} download(s) were refused; the last reason: {last_refusal}"
        notify(
            self.cfg,
            "download_finished",
            f"{verb} downloading {self.purpose}",
            text,
            purpose=self.purpose,
            files=files,
            bytes=nbytes,
            elapsed_s=round(elapsed, 1),
            stopped=bool(reason) or error is not None,
            refused=refused,
        )

    def _check_floor(self, status: DriveStatus, size: int) -> None:
        floor = float(self.cfg.data.disk_floor_gb) * GB
        if floor <= 0.0:
            return
        drive = status.root.drive or status.root.anchor
        hint = f" Then run: {self.resume_hint}" if self.resume_hint else ""
        if status.free_gb is None:
            self._block(
                "disk_floor",
                f"The free space on {drive} cannot be determined, so the download of "
                f"{self.purpose} was not started.{hint}",
            )
        remaining = status.free_gb * GB - size
        if remaining < floor:
            self._block(
                "disk_floor",
                f"Only {max(remaining, 0.0) / GB:.1f} GB would remain free on {drive} after "
                f"downloading {self.purpose}; the floor is {floor / GB:.0f} GB "
                f"(data.disk_floor_gb). Free some space or lower the floor.{hint}",
                free_gb=round(status.free_gb, 2),
                floor_gb=floor / GB,
            )
        with self._lock:
            self._blocked.discard("disk_floor")

    def _check_ceiling(self, size: int) -> None:
        if self.explicit:
            return
        limit = float(self.cfg.data.max_auto_download_gb) * GB
        with self._lock:
            recorded = self._bytes
        shared = _ledger_total()
        planned = max(recorded + size, self.expected_bytes or 0)
        if shared is not None:
            recorded = max(recorded, shared)
            planned = max(planned, shared + size)
        if recorded >= limit or planned > limit:
            command = (
                f"run the explicit command: {self.resume_hint}"
                if self.resume_hint
                else "run the explicit download command (solo fetch)"
            )
            self._block(
                "ceiling",
                f"Automatic downloads for {self.purpose} would exceed the limit of "
                f"{_size(limit)} per command (data.max_auto_download_gb); "
                f"{_size(recorded)} downloaded so far. Raise the limit in the configuration, "
                f"or {command}",
                downloaded_bytes=recorded,
                limit_gb=limit / GB,
            )
        with self._lock:
            self._blocked.discard("ceiling")

    def _notify_block(self, reason: str, message: str, **payload: Any) -> None:
        with self._lock:
            if reason in self._blocked:
                return
            self._blocked.add(reason)
        if reason == "disk_floor":
            kind, title = "disk_low", "Disk space is low"
        else:
            kind, title = "download_blocked", "Automatic download limit reached"
        notify(
            self.cfg,
            kind,
            title,
            message,
            level="action_needed",
            purpose=self.purpose,
            reason=reason,
            **payload,
        )

    def _refuse(self, message: str) -> None:
        with self._lock:
            self._refused += 1
            self._last_refusal = message

    def _block(
        self, reason: Literal["ceiling", "disk_floor"], message: str, **payload: Any
    ) -> NoReturn:
        self._refuse(message)
        self._notify_block(reason, message, **payload)
        raise DownloadBlocked(reason, message)

    def _announce_start(self, what: str) -> None:
        with self._lock:
            if self._started_at is not None:
                return
            self._started_at = _clock()
            files = self.expected_files
            nbytes = self.expected_bytes
        parts: list[str] = []
        if files:
            parts.append(f"{files:,} files")
        if nbytes:
            parts.append(f"about {_size(nbytes)}")
        destination = _destination(self.cfg, self._found_label)
        text = ", ".join([*parts, f"to {destination}"]) if parts else f"Saving to {destination}"
        if what:
            text = f"{what}: {text}"
        notify(
            self.cfg,
            "download_started",
            f"Downloading {self.purpose}",
            text,
            purpose=self.purpose,
            files=files,
            expected_bytes=nbytes,
            destination=str(_absolute(self.cfg.data.root)),
        )


def _implicit_key(cfg: SoloConfig) -> tuple[Any, ...]:
    return (
        str(_absolute(cfg.data.root)),
        cfg.data.drive_label,
        cfg.data.max_auto_download_gb,
        cfg.data.disk_floor_gb,
    )


def finish_implicit_sessions() -> None:
    with _IMPLICIT_LOCK:
        sessions = list(_IMPLICIT.values())
        _IMPLICIT.clear()
    for session in sessions:
        try:
            session.close()
        except Exception as exc:
            log.warning("guard.finish_failed", error=f"{type(exc).__name__}: {exc}")


def reset_implicit_sessions() -> None:
    with _IMPLICIT_LOCK:
        _IMPLICIT.clear()
    with _NOTICE_LOCK:
        _LAST_NOTICE.clear()


def implicit_session(cfg: SoloConfig) -> DownloadSession:
    key = _implicit_key(cfg)
    with _IMPLICIT_LOCK:
        session = _IMPLICIT.get(key)
        if session is None:
            session = DownloadSession(cfg, IMPLICIT_PURPOSE, explicit=False)
            _IMPLICIT[key] = session
            if not _EXIT_HOOK[0]:
                _EXIT_HOOK[0] = True
                atexit.register(finish_implicit_sessions)
    return session


def resolve_guard(cfg: SoloConfig, guard: DownloadSession | None = None) -> DownloadSession:
    return guard if guard is not None else implicit_session(cfg)


def announce_job_paused(
    cfg: SoloConfig, job_id: str, reason: str, *, resume_hint: str = ""
) -> Notification:
    message = reason.strip() or "A required resource is unavailable."
    if resume_hint and resume_hint not in message:
        message = f"{message} Resume with: {resume_hint}"
    return notify(
        cfg,
        "job_paused",
        f"SOLO paused job {job_id}",
        message,
        level="action_needed",
        job_id=job_id,
        resume_hint=resume_hint,
    )
