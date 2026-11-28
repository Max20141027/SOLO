from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from structlog.typing import Processor

from solo.models import LogEntry

__all__ = ["ResearchLog", "configure_logging", "default_research_log_path", "get_logger"]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HANDLER_NAME = "solo"


class _StderrHandler(logging.StreamHandler):
    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        del value


def _shared_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]


def _stderr_is_a_terminal() -> bool:
    isatty = getattr(sys.stderr, "isatty", None)
    try:
        return bool(isatty()) if callable(isatty) else False
    except (OSError, ValueError):
        return False


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    numeric = logging.getLevelNamesMapping().get(level.upper())
    if numeric is None:
        raise ValueError(f"unknown log level {level!r}")

    shared = _shared_processors()
    tail: list[Processor]
    if json_logs:
        tail = [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
    else:
        tail = [structlog.dev.ConsoleRenderer(colors=_stderr_is_a_terminal())]

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *tail],
    )
    handler = _StderrHandler()
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for existing in list(root.handlers):
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)
            existing.close()
    root.addHandler(handler)
    root.setLevel(numeric)


def _ensure_minimal_configuration() -> None:
    if structlog.is_configured():
        return
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.KeyValueRenderer(key_order=["timestamp", "level", "event"]),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    _ensure_minimal_configuration()
    return structlog.stdlib.get_logger(name)


def default_research_log_path() -> Path:
    return _REPO_ROOT / "docs" / "research_log" / "entries.jsonl"


def _as_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _iso_z(ts: datetime) -> str:
    return _as_utc(ts).isoformat().replace("+00:00", "Z")


def _file_lacks_trailing_newline(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"
    except FileNotFoundError:
        return False


def _one_line(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", " ")


class ResearchLog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_research_log_path()

    def append(
        self,
        kind: str,
        message: str,
        *,
        actor: str = "system",
        run_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> LogEntry:
        entry = LogEntry.model_validate(
            {
                "ts": datetime.now(UTC),
                "actor": actor,
                "kind": kind,
                "message": message,
                "run_id": run_id,
                "payload": dict(payload or {}),
            }
        )
        record = entry.model_dump(mode="json")
        record["ts"] = _iso_z(entry.ts)
        line = json.dumps(record, ensure_ascii=False) + "\n"

        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_separator = _file_lacks_trailing_newline(self.path)
        with open(self.path, "ab") as fh:
            if needs_separator:
                fh.write(b"\n")
            fh.write(line.encode("utf-8"))
        return entry

    def entries(self) -> list[LogEntry]:
        if not self.path.exists():
            return []
        out: list[LogEntry] = []
        with open(self.path, encoding="utf-8-sig") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    out.append(LogEntry.model_validate_json(line))
                except ValueError as exc:
                    raise ValueError(
                        f"{self.path}:{lineno}: malformed research-log entry: {exc}"
                    ) from exc
        return out

    def to_markdown(self) -> str:
        entries = sorted(self.entries(), key=lambda e: _as_utc(e.ts))
        lines = ["# SOLO research log", ""]
        current_day: str | None = None
        for entry in entries:
            ts = _as_utc(entry.ts)
            day = ts.date().isoformat()
            if day != current_day:
                if current_day is not None:
                    lines.append("")
                lines.extend([f"## {day}", ""])
                current_day = day
            lines.append(self._bullet(entry, ts))
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _bullet(entry: LogEntry, ts: datetime) -> str:
        who = entry.actor if entry.run_id is None else f"{entry.actor}, run `{entry.run_id}`"
        stamp = ts.strftime("%H:%M:%S")
        text = f"- **{stamp}Z** `{entry.kind}` ({who}): {_one_line(entry.message)}"
        if entry.payload:
            compact = json.dumps(entry.payload, separators=(",", ":"), ensure_ascii=False)
            text += f" — `{compact}`"
        return text
