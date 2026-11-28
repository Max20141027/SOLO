from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import structlog
from pydantic import ValidationError
from solo.logging import ResearchLog, configure_logging, default_research_log_path, get_logger
from solo.models import LogEntry

_ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")


@pytest.fixture(autouse=True)
def _reset_logging_state() -> Iterator[None]:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == "solo":
            root.removeHandler(handler)
            handler.close()
    structlog.reset_defaults()


def _solo_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if h.get_name() == "solo"]


def _json_lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_default_research_log_path_has_the_expected_shape() -> None:
    path = default_research_log_path()
    assert path.parts[-3:] == ("docs", "research_log", "entries.jsonl")


def test_entries_parse_multiple_seed_entries(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    rows = [
        {
            "ts": "2026-09-22T00:00:00Z",
            "actor": "user",
            "kind": "note",
            "message": "first",
            "run_id": None,
            "payload": {"tic_id": 261136679},
        },
        {
            "ts": "2026-09-22T08:10:00Z",
            "actor": "system",
            "kind": "run",
            "message": "second",
            "run_id": None,
            "payload": {"n": 2},
        },
        {
            "ts": "2026-09-22T08:45:00Z",
            "actor": "user",
            "kind": "decision",
            "message": "third",
            "run_id": None,
            "payload": {"plan_version": "0.2"},
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    entries = ResearchLog(path).entries()
    assert len(entries) == 3
    first, second, third = entries
    assert [e.kind for e in (first, second, third)] == ["note", "run", "decision"]
    assert [e.actor for e in (first, second, third)] == ["user", "system", "user"]
    assert first.ts == datetime(2026, 9, 22, 0, 0, tzinfo=UTC)
    assert second.ts == datetime(2026, 9, 22, 8, 10, tzinfo=UTC)
    assert third.ts == datetime(2026, 9, 22, 8, 45, tzinfo=UTC)
    assert all(e.ts.tzinfo is not None for e in (first, second, third))
    assert first.payload["tic_id"] == 261136679
    assert second.payload["n"] == 2
    assert third.payload == {"plan_version": "0.2"}
    assert all(e.run_id is None for e in (first, second, third))


def test_entries_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert ResearchLog(tmp_path / "nope.jsonl").entries() == []


def test_append_writes_utf8_lf_json_lines_with_z_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "log" / "entries.jsonl"
    log = ResearchLog(path)

    e1 = log.append(
        "note",
        "π Mensae first light",
        actor="user",
        payload={"tic_id": 261136679, "nested": {"a": [1, 2.5], "b": None}},
    )
    e2 = log.append("run", "search finished", run_id="01ARZ3NDEKTSV4RRFFQ69G5FAV")

    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r" not in raw
    lines = raw.split(b"\n")
    assert len(lines) == 3 and lines[2] == b""
    d1, d2 = (json.loads(line.decode("utf-8")) for line in lines[:2])

    assert _ISO_Z.match(d1["ts"]) and _ISO_Z.match(d2["ts"])
    assert list(d1) == ["ts", "actor", "kind", "message", "run_id", "payload"]
    assert d1["actor"] == "user" and d1["kind"] == "note"
    assert d1["message"] == "π Mensae first light"
    assert "π".encode() in raw
    assert d1["run_id"] is None
    assert d1["payload"] == {"tic_id": 261136679, "nested": {"a": [1, 2.5], "b": None}}
    assert d2["run_id"] == "01ARZ3NDEKTSV4RRFFQ69G5FAV" and d2["payload"] == {}

    for entry in (e1, e2):
        assert isinstance(entry, LogEntry)
        assert entry.ts.tzinfo is not None and entry.ts.utcoffset() == timedelta(0)
    assert e1.actor == "user"
    assert e2.actor == "system"
    assert log.entries() == [e1, e2]


def test_append_only_extends_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    seed = [
        {"ts": "2026-09-22T00:00:00Z", "actor": "user", "kind": "note", "message": "a"},
        {"ts": "2026-09-22T08:10:00Z", "actor": "system", "kind": "run", "message": "b"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in seed), encoding="utf-8")
    before = path.read_bytes()
    n_before = len(ResearchLog(path).entries())

    ResearchLog(path).append("deviation", "windowed the biweight differently", payload={"k": 1})

    after = path.read_bytes()
    assert after.startswith(before)
    assert len(after) > len(before)
    assert len(ResearchLog(path).entries()) == n_before + 1


def test_append_repairs_a_missing_trailing_newline(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    seed = b'{"ts": "2026-09-22T00:00:00Z", "actor": "user", "kind": "note", "message": "x"}'
    path.write_bytes(seed)

    ResearchLog(path).append("note", "y")

    entries = ResearchLog(path).entries()
    assert [e.message for e in entries] == ["x", "y"]
    assert path.read_bytes().startswith(seed + b"\n")


def test_append_rejects_unknown_actor_without_touching_the_file(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    with pytest.raises(ValidationError):
        ResearchLog(path).append("note", "x", actor="robot")
    assert not path.exists()


def test_entries_raise_on_a_malformed_line(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    path.write_bytes(b'{"ts": "2026-09-22T00:00:00Z", "kind": "note", "message": "ok"}\nnot json\n')
    with pytest.raises(ValueError, match=r"entries\.jsonl:2"):
        ResearchLog(path).entries()


def test_to_markdown_groups_entries_by_utc_day(tmp_path: Path) -> None:
    path = tmp_path / "entries.jsonl"
    rows = [
        {
            "ts": "2026-09-23T00:01:00Z",
            "actor": "system",
            "kind": "run",
            "message": "solo search --tic 261136679",
            "run_id": "01ARZ3NDEKTSV4RRFFQ69G5FAV",
            "payload": {"n_events": 3},
        },
        {
            "ts": "2026-09-22T23:59:00Z",
            "actor": "user",
            "kind": "decision",
            "message": "PLAN v0.2 approved\nsecond line",
            "run_id": None,
            "payload": {"plan_version": "0.2", "ok": True},
        },
        {
            "ts": "2026-09-23T01:30:00+02:00",
            "actor": "system",
            "kind": "note",
            "message": "no payload here",
            "run_id": None,
            "payload": {},
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    md = ResearchLog(path).to_markdown()

    assert md.startswith("# SOLO research log\n")
    assert md.count("## 2026-09-22") == 1 and md.count("## 2026-09-23") == 1
    assert md.index("## 2026-09-22") < md.index("## 2026-09-23")
    bullets = [line for line in md.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
    note, decision, run = bullets
    assert decision.startswith("- **23:59:00Z** `decision` (user): PLAN v0.2 approved second line")
    assert decision.endswith('`{"plan_version":"0.2","ok":true}`')
    assert note == "- **23:30:00Z** `note` (system): no payload here"
    assert "`run`" in run and "run `01ARZ3NDEKTSV4RRFFQ69G5FAV`" in run
    assert run.endswith('`{"n_events":3}`')
    day23 = md.split("## 2026-09-23")[1]
    assert day23.count("\n- ") == 1


def test_to_markdown_of_an_empty_log(tmp_path: Path) -> None:
    md = ResearchLog(tmp_path / "entries.jsonl").to_markdown()
    assert md == "# SOLO research log\n\n"


def test_configure_logging_json_lines(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG", json_logs=True)
    log = get_logger("solo.test_logging")

    log.info("hello", tic_id=261136679)
    log.debug("dbg")
    logging.getLogger("lightkurve").warning("foreign %s", "record")

    records = _json_lines(capsys.readouterr().err)
    assert [r["event"] for r in records] == ["hello", "dbg", "foreign record"]
    assert records[0]["tic_id"] == 261136679
    assert records[0]["level"] == "info" and records[0]["logger"] == "solo.test_logging"
    assert records[2]["level"] == "warning" and records[2]["logger"] == "lightkurve"
    assert all(_ISO_Z.match(r["timestamp"]) for r in records)


def test_configure_logging_filters_by_level_and_is_idempotent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("WARNING", json_logs=True)
    configure_logging("warning", json_logs=True)
    assert len(_solo_handlers()) == 1

    log = get_logger("solo.test_logging")
    log.info("quiet")
    log.warning("loud", n=2)

    records = _json_lines(capsys.readouterr().err)
    assert [r["event"] for r in records] == ["loud"]
    assert records[0]["n"] == 2


def test_configure_logging_console_renderer(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    get_logger("solo.test_logging").info("console hello", sector=1)
    err = capsys.readouterr().err
    assert "console hello" in err and "sector=1" in err
    assert "\x1b[" not in err


def test_configure_logging_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging("LOUD")


def test_get_logger_without_configuration_installs_no_handlers() -> None:
    structlog.reset_defaults()
    log = get_logger("solo.test_logging")
    assert isinstance(log.bind(a=1), structlog.stdlib.BoundLogger)
    assert _solo_handlers() == []
    log.info("nobody is listening")
