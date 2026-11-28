from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest
from solo import sector
from solo.config import SoloConfig
from solo.jobs import JobSummary


def make_summary(
    done: int = 0, failed: int = 0, pending: int = 0, running: int = 0, skipped: int = 0
) -> JobSummary:
    return JobSummary(
        job_id="sector",
        stage="sector",
        total=done + failed + pending + running + skipped,
        done=done,
        failed=failed,
        skipped=skipped,
        pending=pending,
        running=running,
        elapsed_s=0.0,
    )


@pytest.mark.parametrize(
    ("minutes", "text"),
    [
        (0.2, "less than a minute"),
        (0.0, "less than a minute"),
        (1.0, "1 min"),
        (45.0, "45 min"),
        (60.0, "1 h"),
        (192.0, "3 h 12 min"),
        (270.4, "4 h 30 min"),
    ],
)
def test_english_duration(minutes: float, text: str) -> None:
    assert sector.english_duration(minutes) == text


def test_progress_sentence_reads_like_a_status_update() -> None:
    summary = make_summary(done=3200, pending=12794)
    line = sector.progress_sentence(
        2,
        summary,
        finished_this_call=3200,
        elapsed_s=3200 * 60.0 / 60.0,
        clock=datetime(2026, 10, 6, 12, 41),
    )
    assert line.startswith("[12:41] Searching Sector 2: 3,200 of 15,994 stars done (20%).")
    assert "About 3 h 33 min left." in line
    assert line.endswith("No problems so far.")


def test_progress_sentence_has_good_grammar_when_nearly_done() -> None:
    line = sector.progress_sentence(
        2, make_summary(done=990, pending=10), finished_this_call=990, elapsed_s=3600.0
    )
    assert "Less than a minute left." in line
    assert "About less" not in line


def test_progress_sentence_waits_for_enough_stars_before_estimating() -> None:
    line = sector.progress_sentence(
        2, make_summary(done=5, pending=95), finished_this_call=5, elapsed_s=30.0
    )
    assert "Still working out how long it will take." in line
    assert "left." not in line


def test_progress_sentence_reports_problems_and_completion() -> None:
    line = sector.progress_sentence(
        2, make_summary(done=98, failed=2), finished_this_call=100, elapsed_s=60.0
    )
    assert "All stars are finished." in line
    assert "2 stars hit a problem" in line
    one = sector.progress_sentence(
        2, make_summary(done=99, failed=1), finished_this_call=100, elapsed_s=60.0
    )
    assert "1 star hit a problem" in one


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_reporter_announces_once_a_minute_and_notifies_at_milestones(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(sector.time, "monotonic", clock)
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        sector,
        "notify",
        lambda cfg, kind, title, message, **kw: sent.append((kind, title)),
    )
    lines: list[str] = []
    report = sector._progress_reporter(2, 0, clock.now, cfg, lines.append)
    steps = [(10, 90, 0), (20, 80, 30), (30, 70, 70), (60, 40, 135), (80, 20, 150), (100, 0, 210)]
    for done, pending, tick in steps:
        clock.now = 1000.0 + tick
        report(make_summary(done=done, pending=pending))
    assert len(lines) == 4
    assert [kind for kind, _ in sent] == ["sector_progress"] * 3
    assert [title for _, title in sent] == [
        "Sector 2 search is 25% done",
        "Sector 2 search is 50% done",
        "Sector 2 search is 75% done",
    ]


def test_reporter_notifies_when_many_stars_fail(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(sector.time, "monotonic", clock)
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(
        sector,
        "notify",
        lambda cfg, kind, title, message, **kw: sent.append({"kind": kind, **kw}),
    )
    report = sector._progress_reporter(2, 0, clock.now, cfg, None)
    clock.now += 10
    report(make_summary(done=1, failed=2, pending=97))
    assert sent == []
    clock.now += 10
    report(make_summary(done=1, failed=6, pending=93))
    assert [item["kind"] for item in sent] == ["sector_problems"]
    assert sent[0]["level"] == "action_needed"
    clock.now += 10
    report(make_summary(done=1, failed=6, pending=93))
    assert len(sent) == 1


def test_reporter_without_a_config_only_announces(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(sector.time, "monotonic", clock)
    lines: list[str] = []
    report = sector._progress_reporter(2, 0, clock.now, None, lines.append)
    report(make_summary(done=30, pending=70))
    assert len(lines) == 1
