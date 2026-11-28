from __future__ import annotations

from pathlib import Path

import pytest
from solo.models import EventRecord, VettingResult
from solo.stages.s4_vetting.binaries import (
    EXCLUSIONS_NAME,
    MIN_COMPANION_SNR,
    TEST_NAME,
    apply_stellar_companions,
    load_exclusions,
    stellar_companions,
)
from solo.stages.s4_vetting.cascade import decide


def make_event(tic: int, rank: int, snr: float, depth_ppm: float) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S096-{rank:02d}",
        tic_id=tic,
        sector=96,
        t0=3900.0 + rank,
        duration_h=3.5,
        depth_ppm=depth_ppm,
        depth_err_ppm=100.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=rank,
    )


def depth_row(event: EventRecord, status: str) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=0,
        test="depth_radius",
        status=status,  # type: ignore[arg-type]
        note="",
    )


def rows_for(*pairs: tuple[EventRecord, str]) -> dict[str, dict[str, VettingResult]]:
    return {event.event_id: {"depth_radius": depth_row(event, status)} for event, status in pairs}


def write_file(root: Path, text: str) -> None:
    (root / EXCLUSIONS_NAME).write_text(text, encoding="utf-8")


def test_a_missing_exclusion_file_means_no_exclusions(tmp_path: Path) -> None:
    assert load_exclusions(tmp_path) == {}


def test_the_exclusion_file_is_read_with_reasons_and_tolerates_clutter(tmp_path: Path) -> None:
    write_file(
        tmp_path,
        "tic_id,reason\n"
        "34040424,eclipsing binary; community candidate CTOI-34040424.01\n"
        "\n"
        "# a note to self\n"
        "  1234 , listed variable star \n"
        "999\n"
        "not-a-number,whatever\n"
        "-5,negative\n",
    )
    found = load_exclusions(tmp_path)
    assert found == {
        34040424: "eclipsing binary; community candidate CTOI-34040424.01",
        1234: "listed variable star",
        999: "no reason given",
    }


def test_the_header_row_is_optional(tmp_path: Path) -> None:
    write_file(tmp_path, "77,a reason\n")
    assert load_exclusions(tmp_path) == {77: "a reason"}


def test_a_star_on_the_list_loses_every_event(tmp_path: Path) -> None:
    first, second, other = (
        make_event(5, 1, 20.0, 900.0),
        make_event(5, 2, 12.0, 700.0),
        make_event(6, 1, 20.0, 900.0),
    )
    flagged = stellar_companions([first, second, other], {}, {5: "known binary"})
    assert set(flagged) == {first.event_id, second.event_id}
    row = flagged[first.event_id]
    assert row.test == TEST_NAME and row.status == "fail" and row.tier == 0
    assert row.note == "excluded by hand: known binary"
    assert row.metrics["source"] == "exclusion file"


def test_a_deep_event_on_the_same_star_marks_the_others_as_a_binary() -> None:
    deep = make_event(7, 1, 191.0, 81_848.0)
    shallow = make_event(7, 4, 29.8, 6_733.0)
    results = rows_for((deep, "fail"), (shallow, "pass"))
    flagged = stellar_companions([deep, shallow], results, {})
    assert set(flagged) == {shallow.event_id}
    row = flagged[shallow.event_id]
    assert "too deep for a planet" in row.note and "81,848 ppm" in row.note
    assert "signal-to-noise 191" in row.note and "eclipsing binary" in row.note
    assert row.metrics["sibling_event_id"] == deep.event_id
    assert row.metrics["sibling_depth_ppm"] == 81848.0


def test_the_deepest_sibling_is_the_evidence() -> None:
    a, b, c = (
        make_event(8, 1, 40.0, 30_000.0),
        make_event(8, 2, 150.0, 50_000.0),
        make_event(8, 3, 15.0, 800.0),
    )
    results = rows_for((a, "fail"), (b, "fail"), (c, "pass"))
    flagged = stellar_companions([a, b, c], results, {})
    assert flagged[c.event_id].metrics["sibling_event_id"] == b.event_id
    assert flagged[a.event_id].metrics["sibling_event_id"] == b.event_id
    assert b.event_id not in flagged


@pytest.mark.parametrize(
    ("snr", "status"),
    [(MIN_COMPANION_SNR - 1.0, "fail"), (200.0, "pass"), (200.0, "uncertain")],
)
def test_weak_or_planet_sized_siblings_do_not_trigger_the_rule(snr: float, status: str) -> None:
    sibling = make_event(9, 1, snr, 50_000.0)
    candidate = make_event(9, 2, 25.0, 1_000.0)
    results = rows_for((sibling, status), (candidate, "pass"))
    assert stellar_companions([sibling, candidate], results, {}) == {}


def test_other_stars_are_never_touched() -> None:
    deep = make_event(10, 1, 300.0, 60_000.0)
    neighbour_star = make_event(11, 1, 25.0, 1_000.0)
    results = rows_for((deep, "fail"), (neighbour_star, "pass"))
    assert stellar_companions([deep, neighbour_star], results, {}) == {}


def test_applying_the_flags_stores_a_hard_failure_that_rejects_the_event() -> None:
    deep = make_event(12, 1, 120.0, 70_000.0)
    shallow = make_event(12, 2, 28.0, 5_000.0)
    results = rows_for((deep, "fail"), (shallow, "pass"))
    assert decide(shallow, list(results[shallow.event_id].values())).verdict == "survivor"
    changed = apply_stellar_companions(results, stellar_companions([deep, shallow], results, {}))
    assert changed == 1
    verdict = decide(shallow, list(results[shallow.event_id].values()))
    assert verdict.verdict == "rejected" and verdict.stopped_at == TEST_NAME


def test_applying_flags_for_unknown_events_is_ignored() -> None:
    event = make_event(13, 1, 20.0, 900.0)
    flagged = stellar_companions([event], {}, {13: "x"})
    assert apply_stellar_companions({}, flagged) == 0


def test_the_loader_survives_odd_encodings_and_spreadsheet_formats(tmp_path: Path) -> None:
    raw = (
        "tic_id,reason\r\n"
        "340404240.0,float formatted\r\n"
        "3.40404E+08,mangled by a spreadsheet\r\n"
        "55,caf\xe9 note\r\n"
        "7.5,not whole\r\n"
    ).encode("cp1252")
    (tmp_path / EXCLUSIONS_NAME).write_bytes(raw)
    found = load_exclusions(tmp_path)
    assert set(found) == {340404240, 55}
    assert found[340404240] == "float formatted"
    assert found[55].startswith("caf")


def test_an_empty_exclusion_file_means_no_exclusions(tmp_path: Path) -> None:
    (tmp_path / EXCLUSIONS_NAME).write_text("", encoding="utf-8")
    assert load_exclusions(tmp_path) == {}
