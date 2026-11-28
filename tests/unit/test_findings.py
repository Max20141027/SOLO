from __future__ import annotations

import pandas as pd
import pytest
from solo import findings
from solo.config import SoloConfig
from solo.models import EventRecord, PipelineFlags, Verdict, VettingResult
from solo.stages.s4_vetting.cascade import TEST_SPECS, decide

ALL_TESTS = [spec.name for spec in TEST_SPECS] + [
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "codip",
    "flux_recovery",
    "stellar_companion",
    "periodic_wave",
]
STRICT = (
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "codip",
    "flux_recovery",
    "asteroid",
    "known_object",
)
CLEAN = ("systematics_window", "shape", "depth_radius", "flare_artifact", "secondary")


def make_event(
    tic: int,
    snr: float = 12.0,
    rank: int = 1,
    t0: float = 1330.0,
    shape: dict[str, float] | None = None,
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S002-{rank:02d}",
        tic_id=tic,
        sector=2,
        run_id="r",
        t0=t0,
        duration_h=3.5,
        depth_ppm=2000.0,
        depth_err_ppm=100.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=rank,
        above_threshold=True,
        level1_shape={"trap_ingress_frac": 0.2, "dbic_u_v": -3.0} if shape is None else shape,
    )


def row(
    event: EventRecord,
    test: str,
    status: str = "pass",
    metrics: dict[str, float] | None = None,
) -> VettingResult:
    tier = {"known_object": 1, "neighbours": 1, "asteroid": 1, "centroid": 2}.get(test, 0)
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=tier,
        test=test,
        status=status,  # type: ignore[arg-type]
        note="",
        metrics=metrics or {},
    )


def rows_for(
    event: EventRecord, psf: float | None = None, **status: str
) -> dict[str, VettingResult]:
    tests = {name: "pass" for name in (*CLEAN, *STRICT, "centroid")}
    tests.update({"neighbours": "pass"})
    tests.update(status)
    found = {name: row(event, name, value) for name, value in tests.items() if value != "absent"}
    if psf is not None and "neighbours" in found:
        found["neighbours"] = row(
            event, "neighbours", tests["neighbours"], {"psf_min_required_depth": psf}
        )
    return found


def flag(event: EventRecord, **fields: bool) -> PipelineFlags:
    return PipelineFlags(event_id=event.event_id, tic_id=event.tic_id, sector=2, **fields)


def leads_of(
    event: EventRecord,
    cfg: SoloConfig,
    flags: dict[str, PipelineFlags] | None = None,
    inverted: pd.DataFrame | None = None,
    radius: float | None = 1.0,
    psf: float | None = None,
    **status: str,
) -> list[findings.Lead]:
    events = {event.event_id: event}
    rows = {event.event_id: rows_for(event, psf, **status)}
    verdicts = findings.decide_all(events, rows)
    stars = {event.tic_id: {"tmag": 9.0, "radius_rsun": radius}}
    return findings.select_leads(events, rows, verdicts, flags or {}, stars, cfg, inverted)


def test_every_test_name_has_a_distinct_plain_phrase() -> None:
    phrases = [findings.reason_phrase(name) for name in ALL_TESTS]
    assert len(set(phrases)) == len(ALL_TESTS)
    for name, phrase in zip(ALL_TESTS, phrases, strict=True):
        assert phrase and "_" not in phrase, name
        assert phrase != name
    assert findings.reason_phrase("variability") == "the star itself varies as much as the dip"
    assert "sky-background" in findings.reason_phrase("bkg_excursion")
    assert "the star did not dim" in findings.reason_phrase("bkg_excursion")
    assert findings.reason_phrase("sap_concordance") == (
        "the dip appears only in the corrected light curve, not in the raw flux"
    )
    assert "asteroid" in findings.reason_phrase("asteroid")
    assert "known" in findings.reason_phrase("known_object")
    assert "pixel" in findings.reason_phrase("centroid")


def test_unknown_test_names_fall_back_to_the_name_with_spaces() -> None:
    assert findings.reason_phrase("some_new_test") == "some new test"


def build_mixed() -> tuple[dict[str, EventRecord], dict[str, dict[str, VettingResult]]]:
    events: dict[str, EventRecord] = {}
    rows: dict[str, dict[str, VettingResult]] = {}
    plan = (
        [("variability", "fail")] * 5
        + [("shape", "fail")] * 3
        + [("asteroid", "fail")] * 3
        + [("neighbours", "fail")] * 1
        + [("centroid", "fail")] * 1
        + [("depth_radius", "fail")] * 1
        + [("known_object", "known")] * 2
        + [(None, "pass")] * 4
    )
    for index, (test, status) in enumerate(plan):
        event = make_event(1000 + index)
        events[event.event_id] = event
        rows[event.event_id] = rows_for(event, **({test: status} if test else {}))
    return events, rows


def test_tally_counts_each_verdict_and_orders_reasons_by_count_then_name() -> None:
    events, rows = build_mixed()
    verdicts = findings.decide_all(events, rows)
    tally = findings.tally_verdicts(verdicts)
    assert tally.total == 20
    assert tally.rejected == 14
    assert tally.known == 2
    assert tally.standing == 4
    assert tally.by_test == (
        ("variability", 5),
        ("asteroid", 3),
        ("shape", 3),
        ("centroid", 1),
        ("depth_radius", 1),
        ("neighbours", 1),
    )
    assert verdicts[next(iter(verdicts))].verdict == "rejected"


def test_tally_agrees_with_the_cascade_decision_for_every_event() -> None:
    events, rows = build_mixed()
    verdicts = findings.decide_all(events, rows)
    for event_id, event in events.items():
        assert verdicts[event_id] == decide(event, list(rows[event_id].values()))


def test_tally_of_nothing_is_all_zero() -> None:
    tally = findings.tally_verdicts({})
    assert (tally.total, tally.rejected, tally.known, tally.standing) == (0, 0, 0, 0)
    assert "0 rejected" in findings.console_line(tally, [])


def test_console_line_shows_four_reasons_then_counts_the_rest() -> None:
    events, rows = build_mixed()
    tally = findings.tally_verdicts(findings.decide_all(events, rows))
    line = findings.console_line(tally, [])
    assert line.startswith("So far: 20 events checked, 14 rejected (")
    assert "5 the star itself varies as much as the dip" in line
    assert "3 a moving object (asteroid)" in line
    assert "and 2 more for 2 other reasons" in line
    assert "a neighbouring star could explain it" not in line
    assert "2 already known" in line
    assert "4 still standing" in line
    assert "none of them looks like a new lead yet" in line
    assert "\n" not in line


def test_console_line_with_a_single_other_reason_uses_the_singular() -> None:
    events, rows = build_mixed()
    verdicts = findings.decide_all(events, rows)
    keep = {eid: v for eid, v in verdicts.items() if v.stopped_at not in {"neighbours"}}
    tally = findings.tally_verdicts(keep)
    line = findings.console_line(tally, [])
    assert "other reason" not in line
    assert len(tally.by_test) == 5
    assert all(findings.reason_phrase(test) in line for test, _ in tally.by_test)


def test_a_leads_note_replaces_the_lead_sentence() -> None:
    events, rows = build_mixed()
    tally = findings.tally_verdicts(findings.decide_all(events, rows))
    line = findings.console_line(
        tally, [], "leads are not announced because a catalogue list is missing"
    )
    assert line.endswith(
        "still standing, leads are not announced because a catalogue list is missing."
    )
    assert "none of them looks like a new lead yet" not in line


def lead(tic: int, snr: float = 23.0, hours: float = 3.5) -> findings.Lead:
    return findings.Lead(f"{tic}-S002-01", tic, hours, snr, f"TIC {tic}: a dip. Nothing odd.")


def test_console_line_names_leads_and_stays_short_even_when_crowded() -> None:
    events, rows = build_mixed()
    tally = findings.tally_verdicts(findings.decide_all(events, rows))
    leads = [lead(69818173 + i, 23.0 - i) for i in range(7)]
    line = findings.console_line(tally, leads)
    assert "7 of them possible leads" in line
    assert "TIC 69818173 (3.5-hour dip, signal-to-noise 23)" in line
    assert line.endswith("more.")
    assert len(line) <= 320
    big = findings.Tally(
        total=4827,
        rejected=4000,
        known=300,
        standing=527,
        by_test=tuple((name, 900 - i) for i, name in enumerate(ALL_TESTS)),
    )
    long_line = findings.console_line(big, [lead(1234567890 + i, 123.4, 123.4) for i in range(40)])
    assert len(long_line) <= 320
    assert long_line.startswith("So far: 4,827 events checked, 4,000 rejected")
    assert "possible lead" in long_line


def test_a_single_lead_is_spelled_in_the_singular() -> None:
    tally = findings.Tally(10, 4, 0, 6, (("shape", 4),))
    line = findings.console_line(tally, [lead(5)])
    assert "1 of them a possible lead: TIC 5 (3.5-hour dip, signal-to-noise 23)" in line


def test_stage0_line_says_how_many_go_forward() -> None:
    tally = findings.Tally(4827, 3100, 0, 1727, (("shape", 2000), ("systematics_window", 1100)))
    line = findings.stage0_line(tally)
    assert "4,827 events" in line
    assert "3,100 already rejected" in line
    assert "1,727 go forward to the next checks" in line
    assert len(line) <= 320


def test_a_clean_event_with_every_check_passed_is_a_lead(cfg: SoloConfig) -> None:
    event = make_event(77, snr=12.0)
    found = leads_of(event, cfg)
    assert [item.event_id for item in found] == [event.event_id]
    assert found[0].tic_id == 77 and found[0].snr == 12.0 and found[0].duration_h == 3.5
    assert "TIC 77" in found[0].sentence and "3.5-hour dip" in found[0].sentence


@pytest.mark.parametrize("which", ["spoc_tce", "toi_at_time", "qlp_public"])
def test_events_flagged_as_already_known_are_not_leads(cfg: SoloConfig, which: str) -> None:
    event = make_event(77)
    assert leads_of(event, cfg, flags={event.event_id: flag(event, **{which: True})}) == []
    assert leads_of(event, cfg, flags={event.event_id: flag(event)}) != []


def test_low_signal_events_are_not_leads(cfg: SoloConfig) -> None:
    floor = cfg.search.snr_threshold + 1.0
    assert leads_of(make_event(1, snr=floor - 0.1), cfg) == []
    assert leads_of(make_event(1, snr=floor + 0.1), cfg) != []


@pytest.mark.parametrize("missing", STRICT)
def test_nothing_is_a_lead_before_the_strict_checks_have_run(cfg: SoloConfig, missing: str) -> None:
    event = make_event(1)
    assert leads_of(event, cfg, **{missing: "absent"}) == []
    assert leads_of(event, cfg, **{missing: "not_run"}) == []


@pytest.mark.parametrize("missing", ["neighbours", "centroid", "shape", "systematics_window"])
def test_the_other_checks_do_not_have_to_have_run(cfg: SoloConfig, missing: str) -> None:
    event = make_event(1)
    assert leads_of(event, cfg, **{missing: "absent"}) != []
    assert leads_of(event, cfg, **{missing: "not_run"}) != []


@pytest.mark.parametrize("test", STRICT)
def test_uncertain_or_failed_strict_checks_remove_a_lead(cfg: SoloConfig, test: str) -> None:
    event = make_event(1)
    assert leads_of(event, cfg, **{test: "uncertain"}) == []
    assert leads_of(event, cfg, **{test: "fail"}) == []


@pytest.mark.parametrize(
    "test", ["neighbours", "centroid", "shape", "systematics_window", "flare_artifact", "secondary"]
)
def test_an_uncertain_check_outside_the_strict_list_keeps_a_lead_and_a_failure_removes_it(
    cfg: SoloConfig, test: str
) -> None:
    event = make_event(1)
    assert leads_of(event, cfg, **{test: "uncertain"}) != []
    assert leads_of(event, cfg, **{test: "fail"}) == []


@pytest.mark.parametrize(
    ("shape", "kept"),
    [
        ({"trap_ingress_frac": 0.30, "dbic_u_v": 10.0}, True),
        ({"trap_ingress_frac": 0.31, "dbic_u_v": 0.0}, False),
        ({"trap_ingress_frac": 0.1, "dbic_u_v": 10.5}, False),
        ({"trap_ingress_frac": 0.1}, False),
        ({}, False),
    ],
)
def test_a_lead_needs_a_flat_bottomed_dip(
    cfg: SoloConfig, shape: dict[str, float], kept: bool
) -> None:
    event = make_event(1, shape=shape)
    assert (leads_of(event, cfg) != []) is kept


@pytest.mark.parametrize(("radius", "kept"), [(1.0, True), (6.0, False), (None, False)])
def test_a_lead_needs_a_known_planet_sized_minimum_radius(
    cfg: SoloConfig, radius: float | None, kept: bool
) -> None:
    assert (leads_of(make_event(1), cfg, radius=radius) != []) is kept


@pytest.mark.parametrize(
    ("psf", "centroid", "neighbours", "grade"),
    [
        (None, "pass", "pass", "A"),
        (None, "not_run", "pass", "B"),
        (0.9, "not_run", "uncertain", "A"),
        (0.5, "not_run", "uncertain", "B"),
        (0.2, "uncertain", "uncertain", "B"),
        (0.2, "pass", "uncertain", "A"),
        (None, "not_run", "not_run", "B"),
    ],
)
def test_the_grade_comes_from_the_pixel_check_or_the_neighbour_geometry(
    cfg: SoloConfig, psf: float | None, centroid: str, neighbours: str, grade: str
) -> None:
    found = leads_of(make_event(1), cfg, psf=psf, centroid=centroid, neighbours=neighbours)
    assert [item.grade for item in found] == [grade]
    assert f"Grade {grade}" in found[0].sentence


def test_a_known_object_is_not_a_lead(cfg: SoloConfig) -> None:
    assert leads_of(make_event(1), cfg, known_object="known") == []


def test_leads_follow_the_noise_rule_of_the_final_report(cfg: SoloConfig) -> None:
    event = make_event(1, snr=12.0, t0=1330.0)
    quiet = pd.DataFrame({"tic_id": [1], "t0": [1340.0], "snr_emp": [5.0]})
    noisy = pd.DataFrame({"tic_id": [1], "t0": [1340.0], "snr_emp": [11.0]})
    twin = pd.DataFrame({"tic_id": [1], "t0": [1330.2], "snr_emp": [7.0]})
    assert leads_of(event, cfg, inverted=quiet) != []
    assert leads_of(event, cfg, inverted=None) != []
    assert leads_of(event, cfg, inverted=noisy) == []
    assert leads_of(event, cfg, inverted=twin) == []


def test_leads_are_ordered_strongest_first(cfg: SoloConfig) -> None:
    weak, strong = make_event(1, snr=10.0), make_event(2, snr=30.0)
    events = {weak.event_id: weak, strong.event_id: strong}
    rows = {weak.event_id: rows_for(weak), strong.event_id: rows_for(strong)}
    verdicts = findings.decide_all(events, rows)
    stars = {1: {"radius_rsun": 1.0}, 2: {"radius_rsun": 1.0}}
    found = findings.select_leads(events, rows, verdicts, {}, stars, cfg)
    assert [item.tic_id for item in found] == [2, 1]


def test_a_rejected_event_with_good_checks_is_not_a_lead(cfg: SoloConfig) -> None:
    event = make_event(1)
    events = {event.event_id: event}
    rows = {event.event_id: rows_for(event, centroid="fail")}
    verdicts: dict[str, Verdict] = findings.decide_all(events, rows)
    assert verdicts[event.event_id].verdict == "rejected"
    assert findings.select_leads(events, rows, verdicts, {}, {}, cfg) == []


def test_lead_popup_names_at_most_three_and_counts_the_rest() -> None:
    title, message = findings.lead_popup([lead(i) for i in range(1, 6)], 9)
    assert title == "5 new possible leads"
    assert "TIC 1 " in message and "TIC 3 " in message and "TIC 4 " not in message
    assert "and 2 more" in message and "9 possible leads in all" in message
    assert len(message) <= 250


def test_single_lead_popup_uses_the_full_sentence_when_it_fits() -> None:
    title, message = findings.lead_popup([lead(5)], 1)
    assert title == "New possible lead"
    assert message == "TIC 5: a dip. Nothing odd."
    long = findings.Lead("5-S002-01", 5, 3.5, 23.0, "x" * 400)
    _, clipped = findings.lead_popup([long], 1)
    assert clipped.startswith("TIC 5 (3.5-hour dip, signal-to-noise 23)") and len(clipped) <= 250


def test_lost_popup_says_which_test_ruled_the_lead_out() -> None:
    title, message = findings.lost_popup([(lead(5), findings.reason_phrase("centroid"))])
    assert title == "A lead was ruled out"
    assert "TIC 5" in message and "the pixel images point to a different star" in message
    many = [(lead(i), findings.reason_phrase("asteroid")) for i in range(1, 6)]
    title, message = findings.lost_popup(many)
    assert title == "5 leads were ruled out" and "and 2 more" in message and len(message) <= 250


def test_a_lead_is_only_ruled_out_by_a_verdict_or_a_check_that_has_actually_run() -> None:
    def row(test: str, status: str) -> VettingResult:
        return VettingResult(
            event_id="1-S002-01", tic_id=1, sector=2, tier=1, test=test, status=status, note=""
        )

    survivor = Verdict(event_id="1-S002-01", tic_id=1, sector=2, verdict="survivor")
    rejected = Verdict(
        event_id="1-S002-01", tic_id=1, sector=2, verdict="rejected", stopped_at="asteroid"
    )
    assert findings.ruled_out(rejected, {}) is True
    assert findings.ruled_out(survivor, {}) is False
    assert findings.ruled_out(survivor, {"asteroid": row("asteroid", "not_run")}) is False
    assert findings.ruled_out(survivor, {"asteroid": row("asteroid", "pass")}) is False
    assert findings.ruled_out(survivor, {"asteroid": row("asteroid", "uncertain")}) is True
    assert findings.ruled_out(survivor, {"bkg_excursion": row("bkg_excursion", "fail")}) is True
    assert (
        findings.ruled_out(survivor, {"sap_concordance": row("sap_concordance", "uncertain")})
        is True
    )
    assert findings.ruled_out(survivor, {"centroid": row("centroid", "uncertain")}) is False
    assert findings.ruled_out(survivor, {"centroid": row("centroid", "fail")}) is True
    assert findings.ruled_out(survivor, {"neighbours": row("neighbours", "uncertain")}) is False
    assert findings.ruled_out(None, {}) is False


def test_lost_reason_reads_the_verdict() -> None:
    def verdict(label: str, stopped: str | None) -> Verdict:
        return Verdict(
            event_id="e",
            tic_id=1,
            sector=2,
            verdict=label,  # type: ignore[arg-type]
            stopped_at=stopped,
        )

    assert findings.lost_reason(verdict("rejected", "asteroid")) == "a moving object (asteroid)"
    assert findings.lost_reason(verdict("known", None)) == "already a known object"
    assert findings.lost_reason(verdict("survivor", None)) == "a later check was not clear"
    assert findings.lost_reason(None) == "a later check was not clear"


def test_heartbeat_message_carries_stage_percent_and_counts() -> None:
    tally = findings.Tally(4827, 2000, 10, 2817, (("shape", 2000),))
    message = findings.heartbeat_message(2, 5, 40, tally, 3)
    assert "Stage 2 of 5 is 40% done" in message
    assert "2,000 events rejected" in message and "2,817 still standing" in message
    assert "3 possible leads" in message and len(message) <= 250
    assert "no possible leads yet" in findings.heartbeat_message(1, 5, 5, tally, 0)


def test_stage_done_sentence_counts() -> None:
    tally = findings.Tally(100, 60, 5, 35, (("shape", 60),))
    sentence = findings.stage_done_sentence(tally, 1)
    assert "60 of 100 events are rejected" in sentence and "35 still standing" in sentence
    assert "1 possible lead." in sentence


def test_fit_cuts_long_text_at_a_word_and_leaves_short_text_alone() -> None:
    assert findings.fit("short", 250) == "short"
    cut = findings.fit("word " * 100, 60)
    assert len(cut) <= 60 and cut.endswith("...")


def test_final_sentence_names_the_best_lead() -> None:
    assert findings.final_leads_sentence(pd.DataFrame()) == "No possible leads."
    frame = pd.DataFrame(
        {
            "event_id": ["9-S002-01", "8-S002-01"],
            "tic_id": [9, 8],
            "duration_h": [3.5, 2.0],
            "snr_emp": [23.0, 11.0],
            "description": ["a", "b"],
        }
    )
    assert findings.final_leads_sentence(frame.head(1)) == (
        "1 possible lead: TIC 9 (3.5-hour dip, signal-to-noise 23)."
    )
    assert findings.final_leads_sentence(frame) == (
        "2 possible leads, the best is TIC 9 (3.5-hour dip, signal-to-noise 23)."
    )
    graded = frame.assign(grade=["B", "A"])
    assert findings.final_leads_sentence(graded) == (
        "2 possible leads, the best is TIC 9 (3.5-hour dip, signal-to-noise 23, grade B)."
    )


def test_a_lead_phrase_names_the_grade_in_words() -> None:
    graded = findings.Lead("5-S002-01", 5, 3.5, 23.0, "x", "A")
    assert findings.lead_phrase(graded) == "TIC 5 (3.5-hour dip, signal-to-noise 23, grade A)"
    assert findings.lead_phrase(lead(5)) == "TIC 5 (3.5-hour dip, signal-to-noise 23)"


def test_leads_saved_before_grades_existed_can_still_be_restored() -> None:
    old = {
        "event_id": "5-S002-01",
        "tic_id": 5,
        "duration_h": 3.5,
        "snr": 23.0,
        "sentence": "TIC 5: a dip.",
    }
    assert findings.Lead(**old).grade == ""
    assert findings.Lead(**old, grade="B").grade == "B"
