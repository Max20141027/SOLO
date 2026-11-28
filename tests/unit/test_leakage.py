from __future__ import annotations

import pytest
from solo.models import EventRecord
from solo.stages.s4_vetting import cascade
from solo.stages.s4_vetting.cascade import decide
from solo.stages.s4_vetting.leakage import (
    PIXEL_ARCSEC,
    TEST_NAME,
    apply_neighbour_leaks,
    leak_share,
    neighbour_leaks,
    separation_arcsec,
)

TARGET = 15521072
SOURCE = 15521048
DEC = -48.60665
RA = 185.23952


def make_event(
    tic: int, depth_ppm: float, t0: float = 3054.12, duration_h: float = 10.3, snr: float = 15.0
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S064-01",
        tic_id=tic,
        sector=64,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=70.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.2,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def stars(sep_arcsec: float = 61.6, source_tmag: float = 11.795) -> dict[int, dict[str, float]]:
    return {
        TARGET: {"ra_deg": RA, "dec_deg": DEC, "tmag": 9.16},
        SOURCE: {"ra_deg": RA, "dec_deg": DEC - sep_arcsec / 3600.0, "tmag": source_tmag},
    }


def test_the_lead_that_prompted_the_rule_is_caught() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, t0=3054.14, duration_h=5.06, snr=277.0)
    flagged = neighbour_leaks([target, source], stars())
    row = flagged[target.event_id]
    assert row.status == "fail"
    assert row.test == TEST_NAME
    assert row.metrics["source_tic"] == SOURCE
    assert row.metrics["needed_leak_share"] == pytest.approx(0.094, abs=0.002)
    assert source.event_id not in flagged


def test_a_failed_leak_rejects_the_dip() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, t0=3054.14, duration_h=5.06, snr=277.0)
    results: dict = {target.event_id: {}}
    assert apply_neighbour_leaks(results, neighbour_leaks([target, source], stars())) == 1
    verdict = decide(target, list(results[target.event_id].values()))
    assert verdict.verdict == "rejected"
    assert verdict.stopped_at == TEST_NAME


def test_a_dip_at_another_time_is_not_flagged() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, t0=3060.0, duration_h=5.06, snr=277.0)
    assert neighbour_leaks([target, source], stars()) == {}


def test_a_star_too_far_away_is_not_flagged() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=277.0)
    assert neighbour_leaks([target, source], stars(sep_arcsec=130.0)) == {}


def test_a_neighbour_that_loses_too_little_light_is_not_flagged() -> None:
    target = make_event(TARGET, 3000.0)
    source = make_event(SOURCE, 20000.0, snr=50.0)
    assert neighbour_leaks([target, source], stars()) == {}


def test_more_leak_than_the_separation_allows_is_not_flagged() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=277.0)
    assert neighbour_leaks([target, source], stars(sep_arcsec=110.0, source_tmag=11.795)) == {}


def test_a_weak_neighbour_dip_is_not_evidence() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=9.0)
    assert neighbour_leaks([target, source], stars()) == {}


def test_a_star_inside_one_pixel_is_only_uncertain() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=277.0)
    flagged = neighbour_leaks([target, source], stars(sep_arcsec=0.5 * PIXEL_ARCSEC))
    assert flagged[target.event_id].status == "uncertain"
    results = {target.event_id: {TEST_NAME: flagged[target.event_id]}}
    assert decide(target, list(results[target.event_id].values())).verdict == "survivor"


def test_a_clear_neighbour_outranks_a_closer_unclear_one() -> None:
    third = 77
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=277.0)
    close = make_event(third, 145195.0, snr=277.0)
    table = {
        **stars(),
        third: {"ra_deg": RA, "dec_deg": DEC + 5.0 / 3600.0, "tmag": 10.0},
    }
    row = neighbour_leaks([target, source, close], table)[target.event_id]
    assert row.status == "fail"
    assert row.metrics["source_tic"] == SOURCE


def test_missing_star_details_flag_nothing() -> None:
    target = make_event(TARGET, 1212.0)
    source = make_event(SOURCE, 145195.0, snr=277.0)
    assert neighbour_leaks([target, source], {TARGET: stars()[TARGET]}) == {}
    assert neighbour_leaks([target], stars()) == {}


def test_the_leak_share_falls_with_distance() -> None:
    assert leak_share(0.5) == 1.0
    assert leak_share(3.0) == pytest.approx(0.135, abs=0.001)
    assert leak_share(6.0) < leak_share(3.0)


def test_separation_shrinks_right_ascension_near_the_pole() -> None:
    assert separation_arcsec(10.0, 60.0, 10.0 + 1.0 / 3600.0, 60.0) == pytest.approx(0.5, abs=1e-3)


LEAD_FIELDS = {"ingress_frac": 0.2, "dbic_u_v": 0.0, "radius_rsun": 1.0, "depth_ppm": 1000.0}
STATUSES = {name: "pass" for name in cascade.LEAD_PASS_TESTS}


@pytest.mark.parametrize(
    ("coverage", "expected"),
    [(0.52, False), (0.6999, False), (0.7, True), (1.0, True), (None, True), (float("nan"), True)],
)
def test_a_dip_cut_by_a_gap_cannot_be_a_lead(coverage: float | None, expected: bool) -> None:
    assert cascade.lead_clean(STATUSES, coverage_frac=coverage, **LEAD_FIELDS) is expected
