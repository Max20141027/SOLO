from __future__ import annotations

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import EventRecord, VettingResult
from solo.stages.s4_vetting.crowding import (
    HALF_WINDOW_D,
    MIN_EVENTS_FOR_RATE,
    apply_crowding,
    time_crowding,
)


def make_event(index: int, t0: float, tic: int | None = None, snr: float = 10.0) -> EventRecord:
    tic_id = tic if tic is not None else 1000 + index
    return EventRecord(
        event_id=f"{tic_id}-S002-01",
        tic_id=tic_id,
        sector=2,
        t0=t0,
        duration_h=3.0,
        depth_ppm=1000.0,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=snr,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def uniform_events(
    n: int, seed: int = 1, lo: float = 1354.0, hi: float = 1381.0
) -> list[EventRecord]:
    times = np.random.default_rng(seed).uniform(lo, hi, n)
    return [make_event(i, float(t)) for i, t in enumerate(times)]


def test_uniform_event_times_are_never_flagged(cfg: SoloConfig) -> None:
    results = time_crowding(uniform_events(2000), cfg)
    assert len(results) == 2000
    assert all(row.status == "pass" for row in results.values())
    assert all(row.test == "sector_coincidence" and row.tier == 0 for row in results.values())


def test_a_pile_of_events_from_different_stars_is_flagged_and_neighbours_are_not(
    cfg: SoloConfig,
) -> None:
    background = uniform_events(1500, seed=3)
    pile = [make_event(5000 + i, 1366.30 + 0.002 * i) for i in range(45)]
    results = time_crowding(background + pile, cfg)
    flagged = {event_id for event_id, row in results.items() if row.status == "fail"}
    assert {event.event_id for event in pile} <= flagged
    assert len(flagged) < len(pile) + 30
    row = results[pile[0].event_id]
    assert row.metrics["n_window"] >= 45
    assert "sector-wide instrument pile-up" in row.note
    far = [e for e in background if abs(e.t0 - 1366.3) > 1.0]
    assert all(results[e.event_id].status == "pass" for e in far)


def test_small_samples_give_no_verdict(cfg: SoloConfig) -> None:
    assert time_crowding(uniform_events(MIN_EVENTS_FOR_RATE - 1), cfg) == {}


def test_empty_stretches_do_not_lower_the_expected_rate(cfg: SoloConfig) -> None:
    first = uniform_events(700, seed=5, lo=1354.0, hi=1367.0)
    second = uniform_events(700, seed=6, lo=1369.0, hi=1381.0)
    results = time_crowding(first + second, cfg)
    assert sum(1 for row in results.values() if row.status == "fail") == 0


def test_a_pile_needs_the_minimum_count(cfg: SoloConfig) -> None:
    cfg.vetting.coincidence.min_count = 100
    background = uniform_events(1500, seed=3)
    pile = [make_event(5000 + i, 1366.30 + 0.002 * i) for i in range(45)]
    results = time_crowding(background + pile, cfg)
    assert all(row.status == "pass" for row in results.values())


def test_events_with_a_bad_time_are_skipped(cfg: SoloConfig) -> None:
    events = uniform_events(200, seed=7)
    events.append(make_event(9999, float("nan")))
    results = time_crowding(events, cfg)
    assert len(results) == 200 and events[-1].event_id not in results


def test_window_half_width_is_a_tenth_of_a_day() -> None:
    assert pytest.approx(0.1) == HALF_WINDOW_D


def test_applying_crowding_adds_failures_without_overwriting_existing_ones(
    cfg: SoloConfig,
) -> None:
    background = uniform_events(1500, seed=3)
    pile = [make_event(5000 + i, 1366.30 + 0.002 * i) for i in range(45)]
    crowding = time_crowding(background + pile, cfg)
    results: dict[str, dict[str, VettingResult]] = {
        event.event_id: {} for event in background + pile
    }
    earlier = VettingResult(
        event_id=pile[1].event_id,
        tic_id=pile[1].tic_id,
        sector=2,
        tier=0,
        test="sector_coincidence",
        status="fail",
        note="camera-level pile-up",
    )
    results[pile[1].event_id]["sector_coincidence"] = earlier
    passing = VettingResult(
        event_id=pile[2].event_id,
        tic_id=pile[2].tic_id,
        sector=2,
        tier=0,
        test="sector_coincidence",
        status="pass",
    )
    results[pile[2].event_id]["sector_coincidence"] = passing
    changed = apply_crowding(results, crowding)
    assert results[pile[1].event_id]["sector_coincidence"] is earlier
    assert results[pile[2].event_id]["sector_coincidence"].status == "fail"
    expected = sum(
        1
        for event_id, row in crowding.items()
        if row.status == "fail" and event_id != pile[1].event_id
    )
    assert changed == expected and changed >= len(pile) - 1
    assert all("sector_coincidence" not in results[e.event_id] for e in background if e.t0 < 1360.0)


def test_a_much_stronger_event_inside_a_pile_is_uncertain_not_rejected(cfg: SoloConfig) -> None:
    background = uniform_events(1500, seed=3)
    pile = [make_event(5000 + i, 1366.30 + 0.002 * i) for i in range(45)]
    strong = make_event(6000, 1366.33, snr=45.0)
    results = time_crowding(background + pile + [strong], cfg)
    row = results[strong.event_id]
    assert row.status == "uncertain"
    assert "much stronger" in row.note
    assert results[pile[0].event_id].status == "fail"


def test_clumpy_but_natural_counts_do_not_trigger_the_pile_up_test(cfg: SoloConfig) -> None:
    rng = np.random.default_rng(7)
    mean, dispersion = 15.0, 5.0
    shape = mean / (dispersion - 1.0)
    events: list[EventRecord] = []
    index = 0
    for window in range(270):
        rate = rng.gamma(shape, dispersion - 1.0)
        for t in 1354.0 + 0.1 * window + rng.uniform(0.0, 0.1, rng.poisson(rate)):
            events.append(make_event(index, float(t)))
            index += 1
    results = time_crowding(events, cfg)
    poisson_threshold = mean + cfg.vetting.coincidence.sigma_fail * np.sqrt(mean)
    assert any(row.metrics["n_window"] > poisson_threshold for row in results.values())
    assert all(row.status == "pass" for row in results.values())
    assert next(iter(results.values())).metrics["dispersion"] > 2.0


def test_apply_crowding_keeps_uncertain_rows_but_never_overwrites_a_fail() -> None:
    def row(event_id: str, status: str, note: str) -> VettingResult:
        return VettingResult(
            event_id=event_id,
            tic_id=1,
            sector=2,
            tier=0,
            test="sector_coincidence",
            status=status,  # type: ignore[arg-type]
            note=note,
        )

    results = {
        "a": {"sector_coincidence": row("a", "pass", "camera check")},
        "b": {"sector_coincidence": row("b", "fail", "camera pile-up")},
        "c": {"sector_coincidence": row("c", "pass", "camera check")},
    }
    crowding = {
        "a": row("a", "uncertain", "strong in a pile"),
        "b": row("b", "uncertain", "strong in a pile"),
        "c": row("c", "pass", "nothing"),
    }
    assert apply_crowding(results, crowding) == 1
    assert results["a"]["sector_coincidence"].note == "strong in a pile"
    assert results["b"]["sector_coincidence"].note == "camera pile-up"
    assert results["c"]["sector_coincidence"].note == "camera check"
