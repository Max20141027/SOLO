from __future__ import annotations

import math

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord, VettingResult
from solo.stages.s4_vetting import tier3
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier3 import OtherSector

CADENCE_S = 600.0
DURATION_H = 6.0
DEPTH_PPM = 5000.0
DEPTH_ERR_PPM = 200.0
METRIC_KEYS = {
    "n_other_sectors",
    "n_matches",
    "matched_sectors",
    "match_dt_d",
    "n_aliases_allowed",
    "min_alias_period_d",
    "max_alias_period_d",
    "aliases_d",
}


def make_lc(
    sector: int,
    t_start: float,
    t_end: float,
    *,
    gaps: tuple[tuple[float, float], ...] = (),
    unusable: tuple[tuple[float, float], ...] = (),
) -> LightCurveRecord:
    step = CADENCE_S / 86400.0
    time = t_start + step * np.arange(round((t_end - t_start) / step) + 1)
    for lo, hi in gaps:
        time = time[(time < lo) | (time > hi)]
    usable = np.ones(time.size, dtype=bool)
    for lo, hi in unusable:
        usable &= (time < lo) | (time > hi)
    return LightCurveRecord(
        tic_id=1,
        sector=sector,
        author="SPOC",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=np.ones(time.size),
        flux_err=np.full(time.size, 1e-3),
        quality=np.zeros(time.size, dtype=np.int32),
        usable=usable,
    )


def make_event(
    t0: float,
    sector: int,
    index: int = 1,
    *,
    depth_ppm: float = DEPTH_PPM,
    duration_h: float = DURATION_H,
    above_threshold: bool = True,
) -> EventRecord:
    return EventRecord(
        event_id=f"1-S{sector:03d}-{index:02d}",
        tic_id=1,
        sector=sector,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=DEPTH_ERR_PPM,
        snr_white=10.0,
        snr_emp=9.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=index,
        above_threshold=above_threshold,
    )


def make_ctx(
    cfg: SoloConfig,
    lc: LightCurveRecord,
    event: EventRecord,
    star_events: list[EventRecord] | None = None,
) -> VetContext:
    n = lc.time.size
    det = DetrendRecord(
        tic_id=1,
        sector=lc.sector,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    return VetContext(
        event=event,
        lc=lc,
        det=det,
        target=TargetRecord(tic_id=1),
        cfg=cfg,
        star_events=star_events if star_events is not None else [event],
    )


def compatible(primary: EventRecord, other: EventRecord, cfg: SoloConfig) -> bool:
    sigma = math.hypot(primary.depth_err_ppm, other.depth_err_ppm)
    return (
        abs(other.depth_ppm - primary.depth_ppm) <= cfg.vetting.multisector.depth_sigma * sigma
        and abs(other.duration_h - primary.duration_h)
        <= cfg.vetting.multisector.duration_frac * primary.duration_h
    )


def reference_aliases(
    primary: EventRecord,
    partners: list[EventRecord],
    sectors: list[tuple[LightCurveRecord, list[EventRecord]]],
    cfg: SoloConfig,
) -> list[float]:
    duration_d = primary.duration_h / 24.0
    tolerance = max(
        cfg.recovery.min_match_tolerance_d, cfg.recovery.match_tolerance_durations * duration_d
    )
    t_lo = min(float(lc.time.min()) for lc, _ in sectors)
    t_hi = max(float(lc.time.max()) for lc, _ in sectors)
    found: dict[float, float] = {}
    for partner in partners:
        dt = partner.t0 - primary.t0
        gap = abs(dt)
        n = 0
        while True:
            n += 1
            period = gap / n
            if period < 3.0 * duration_d:
                break
            if period > cfg.vetting.multisector.max_period_d:
                continue
            sign = 1 if dt > 0 else -1
            k_lo = math.ceil((t_lo - primary.t0) / period)
            k_hi = math.floor((t_hi - primary.t0) / period)
            consistent = True
            for k in range(k_lo, k_hi + 1):
                if k in (0, sign * n):
                    continue
                predicted = primary.t0 + k * period
                for lc, events in sectors:
                    usable_time = lc.time[lc.usable]
                    count = int(np.sum(np.abs(usable_time - predicted) <= 0.5 * duration_d))
                    expected = max(duration_d / (lc.cadence_s / 86400.0), 1.0)
                    if count < 0.5 * expected:
                        continue
                    hits = [
                        e
                        for e in events
                        if e.above_threshold
                        and compatible(primary, e, cfg)
                        and abs(e.t0 - predicted) <= tolerance
                    ]
                    if not hits:
                        consistent = False
                        break
                if not consistent:
                    break
            if consistent:
                found.setdefault(round(period, 4), period)
    return sorted(found.values())


def aliases_of(result: VettingResult) -> list[float]:
    text = str(result.metrics["aliases_d"])
    return [float(x) for x in text.split(",")] if text else []


def two_sector_case(
    cfg: SoloConfig,
) -> tuple[VetContext, list[OtherSector], EventRecord, EventRecord]:
    lc1 = make_lc(1, 1325.0, 1352.0)
    lc2 = make_lc(2, 1395.0, 1422.0)
    primary = make_event(1330.0, 1)
    partner = make_event(1410.0, 2)
    ctx = make_ctx(cfg, lc1, primary)
    return ctx, [OtherSector(sector=2, lc=lc2, events=[partner])], primary, partner


def test_without_other_sectors_the_test_is_not_run(cfg: SoloConfig) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    for empty in ([], ()):
        result = tier3.multi_sector(ctx, empty)
        assert result.status == "not_run" and result.note == "no other sector data"
    own_sector = OtherSector(sector=1, lc=others[0].lc, events=others[0].events)
    assert tier3.multi_sector(ctx, [own_sector]).status == "not_run"
    empty_lc = make_lc(3, 1500.0, 1501.0, unusable=((1499.0, 1502.0),))
    dead = tier3.multi_sector(ctx, [OtherSector(sector=3, lc=empty_lc, events=[])])
    assert dead.status == "not_run" and "usable" in dead.note
    assert (dead.tier, dead.test, dead.test_version) == (3, "multi_sector", "1")


def test_the_true_alias_is_allowed_and_impossible_ones_are_removed(cfg: SoloConfig) -> None:
    ctx, others, primary, partner = two_sector_case(cfg)
    result = tier3.multi_sector(ctx, others)
    assert result.status == "pass", result.note
    assert (result.tier, result.test) == (3, "multi_sector")
    assert (result.event_id, result.tic_id, result.sector) == (primary.event_id, 1, 1)
    assert result.metrics["n_matches"] == 1
    assert result.metrics["matched_sectors"] == "2"
    assert result.metrics["match_dt_d"] == pytest.approx(80.0)
    assert result.metrics["n_aliases_allowed"] == 3
    assert result.metrics["aliases_d"] == "26.6667,40.0000,80.0000"
    assert result.metrics["min_alias_period_d"] == pytest.approx(80.0 / 3.0)
    assert result.metrics["max_alias_period_d"] == pytest.approx(80.0)
    assert 40.0 in aliases_of(result)
    assert 20.0 not in aliases_of(result) and 16.0 not in aliases_of(result)
    assert set(result.metrics) == METRIC_KEYS
    assert set(result.thresholds) >= {"depth_sigma", "duration_frac", "max_period_d"}
    reference = reference_aliases(
        primary, [partner], [(ctx.lc, [primary]), (others[0].lc, others[0].events)], cfg
    )
    assert aliases_of(result) == pytest.approx(reference, abs=1e-4)


def test_a_repeat_inside_the_primary_sector_keeps_its_alias(cfg: SoloConfig) -> None:
    lc1 = make_lc(1, 1325.0, 1352.0)
    lc2 = make_lc(2, 1395.0, 1405.0)
    primary = make_event(1330.0, 1, 1)
    repeat = make_event(1343.5, 1, 2)
    partner = make_event(1397.5, 2)
    others = [OtherSector(sector=2, lc=lc2, events=[partner])]
    with_repeat = tier3.multi_sector(make_ctx(cfg, lc1, primary, [primary, repeat]), others)
    assert with_repeat.status == "pass"
    assert aliases_of(with_repeat) == pytest.approx([13.5, 22.5, 33.75, 67.5])
    alone = tier3.multi_sector(make_ctx(cfg, lc1, primary, [primary]), others)
    assert 13.5 not in aliases_of(alone)
    assert 67.5 in aliases_of(alone)
    weak = make_event(1343.5, 1, 2, above_threshold=False)
    ignored = tier3.multi_sector(make_ctx(cfg, lc1, primary, [primary, weak]), others)
    assert aliases_of(ignored) == aliases_of(alone)
    odd = make_event(1343.5, 1, 2, depth_ppm=9000.0)
    unlike = tier3.multi_sector(make_ctx(cfg, lc1, primary, [primary, odd]), others)
    assert aliases_of(unlike) == aliases_of(alone)


def test_a_gap_at_a_predicted_transit_keeps_the_alias_unless_coverage_is_enough(
    cfg: SoloConfig,
) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    assert 20.0 not in aliases_of(tier3.multi_sector(ctx, others))
    lc_gap = make_lc(1, 1325.0, 1352.0, gaps=((1346.0, 1352.0),))
    gapped = tier3.multi_sector(make_ctx(cfg, lc_gap, ctx.event), others)
    assert 20.0 in aliases_of(gapped)
    dead_data = make_lc(1, 1325.0, 1352.0, unusable=((1346.0, 1352.0),))
    flagged = tier3.multi_sector(make_ctx(cfg, dead_data, ctx.event), others)
    assert aliases_of(flagged) == aliases_of(gapped)
    mostly_missing = make_lc(1, 1325.0, 1352.0, gaps=((1349.95, 1352.0),))
    thin = tier3.multi_sector(make_ctx(cfg, mostly_missing, ctx.event), others)
    assert 20.0 in aliases_of(thin)
    mostly_there = make_lc(1, 1325.0, 1352.0, gaps=((1350.05, 1352.0),))
    thick = tier3.multi_sector(make_ctx(cfg, mostly_there, ctx.event), others)
    assert 20.0 not in aliases_of(thick)


def test_no_matching_event_leaves_a_single_transit_single(cfg: SoloConfig) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    lc2 = others[0].lc
    cases = {
        "depth": make_event(1410.0, 2, depth_ppm=6000.0),
        "duration": make_event(1410.0, 2, duration_h=9.0),
        "threshold": make_event(1410.0, 2, above_threshold=False),
    }
    for label, event in cases.items():
        result = tier3.multi_sector(ctx, [OtherSector(sector=2, lc=lc2, events=[event])])
        assert result.status == "pass", label
        assert result.note == "no matching event in other sectors"
        assert result.metrics["n_matches"] == 0 and result.metrics["n_aliases_allowed"] == 0
    quiet = tier3.multi_sector(ctx, [OtherSector(sector=2, lc=lc2, events=[])])
    assert quiet.status == "pass" and quiet.metrics["n_matches"] == 0


def test_depth_and_duration_tolerances_follow_the_configuration(cfg: SoloConfig) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    lc2 = others[0].lc
    close = make_event(1410.0, 2, depth_ppm=DEPTH_PPM + 800.0)
    assert tier3.multi_sector(ctx, [OtherSector(2, lc2, [close])]).metrics["n_matches"] == 1
    far = make_event(1410.0, 2, depth_ppm=DEPTH_PPM + 900.0)
    assert tier3.multi_sector(ctx, [OtherSector(2, lc2, [far])]).metrics["n_matches"] == 0
    cfg.vetting.multisector.depth_sigma = 4.0
    assert tier3.multi_sector(ctx, [OtherSector(2, lc2, [far])]).metrics["n_matches"] == 1
    longer = make_event(1410.0, 2, duration_h=DURATION_H * 1.25)
    assert tier3.multi_sector(ctx, [OtherSector(2, lc2, [longer])]).metrics["n_matches"] == 1
    cfg.vetting.multisector.duration_frac = 0.2
    assert tier3.multi_sector(ctx, [OtherSector(2, lc2, [longer])]).metrics["n_matches"] == 0


def test_every_alias_excluded_is_uncertain_with_a_note(cfg: SoloConfig) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    cfg.vetting.multisector.max_period_d = 10.0
    result = tier3.multi_sector(ctx, others)
    assert result.status == "uncertain"
    assert "excluded" in result.note and "inconsistent" in result.note
    assert result.metrics["n_matches"] == 1 and result.metrics["n_aliases_allowed"] == 0
    assert result.metrics["min_alias_period_d"] is None
    assert result.metrics["max_alias_period_d"] is None
    assert result.metrics["aliases_d"] == ""


def test_events_closer_than_three_durations_have_no_alias(cfg: SoloConfig) -> None:
    lc1 = make_lc(1, 1325.0, 1352.0)
    lc2 = make_lc(2, 1329.0, 1335.0)
    primary = make_event(1330.0, 1)
    partner = make_event(1330.5, 2)
    result = tier3.multi_sector(
        make_ctx(cfg, lc1, primary), [OtherSector(sector=2, lc=lc2, events=[partner])]
    )
    assert result.status == "uncertain" and result.metrics["n_aliases_allowed"] == 0
    distant = make_event(1331.0, 2)
    ok = tier3.multi_sector(
        make_ctx(cfg, lc1, primary), [OtherSector(sector=2, lc=lc2, events=[distant])]
    )
    assert ok.metrics["n_matches"] == 1


def test_the_alias_list_is_capped_at_twenty_values(cfg: SoloConfig) -> None:
    lc1 = make_lc(1, 1329.0, 1331.0)
    lc2 = make_lc(2, 1409.0, 1411.0)
    primary = make_event(1330.0, 1)
    partner = make_event(1410.0, 2)
    result = tier3.multi_sector(
        make_ctx(cfg, lc1, primary), [OtherSector(sector=2, lc=lc2, events=[partner])]
    )
    assert result.status == "pass"
    assert int(result.metrics["n_aliases_allowed"] or 0) > 20
    listed = aliases_of(result)
    assert len(listed) == 20 and listed == sorted(listed)
    reference = reference_aliases(primary, [partner], [(lc1, [primary]), (lc2, [partner])], cfg)
    assert result.metrics["n_aliases_allowed"] == len(reference)
    assert listed == pytest.approx(reference[:20], abs=1e-4)
    assert result.metrics["max_alias_period_d"] == pytest.approx(80.0)
    assert result.metrics["min_alias_period_d"] == pytest.approx(reference[0])


def test_two_other_sectors_combine_their_constraints(cfg: SoloConfig) -> None:
    lc1 = make_lc(1, 1325.0, 1352.0)
    lc2 = make_lc(2, 1395.0, 1422.0)
    lc3 = make_lc(3, 1475.0, 1502.0)
    primary = make_event(1330.0, 1)
    second = make_event(1410.0, 2)
    third = make_event(1490.0, 3)
    others = [
        OtherSector(sector=2, lc=lc2, events=[second]),
        OtherSector(sector=3, lc=lc3, events=[third]),
    ]
    result = tier3.multi_sector(make_ctx(cfg, lc1, primary), others)
    assert result.status == "pass"
    assert result.metrics["n_matches"] == 2
    assert result.metrics["matched_sectors"] == "2,3"
    assert result.metrics["n_other_sectors"] == 2
    assert 40.0 in aliases_of(result) and 80.0 in aliases_of(result)
    reference = reference_aliases(
        primary,
        [second, third],
        [(lc1, [primary]), (lc2, [second]), (lc3, [third])],
        cfg,
    )
    assert aliases_of(result) == pytest.approx(reference[:20], abs=1e-4)
    missing = [OtherSector(sector=2, lc=lc2, events=[second]), OtherSector(3, lc3, [])]
    partial = tier3.multi_sector(make_ctx(cfg, lc1, primary), missing)
    assert partial.metrics["n_matches"] == 1
    assert 80.0 / 3.0 not in [round(x, 4) for x in aliases_of(partial)]
    assert 40.0 not in aliases_of(partial)


def test_the_primary_event_alone_in_its_sector_list_is_enough(cfg: SoloConfig) -> None:
    ctx, others, primary, _ = two_sector_case(cfg)
    ctx.star_events = []
    assert tier3.multi_sector(ctx, others).status == "pass"
    ctx.star_events = [primary, primary]
    assert tier3.multi_sector(ctx, others).metrics["n_aliases_allowed"] == 3


@pytest.mark.parametrize("seed", range(6))
def test_random_scenarios_agree_with_a_direct_reference(cfg: SoloConfig, seed: int) -> None:
    rng = np.random.default_rng(seed)
    starts = [1325.0, 1325.0 + rng.uniform(40.0, 120.0), 1325.0 + rng.uniform(150.0, 330.0)]
    lengths = rng.uniform(8.0, 27.0, 3)
    lcs = [
        make_lc(
            i + 1,
            float(s),
            float(s + length),
            gaps=((float(s + 0.4 * length), float(s + 0.4 * length + rng.uniform(0.5, 3.0))),),
        )
        for i, (s, length) in enumerate(zip(starts, lengths, strict=True))
    ]
    events = [
        make_event(float(s + rng.uniform(0.1, 0.9) * length), i + 1)
        for i, (s, length) in enumerate(zip(starts, lengths, strict=True))
    ]
    ctx = make_ctx(cfg, lcs[0], events[0])
    others = [OtherSector(sector=i + 1, lc=lcs[i], events=[events[i]]) for i in (1, 2)]
    result = tier3.multi_sector(ctx, others)
    reference = reference_aliases(
        events[0],
        [events[1], events[2]],
        [(lcs[i], [events[i]]) for i in range(3)],
        cfg,
    )
    assert result.status in {"pass", "uncertain"}
    assert result.metrics["n_aliases_allowed"] == len(reference)
    assert aliases_of(result) == pytest.approx(reference[:20], abs=1e-4)
    if reference:
        assert result.status == "pass"
        assert result.metrics["min_alias_period_d"] == pytest.approx(reference[0])
        assert result.metrics["max_alias_period_d"] == pytest.approx(reference[-1])
    else:
        assert result.status == "uncertain"


def test_the_test_never_fails_and_the_result_round_trips(cfg: SoloConfig) -> None:
    ctx, others, _, _ = two_sector_case(cfg)
    for variant in (others, [], [OtherSector(2, others[0].lc, [])]):
        result = tier3.multi_sector(ctx, variant)
        assert result.status in {"pass", "uncertain", "not_run"}
        assert VettingResult.model_validate_json(result.model_dump_json()) == result
    passed = tier3.multi_sector(ctx, others)
    values = [v for v in passed.metrics.values() if isinstance(v, float)]
    assert all(math.isfinite(v) for v in values)


def test_the_input_records_are_not_modified(cfg: SoloConfig) -> None:
    ctx, others, primary, partner = two_sector_case(cfg)
    before = (ctx.lc.time.copy(), ctx.lc.usable.copy(), others[0].lc.time.copy())
    tier3.multi_sector(ctx, others)
    np.testing.assert_array_equal(ctx.lc.time, before[0])
    np.testing.assert_array_equal(ctx.lc.usable, before[1])
    np.testing.assert_array_equal(others[0].lc.time, before[2])
    assert ctx.event == primary and others[0].events == [partner]
