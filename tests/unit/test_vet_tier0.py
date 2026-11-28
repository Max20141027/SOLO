from __future__ import annotations

import math
from collections.abc import Callable

import batman
import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import (
    DetrendRecord,
    EventRecord,
    Interval,
    LightCurveRecord,
    TargetRecord,
    VettingResult,
)
from solo.stages.s1_ingest import clean
from solo.stages.s2_detrend.base import detrend_lightcurve
from solo.stages.s4_vetting import tier0
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier0 import (
    RJUP_PER_RSUN,
    depth_radius,
    flare_artifact,
    run_tier0,
    secondary,
    sector_coincidence,
    shape,
    systematics_window,
    systematics_window_h,
)

CADENCE_D = 120.0 / 86400.0
SIGMA = 200e-6
T_START = 1325.0
H = 1.0 / 24.0

SyntheticLc = Callable[..., dict[str, np.ndarray]]


def _axis(n_days: float = 12.0, hole: tuple[float, float] | None = None) -> np.ndarray:
    n = round(n_days / CADENCE_D)
    t = T_START + CADENCE_D * np.arange(n)
    if hole is not None:
        t = t[(t < hole[0]) | (t > hole[1])]
    return t


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, SIGMA, n)


def _trapezoid(
    time: np.ndarray, t0: float, duration_h: float, frac: float, depth: float
) -> np.ndarray:
    half = 0.5 * duration_h * H
    ramp = max(frac * duration_h * H, 1e-9)
    return depth * np.clip((half - np.abs(time - t0)) / ramp, 0.0, 1.0)


def _lc(
    time: np.ndarray,
    flux: np.ndarray | None = None,
    *,
    usable: np.ndarray | None = None,
    segments: list[Interval] | None = None,
    gaps: list[Interval] | None = None,
    dumps: list[Interval] | None = None,
    straylight: list[Interval] | None = None,
    clipped: list[Interval] | None = None,
    dilution: str = "crowding_corrected",
) -> LightCurveRecord:
    n = time.size
    if segments is None:
        segments = (
            [Interval(start=float(time[0]), end=float(time[-1]), kind="segment")] if n else []
        )
    return LightCurveRecord(
        tic_id=42,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state=dilution,
        time=time,
        flux=np.ones(n) if flux is None else flux,
        flux_err=np.full(n, SIGMA),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool) if usable is None else usable,
        segments=segments,
        gaps=gaps or [],
        dumps=dumps or [],
        straylight=straylight or [],
        clipped=clipped or [],
    )


def _det(
    lc: LightCurveRecord,
    flux_flat: np.ndarray,
    *,
    usable: np.ndarray | None = None,
    window_d: float = 0.5,
) -> DetrendRecord:
    n = lc.time.size
    return DetrendRecord(
        tic_id=lc.tic_id,
        sector=lc.sector,
        method="biweight",
        params={"window_d": window_d},
        trend=np.ones(n),
        flux_flat=flux_flat,
        usable=lc.usable.copy() if usable is None else usable,
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=200.0,
    )


def _event(
    t0: float,
    duration_h: float,
    *,
    depth_ppm: float = 900.0,
    snr_emp: float = 10.0,
    family: str = "trapezoid",
    ingress: float = 0.25,
    event_id: str = "42-S001-01",
    tic_id: int = 42,
    level1: dict[str, float] | None = None,
    level2: dict[str, float] | None = None,
    rank: int = 1,
) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        tic_id=tic_id,
        sector=1,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=60.0,
        snr_white=snr_emp,
        snr_emp=snr_emp,
        dlogl=0.5 * snr_emp**2,
        template_family=family,
        ingress_frac=ingress,
        coverage_frac=1.0,
        rank_in_star=rank,
        level1_shape=level1 or {},
        level2_evidence=level2 or {},
    )


def _target(radius: float | None = 1.0, contratio: float | None = None) -> TargetRecord:
    return TargetRecord(tic_id=42, radius_rsun=radius, contratio=contratio)


def _ctx(
    cfg: SoloConfig,
    lc: LightCurveRecord,
    det: DetrendRecord,
    event: EventRecord,
    *,
    target: TargetRecord | None = None,
    star_events: list[EventRecord] | None = None,
) -> VetContext:
    return VetContext(
        event=event,
        lc=lc,
        det=det,
        target=target or _target(),
        cfg=cfg,
        star_events=star_events if star_events is not None else [event],
        detrends=[det],
    )


def _dip_scene(
    cfg: SoloConfig,
    *,
    t0_offset_d: float,
    duration_h: float = 3.0,
    depth: float = 900e-6,
    frac: float = 0.25,
    step: float = 0.0,
    step_at: float | None = None,
    seed: int = 1,
    dumps: list[Interval] | None = None,
    gaps: list[Interval] | None = None,
    segments: list[Interval] | None = None,
    straylight: list[Interval] | None = None,
    hole: tuple[float, float] | None = None,
    level1: dict[str, float] | None = None,
) -> tuple[VetContext, float]:
    time = _axis(hole=hole)
    t0 = T_START + t0_offset_d
    flat = 1.0 - _trapezoid(time, t0, duration_h, frac, depth) + _noise(time.size, seed)
    if step_at is not None:
        flat = flat - step * (time >= step_at)
    lc = _lc(time, flat, dumps=dumps, gaps=gaps, segments=segments, straylight=straylight)
    det = _det(lc, flat)
    event = _event(t0, duration_h, depth_ppm=depth * 1e6, ingress=frac, level1=level1)
    return _ctx(cfg, lc, det, event), t0


def _plain_ctx(
    cfg: SoloConfig,
    event: EventRecord,
    *,
    target: TargetRecord | None = None,
    dilution: str = "crowding_corrected",
    star_events: list[EventRecord] | None = None,
) -> VetContext:
    time = _axis(2.0)
    lc = _lc(time, np.ones(time.size), dilution=dilution)
    det = _det(lc, np.ones(time.size))
    return _ctx(cfg, lc, det, event, target=target, star_events=star_events)


def _l1(**over: float) -> dict[str, float]:
    base = {
        "n_points": 600.0,
        "dbic_u_v": -20.0,
        "dbic_v_trap": 20.0,
        "dbic_gauss_trap": 15.0,
        "dbic_step_trap": 40.0,
        "dbic_ramp_trap": 60.0,
        "trap_ingress_frac": 0.2,
        "u_ingress_frac": 0.2,
        "trap_depth_ppm": 900.0,
    }
    base.update(over)
    return base


def _dump_at(t: float) -> Interval:
    return Interval(start=t, end=t + 2.0 * CADENCE_D, kind="dump")


def test_window_formula_is_scaled_by_duration(cfg: SoloConfig) -> None:
    assert systematics_window_h(2.0, cfg) == pytest.approx(2.0)
    assert systematics_window_h(4.0, cfg) == pytest.approx(2.0)
    assert systematics_window_h(12.0, cfg) == pytest.approx(6.0)
    cfg.vetting.systematics.band_factor = 1.5
    assert systematics_window_h(8.0, cfg) == pytest.approx(2.0 * 1.5 * 2.0)


def test_dip_at_dump_explained_by_step_fails(cfg: SoloConfig) -> None:
    t_dump = T_START + 6.0
    ctx, _ = _dip_scene(
        cfg,
        t0_offset_d=6.0 + 0.06,
        depth=0.0,
        step=700e-6,
        step_at=t_dump,
        dumps=[_dump_at(t_dump)],
    )
    r = systematics_window(ctx)
    assert r.status == "fail"
    assert r.tier == 0 and r.test == "systematics_window"
    assert r.metrics["in_window"] is True
    assert r.metrics["nearest_kind"] == "dump"
    assert r.metrics["systematic_beats_transit"] is True
    assert float(r.metrics["dbic_step_trap"]) < 0.0
    assert "step" in r.note


def test_dip_at_dump_with_clean_transit_is_uncertain(cfg: SoloConfig) -> None:
    t_dump = T_START + 6.0
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.0 + 0.06, depth=900e-6, dumps=[_dump_at(t_dump)], seed=5)
    r = systematics_window(ctx)
    assert r.status == "uncertain"
    assert r.metrics["in_window"] is True
    assert r.metrics["systematic_beats_transit"] is False
    assert float(r.metrics["dbic_step_trap"]) > 0.0
    assert float(r.metrics["dbic_ramp_trap"]) > 0.0


def test_dip_far_from_systematics_passes_without_fitting(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(tier0, "fit_shapes", lambda *a, **k: calls.append(1) or {})
    ctx, t0 = _dip_scene(cfg, t0_offset_d=6.0, dumps=[_dump_at(T_START + 2.0)])
    r = systematics_window(ctx)
    assert r.status == "pass"
    assert r.metrics["in_window"] is False
    assert float(r.metrics["dump_dist_h"]) == pytest.approx(
        (t0 - T_START - 2.0) * 24.0 - 1.5 - 2.0 * CADENCE_D * 24.0, abs=1e-6
    )
    assert float(r.metrics["min_dist_h"]) > 2.0
    assert "dbic_step_trap" not in r.metrics
    assert calls == []


def test_distances_are_reported_for_each_kind(cfg: SoloConfig) -> None:
    t0 = T_START + 6.0
    dump = Interval(start=t0 + 1.5 * H + 3.0 * H, end=t0 + 1.5 * H + 3.0 * H + 0.001, kind="dump")
    stray = Interval(start=t0 - 1.5 * H - 10.0 * H, end=t0 - 1.5 * H - 9.0 * H, kind="straylight")
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.0, dumps=[dump], straylight=[stray])
    r = systematics_window(ctx)
    assert r.status == "pass"
    assert float(r.metrics["dump_dist_h"]) == pytest.approx(3.0, abs=1e-6)
    assert float(r.metrics["straylight_dist_h"]) == pytest.approx(9.0, abs=1e-6)
    assert r.metrics["gap_dist_h"] is None
    assert float(r.metrics["orbit_edge_dist_h"]) > 100.0
    assert r.metrics["nearest_kind"] == "dump"
    assert float(r.metrics["min_dist_h"]) == pytest.approx(3.0, abs=1e-6)


def test_long_events_get_a_wider_window(cfg: SoloConfig) -> None:
    t0 = T_START + 6.0
    ctx_long, _ = _dip_scene(
        cfg,
        t0_offset_d=6.0,
        duration_h=12.0,
        frac=0.25,
        depth=900e-6,
        dumps=[Interval(start=t0 + 10.0 * H, end=t0 + 10.0 * H + 0.001, kind="dump")],
        seed=7,
    )
    long_result = systematics_window(ctx_long)
    assert float(long_result.metrics["dump_dist_h"]) == pytest.approx(4.0, abs=1e-6)
    assert float(long_result.metrics["window_h"]) == pytest.approx(6.0)
    assert long_result.status == "uncertain"
    ctx_short, _ = _dip_scene(
        cfg,
        t0_offset_d=6.0,
        duration_h=2.0,
        depth=900e-6,
        dumps=[Interval(start=t0 + 5.0 * H, end=t0 + 5.0 * H + 0.001, kind="dump")],
        seed=7,
    )
    short_result = systematics_window(ctx_short)
    assert float(short_result.metrics["dump_dist_h"]) == pytest.approx(4.0, abs=1e-6)
    assert float(short_result.metrics["window_h"]) == pytest.approx(2.0)
    assert short_result.status == "pass"


def test_gap_and_orbit_edge_adjacent_dip(cfg: SoloConfig) -> None:
    gap_start = T_START + 6.0
    gap_end = T_START + 7.0
    time = _axis(hole=(gap_start, gap_end))
    before = time[time < gap_start]
    after = time[time > gap_end]
    t0 = float(before[-1]) - 1.0 * H - 1.5 * H
    flat = 1.0 - _trapezoid(time, t0, 3.0, 0.25, 900e-6) + _noise(time.size, 9)
    segments = [
        Interval(start=float(time[0]), end=float(before[-1]), kind="segment"),
        Interval(start=float(after[0]), end=float(time[-1]), kind="segment"),
    ]
    gaps = [Interval(start=float(before[-1]), end=float(after[0]), kind="gap")]
    lc = _lc(time, flat, segments=segments, gaps=gaps)
    ctx = _ctx(cfg, lc, _det(lc, flat), _event(t0, 3.0, ingress=0.25))
    r = systematics_window(ctx)
    assert r.status == "uncertain"
    assert r.metrics["nearest_kind"] == "gap"
    assert float(r.metrics["gap_dist_h"]) == pytest.approx(1.0, abs=0.05)
    assert float(r.metrics["orbit_edge_dist_h"]) == pytest.approx(1.0, abs=0.05)
    assert r.metrics["dump_dist_h"] is None


def test_orbit_edge_only_uses_segment_edges(cfg: SoloConfig) -> None:
    time = _axis()
    t0 = float(time[0]) + 1.5 * H + 0.5 * H
    flat = 1.0 - _trapezoid(time, t0, 3.0, 0.25, 900e-6) + _noise(time.size, 11)
    lc = _lc(time, flat)
    r = systematics_window(_ctx(cfg, lc, _det(lc, flat), _event(t0, 3.0)))
    assert r.metrics["nearest_kind"] == "orbit_edge"
    assert float(r.metrics["orbit_edge_dist_h"]) == pytest.approx(0.5, abs=0.05)
    assert r.metrics["in_window"] is True


def test_straylight_interval_counts(cfg: SoloConfig) -> None:
    t0 = T_START + 6.0
    stray = Interval(start=t0 + 2.0 * H, end=t0 + 3.0 * H, kind="straylight")
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.0, straylight=[stray], seed=13)
    r = systematics_window(ctx)
    assert r.metrics["nearest_kind"] == "straylight"
    assert float(r.metrics["straylight_dist_h"]) == pytest.approx(0.5, abs=1e-6)
    assert r.status == "uncertain"


def test_supplied_level1_decides_without_refit(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> dict[str, float]:
        raise AssertionError("fit_shapes must not run")

    monkeypatch.setattr(tier0, "fit_shapes", boom)
    t_dump = T_START + 6.0
    dumps = [_dump_at(t_dump)]
    ctx, _ = _dip_scene(
        cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_step_trap=-25.0, dbic_ramp_trap=10.0)
    )
    assert systematics_window(ctx).status == "fail"
    ctx, _ = _dip_scene(
        cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_step_trap=30.0, dbic_ramp_trap=-12.0)
    )
    r = systematics_window(ctx)
    assert r.status == "fail" and "ramp" in r.note
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1())
    assert systematics_window(ctx).status == "uncertain"


def test_ramp_bic_margin_is_respected(cfg: SoloConfig) -> None:
    cfg.vetting.systematics.ramp_bic_margin = 5.0
    dumps = [_dump_at(T_START + 6.0)]
    ctx, _ = _dip_scene(
        cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_step_trap=-3.0, dbic_ramp_trap=-4.0)
    )
    assert systematics_window(ctx).status == "uncertain"
    ctx, _ = _dip_scene(
        cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_step_trap=-3.0, dbic_ramp_trap=-6.0)
    )
    assert systematics_window(ctx).status == "fail"


def _gap_scene(
    cfg: SoloConfig,
    *,
    kind: str,
    amp: float,
    par: float,
    seed: int,
    transit_h: float | None = None,
) -> tuple[VetContext, float]:
    gap_start = T_START + 6.0
    gap_end = T_START + 7.0
    time = _axis(hole=(gap_start, gap_end))
    before = time[time < gap_start]
    after = time[time > gap_end]
    t_before, t_after = float(before[-1]), float(after[0])
    flat = 1.0 + _noise(time.size, seed)
    if kind == "hinge":
        flat = flat - amp * np.clip((time - (t_before - par)) / par, 0.0, 1.0) * (time <= t_before)
        t0 = t_before - 0.1
    else:
        flat = flat - amp * np.exp(-(time - t_after) / par) * (time >= t_after)
        t0 = t_after + 0.1
    if transit_h is not None:
        t0 = t_before - transit_h * H if kind == "hinge" else t_after + transit_h * H
        flat = flat - _trapezoid(time, t0, 3.0, 0.1, 1000e-6)
    segments = [
        Interval(start=float(time[0]), end=t_before, kind="segment"),
        Interval(start=t_after, end=float(time[-1]), kind="segment"),
    ]
    gaps = [Interval(start=t_before, end=t_after, kind="gap")]
    lc = _lc(time, flat, segments=segments, gaps=gaps)
    usable = time < gap_start if kind == "hinge" else time > gap_end
    ctx = _ctx(cfg, lc, _det(lc, flat, usable=usable), _event(t0, 3.0, ingress=0.25))
    return ctx, t0


@pytest.mark.parametrize(
    ("kind", "amp", "par"), [("hinge", 2.5e-3, 0.3), ("exp", 3.0e-3, 0.15), ("exp", 2.0e-3, 0.3)]
)
def test_edge_ramp_that_mimics_a_dip_at_a_gap_fails(
    cfg: SoloConfig, kind: str, amp: float, par: float
) -> None:
    ctx, _ = _gap_scene(cfg, kind=kind, amp=amp, par=par, seed=7)
    r = systematics_window(ctx)
    assert r.status == "fail"
    assert r.metrics["nearest_kind"] == "gap"
    assert r.metrics["systematic_beats_transit"] is True
    assert float(r.metrics["dbic_edge_ramp_trap"]) < 0.0
    assert "edge ramp" in r.note


@pytest.mark.parametrize(("kind", "amp", "par"), [("hinge", 2.5e-3, 0.3), ("exp", 3.0e-3, 0.15)])
def test_sharp_edge_ramp_is_invisible_to_the_linear_ramp_and_step_models(
    cfg: SoloConfig, kind: str, amp: float, par: float
) -> None:
    ctx, _ = _gap_scene(cfg, kind=kind, amp=amp, par=par, seed=7)
    r = systematics_window(ctx)
    assert float(r.metrics["dbic_ramp_trap"]) > 0.0
    assert float(r.metrics["dbic_step_trap"]) > 0.0
    assert float(r.metrics["dbic_edge_ramp_trap"]) < 0.0
    assert r.status == "fail" and "edge ramp" in r.note


@pytest.mark.parametrize("kind", ["hinge", "exp"])
def test_clean_transit_a_little_way_from_a_gap_is_not_failed(cfg: SoloConfig, kind: str) -> None:
    ctx, _ = _gap_scene(cfg, kind=kind, amp=0.0, par=0.2, seed=8, transit_h=2.5)
    r = systematics_window(ctx)
    assert r.status == "uncertain"
    assert r.metrics["systematic_beats_transit"] is False
    assert float(r.metrics["dbic_edge_ramp_trap"]) > 20.0
    assert "edge-ramp" in r.note


def test_edge_ramp_decides_through_the_supplied_level1(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> dict[str, float]:
        raise AssertionError("fit_shapes must not run")

    monkeypatch.setattr(tier0, "fit_shapes", boom)
    dumps = [_dump_at(T_START + 6.0)]
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_edge_ramp_trap=-15.0))
    r = systematics_window(ctx)
    assert r.status == "fail" and "edge ramp" in r.note
    assert float(r.metrics["dbic_edge_ramp_trap"]) == -15.0
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_edge_ramp_trap=5.0))
    r = systematics_window(ctx)
    assert r.status == "uncertain" and "edge-ramp" in r.note
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1())
    r = systematics_window(ctx)
    assert r.status == "uncertain" and r.metrics["dbic_edge_ramp_trap"] is None
    assert "edge-ramp" not in r.note and "linear-ramp" in r.note
    cfg.vetting.systematics.ramp_bic_margin = 5.0
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_edge_ramp_trap=-4.0))
    assert systematics_window(ctx).status == "uncertain"
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.05, dumps=dumps, level1=_l1(dbic_edge_ramp_trap=-6.0))
    assert systematics_window(ctx).status == "fail"


@pytest.mark.parametrize(("kind", "amp", "par"), [("hinge", 2.5e-3, 0.3), ("exp", 3.0e-3, 0.15)])
def test_edge_ramp_is_rejected_after_the_real_detrending(
    cfg: SoloConfig, kind: str, amp: float, par: float
) -> None:
    cfg.vetting.systematics.ramp_bic_margin = 0.0
    ctx, t0 = _gap_scene(cfg, kind=kind, amp=amp, par=par, seed=9)
    lc = ctx.lc
    clean_lc = clean(
        lc.time,
        lc.flux * 1000.0,
        np.full(lc.time.size, SIGMA * 1000.0),
        np.zeros(lc.time.size, dtype=np.int32),
        cfg=cfg,
        tic_id=42,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
    )
    det = detrend_lightcurve(clean_lc, cfg)
    r = systematics_window(_ctx(cfg, clean_lc, det, _event(t0, 3.0, ingress=0.25)))
    assert r.status == "fail"
    assert float(r.metrics["dbic_edge_ramp_trap"]) < 0.0
    assert "edge ramp" in r.note


def test_systematics_without_level1_is_uncertain_when_near(cfg: SoloConfig) -> None:
    time = _axis()
    t0 = T_START + 6.0
    flat = np.ones(time.size)
    lc = _lc(time, flat, dumps=[_dump_at(t0)])
    det = _det(lc, flat, usable=np.zeros(time.size, dtype=bool))
    r = systematics_window(_ctx(cfg, lc, det, _event(t0, 3.0)))
    assert r.status == "uncertain"
    assert "unavailable" in r.note
    assert r.metrics["dbic_step_trap"] is None


def test_systematics_empty_light_curve_is_not_run(cfg: SoloConfig) -> None:
    empty = np.array([])
    lc = _lc(empty)
    det = _det(lc, empty)
    r = systematics_window(_ctx(cfg, lc, det, _event(T_START + 1.0, 3.0)))
    assert r.status == "not_run"
    assert "empty" in r.note


def test_comet_event_uses_asymmetric_support(cfg: SoloConfig) -> None:
    t0 = T_START + 6.0
    ctx, _ = _dip_scene(
        cfg,
        t0_offset_d=6.0,
        duration_h=4.0,
        dumps=[Interval(start=t0 + 4.0 * H, end=t0 + 4.2 * H, kind="dump")],
        level1=_l1(),
    )
    comet = ctx.event.model_copy(update={"template_family": "comet", "ingress_frac": 0.25})
    ctx = VetContext(
        event=comet, lc=ctx.lc, det=ctx.det, target=ctx.target, cfg=cfg, star_events=[comet]
    )
    r = systematics_window(ctx)
    assert float(r.metrics["dump_dist_h"]) == pytest.approx(0.0, abs=1e-9)
    ctx_box, _ = _dip_scene(
        cfg,
        t0_offset_d=6.0,
        duration_h=4.0,
        dumps=[Interval(start=t0 + 4.0 * H, end=t0 + 4.2 * H, kind="dump")],
        level1=_l1(),
    )
    assert float(systematics_window(ctx_box).metrics["dump_dist_h"]) == pytest.approx(2.0, abs=1e-6)


def test_shape_deep_v_fails(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=14.0, trap_depth_ppm=80000.0))
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "fail"
    assert r.tier == 0 and r.test == "shape"
    assert float(r.metrics["dbic_u_v"]) == 14.0
    assert "dbic_v_trap" in r.metrics
    assert r.thresholds["delta_bic_fail"] == 10.0


def test_shape_shallow_v_is_uncertain(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=14.0, trap_depth_ppm=900.0))
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "uncertain"
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=3.0, trap_depth_ppm=80000.0))
    assert shape(_plain_ctx(cfg, ev)).status == "uncertain"


def test_shape_u_shape_passes(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=-25.0, trap_depth_ppm=80000.0))
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "pass"
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=1.5, trap_depth_ppm=80000.0))
    assert shape(_plain_ctx(cfg, ev)).status == "pass"


def test_shape_level2_evidence_is_used(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=-20.0), level2={"lnbf_transit_v": -2.5})
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "uncertain"
    assert r.metrics["lnbf_transit_v"] == -2.5
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=-20.0), level2={"lnbf_transit_v": 3.0})
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "pass"
    assert r.metrics["lnbf_transit_v"] == 3.0
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=-20.0), level2={"failed": 1.0})
    assert shape(_plain_ctx(cfg, ev)).status == "pass"


def test_shape_boundaries_follow_the_config(cfg: SoloConfig) -> None:
    cfg.vetting.shape.delta_bic_fail = 6.0
    cfg.vetting.shape.depth_fail_frac = 0.02
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=7.0, trap_depth_ppm=30000.0))
    assert shape(_plain_ctx(cfg, ev)).status == "fail"
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=7.0, trap_depth_ppm=15000.0))
    assert shape(_plain_ctx(cfg, ev)).status == "uncertain"
    ev = _event(T_START + 1.0, 4.0, level1=_l1(dbic_u_v=5.0, trap_depth_ppm=30000.0))
    assert shape(_plain_ctx(cfg, ev)).status == "uncertain"


def _shape_scene(
    cfg: SoloConfig, *, frac: float, depth: float, seed: int, duration_h: float = 5.0
) -> VettingResult:
    time = _axis()
    t0 = float(time[4000])
    flat = 1.0 - _trapezoid(time, t0, duration_h, frac, depth) + _noise(time.size, seed)
    lc = _lc(time, flat)
    event = _event(t0, duration_h, ingress=frac, depth_ppm=depth * 1e6)
    return shape(_ctx(cfg, lc, _det(lc, flat), event))


def test_shape_computes_level1_from_the_detrended_flux(cfg: SoloConfig) -> None:
    time = _axis()
    t0 = float(time[4000])
    flat = 1.0 - _trapezoid(time, t0, 5.0, 0.5, 2000e-6) + _noise(time.size, 21)
    lc = _lc(time, flat)
    event = _event(t0, 5.0, ingress=0.5, depth_ppm=2000.0)
    r = shape(_ctx(cfg, lc, _det(lc, flat), event))
    n_points = float(r.metrics["n_points"])
    dbic_u_v = float(r.metrics["dbic_u_v"])
    dbic_v = float(r.metrics["dbic_v_trap"])
    assert r.status == "uncertain"
    assert dbic_u_v > cfg.vetting.shape.delta_bic_uncertain
    assert dbic_v >= -math.log(n_points) - 1e-9
    assert float(r.metrics["trap_ingress_frac"]) > 0.3
    flat_u = 1.0 - _trapezoid(time, t0, 5.0, 0.05, 2000e-6) + _noise(time.size, 22)
    lc_u = _lc(time, flat_u)
    event_u = _event(t0, 5.0, ingress=0.05, depth_ppm=2000.0)
    r_u = shape(_ctx(cfg, lc_u, _det(lc_u, flat_u), event_u))
    assert r_u.status == "pass"
    assert float(r_u.metrics["dbic_u_v"]) < -10.0
    assert float(r_u.metrics["u_ingress_frac"]) < 0.25


@pytest.mark.parametrize("seed", [31, 32, 33])
@pytest.mark.parametrize("duration_h", [2.0, 5.0, 12.0])
def test_shape_real_deep_v_dip_fails(cfg: SoloConfig, seed: int, duration_h: float) -> None:
    r = _shape_scene(cfg, frac=0.5, depth=0.08, seed=seed, duration_h=duration_h)
    assert r.status == "fail"
    assert float(r.metrics["dbic_u_v"]) > cfg.vetting.shape.delta_bic_fail
    assert float(r.metrics["trap_depth_ppm"]) > 0.05 * 1e6
    assert float(r.metrics["dbic_v_trap"]) >= -math.log(float(r.metrics["n_points"])) - 1e-9


@pytest.mark.parametrize("seed", [41, 42])
def test_shape_real_shallow_v_dip_is_not_failed(cfg: SoloConfig, seed: int) -> None:
    r = _shape_scene(cfg, frac=0.5, depth=0.01, seed=seed)
    assert r.status == "uncertain"
    assert float(r.metrics["dbic_u_v"]) > cfg.vetting.shape.delta_bic_fail
    weak = _shape_scene(cfg, frac=0.5, depth=600e-6, seed=seed)
    assert weak.status in {"uncertain", "pass"}


@pytest.mark.parametrize("frac", [0.05, 0.1, 0.2])
def test_shape_real_deep_flat_bottomed_dip_passes(cfg: SoloConfig, frac: float) -> None:
    r = _shape_scene(cfg, frac=frac, depth=0.08, seed=51)
    assert r.status == "pass"
    assert float(r.metrics["dbic_u_v"]) < -cfg.vetting.shape.delta_bic_fail
    assert float(r.metrics["u_ingress_frac"]) <= 0.25 + 1e-9


@pytest.mark.parametrize(("k", "b"), [(0.28, 0.7), (0.28, 0.8), (0.35, 0.7)])
def test_shape_limb_darkened_giant_planet_is_not_failed(
    cfg: SoloConfig, k: float, b: float
) -> None:
    time = _axis(14.0)
    tc = float(time[time.size // 2])
    a_rs, period = 8.0, 3.0
    inc = math.degrees(math.acos(b / a_rs))
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a = tc, period, k, a_rs
    params.inc, params.ecc, params.w = inc, 0.0, 90.0
    params.u, params.limb_dark = [0.4, 0.25], "quadratic"
    model = batman.TransitModel(params, time).light_curve(params)
    arg = math.sqrt((1 + k) ** 2 - b**2) / (a_rs * math.sin(math.radians(inc)))
    duration_h = period / math.pi * math.asin(arg) * 24.0
    tau_frac = min(max(min(k / (1 - b * b), 1.0) * 0.5, 0.02), 0.5)
    flux = model + _noise(time.size, 7)
    lc = _lc(time, flux)
    event = _event(tc, duration_h, ingress=tau_frac, depth_ppm=(1.0 - float(model.min())) * 1e6)
    r = shape(_ctx(cfg, lc, _det(lc, flux), event))
    assert r.status != "fail"
    assert float(r.metrics["dbic_u_v"]) < cfg.vetting.shape.delta_bic_fail


def test_shape_refits_a_stored_level1_without_the_flat_bottom_statistic(cfg: SoloConfig) -> None:
    time = _axis()
    t0 = float(time[4000])
    flat = 1.0 - _trapezoid(time, t0, 5.0, 0.5, 0.08) + _noise(time.size, 61)
    lc = _lc(time, flat)
    stale = {"n_points": 600.0, "dbic_v_trap": -6.0, "dbic_step_trap": 30.0, "dbic_ramp_trap": 40.0}
    event = _event(t0, 5.0, ingress=0.5, depth_ppm=80000.0, level1=stale)
    r = shape(_ctx(cfg, lc, _det(lc, flat), event))
    assert r.status == "fail"
    kept = shape(_plain_ctx(cfg, _event(T_START + 1.0, 4.0, level1=stale)))
    assert kept.status == "not_run" and "dbic_u_v" in kept.note


def test_shape_without_level1_is_not_run(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0)
    r = shape(_plain_ctx(cfg, ev))
    assert r.status == "not_run"
    assert "level 1" in r.note
    ev_failed = _event(T_START + 1.0, 4.0, level1={"failed": 1.0, "n_points": 3.0})
    assert shape(_plain_ctx(cfg, ev_failed)).status == "not_run"
    ev_v = _event(T_START + 1.0, 4.0, level2={"lnbf_transit_v": -1.0})
    assert shape(_plain_ctx(cfg, ev_v)).status == "uncertain"
    ev_partial = _event(T_START + 1.0, 4.0, level1={"n_points": 100.0})
    assert shape(_plain_ctx(cfg, ev_partial)).status == "not_run"


def _depth_for_rjup(rjup: float, radius_rsun: float = 1.0) -> float:
    return (rjup / (radius_rsun * RJUP_PER_RSUN)) ** 2 * 1e6


def test_depth_radius_constants_are_nominal() -> None:
    assert pytest.approx(6.957e8 / 7.1492e7) == RJUP_PER_RSUN


def test_depth_radius_thresholds(cfg: SoloConfig) -> None:
    def run(rjup: float) -> VettingResult:
        return depth_radius(
            _plain_ctx(cfg, _event(T_START + 1.0, 4.0, depth_ppm=_depth_for_rjup(rjup)))
        )

    big = run(2.5)
    assert big.status == "fail"
    assert float(big.metrics["rp_min_rjup"]) == pytest.approx(2.5, rel=1e-9)
    assert run(1.5).status == "uncertain"
    small = run(0.5)
    assert small.status == "pass"
    assert float(small.metrics["rp_min_rjup"]) == pytest.approx(0.5, rel=1e-9)
    assert big.thresholds == {"fail_rjup": 2.0, "uncertain_rjup": 1.0}


def test_depth_radius_scales_with_the_stellar_radius(cfg: SoloConfig) -> None:
    depth = _depth_for_rjup(1.5)
    ev = _event(T_START + 1.0, 4.0, depth_ppm=depth)
    assert depth_radius(_plain_ctx(cfg, ev, target=_target(radius=1.0))).status == "uncertain"
    assert depth_radius(_plain_ctx(cfg, ev, target=_target(radius=0.5))).status == "pass"
    r = depth_radius(_plain_ctx(cfg, ev, target=_target(radius=2.0)))
    assert r.status == "fail"
    assert float(r.metrics["rp_min_rjup"]) == pytest.approx(3.0, rel=1e-9)


def test_depth_radius_uses_dilution_state(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, depth_ppm=40000.0)
    corrected = depth_radius(
        _plain_ctx(cfg, ev, target=_target(contratio=1.0), dilution="crowding_corrected")
    )
    assert corrected.status == "uncertain"
    assert corrected.metrics["dilution_corrected"] is False
    assert float(corrected.metrics["rp_min_rjup"]) == pytest.approx(math.sqrt(0.04) * RJUP_PER_RSUN)
    raw = depth_radius(_plain_ctx(cfg, ev, target=_target(contratio=1.0), dilution="uncorrected"))
    assert raw.status == "fail"
    assert raw.metrics["dilution_corrected"] is True
    assert float(raw.metrics["depth_corrected_ppm"]) == pytest.approx(80000.0)
    assert float(raw.metrics["rp_min_rjup"]) == pytest.approx(math.sqrt(0.08) * RJUP_PER_RSUN)
    unknown_ratio = depth_radius(
        _plain_ctx(cfg, ev, target=_target(contratio=None), dilution="uncorrected")
    )
    assert unknown_ratio.status == "uncertain"
    assert unknown_ratio.metrics["dilution_corrected"] is False
    assert "not dilution corrected" in unknown_ratio.note
    unknown_state = depth_radius(
        _plain_ctx(cfg, ev, target=_target(contratio=1.0), dilution="unknown")
    )
    assert unknown_state.metrics["dilution_corrected"] is False
    assert "not dilution corrected" in unknown_state.note


def test_depth_radius_unknown_radius_is_uncertain(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, depth_ppm=5000.0)
    r = depth_radius(_plain_ctx(cfg, ev, target=_target(radius=None)))
    assert r.status == "uncertain"
    assert r.note == "stellar radius unknown"
    assert depth_radius(_plain_ctx(cfg, ev, target=_target(radius=0.0))).status == "uncertain"
    assert (
        depth_radius(_plain_ctx(cfg, ev, target=_target(radius=float("nan")))).note
        == "stellar radius unknown"
    )


def test_depth_radius_nonfinite_depth_is_not_run(cfg: SoloConfig) -> None:
    ev = _event(T_START + 1.0, 4.0, depth_ppm=float("nan"))
    assert depth_radius(_plain_ctx(cfg, ev)).status == "not_run"


def _flare_scene(
    cfg: SoloConfig,
    synthetic_lc: SyntheticLc,
    *,
    dip: bool,
    flare_offset_d: float = 0.15,
    seed: int = 3,
) -> tuple[LightCurveRecord, DetrendRecord, float]:
    t0 = T_START + 4.0
    arrays = synthetic_lc(
        n_days=8.0,
        sigma_ppm=200.0,
        seed=seed,
        dip=(t0, 3.0, 1500.0) if dip else None,
        flare_at=(t0 + flare_offset_d, 4000.0, 8),
    )
    lc = clean(
        arrays["time"],
        arrays["flux"],
        arrays["flux_err"],
        arrays["quality"],
        cfg=cfg,
        tic_id=42,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
    )
    det = detrend_lightcurve(lc, cfg)
    return lc, det, t0


def test_flare_next_to_a_real_dip_is_uncertain(cfg: SoloConfig, synthetic_lc: SyntheticLc) -> None:
    lc, det, t0 = _flare_scene(cfg, synthetic_lc, dip=True)
    assert len(lc.clipped) >= 1
    event = _event(t0, 3.0, depth_ppm=1500.0, family="box", ingress=0.0)
    r = flare_artifact(_ctx(cfg, lc, det, event))
    assert r.status == "uncertain"
    assert r.test == "flare_artifact"
    assert int(r.metrics["n_flares"]) >= 1
    assert float(r.metrics["retained_depth_frac"]) > 0.8
    assert float(r.metrics["nearest_flare_h"]) < 3.0
    assert "survives" in r.note


def test_flare_overlapping_a_spurious_dip_fails(cfg: SoloConfig, synthetic_lc: SyntheticLc) -> None:
    lc, det, t0 = _flare_scene(cfg, synthetic_lc, dip=False)
    assert len(lc.clipped) >= 1
    flat = det.flux_flat.copy()
    flat[np.abs(lc.time - t0) < 1.5 * H] -= 1500e-6
    det_dip = det.model_copy(update={"flux_flat": flat})
    event = _event(t0, 3.0, depth_ppm=1500.0, family="box", ingress=0.0)
    r = flare_artifact(_ctx(cfg, lc, det_dip, event))
    assert r.status == "fail"
    assert float(r.metrics["retained_depth_frac"]) < 0.5
    assert float(r.metrics["depth_restored_ppm"]) < 750.0
    assert int(r.metrics["n_restored_cadences"]) > 500


def test_flare_far_from_the_dip_passes(cfg: SoloConfig, synthetic_lc: SyntheticLc) -> None:
    lc, det, t0 = _flare_scene(cfg, synthetic_lc, dip=True, flare_offset_d=1.5)
    event = _event(t0, 3.0, depth_ppm=1500.0, family="box", ingress=0.0)
    r = flare_artifact(_ctx(cfg, lc, det, event))
    assert r.status == "pass"
    assert r.metrics["n_flares"] == 0
    assert float(r.metrics["nearest_flare_h"]) > 3.0


def test_no_clipped_intervals_passes(cfg: SoloConfig) -> None:
    time = _axis(4.0)
    flat = 1.0 + _noise(time.size, 4)
    lc = _lc(time, flat)
    r = flare_artifact(_ctx(cfg, lc, _det(lc, flat), _event(T_START + 2.0, 3.0)))
    assert r.status == "pass"
    assert r.metrics["nearest_flare_h"] is None
    assert r.metrics["n_flares"] == 0


def test_flare_overlap_window_scales_with_duration(cfg: SoloConfig) -> None:
    time = _axis(4.0)
    flat = 1.0 + _noise(time.size, 4)
    t0 = T_START + 2.0
    flare = Interval(start=t0 + 1.5 * H + 4.0 * H, end=t0 + 1.5 * H + 4.2 * H, kind="clipped")
    lc = _lc(time, flat, clipped=[flare])
    det = _det(lc, flat)
    near = flare_artifact(_ctx(cfg, lc, det, _event(t0, 3.0, family="box", ingress=0.0)))
    assert near.metrics["n_flares"] == 0
    assert float(near.metrics["nearest_flare_h"]) == pytest.approx(4.0, abs=1e-6)
    cfg.vetting.flare.overlap_durations = 3.0
    wide = flare_artifact(_ctx(cfg, lc, det, _event(t0, 3.0, family="box", ingress=0.0)))
    assert wide.metrics["n_flares"] == 1


def test_flare_with_too_little_data_is_uncertain(cfg: SoloConfig) -> None:
    time = _axis(0.02)
    flat = np.ones(time.size)
    t0 = float(time[time.size // 2])
    lc = _lc(time, flat, clipped=[Interval(start=t0, end=t0, kind="clipped")])
    r = flare_artifact(_ctx(cfg, lc, _det(lc, flat), _event(t0, 3.0, family="box", ingress=0.0)))
    assert r.status == "uncertain"
    assert "unavailable" in r.note


def test_flare_empty_light_curve_is_not_run(cfg: SoloConfig) -> None:
    empty = np.array([])
    lc = _lc(empty)
    r = flare_artifact(_ctx(cfg, lc, _det(lc, empty), _event(T_START, 3.0)))
    assert r.status == "not_run"


def _star(event_id: str, t0: float, **kw: float) -> EventRecord:
    return _event(
        t0,
        kw.pop("duration_h", 3.0),
        event_id=event_id,
        depth_ppm=kw.pop("depth_ppm", 900.0),
        snr_emp=kw.pop("snr_emp", 8.0),
        rank=2,
    )


def _secondary_result(cfg: SoloConfig, others: list[EventRecord]) -> VettingResult:
    primary = _event(T_START + 5.0, 3.0, depth_ppm=1000.0, snr_emp=12.0)
    return secondary(_plain_ctx(cfg, primary, star_events=[primary, *others]))


def test_secondary_comparable_dip_fails(cfg: SoloConfig) -> None:
    r = _secondary_result(cfg, [_star("42-S001-02", T_START + 9.2, depth_ppm=800.0)])
    assert r.status == "fail"
    assert r.test == "secondary"
    assert float(r.metrics["epoch_gap_d"]) == pytest.approx(4.2)
    assert r.metrics["secondary_event_id"] == "42-S001-02"
    assert "4.20 d" in r.note
    assert "second comparable dip" in r.note
    assert float(r.metrics["depth_ratio"]) == pytest.approx(0.8)


def test_secondary_absent_is_uncertain(cfg: SoloConfig) -> None:
    r = _secondary_result(cfg, [])
    assert r.status == "uncertain"
    assert r.metrics["n_comparable"] == 0
    assert "weak" in r.note


@pytest.mark.parametrize(
    ("other_kwargs", "dt"),
    [
        ({"snr_emp": 4.0}, 4.0),
        ({"depth_ppm": 400.0}, 4.0),
        ({"duration_h": 7.0}, 4.0),
        ({"duration_h": 1.0}, 4.0),
        ({}, 0.1),
    ],
)
def test_secondary_rejects_non_comparable_dips(
    cfg: SoloConfig, other_kwargs: dict[str, float], dt: float
) -> None:
    r = _secondary_result(cfg, [_star("42-S001-02", T_START + 5.0 + dt, **other_kwargs)])
    assert r.status == "uncertain"
    assert r.metrics["n_other_events"] == 1
    assert r.metrics["n_comparable"] == 0


def test_secondary_boundaries_are_inclusive_where_specified(cfg: SoloConfig) -> None:
    ok = _star("42-S001-02", T_START + 9.0, snr_emp=5.0, depth_ppm=500.0, duration_h=6.0)
    assert _secondary_result(cfg, [ok]).status == "fail"
    near = _star("42-S001-02", T_START + 5.0 + 2.9 * H)
    assert _secondary_result(cfg, [near]).status == "uncertain"
    just_outside = _star("42-S001-02", T_START + 5.0 + 3.1 * H)
    assert _secondary_result(cfg, [just_outside]).status == "fail"


def test_secondary_ignores_the_event_itself_and_picks_the_strongest(cfg: SoloConfig) -> None:
    primary = _event(T_START + 5.0, 3.0, depth_ppm=1000.0, snr_emp=12.0)
    twin = primary.model_copy()
    weak = _star("42-S001-03", T_START + 8.0, snr_emp=6.0)
    strong = _star("42-S001-04", T_START + 10.0, snr_emp=11.0)
    r = secondary(_plain_ctx(cfg, primary, star_events=[primary, twin, weak, strong]))
    assert r.status == "fail"
    assert r.metrics["secondary_event_id"] == "42-S001-04"
    assert r.metrics["n_comparable"] == 2
    only_self = secondary(_plain_ctx(cfg, primary, star_events=[primary]))
    assert only_self.status == "uncertain"
    assert only_self.metrics["n_other_events"] == 0


def test_invalid_event_timing_is_not_run(cfg: SoloConfig) -> None:
    for bad in (
        _event(float("nan"), 3.0, level1=_l1()),
        _event(T_START + 1.0, float("nan"), level1=_l1()),
    ):
        ctx = _plain_ctx(cfg, bad)
        assert systematics_window(ctx).status == "not_run"
        assert flare_artifact(ctx).status == "not_run"
    assert secondary(_plain_ctx(cfg, _event(float("nan"), 3.0))).status == "uncertain"


def test_shape_omits_level2_metric_when_absent(cfg: SoloConfig) -> None:
    r = shape(_plain_ctx(cfg, _event(T_START + 1.0, 4.0, level1=_l1())))
    assert "lnbf_transit_v" not in r.metrics


def test_run_tier0_returns_the_five_tests_in_order(cfg: SoloConfig) -> None:
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.0, depth=_depth_for_rjup(0.5) * 1e-6)
    results = run_tier0(ctx)
    assert [r.test for r in results] == [
        "systematics_window",
        "shape",
        "depth_radius",
        "flare_artifact",
        "secondary",
    ]
    assert all(r.tier == 0 and r.event_id == ctx.event.event_id for r in results)
    assert all(r.test_version == "1" for r in results)
    assert [r.status for r in results] == ["pass", "pass", "pass", "pass", "uncertain"]
    for r in results:
        assert VettingResult.model_validate_json(r.model_dump_json()) == r


def test_run_tier0_fits_level1_once(cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = tier0.fit_shapes

    def counting(*args: object, **kwargs: object) -> dict[str, float]:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tier0, "fit_shapes", counting)
    ctx, _ = _dip_scene(
        cfg, t0_offset_d=6.06, depth=900e-6, dumps=[_dump_at(T_START + 6.0)], seed=5
    )
    results = run_tier0(ctx)
    assert len(calls) == 1
    assert results[0].status == "uncertain"
    assert results[1].status == "pass"
    assert ctx.event.level1_shape == {}


def test_run_tier0_wraps_exceptions_as_not_run(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(ctx: VetContext) -> VettingResult:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(tier0, "depth_radius", boom)
    monkeypatch.setattr(tier0, "secondary", boom)
    ctx, _ = _dip_scene(cfg, t0_offset_d=6.0)
    results = run_tier0(ctx)
    assert len(results) == 5
    by_test = {r.test: r for r in results}
    assert by_test["depth_radius"].status == "not_run"
    assert "synthetic failure" in by_test["depth_radius"].note
    assert "RuntimeError" in by_test["secondary"].note
    assert by_test["shape"].status in {"pass", "uncertain"}
    assert by_test["systematics_window"].status == "pass"


def test_run_tier0_survives_missing_inputs(cfg: SoloConfig) -> None:
    empty = np.array([])
    lc = _lc(empty)
    det = _det(lc, empty)
    ctx = _ctx(cfg, lc, det, _event(T_START, 3.0), target=_target(radius=None))
    results = run_tier0(ctx)
    assert [r.status for r in results] == [
        "not_run",
        "not_run",
        "uncertain",
        "not_run",
        "uncertain",
    ]
    assert all(r.note for r in results)


def _coincidence_events(
    times: np.ndarray, tic_start: int = 1000, sector: int = 1
) -> list[EventRecord]:
    return [
        _event(float(t), 3.0, event_id=f"{tic_start + i}-S{sector:03d}-01", tic_id=tic_start + i)
        for i, t in enumerate(times)
    ]


def _burst_times(bin_h: float, n: int, anchor: float) -> np.ndarray:
    bin_d = bin_h * H
    start = (math.floor(anchor / bin_d) + 1) * bin_d
    return start + np.linspace(0.1 * H, bin_h * H * 0.9, n)


def test_coincidence_burst_fails_and_uniform_events_pass(cfg: SoloConfig) -> None:
    uniform = np.linspace(T_START, T_START + 27.0, 160)
    burst = _burst_times(cfg.vetting.coincidence.bin_h, 12, T_START + 13.3)
    events = _coincidence_events(np.concatenate([uniform, burst]))
    mapping = {ev.tic_id: (1, 1) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    assert set(out) == {ev.event_id for ev in events}
    assert all(r.test == "sector_coincidence" and r.tier == 0 for r in out.values())
    burst_ids = {ev.event_id for ev in events[-12:]}
    for event_id in burst_ids:
        r = out[event_id]
        assert r.status == "fail"
        assert float(r.metrics["z"]) >= cfg.vetting.coincidence.sigma_fail
        assert int(r.metrics["bin_count"]) >= 12
        assert r.metrics["camera"] == 1 and r.metrics["ccd"] == 1
        assert "likely a common systematic" in r.note
    bin_d = cfg.vetting.coincidence.bin_h * H
    burst_bin = math.floor(float(burst[0]) / bin_d)
    for ev in events[:-12]:
        r = out[ev.event_id]
        if math.floor(ev.t0 / bin_d) != burst_bin:
            assert r.status == "pass"
            assert float(r.metrics["expected_per_bin"]) >= 1.0


def test_coincidence_uniform_epochs_all_pass(cfg: SoloConfig) -> None:
    events = _coincidence_events(np.linspace(T_START, T_START + 27.0, 200))
    mapping = {ev.tic_id: (2, 3) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    assert {r.status for r in out.values()} == {"pass"}
    rng = np.random.default_rng(5)
    jittered = _coincidence_events(np.sort(T_START + rng.uniform(0.0, 27.0, 300)))
    mapping = {ev.tic_id: (2, 3) for ev in jittered}
    assert {r.status for r in sector_coincidence(jittered, mapping, cfg).values()} == {"pass"}


def test_coincidence_groups_are_independent(cfg: SoloConfig) -> None:
    a = _coincidence_events(np.linspace(T_START, T_START + 27.0, 150), tic_start=1000)
    burst_times = _burst_times(cfg.vetting.coincidence.bin_h, 10, T_START + 8.2)
    burst = _coincidence_events(burst_times, tic_start=5000)
    b = _coincidence_events(np.linspace(T_START, T_START + 27.0, 150), tic_start=9000)
    mapping = {ev.tic_id: (1, 1) for ev in a}
    mapping.update({ev.tic_id: (1, 1) for ev in burst})
    mapping.update({ev.tic_id: (4, 2) for ev in b})
    out = sector_coincidence([*a, *burst, *b], mapping, cfg)
    assert all(out[ev.event_id].status == "fail" for ev in burst)
    assert all(out[ev.event_id].status == "pass" for ev in b)
    assert all(out[ev.event_id].metrics["camera"] == 4 for ev in b)


def test_coincidence_small_groups_are_uncertain(cfg: SoloConfig) -> None:
    events = _coincidence_events(np.linspace(T_START, T_START + 20.0, 19))
    mapping = {ev.tic_id: (1, 2) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    assert {r.status for r in out.values()} == {"uncertain"}
    assert all("not estimable" in r.note for r in out.values())
    twenty = _coincidence_events(np.linspace(T_START, T_START + 20.0, 20))
    mapping = {ev.tic_id: (1, 2) for ev in twenty}
    assert {r.status for r in sector_coincidence(twenty, mapping, cfg).values()} == {"pass"}


def test_coincidence_unknown_camera_ccd_is_grouped_with_a_note(cfg: SoloConfig) -> None:
    known = _coincidence_events(np.linspace(T_START, T_START + 27.0, 100), tic_start=1000)
    unknown = _coincidence_events(np.linspace(T_START, T_START + 27.0, 40), tic_start=7000)
    mapping = {ev.tic_id: (3, 3) for ev in known}
    out = sector_coincidence([*known, *unknown], mapping, cfg)
    for ev in unknown:
        r = out[ev.event_id]
        assert r.metrics["camera"] == -1 and r.metrics["ccd"] == -1
        assert r.metrics["group_n_events"] == 40
        assert "unknown" in r.note
        assert r.status == "pass"
    assert all("unknown" not in out[ev.event_id].note for ev in known)


def test_coincidence_min_count_is_required(cfg: SoloConfig) -> None:
    cfg.vetting.coincidence.sigma_fail = 2.0
    bin_d = cfg.vetting.coincidence.bin_h * H
    burst = _burst_times(cfg.vetting.coincidence.bin_h, 4, T_START + 13.3)
    base = np.linspace(T_START, T_START + 27.0, 40)
    base = base[np.floor(base / bin_d) != math.floor(float(burst[0]) / bin_d)]
    events = _coincidence_events(np.concatenate([base, burst]))
    mapping = {ev.tic_id: (1, 1) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    last = out[events[-1].event_id]
    assert float(last.metrics["z"]) >= 2.0
    assert last.metrics["bin_count"] == 4
    assert last.status == "pass"
    cfg.vetting.coincidence.min_count = 3
    again = sector_coincidence(events, mapping, cfg)
    assert again[events[-1].event_id].status == "fail"


def test_coincidence_handles_empty_and_nonfinite_input(cfg: SoloConfig) -> None:
    assert sector_coincidence([], {}, cfg) == {}
    bad = _event(float("nan"), 3.0, event_id="1-S001-01", tic_id=1)
    out = sector_coincidence([bad], {1: (1, 1)}, cfg)
    assert out["1-S001-01"].status == "not_run"
    assert out["1-S001-01"].note


def test_coincidence_separates_sectors(cfg: SoloConfig) -> None:
    s1 = _coincidence_events(np.linspace(T_START, T_START + 27.0, 100), tic_start=1000, sector=1)
    shifted = _coincidence_events(
        np.linspace(T_START + 400.0, T_START + 427.0, 100), tic_start=3000, sector=2
    )
    events = [*s1, *(e.model_copy(update={"sector": 2}) for e in shifted)]
    mapping = {ev.tic_id: (1, 1) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    assert {r.status for r in out.values()} == {"pass"}
    assert all(r.metrics["n_bins"] < 200 for r in out.values())


def test_coincidence_expected_rate_is_robust_to_the_burst(cfg: SoloConfig) -> None:
    uniform = np.linspace(T_START, T_START + 27.0, 600)
    burst = _burst_times(cfg.vetting.coincidence.bin_h, 60, T_START + 5.1)
    events = _coincidence_events(np.concatenate([uniform, burst]))
    mapping = {ev.tic_id: (1, 1) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    r = out[events[-1].event_id]
    assert r.status == "fail"
    assert float(r.metrics["expected_per_bin"]) == pytest.approx(
        600 / (27.0 / (cfg.vetting.coincidence.bin_h * H)), rel=0.35
    )


def test_coincidence_keeps_a_dip_far_stronger_than_its_pile_up_as_uncertain(
    cfg: SoloConfig,
) -> None:
    uniform = np.linspace(T_START, T_START + 27.0, 160)
    burst = _burst_times(cfg.vetting.coincidence.bin_h, 12, T_START + 13.3)
    events = _coincidence_events(np.concatenate([uniform, burst]))
    strong = events[-1].model_copy(update={"snr_emp": 10.0 * events[-2].snr_emp})
    events = [*events[:-1], strong]
    mapping = {ev.tic_id: (1, 1) for ev in events}
    out = sector_coincidence(events, mapping, cfg)
    assert out[strong.event_id].status == "uncertain"
    assert "much stronger" in out[strong.event_id].note
    assert out[events[-2].event_id].status == "fail"
    off = cfg.model_copy(deep=True)
    off.vetting.coincidence.strong_factor = 0.0
    assert sector_coincidence(events, mapping, off)[strong.event_id].status == "fail"
