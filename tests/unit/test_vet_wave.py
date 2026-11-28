from __future__ import annotations

import numpy as np
from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.wave import (
    TEST_NAME,
    depth_reference,
    local_depth,
    periodic_wave,
)

CADENCE_D = 120.0 / 86400.0
T_START = 1354.0
DAYS = 25.0
T0 = 1366.0
HOURS_PER_DAY = 24.0


def _axis() -> np.ndarray:
    return T_START + CADENCE_D * np.arange(int(DAYS / CADENCE_D))


def _ctx(
    cfg: SoloConfig,
    time: np.ndarray,
    flux: np.ndarray,
    *,
    t0: float = T0,
    duration_h: float = 3.5,
    depth_ppm: float = 2000.0,
    snr_white: float = 12.0,
    snr_emp: float = 10.0,
    others: list[EventRecord] | None = None,
) -> VetContext:
    n = time.size
    lc = LightCurveRecord(
        tic_id=7,
        sector=2,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, 1e-4),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=7,
        sector=2,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    event = EventRecord(
        event_id="7-S002-01",
        tic_id=7,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=100.0,
        snr_white=snr_white,
        snr_emp=snr_emp,
        dlogl=100.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    return VetContext(
        event=event,
        lc=lc,
        det=det,
        target=TargetRecord(tic_id=7),
        cfg=cfg,
        star_events=[event, *(others or [])],
    )


def _wave(time: np.ndarray, period_h: float, amplitude_ppm: float, phase: float) -> np.ndarray:
    return amplitude_ppm * 1e-6 * np.sin(2.0 * np.pi * time * HOURS_PER_DAY / period_h + phase)


def _dip(time: np.ndarray, t0: float, duration_h: float, depth_ppm: float) -> np.ndarray:
    inside = np.abs(time - t0) <= duration_h / (2.0 * HOURS_PER_DAY)
    return np.where(inside, -depth_ppm * 1e-6, 0.0)


def _noise(time: np.ndarray, ppm: float, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, ppm * 1e-6, time.size)


def _trough_time(period_h: float, phase: float, near: float) -> float:
    period_d = period_h / HOURS_PER_DAY
    cycle = round(near / period_d + 0.25 + phase / (2.0 * np.pi))
    return float((cycle - 0.25 - phase / (2.0 * np.pi)) * period_d)


def test_a_pulsation_trough_on_a_fast_pulsator_fails(cfg: SoloConfig) -> None:
    time = _axis()
    period_h, amplitude, phase = 0.9, 1400.0, 0.3
    t0 = _trough_time(period_h, phase, T0)
    flux = 1.0 + _wave(time, period_h, amplitude, phase) + _noise(time, 300.0)
    result = periodic_wave(_ctx(cfg, time, flux, t0=t0, duration_h=0.5, depth_ppm=1400.0))
    assert result.test == TEST_NAME
    assert result.status == "fail"
    assert result.metrics["reason"] == "wave_trough"
    assert abs(float(result.metrics["dominant_period_h"]) - period_h) < 0.05
    assert float(result.metrics["trough_fraction"]) >= 0.5
    assert float(result.metrics["residual_fraction"]) <= 0.5


def test_a_spotted_red_dwarf_trough_with_a_short_dip_fails(cfg: SoloConfig) -> None:
    time = _axis()
    period_h, amplitude, phase = 40.6, 13000.0, 1.1
    t0 = _trough_time(period_h, phase, T0)
    flux = 1.0 + _wave(time, period_h, amplitude, phase) + _noise(time, 3000.0)
    result = periodic_wave(_ctx(cfg, time, flux, t0=t0, duration_h=3.5, depth_ppm=17000.0))
    assert result.status == "fail"
    assert abs(float(result.metrics["dominant_period_h"]) - period_h) < 1.0


def test_a_real_transit_at_a_wave_minimum_is_not_rejected(cfg: SoloConfig) -> None:
    time = _axis()
    period_h, amplitude, phase = 40.6, 6000.0, 1.1
    t0 = _trough_time(period_h, phase, T0)
    flux = (
        1.0
        + _wave(time, period_h, amplitude, phase)
        + _dip(time, t0, 3.5, 12000.0)
        + _noise(time, 800.0)
    )
    result = periodic_wave(_ctx(cfg, time, flux, t0=t0, duration_h=3.5, depth_ppm=12000.0))
    assert result.status != "fail"
    assert float(result.metrics["residual_fraction"]) > 0.5


def test_a_slow_wave_with_a_long_dip_is_left_to_the_variability_test(cfg: SoloConfig) -> None:
    time = _axis()
    period_h, amplitude, phase = 120.0, 5000.0, 0.7
    t0 = _trough_time(period_h, phase, T0)
    flux = 1.0 + _wave(time, period_h, amplitude, phase) + _noise(time, 500.0)
    result = periodic_wave(_ctx(cfg, time, flux, t0=t0, duration_h=20.0, depth_ppm=4000.0))
    assert result.status == "pass"


def test_a_quiet_star_with_a_transit_passes(cfg: SoloConfig) -> None:
    time = _axis()
    flux = 1.0 + _dip(time, T0, 3.5, 2000.0) + _noise(time, 400.0)
    result = periodic_wave(_ctx(cfg, time, flux))
    assert result.status == "pass"
    assert result.metrics["reason"] in ("clean", "no_wave")


def test_red_noise_shows_as_a_white_to_empirical_ratio(cfg: SoloConfig) -> None:
    time = _axis()
    flux = 1.0 + _dip(time, T0, 3.5, 2000.0) + _noise(time, 400.0)
    result = periodic_wave(_ctx(cfg, time, flux, snr_white=30.0, snr_emp=8.0))
    assert result.status == "uncertain"
    assert result.metrics["reason"] == "red_noise"


def test_too_few_cadences_is_not_run(cfg: SoloConfig) -> None:
    time = _axis()[:200]
    flux = np.ones(time.size)
    result = periodic_wave(_ctx(cfg, time, flux, t0=float(time[100])))
    assert result.status == "not_run"


def test_the_depth_reference_prefers_the_local_depth_with_a_floor() -> None:
    assert depth_reference(3000.0, 1100.0, 0.4) == 1200.0
    assert depth_reference(3000.0, 2500.0, 0.4) == 3000.0
    assert depth_reference(3000.0, 1450.0, 0.4) == 1450.0
    assert depth_reference(3000.0, 4000.0, 0.4) == 3000.0
    assert depth_reference(3000.0, float("nan"), 0.4) == 3000.0


def test_the_local_depth_measures_the_dip_against_its_flanks() -> None:
    time = _axis()
    flux = _dip(time, T0, 3.5, 2000.0)
    measured = local_depth(time, flux, T0, 3.5)
    assert abs(measured - 2000.0e-6) < 1.0e-7
    assert np.isnan(local_depth(time[:50], flux[:50], T0, 3.5))


def _transit_train(
    time: np.ndarray, period_d: float, depth_ppm: float, duration_h: float, t_first: float
) -> np.ndarray:
    phase = ((time - t_first) / period_d + 0.5) % 1.0 - 0.5
    inside = np.abs(phase * period_d) <= duration_h / (2.0 * HOURS_PER_DAY)
    return np.where(inside, -depth_ppm * 1e-6, 0.0)


def test_a_periodic_planet_is_not_mistaken_for_a_wave(cfg: SoloConfig) -> None:
    time = _axis()
    period_d, depth, duration_h = 0.94, 5000.0, 2.0
    flux = 1.0 + _transit_train(time, period_d, depth, duration_h, T0) + _noise(time, 600.0)
    others = [
        EventRecord(
            event_id=f"7-S002-{k:02d}",
            tic_id=7,
            sector=2,
            t0=T0 + k * period_d,
            duration_h=duration_h,
            depth_ppm=depth,
            depth_err_ppm=100.0,
            snr_white=20.0,
            snr_emp=18.0,
            dlogl=100.0,
            template_family="box",
            ingress_frac=0.0,
            coverage_frac=1.0,
            rank_in_star=k + 1,
        )
        for k in range(2, 8)
    ]
    result = periodic_wave(
        _ctx(cfg, time, flux, duration_h=duration_h, depth_ppm=depth, others=others)
    )
    assert result.status != "fail"
    assert bool(result.metrics["events_follow_wave"]) or result.metrics["reason"] in (
        "clean",
        "no_wave",
    )
