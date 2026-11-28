from __future__ import annotations

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.variability import (
    FAIL_RATIO,
    GLOBAL_FAIL_RATIO,
    GLOBAL_UNCERTAIN_RATIO,
    MINIMUM_RANK,
    UNCERTAIN_RATIO,
    variability,
)

CADENCE_D = 120.0 / 86400.0
T_START = 1354.0
T0 = 1366.0


def make_ctx(
    cfg: SoloConfig,
    flux: np.ndarray,
    time: np.ndarray,
    *,
    t0: float = T0,
    duration_h: float = 3.5,
    depth_ppm: float = 1400.0,
    usable: np.ndarray | None = None,
) -> VetContext:
    n = time.size
    mask = np.ones(n, dtype=bool) if usable is None else usable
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
        usable=mask,
    )
    det = DetrendRecord(
        tic_id=7,
        sector=2,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=mask,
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
        snr_white=15.0,
        snr_emp=15.0,
        dlogl=100.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    return VetContext(event=event, lc=lc, det=det, target=TargetRecord(tic_id=7), cfg=cfg)


def make_flux(
    amplitude_ppm: float = 0.0,
    period_d: float = 5.0,
    dip_ppm: float = 1400.0,
    duration_h: float = 3.5,
    noise_ppm: float = 120.0,
    seed: int = 1,
    event_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    time = np.arange(T_START, T_START + 27.0, CADENCE_D)
    rng = np.random.default_rng(seed)
    flux = 1.0 + rng.normal(0.0, noise_ppm * 1e-6, time.size)
    flux += amplitude_ppm * 1e-6 * np.sin(2 * np.pi * ((time - T0) / period_d + event_phase))
    flux -= dip_ppm * 1e-6 * (np.abs(time - T0) <= duration_h / 48.0)
    return time, flux


def test_a_quiet_star_with_a_real_dip_passes(cfg: SoloConfig) -> None:
    time, flux = make_flux()
    row = variability(make_ctx(cfg, flux, time))
    assert row.status == "pass" and row.test == "variability" and row.tier == 0
    assert row.metrics["ratio"] < UNCERTAIN_RATIO
    assert row.metrics["depth_ppm"] == pytest.approx(1400.0, abs=150.0)
    assert row.metrics["global_ratio"] < GLOBAL_UNCERTAIN_RATIO
    assert row.thresholds == {
        "fail_ratio": FAIL_RATIO,
        "uncertain_ratio": UNCERTAIN_RATIO,
        "global_fail_ratio": GLOBAL_FAIL_RATIO,
        "global_uncertain_ratio": GLOBAL_UNCERTAIN_RATIO,
        "minimum_rank": MINIMUM_RANK,
    }


def test_a_dip_inside_a_large_slow_swing_fails(cfg: SoloConfig) -> None:
    time, flux = make_flux(amplitude_ppm=4500.0, period_d=5.0, dip_ppm=0.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=4800.0))
    assert row.status == "fail"
    assert row.metrics["ratio"] >= FAIL_RATIO
    assert "stellar variability" in row.note


def test_a_moderate_swing_is_uncertain(cfg: SoloConfig) -> None:
    time, flux = make_flux(amplitude_ppm=600.0, period_d=6.0, dip_ppm=0.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=1400.0))
    assert row.status == "uncertain"
    assert UNCERTAIN_RATIO <= float(row.metrics["ratio"]) < FAIL_RATIO


def test_the_dip_itself_is_not_counted_as_variability(cfg: SoloConfig) -> None:
    time, flux = make_flux(dip_ppm=6000.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=6000.0))
    assert row.status == "pass"
    assert float(row.metrics["swing_ppm"]) < 1000.0


def test_white_noise_alone_does_not_trigger_the_test_for_a_strong_event(cfg: SoloConfig) -> None:
    for seed in range(8):
        time, flux = make_flux(noise_ppm=300.0, dip_ppm=3000.0, seed=seed)
        assert variability(make_ctx(cfg, flux, time, depth_ppm=3000.0)).status == "pass"


def test_plain_noise_on_a_faint_star_is_not_mistaken_for_variability(cfg: SoloConfig) -> None:
    results = []
    for seed in range(6):
        time, flux = make_flux(noise_ppm=1500.0, dip_ppm=0.0, duration_h=1.0, seed=seed)
        row = variability(make_ctx(cfg, flux, time, duration_h=1.0, depth_ppm=1400.0))
        results.append(row)
        assert float(row.metrics["swing_ppm"]) > float(row.metrics["excess_ppm"])
    assert sum(1 for row in results if row.status == "fail") <= 1


def test_the_stars_own_other_dips_are_not_counted_as_variability(cfg: SoloConfig) -> None:
    time, flux = make_flux(dip_ppm=1400.0)
    other_t0 = T0 + 0.8
    flux = flux - 3000e-6 * (np.abs(time - other_t0) <= 3.5 / 48.0)
    ctx = make_ctx(cfg, flux, time)
    other = ctx.event.model_copy(
        update={"event_id": "7-S002-02", "t0": other_t0, "rank_in_star": 2}
    )
    unmasked = variability(ctx)
    assert unmasked.status == "fail"
    ctx.star_events = [ctx.event, other.model_copy(update={"above_threshold": True})]
    masked = variability(ctx)
    assert masked.status == "pass"


def test_long_events_use_longer_bins(cfg: SoloConfig) -> None:
    time, flux = make_flux(duration_h=10.0, dip_ppm=800.0)
    row = variability(make_ctx(cfg, flux, time, duration_h=10.0, depth_ppm=800.0))
    assert row.metrics["bin_h"] == pytest.approx(8.0)
    assert row.status == "pass"


def test_not_enough_data_gives_not_run(cfg: SoloConfig) -> None:
    time = np.arange(T0 - 0.2, T0 + 0.2, CADENCE_D)
    flux = np.ones(time.size)
    row = variability(make_ctx(cfg, flux, time))
    assert row.status == "not_run" and "too little data" in row.note


def test_unusable_cadences_are_ignored(cfg: SoloConfig) -> None:
    time, flux = make_flux(amplitude_ppm=4500.0, dip_ppm=0.0)
    usable = np.ones(time.size, dtype=bool)
    usable[np.abs(time - T0) > 0.3] = False
    row = variability(make_ctx(cfg, flux, time, usable=usable, depth_ppm=4800.0))
    assert row.status == "not_run"


@pytest.mark.parametrize(
    ("t0", "duration_h", "depth_ppm"),
    [(float("nan"), 3.5, 1400.0), (T0, 0.0, 1400.0), (T0, 3.5, 0.0)],
)
def test_bad_event_values_give_not_run(
    cfg: SoloConfig, t0: float, duration_h: float, depth_ppm: float
) -> None:
    time, flux = make_flux()
    row = variability(make_ctx(cfg, flux, time, t0=t0, duration_h=duration_h, depth_ppm=depth_ppm))
    assert row.status == "not_run"


ROTATION_PERIOD_D = 12.0
AT_MINIMUM = -0.25
AT_MAXIMUM = 0.25


def test_the_global_amplitude_and_period_of_a_rotating_star_are_measured(cfg: SoloConfig) -> None:
    time, flux = make_flux(amplitude_ppm=20000.0, period_d=8.0, dip_ppm=0.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=5000.0))
    assert float(row.metrics["global_pp_ppm"]) == pytest.approx(40000.0, rel=0.1)
    assert float(row.metrics["global_period_d"]) == pytest.approx(8.0, rel=0.05)
    assert float(row.metrics["global_ratio"]) == pytest.approx(8.0, rel=0.1)


def test_a_dip_at_the_deepest_rotational_minimum_of_a_spotted_star_fails(cfg: SoloConfig) -> None:
    time, flux = make_flux(
        amplitude_ppm=45000.0, period_d=ROTATION_PERIOD_D, dip_ppm=25000.0, event_phase=AT_MINIMUM
    )
    row = variability(make_ctx(cfg, flux, time, depth_ppm=25000.0))
    assert float(row.metrics["ratio"]) < UNCERTAIN_RATIO
    assert float(row.metrics["global_ratio"]) >= GLOBAL_FAIL_RATIO
    assert row.metrics["at_minimum"] is True
    assert float(row.metrics["event_rank"]) <= MINIMUM_RANK
    assert row.status == "fail"
    assert "minimum" in row.note and "rotational" in row.note


def test_the_same_dip_away_from_a_minimum_is_only_uncertain(cfg: SoloConfig) -> None:
    time, flux = make_flux(
        amplitude_ppm=45000.0, period_d=ROTATION_PERIOD_D, dip_ppm=25000.0, event_phase=AT_MAXIMUM
    )
    row = variability(make_ctx(cfg, flux, time, depth_ppm=25000.0))
    assert float(row.metrics["ratio"]) < UNCERTAIN_RATIO
    assert row.metrics["at_minimum"] is False
    assert row.status == "uncertain"


def test_a_planet_on_a_moderately_variable_star_passes(cfg: SoloConfig) -> None:
    for phase in (AT_MINIMUM, 0.0, AT_MAXIMUM):
        time, flux = make_flux(
            amplitude_ppm=1000.0, period_d=ROTATION_PERIOD_D, dip_ppm=8000.0, event_phase=phase
        )
        row = variability(make_ctx(cfg, flux, time, depth_ppm=8000.0))
        assert float(row.metrics["global_ratio"]) < GLOBAL_UNCERTAIN_RATIO
        assert row.status == "pass"


def test_a_transit_on_a_quiet_star_passes_at_any_phase(cfg: SoloConfig) -> None:
    for seed in range(4):
        time, flux = make_flux(
            amplitude_ppm=150.0, period_d=7.0, dip_ppm=2500.0, seed=seed, event_phase=AT_MINIMUM
        )
        row = variability(make_ctx(cfg, flux, time, depth_ppm=2500.0))
        assert row.status == "pass"
        assert float(row.metrics["global_ratio"]) < 0.5


def test_the_global_check_still_works_when_the_local_window_has_no_data(cfg: SoloConfig) -> None:
    time, flux = make_flux(
        amplitude_ppm=45000.0, period_d=ROTATION_PERIOD_D, dip_ppm=25000.0, event_phase=AT_MINIMUM
    )
    usable = np.ones(time.size, dtype=bool)
    usable[(np.abs(time - T0) > 0.25) & (np.abs(time - T0) < 1.6)] = False
    row = variability(make_ctx(cfg, flux, time, usable=usable, depth_ppm=25000.0))
    assert "ratio" not in row.metrics
    assert row.status == "fail"
    quiet_time, quiet_flux = make_flux()
    quiet = variability(make_ctx(cfg, quiet_flux, quiet_time, usable=usable))
    assert quiet.status == "not_run" and "too little data" in quiet.note
    assert "global_ratio" in quiet.metrics


def test_the_stars_other_long_events_are_masked_from_the_global_amplitude(cfg: SoloConfig) -> None:
    time, flux = make_flux(dip_ppm=1400.0)
    other_t0 = T0 + 8.0
    flux = flux - 30000e-6 * (np.abs(time - other_t0) <= 36.0 / 48.0)
    ctx = make_ctx(cfg, flux, time)
    unmasked = variability(ctx)
    assert float(unmasked.metrics["global_ratio"]) >= GLOBAL_UNCERTAIN_RATIO
    assert unmasked.status in ("uncertain", "fail")
    other = ctx.event.model_copy(
        update={
            "event_id": "7-S002-02",
            "t0": other_t0,
            "duration_h": 36.0,
            "rank_in_star": 2,
            "above_threshold": True,
        }
    )
    ctx.star_events = [ctx.event, other]
    masked = variability(ctx)
    assert float(masked.metrics["global_ratio"]) < 0.5
    assert masked.status == "pass"


def test_the_worse_of_the_local_and_global_verdicts_wins(cfg: SoloConfig) -> None:
    time, flux = make_flux(amplitude_ppm=4500.0, period_d=5.0, dip_ppm=4800.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=4800.0))
    assert row.status == "fail"
    assert float(row.metrics["ratio"]) >= FAIL_RATIO
    assert float(row.metrics["global_ratio"]) < GLOBAL_FAIL_RATIO


def test_a_light_curve_too_short_for_a_global_amplitude_gets_a_local_verdict_only(
    cfg: SoloConfig,
) -> None:
    time = np.arange(T0 - 1.2, T0 + 1.2, CADENCE_D)
    flux = np.ones(time.size)
    row = variability(make_ctx(cfg, flux, time))
    assert "global_ratio" not in row.metrics
    assert row.status == "pass"


def test_the_reference_depth_follows_the_local_depth_when_the_search_depth_is_inflated(
    cfg: SoloConfig,
) -> None:
    time, flux = make_flux(dip_ppm=1400.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=4200.0))
    assert row.metrics["depth_search_ppm"] == pytest.approx(4200.0)
    assert abs(float(row.metrics["depth_local_ppm"]) - 1400.0) < 150.0
    assert row.metrics["depth_ref_ppm"] == pytest.approx(1680.0)
    assert row.metrics["depth_ppm"] == pytest.approx(1680.0)


def test_the_reference_depth_stays_at_the_search_depth_for_an_honest_fit(cfg: SoloConfig) -> None:
    time, flux = make_flux(dip_ppm=1400.0)
    row = variability(make_ctx(cfg, flux, time, depth_ppm=1400.0))
    assert abs(float(row.metrics["depth_ref_ppm"]) - 1400.0) < 150.0
