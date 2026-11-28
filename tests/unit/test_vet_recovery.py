from __future__ import annotations

import numpy as np
from solo.config import SoloConfig
from solo.models import EventRecord
from solo.stages.s4_vetting.ensemble import Ensemble
from solo.stages.s4_vetting.recovery import TEST_FLUX_RECOVERY, measure_level, recovery_rows

N_STARS = 120
N_BINS = 1300
BIN_D = 0.5 / 24.0
START = 1330.0
TARGET = 0
DEPTH = 2000.0
WIDTH = 12


def _event(
    t0: float, duration_h: float = WIDTH * BIN_D * 24.0, depth_ppm: float = DEPTH
) -> EventRecord:
    return EventRecord(
        event_id="0-S002-01",
        tic_id=TARGET,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=100.0,
        snr_white=12.0,
        snr_emp=10.0,
        dlogl=40.0,
        template_family="box",
        ingress_frac=0.1,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def _ensemble(seed: int = 1) -> Ensemble:
    rng = np.random.default_rng(seed)
    time = START + (np.arange(N_BINS) + 0.5) * BIN_D
    sap = 1.0 + rng.normal(0.0, 2.0e-4, (N_STARS, N_BINS))
    pdc = 1.0 + rng.normal(0.0, 2.0e-4, (N_STARS, N_BINS))
    grid = np.arange(N_STARS)
    return Ensemble(
        sector=2,
        bin_d=BIN_D,
        time=time,
        tic_id=grid.astype(np.int64),
        camera=np.ones(N_STARS, dtype=np.int64),
        ccd=np.ones(N_STARS, dtype=np.int64),
        tmag=np.full(N_STARS, 10.0),
        ra_deg=80.0 + 0.1 * (grid % 12),
        dec_deg=-30.0 + 0.1 * (grid // 12),
        crowdsap=np.ones(N_STARS),
        flfrcsap=np.ones(N_STARS),
        sap=sap.astype(np.float32),
        pdc=pdc.astype(np.float32),
        bkg=np.zeros((N_STARS, N_BINS), dtype=np.float32),
        jitter=np.zeros((4, 4, N_BINS), dtype=np.float32),
        quality_bitmask=0,
    )


def _dip(ens: Ensemble, j: int, depth: float = DEPTH * 1e-6, sap: bool = True) -> float:
    lo, hi = j - WIDTH // 2, j - WIDTH // 2 + WIDTH
    ens.pdc[TARGET, lo:hi] -= depth
    if sap:
        ens.sap[TARGET, lo:hi] -= depth
    return float(ens.time[lo:hi].mean())


def _step(ens: Ensemble, j: int, drop: float, pdc: bool = True, sap: bool = True) -> None:
    if pdc:
        ens.pdc[TARGET, j:] -= drop
    if sap:
        ens.sap[TARGET, j:] -= drop


def test_a_dip_that_returns_to_its_level_passes(cfg: SoloConfig) -> None:
    ens = _ensemble()
    t0 = _dip(ens, 600)
    out = recovery_rows([_event(t0)], ens, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.test == TEST_FLUX_RECOVERY and out.tier == 0
    assert out.status == "pass" and out.metrics["reason"] == "recovered"
    assert abs(float(out.metrics["pdcsap_fraction"] or 1.0)) < 0.15
    assert abs(float(out.metrics["sap_fraction"] or 1.0)) < 0.15
    assert float(out.metrics["baseline_h"] or 0.0) == 12.0
    assert int(out.metrics["pdcsap_n_null"] or 0) >= cfg.vetting.flux_recovery.null_min_windows
    assert "returned to its previous level" in out.note


def test_a_dip_followed_by_a_lasting_drop_fails(cfg: SoloConfig) -> None:
    ens = _ensemble()
    t0 = _dip(ens, 600)
    _step(ens, 600, 0.8 * DEPTH * 1e-6)
    out = recovery_rows([_event(t0)], ens, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.status == "fail" and out.metrics["reason"] == "no_recovery"
    assert float(out.metrics["pdcsap_fraction"] or 0.0) > cfg.vetting.flux_recovery.fraction
    assert float(out.metrics["sap_fraction"] or 0.0) > cfg.vetting.flux_recovery.fraction
    assert float(out.metrics["pdcsap_z"] or 0.0) < -cfg.vetting.flux_recovery.fail_sigma
    assert float(out.metrics["sap_z"] or 0.0) < -cfg.vetting.flux_recovery.fail_sigma
    assert "a transit returns to its previous brightness" in out.note


def test_a_drop_seen_only_in_one_product_is_uncertain(cfg: SoloConfig) -> None:
    ens = _ensemble()
    t0 = _dip(ens, 600)
    _step(ens, 600, 0.8 * DEPTH * 1e-6, pdc=False)
    out = recovery_rows([_event(t0)], ens, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.status == "uncertain" and out.metrics["reason"] == "partial_recovery"
    assert "raw flux" in out.note


def test_an_unobserved_egress_is_uncertain_and_never_fails(cfg: SoloConfig) -> None:
    ens = _ensemble()
    t0 = _dip(ens, N_BINS - 14)
    _step(ens, N_BINS - 14, 0.8 * DEPTH * 1e-6)
    out = recovery_rows([_event(t0)], ens, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.status == "uncertain" and out.metrics["reason"] == "egress_unobserved"
    assert float(out.metrics["fill_after"] or 1.0) < cfg.vetting.flux_recovery.fill_min
    gap = _ensemble(seed=2)
    t0 = _dip(gap, 600)
    gap.pdc[TARGET, 606:660] = np.nan
    gap.sap[TARGET, 606:660] = np.nan
    out = recovery_rows([_event(t0)], gap, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.status == "uncertain" and out.metrics["reason"] == "egress_unobserved"


def test_a_slow_trend_is_not_mistaken_for_a_missing_recovery(cfg: SoloConfig) -> None:
    ens = _ensemble()
    slope = np.linspace(0.0, -6.0 * DEPTH * 1e-6, N_BINS, dtype=np.float32)
    ens.pdc[TARGET] += slope
    ens.sap[TARGET] += slope
    t0 = _dip(ens, 600)
    out = recovery_rows([_event(t0)], ens, cfg.vetting.flux_recovery)["0-S002-01"]
    assert out.status == "pass" and out.metrics["reason"] == "recovered"
    assert float(out.metrics["pdcsap_null_median_ppm"] or 0.0) < -100.0
    level = measure_level(
        ens.time,
        (ens.pdc[TARGET] - 1.0) * 1e6,
        t0,
        WIDTH * BIN_D * 24.0,
        BIN_D,
        cfg.vetting.flux_recovery,
    )
    assert abs(level.excess) < 3.0 * np.hypot(level.sigma, level.null_sigma)


def test_missing_inputs_are_not_run(cfg: SoloConfig) -> None:
    ens = _ensemble()
    t0 = _dip(ens, 600)
    event = _event(t0)
    assert (
        recovery_rows([event], None, cfg.vetting.flux_recovery)[event.event_id].status == "not_run"
    )
    unknown = _event(t0)
    unknown = unknown.model_copy(update={"tic_id": 999, "event_id": "999-S002-01"})
    out = recovery_rows([unknown], ens, cfg.vetting.flux_recovery)["999-S002-01"]
    assert out.status == "not_run" and "not in the sector ensemble" in out.note
    cfg.vetting.flux_recovery.enabled = False
    off = recovery_rows([event], ens, cfg.vetting.flux_recovery)[event.event_id]
    assert off.status == "not_run" and "switched off" in off.note
    assert off.thresholds["fraction"] == 0.5
