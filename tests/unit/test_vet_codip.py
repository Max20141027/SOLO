from __future__ import annotations

import numpy as np
from solo.config import SoloConfig
from solo.models import EventRecord
from solo.stages.s4_vetting.codip import TEST_CODIP, codip_rows
from solo.stages.s4_vetting.ensemble import Ensemble

N_STARS = 120
N_BINS = 800
BIN_D = 0.5 / 24.0
START = 1330.0
TARGET = 0


def _event(
    t0: float, duration_h: float, tic_id: int = TARGET, event_id: str = "0-S002-01"
) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        tic_id=tic_id,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=2000.0,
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


def _dip(ensemble: Ensemble, rows: list[int], j: int, width: int, depth: float) -> None:
    lo, hi = j - width // 2, j - width // 2 + width
    for row in rows:
        ensemble.sap[row, lo:hi] -= depth
        ensemble.pdc[row, lo:hi] -= depth


def test_a_dip_only_on_the_target_passes(cfg: SoloConfig) -> None:
    ens = _ensemble()
    j, width = 400, 12
    _dip(ens, [TARGET], j, width, 0.002)
    event = _event(float(ens.time[j]), width * BIN_D * 24.0)
    out = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert out.test == TEST_CODIP and out.status == "pass"
    assert out.metrics["own_z_pdc"] > 3.0
    assert out.metrics["local_n"] >= 5


def test_a_dip_shared_with_the_nearest_stars_fails_as_regional(cfg: SoloConfig) -> None:
    ens = _ensemble()
    j, width = 400, 12
    sep = np.hypot(ens.ra_deg - ens.ra_deg[TARGET], ens.dec_deg - ens.dec_deg[TARGET])
    nearest = [int(i) for i in np.argsort(sep)[1:9]]
    _dip(ens, [TARGET], j, width, 0.002)
    _dip(ens, nearest, j, width, 0.0015)
    event = _event(float(ens.time[j]), width * BIN_D * 24.0)
    out = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert out.status == "fail" and out.metrics["reason"] == "local"
    assert out.metrics["local_ratio_pdc"] >= cfg.vetting.codip.local_fail_ratio
    assert "nearest uncrowded stars dip" in out.note


def test_a_detector_wide_episode_is_flagged_uncertain(cfg: SoloConfig) -> None:
    ens = _ensemble()
    j, width = 400, 12
    rng = np.random.default_rng(9)
    affected = [int(i) for i in rng.choice(np.arange(1, N_STARS), 30, replace=False)]
    _dip(ens, [TARGET], j, width, 0.002)
    for row in affected:
        sign = 1.0 if row % 2 else -1.0
        _dip(ens, [row], j, width, sign * 0.0012)
    event = _event(float(ens.time[j]), width * BIN_D * 24.0)
    out = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert out.status == "uncertain" and out.metrics["reason"] == "ccd_elevated"
    assert out.metrics["frac_pdc_abs"] >= out.metrics["null_high_pdc_abs"]


def test_a_box_at_the_data_edge_cannot_fail_on_the_detector_fraction(cfg: SoloConfig) -> None:
    ens = _ensemble()
    j, width = 4, 12
    _dip(ens, list(range(N_STARS)), j, width, 0.002)
    event = _event(float(ens.time[j]), width * BIN_D * 24.0)
    out = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert out.status != "fail"
    assert out.metrics["two_sided"] is False


def test_unknown_star_disabled_check_and_missing_ensemble_are_not_run(cfg: SoloConfig) -> None:
    ens = _ensemble()
    event = _event(float(ens.time[400]), 6.0, tic_id=999, event_id="999-S002-01")
    unknown = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert unknown.status == "not_run" and "not in the sector ensemble" in unknown.note
    missing = codip_rows([event], None, cfg.vetting.codip)[event.event_id]
    assert missing.status == "not_run"
    cfg.vetting.codip.enabled = False
    off = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert off.status == "not_run" and "switched off" in off.note


def test_too_few_usable_stars_is_not_run(cfg: SoloConfig) -> None:
    ens = _ensemble()
    ens.pdc[1:, :] = np.nan
    event = _event(float(ens.time[400]), 6.0)
    out = codip_rows([event], ens, cfg.vetting.codip)[event.event_id]
    assert out.status == "not_run" and out.metrics["reason"] == "too_few_stars"
