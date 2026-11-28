from __future__ import annotations

import numpy as np
from solo.config import SoloConfig, load_config
from solo.models import Interval, LightCurveRecord
from solo.stages.s2_detrend.iterate import (
    _merge_duplicate_events,
    _rerank,
    _search_all_bands,
    search_with_iteration,
)
from solo.stages.s2_detrend.multiscale import detrend_multiscale

N_DAYS = 27.0
CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
T_START = 1325.0
SIGMA_PPM = 200.0
TIC_ID = 90210001
SEED = 7

DEEP_T0 = 1338.0
DEEP_DURATION_H = 8.0
DEEP_DEPTH_PPM = 3000.0

SHALLOW_T0 = 1345.0
SHALLOW_DURATION_H = 3.0
SHALLOW_DEPTH_PPM = 600.0

T0_TOLERANCE_D = 0.01


def _box(time: np.ndarray, t0: float, duration_h: float, depth_ppm: float) -> np.ndarray:
    half_d = 0.5 * duration_h / 24.0
    return np.where(np.abs(time - t0) < half_d, depth_ppm * 1e-6, 0.0)


def _synthetic_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    n = round(N_DAYS / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + rng.normal(0.0, SIGMA_PPM * 1e-6, n)
    flux -= _box(time, DEEP_T0, DEEP_DURATION_H, DEEP_DEPTH_PPM)
    flux -= _box(time, SHALLOW_T0, SHALLOW_DURATION_H, SHALLOW_DEPTH_PPM)
    flux_err = np.full(n, SIGMA_PPM * 1e-6)
    quality = np.zeros(n, dtype=np.int32)
    return time, flux, flux_err, quality


def _build_lc(
    cfg: SoloConfig, time: np.ndarray, flux: np.ndarray, flux_err: np.ndarray, quality: np.ndarray
) -> LightCurveRecord:
    try:
        from solo.stages.s1_ingest import clean
    except ImportError:
        clean = None
    if clean is not None:
        return clean(
            time,
            flux,
            flux_err,
            quality,
            cfg=cfg,
            tic_id=TIC_ID,
            sector=1,
            author="synthetic",
            cadence_s=CADENCE_S,
            flux_column="pdcsap_flux",
            dilution_state="crowding_corrected",
        )
    n = time.size
    return LightCurveRecord(
        tic_id=TIC_ID,
        sector=1,
        author="synthetic",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=flux_err,
        quality=quality,
        usable=np.ones(n, dtype=bool),
        segments=[Interval(start=float(time[0]), end=float(time[-1]), kind="segment")],
    )


def test_iterate_finds_both_events_ranked_and_converges(cfg: SoloConfig) -> None:
    iter_cfg = load_config(overrides={"detrend": {"multiscale": True, "iterate_max": 3}})
    lc = _build_lc(iter_cfg, *_synthetic_arrays())

    result = search_with_iteration(lc, iter_cfg, run_id="test-iterate")

    assert result.converged is True
    assert 1 <= result.n_iterations <= 3
    assert len(result.events) >= 2

    deep = result.events[0]
    assert deep.rank_in_star == 1
    assert abs(deep.t0 - DEEP_T0) < T0_TOLERANCE_D

    shallow_matches = [e for e in result.events if abs(e.t0 - SHALLOW_T0) < T0_TOLERANCE_D]
    assert shallow_matches, "the shallow, short event was not recovered"

    for e in result.events:
        assert e.scale_band_h is not None
        assert e.detrend_iteration == result.n_iterations - 1

    events = result.events
    for i, a in enumerate(events):
        for b in events[i + 1 :]:
            min_sep_d = 0.5 * max(a.duration_h, b.duration_h) / 24.0
            assert abs(a.t0 - b.t0) >= min_sep_d


def test_masking_preserves_or_improves_deep_event_depth(cfg: SoloConfig) -> None:
    iter_cfg = load_config(overrides={"detrend": {"multiscale": True, "iterate_max": 3}})
    lc = _build_lc(iter_cfg, *_synthetic_arrays())

    detrends0 = detrend_multiscale(lc, iter_cfg, iteration=0)
    events0 = _rerank(
        _merge_duplicate_events(_search_all_bands(lc, detrends0, iter_cfg, run_id="", iteration=0))
    )
    deep0 = min(events0, key=lambda e: abs(e.t0 - DEEP_T0))
    assert abs(deep0.t0 - DEEP_T0) < T0_TOLERANCE_D

    result = search_with_iteration(lc, iter_cfg, run_id="test-iterate-depth")
    deep_final = min(result.events, key=lambda e: abs(e.t0 - DEEP_T0))
    assert abs(deep_final.t0 - DEEP_T0) < T0_TOLERANCE_D

    assert deep_final.depth_ppm >= deep0.depth_ppm * 0.98


def test_iterate_single_pass_when_iterate_max_is_one(cfg: SoloConfig) -> None:
    single_cfg = load_config(overrides={"detrend": {"multiscale": False, "iterate_max": 1}})
    assert single_cfg.detrend.iterate_max == 1
    lc = _build_lc(single_cfg, *_synthetic_arrays())

    result = search_with_iteration(lc, single_cfg, run_id="test-iterate-single")

    assert result.n_iterations == 1
    assert len(result.detrends) == 1
    assert result.detrends[0].scale_band_h is None
    assert all(e.scale_band_h is None for e in result.events)
    assert all(e.detrend_iteration == 0 for e in result.events)


def test_iteration_result_history_shape(cfg: SoloConfig) -> None:
    iter_cfg = load_config(overrides={"detrend": {"multiscale": True, "iterate_max": 3}})
    lc = _build_lc(iter_cfg, *_synthetic_arrays())
    result = search_with_iteration(lc, iter_cfg, run_id="test-iterate-history")

    assert len(result.history) == result.n_iterations
    for h in result.history:
        assert set(h) >= {"iteration", "n_events", "n_masked", "masked_t0s"}
        assert h["n_masked"] == len(h["masked_t0s"])
        assert h["n_masked"] <= h["n_events"]


def _merge_event(t0: float, hours: float, depth: float, snr: float, band: tuple[float, float]):
    from solo.models import EventRecord

    return EventRecord(
        event_id=f"x-{t0}-{hours}",
        tic_id=TIC_ID,
        sector=2,
        t0=t0,
        duration_h=hours,
        depth_ppm=depth,
        depth_err_ppm=10.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=snr * snr / 2.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
        scale_band_h=band,
    )


def test_merge_keeps_the_long_dip_instead_of_its_short_pieces() -> None:
    cfg = load_config()
    short = (0.5, 4.0)
    middle = (4.0, 12.0)
    long = (12.0, 30.0)
    events = [
        _merge_event(1830.71, 3.54, 4700.0, 75.0, short),
        _merge_event(1831.08, 3.54, 4300.0, 56.0, short),
        _merge_event(1830.67, 10.31, 4370.0, 68.0, middle),
        _merge_event(1830.81, 25.11, 3640.0, 33.0, long),
    ]
    kept = _merge_duplicate_events(events, cfg)
    assert [round(e.duration_h, 2) for e in kept] == [25.11]
    old = _merge_duplicate_events(events)
    assert sorted(round(e.duration_h, 2) for e in old) == [3.54, 3.54]


def test_merge_keeps_a_short_dip_short() -> None:
    cfg = load_config()
    from solo.stages.s3_search.templates import duration_grid_h

    lowest_middle = min(float(d) for d in duration_grid_h(cfg) if 4.0 <= d < 12.0)
    shallow = [
        _merge_event(1830.70, 2.0, 5000.0, 40.0, (0.5, 4.0)),
        _merge_event(1830.70, 8.0, 1200.0, 15.0, (4.0, 12.0)),
    ]
    assert [e.duration_h for e in _merge_duplicate_events(shallow, cfg)] == [2.0]
    edge = [
        _merge_event(1830.70, 3.0, 5000.0, 40.0, (0.5, 4.0)),
        _merge_event(1830.70, lowest_middle, 4800.0, 30.0, (4.0, 12.0)),
    ]
    assert [e.duration_h for e in _merge_duplicate_events(edge, cfg)] == [3.0]
    off = cfg.model_copy(deep=True)
    off.search.prefer_longer = False
    events = [
        _merge_event(1830.71, 3.54, 4700.0, 75.0, (0.5, 4.0)),
        _merge_event(1830.81, 25.11, 3640.0, 33.0, (12.0, 30.0)),
    ]
    assert [e.duration_h for e in _merge_duplicate_events(events, off)] == [3.54]
