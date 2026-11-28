from __future__ import annotations

import json
import logging
import time as _time
from collections.abc import Iterator
from itertools import pairwise

import numpy as np
import pytest
import structlog
from solo.config import SoloConfig
from solo.logging import configure_logging
from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord
from solo.stages.s3_search import (
    Peak,
    Template,
    TemplateResponse,
    correlate,
    find_peaks,
    local_noise,
    peaks_to_events,
    run_matched_filter,
    search_lightcurve,
    template_bank,
    to_uniform_grid,
)

CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
SIGMA_PPM = 200.0
T_START = 1325.0


@pytest.fixture
def _reset_logging_state() -> Iterator[None]:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == "solo":
            root.removeHandler(handler)
            handler.close()
    structlog.reset_defaults()


def _json_events(err: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in err.strip().splitlines() if line]


def _brute_force(
    y_w: np.ndarray, w: np.ndarray, kernel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n, h = y_w.size, kernel.size // 2
    num = np.zeros(n)
    den = np.zeros(n)
    for i in range(n):
        for d in range(-h, h + 1):
            j = i + d
            if 0 <= j < n:
                num[i] += y_w[j] * kernel[h + d]
                den[i] += w[j] * kernel[h + d] ** 2
    return num, den


def _records(
    time: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray | None = None,
    *,
    gaps: list[Interval] | None = None,
    dumps: list[Interval] | None = None,
    tic_id: int = 12345,
    sector: int = 7,
    band: tuple[float, float] | None = None,
    iteration: int = 0,
) -> tuple[LightCurveRecord, DetrendRecord]:
    n = time.size
    if usable is None:
        usable = np.ones(n, dtype=bool)
    lc = LightCurveRecord(
        tic_id=tic_id,
        sector=sector,
        author="synthetic",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, SIGMA_PPM * 1e-6),
        quality=np.zeros(n, dtype=np.int32),
        usable=usable,
        gaps=gaps or [],
        dumps=dumps or [],
    )
    det = DetrendRecord(
        tic_id=tic_id,
        sector=sector,
        method="none",
        scale_band_h=band,
        iteration=iteration,
        trend=np.ones(n),
        flux_flat=flux,
        usable=usable,
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=SIGMA_PPM,
    )
    return lc, det


def _synthetic(
    seed: int,
    *,
    n_days: float = 27.4,
    dips: list[tuple[int, float, float]] | None = None,
    gap_days_after: tuple[int, float] | None = None,
) -> tuple[LightCurveRecord, DetrendRecord, dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = round(n_days / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = np.ones(n)
    info: dict[str, float] = {}
    in_any = np.zeros(n, dtype=bool)
    for k, (i0, dur_h, depth_ppm) in enumerate(dips or []):
        in_tr = np.abs(time - time[i0]) < 0.5 * dur_h / 24.0
        flux[in_tr] -= depth_ppm * 1e-6
        in_any |= in_tr
        info[f"t{k}"] = float(time[i0])
        info[f"n_in{k}"] = float(in_tr.sum())
    flux += rng.normal(0.0, SIGMA_PPM * 1e-6, n)
    keep = np.ones(n, dtype=bool)
    gaps: list[Interval] = []
    if gap_days_after is not None:
        i_gap, length_d = gap_days_after
        keep &= ~((time >= time[i_gap]) & (time <= time[i_gap] + length_d))
        last_before = time[keep & (time < time[i_gap])][-1]
        first_after = time[keep & (time > time[i_gap] + length_d)][0]
        gaps.append(Interval(start=float(last_before), end=float(first_after), kind="gap"))
        info["n_in0_observed"] = float((in_any & keep).sum())
    lc, det = _records(time[keep], flux[keep], gaps=gaps)
    return lc, det, info


def test_to_uniform_grid_rounds_averages_and_marks_cells() -> None:
    time = np.array([0.0, 1.0, 1.96, 2.04, 4.0, 5.0])
    flux = np.array([1.0, 0.9, 0.8, 0.6, np.nan, 1.0])
    usable = np.array([True, True, True, True, True, False])
    grid = to_uniform_grid(time, flux, usable, 1.0)
    assert grid.t0 == 0.0 and grid.cadence_d == 1.0
    assert grid.n == 6
    assert np.array_equal(grid.t, np.arange(6.0))
    assert np.array_equal(grid.has_data, [True, True, True, False, False, False])
    assert np.allclose(grid.y, [0.0, 0.1, 0.3, 0.0, 0.0, 0.0])
    assert np.array_equal(grid.w, grid.has_data.astype(float))
    with pytest.raises(ValueError):
        to_uniform_grid(np.array([0.0, 0.0]), np.ones(2), np.ones(2, bool), 1.0)
    empty = to_uniform_grid(np.zeros(0), np.zeros(0), np.zeros(0, bool), 1.0)
    assert empty.n == 0


def test_to_uniform_grid_warns_on_colliding_cadences(
    capsys: pytest.CaptureFixture[str], _reset_logging_state: None
) -> None:
    configure_logging("DEBUG", json_logs=True)
    time = np.array([0.0, 1.0, 1.96, 2.04, 3.0])
    flux = np.array([1.0, 0.9, 0.8, 0.6, 1.0])
    usable = np.ones(5, dtype=bool)
    grid = to_uniform_grid(time, flux, usable, 1.0)
    assert grid.n == 4
    assert np.array_equal(grid.has_data, [True, True, True, True])
    assert np.allclose(grid.y, [0.0, 0.1, 0.3, 0.0])
    events = _json_events(capsys.readouterr().err)
    warnings = [e for e in events if "colliding cadences were merged" in str(e.get("event"))]
    assert len(warnings) == 1
    assert warnings[0]["level"] == "warning"
    assert warnings[0]["n_collisions"] == 1
    assert warnings[0]["n_merged_cadences"] == 2


def test_to_uniform_grid_warns_on_cadence_drift_collision(
    capsys: pytest.CaptureFixture[str], _reset_logging_state: None
) -> None:
    configure_logging("DEBUG", json_logs=True)
    n = 20_000
    true_cadence_d = 120.0 / 86400.0
    time = np.arange(n) * true_cadence_d
    flux = np.ones(n)
    usable = np.ones(n, dtype=bool)
    biased_cadence_d = true_cadence_d * (1.0 + 3e-5)

    grid = to_uniform_grid(time, flux, usable, biased_cadence_d)

    assert grid.n == n - 1
    counts = np.bincount(np.rint((time - time[0]) / biased_cadence_d).astype(np.int64))
    (collided_idx,) = np.flatnonzero(counts > 1)
    assert collided_idx == 16667 and counts[collided_idx] == 2
    assert grid.has_data[collided_idx]
    events = _json_events(capsys.readouterr().err)
    warnings = [e for e in events if "colliding cadences were merged" in str(e.get("event"))]
    assert len(warnings) == 1
    assert warnings[0]["n_collisions"] == 1
    assert warnings[0]["n_merged_cadences"] == 2


def test_to_uniform_grid_does_not_warn_without_collisions(
    capsys: pytest.CaptureFixture[str], _reset_logging_state: None
) -> None:
    configure_logging("DEBUG", json_logs=True)
    n = 2000
    cadence_d = 120.0 / 86400.0
    time = np.arange(n) * cadence_d
    flux = np.ones(n)
    usable = np.ones(n, dtype=bool)

    to_uniform_grid(time, flux, usable, cadence_d)
    events = _json_events(capsys.readouterr().err)
    assert not any("colliding cadences were merged" in str(e.get("event")) for e in events)


def test_correlate_matches_brute_force_with_gaps() -> None:
    rng = np.random.default_rng(3)
    n = 500
    y = rng.normal(0.0, 1.0, n)
    w = rng.uniform(0.5, 2.0, n)
    for lo, hi in [(40, 70), (200, 260), (480, 500)]:
        w[lo:hi] = 0.0
        y[lo:hi] = 0.0
    y_w = w * y
    asymmetric = rng.uniform(0.0, 1.0, 21)
    template = Template("trapezoid", 1.5, 0.25).kernel(CADENCE_D)
    for kernel in (asymmetric, template):
        num, den = correlate(y_w, w, kernel)
        num_bf, den_bf = _brute_force(y_w, w, kernel)
        assert np.allclose(num, num_bf, rtol=1e-8, atol=1e-8 * np.abs(num_bf).max())
        assert np.allclose(den, den_bf, rtol=1e-8, atol=1e-8 * np.abs(den_bf).max())
    with pytest.raises(ValueError):
        correlate(y_w, w, np.ones(4))


def test_run_matched_filter_matches_correlate(cfg: SoloConfig) -> None:
    lc, det, _ = _synthetic(seed=5, n_days=3.0, dips=[(800, 2.0, 1500.0)])
    grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, CADENCE_D)
    templates = [
        Template("box", 2.0, 0.0),
        Template("trapezoid", 7.3, 0.5),
        Template("box", 0.5, 0.0),
    ]
    responses = run_matched_filter(grid, templates, cfg)
    assert np.all(grid.w[grid.has_data] > 0) and np.all(grid.w[~grid.has_data] == 0)
    for resp, tpl in zip(responses, templates, strict=True):
        num, den = correlate(grid.w * grid.y, grid.w, tpl.kernel(CADENCE_D))
        assert np.allclose(resp.num, num, rtol=1e-10, atol=1e-10 * np.abs(num).max())
        assert np.allclose(resp.den, den, rtol=1e-10, atol=1e-10 * np.abs(den).max())
        ok = resp.coverage >= cfg.search.min_coverage
        assert np.allclose(resp.depth[ok], num[ok] / den[ok])
        assert np.allclose(resp.snr_white[ok], np.maximum(num[ok] / np.sqrt(den[ok]), 0.0))
        assert np.all(resp.snr_white >= 0.0)
        assert np.all(resp.snr_emp[~ok] == 0.0)
        assert np.all((resp.coverage >= 0.0) & (resp.coverage <= 1.0))
        interior = slice(tpl.kernel(CADENCE_D).size, grid.n - tpl.kernel(CADENCE_D).size)
        assert np.allclose(resp.coverage[interior], 1.0)


def test_local_noise_estimates_sigma_and_falls_back() -> None:
    rng = np.random.default_rng(11)
    n = 5000
    y = rng.normal(0.0, 3.0, n)
    has_data = np.ones(n, dtype=bool)
    has_data[2000:2600] = False
    sigma = local_noise(y, has_data, 181)
    assert sigma.shape == (n,)
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0)
    assert abs(np.median(sigma[has_data]) / 3.0 - 1.0) < 0.05
    global_sigma = 1.4826 * np.median(np.abs(y[has_data] - np.median(y[has_data])))
    assert np.allclose(sigma[2200:2400], global_sigma)
    assert np.all(np.isnan(local_noise(y, np.zeros(n, dtype=bool), 181)))


def test_recovers_six_hour_box_at_right_time_and_snr(cfg: SoloConfig) -> None:
    i_inj, depth_ppm = 7200, 800.0
    lc, det, info = _synthetic(seed=0, dips=[(i_inj, 6.0, depth_ppm)])
    events = search_lightcurve(lc, det, cfg, run_id="test-run")
    assert events and all(isinstance(e, EventRecord) for e in events)
    top = events[0]
    assert top.rank_in_star == 1 and top.event_id == f"{lc.tic_id}-S{lc.sector:03d}-01"
    assert top.run_id == "test-run"
    assert abs(top.t0 - info["t0"]) <= CADENCE_D * (1.0 + 1e-6)
    analytic = depth_ppm * 1e-6 * np.sqrt(info["n_in0"]) / (SIGMA_PPM * 1e-6)
    assert abs(top.snr_white / analytic - 1.0) < 0.20
    assert top.above_threshold and not top.partial and not top.gap_adjacent
    assert top.coverage_frac == pytest.approx(1.0, abs=1e-6)
    assert 4.5 < top.duration_h < 8.0
    assert abs(top.depth_ppm / depth_ppm - 1.0) < 0.25
    assert top.depth_err_ppm > 0 and top.dlogl == pytest.approx(0.5 * top.snr_white**2)
    assert top.nearest_gap_h is None and top.nearest_dump_h is None
    assert sum(e.above_threshold for e in events) == 1
    assert len(events) <= cfg.search.max_events_per_star
    assert [e.rank_in_star for e in events] == list(range(1, len(events) + 1))
    assert all(a.snr_emp >= b.snr_emp for a, b in pairwise(events))


def test_two_transits_give_two_ranked_events(cfg: SoloConfig) -> None:
    lc, det, info = _synthetic(seed=2, dips=[(3000, 6.0, 800.0), (12000, 3.0, 700.0)])
    events = search_lightcurve(lc, det, cfg)
    above = [e for e in events if e.above_threshold]
    assert len(above) == 2
    assert abs(above[0].t0 - info["t0"]) <= 2 * CADENCE_D
    assert abs(above[1].t0 - info["t1"]) <= 2 * CADENCE_D
    assert above[0].snr_emp > above[1].snr_emp
    assert len({e.event_id for e in events}) == len(events)


def test_gap_straddling_injection_is_partial(cfg: SoloConfig) -> None:
    i_inj = 7200
    lc, det, info = _synthetic(seed=1, dips=[(i_inj, 6.0, 800.0)], gap_days_after=(i_inj, 1.0))
    observed_frac = info["n_in0_observed"] / info["n_in0"]
    assert 0.45 < observed_frac < 0.55
    grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, CADENCE_D)
    responses = run_matched_filter(grid, template_bank(cfg), cfg)
    box6 = min(
        (r for r in responses if r.template.family == "box"),
        key=lambda r: abs(r.template.duration_h - 6.0),
    )
    j_inj = int(np.rint((info["t0"] - grid.t0) / CADENCE_D))
    assert abs(box6.coverage[j_inj] - observed_frac) <= 0.1

    peaks = find_peaks([box6], grid, cfg)
    top = peaks[0]
    assert abs(top.t0 - info["t0"]) <= 5 * CADENCE_D
    assert abs(top.coverage - observed_frac) <= 0.1
    assert top.coverage < cfg.search.partial_coverage
    penalised = cfg.search.snr_threshold + cfg.search.partial_penalty
    assert top.above_threshold == (top.snr_emp >= penalised)
    assert top.above_threshold

    events = peaks_to_events(peaks, lc, det, cfg)
    ev = events[0]
    assert ev.partial and ev.gap_adjacent
    assert ev.nearest_gap_h == 0.0
    assert abs(ev.coverage_frac - observed_frac) <= 0.1

    full = search_lightcurve(lc, det, cfg)
    assert full[0].gap_adjacent and full[0].nearest_gap_h == 0.0 and full[0].above_threshold
    assert (
        full[0].t0 - full[0].duration_h / 48.0 < info["t0"] < full[0].t0 + full[0].duration_h / 48.0
    )
    assert full[0].partial or full[0].duration_h < 6.0


def test_partial_penalty_raises_threshold(cfg: SoloConfig) -> None:
    n = 200
    grid = to_uniform_grid(np.arange(n) * CADENCE_D, np.ones(n), np.ones(n, bool), CADENCE_D)
    tpl = Template("box", 1.0, 0.0)
    s = cfg.search

    def response(peak_index: int, snr: float, coverage: float) -> TemplateResponse:
        snr_emp = np.zeros(n)
        snr_emp[peak_index] = snr
        cov = np.ones(n)
        cov[peak_index] = coverage
        return TemplateResponse(
            template=tpl,
            num=snr_emp.copy(),
            den=np.ones(n),
            snr_white=snr_emp.copy(),
            snr_emp=snr_emp,
            depth=snr_emp.copy(),
            coverage=cov,
        )

    just_above = s.snr_threshold + 0.5 * s.partial_penalty
    full = find_peaks([response(100, just_above, 1.0)], grid, cfg)[0]
    partial = find_peaks(
        [response(100, just_above, 0.5 * (s.min_coverage + s.partial_coverage))], grid, cfg
    )[0]
    ignored = find_peaks([response(100, just_above, 0.5 * s.min_coverage)], grid, cfg)
    assert full.above_threshold
    assert not partial.above_threshold and partial.coverage < s.partial_coverage
    assert ignored == []
    assert full.index == 100 and full.t0 == pytest.approx(grid.t[100])
    assert full.depth_err == pytest.approx(1.0)


def test_peaks_to_events_fields(cfg: SoloConfig) -> None:
    n = 2000
    time = T_START + CADENCE_D * np.arange(n)
    dump = Interval(start=float(time[1000]), end=float(time[1003]), kind="dump")
    gap = Interval(start=float(time[1500]), end=float(time[1500]) + 0.5, kind="gap")
    lc, det = _records(time, np.ones(n), gaps=[gap], dumps=[dump], band=(4.0, 12.0), iteration=2)
    tpl = Template("trapezoid", 2.0, 0.25)
    peak = Peak(
        t0=float(time[900]),
        template=tpl,
        depth=0.0012,
        depth_err=0.0001,
        snr_white=12.0,
        snr_emp=9.5,
        coverage=0.97,
        index=900,
        above_threshold=True,
    )
    events = peaks_to_events([peak, peak], lc, det, cfg, run_id="r1")
    assert [e.rank_in_star for e in events] == [1, 2]
    ev = events[0]
    assert ev.event_id == f"{lc.tic_id}-S{lc.sector:03d}-01" and events[1].event_id.endswith("-02")
    assert ev.tic_id == lc.tic_id and ev.sector == lc.sector and ev.run_id == "r1"
    assert ev.depth_ppm == pytest.approx(1200.0) and ev.depth_err_ppm == pytest.approx(100.0)
    assert ev.dlogl == pytest.approx(72.0)
    assert ev.template_family == "trapezoid" and ev.ingress_frac == 0.25 and ev.duration_h == 2.0
    assert ev.coverage_frac == 0.97 and not ev.partial and ev.above_threshold
    assert ev.scale_band_h == (4.0, 12.0) and ev.detrend_iteration == 0
    assert ev.t0_err == pytest.approx((2.0 / 24.0) / np.sqrt(12.0) / 2.0)
    assert ev.nearest_dump_h == pytest.approx((100 * CADENCE_D - 1.0 / 24.0) * 24.0)
    assert ev.nearest_gap_h == pytest.approx((600 * CADENCE_D - 1.0 / 24.0) * 24.0)
    assert not ev.gap_adjacent

    explicit = peaks_to_events([peak], lc, det, cfg, band=(0.5, 4.0), iteration=3)[0]
    assert explicit.scale_band_h == (0.5, 4.0) and explicit.detrend_iteration == 3
    near = Peak(**{**peak.__dict__, "t0": float(time[1490]), "index": 1490})
    ev_near = peaks_to_events([near], lc, det, cfg)[0]
    assert ev_near.gap_adjacent and ev_near.nearest_gap_h == pytest.approx(0.0)
    assert peaks_to_events([], lc, det, cfg) == []


def test_search_lightcurve_handles_no_usable_data_and_mismatch(cfg: SoloConfig) -> None:
    n = 500
    time = T_START + CADENCE_D * np.arange(n)
    lc, det = _records(time, np.ones(n), usable=np.zeros(n, dtype=bool))
    assert search_lightcurve(lc, det, cfg) == []
    other_lc, _ = _records(time, np.ones(n), sector=8)
    with pytest.raises(ValueError):
        search_lightcurve(other_lc, det, cfg)


@pytest.mark.slow
def test_timing_default_bank_on_20k_points(cfg: SoloConfig) -> None:
    n = 20_000
    lc, det, _ = _synthetic(seed=7, n_days=n * CADENCE_D, dips=[(9000, 6.0, 800.0)])
    assert lc.time.size == n
    bank = template_bank(cfg)
    small = to_uniform_grid(lc.time[:2000], det.flux_flat[:2000], det.usable[:2000], CADENCE_D)
    run_matched_filter(small, bank[:2], cfg)
    grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, CADENCE_D)
    window = round(cfg.search.noise_window_h / 24.0 / CADENCE_D)
    t0 = _time.perf_counter()
    local_noise(grid.y, grid.has_data, window)
    t_noise = _time.perf_counter() - t0
    t0 = _time.perf_counter()
    responses = run_matched_filter(grid, bank, cfg)
    peaks = find_peaks(responses, grid, cfg)
    elapsed = _time.perf_counter() - t0
    assert len(responses) == len(bank) and peaks
    assert t_noise < 0.2, f"local_noise took {t_noise:.3f} s"
    assert elapsed < 1.0, f"run_matched_filter + find_peaks took {elapsed:.3f} s"
