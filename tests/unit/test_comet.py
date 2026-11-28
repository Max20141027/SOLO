from __future__ import annotations

import numpy as np
import pytest
from solo.config import SoloConfig, load_config
from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord
from solo.stages.s3_search import (
    GridData,
    Peak,
    Template,
    TemplateResponse,
    correlate,
    find_peaks,
    peaks_to_events,
    run_matched_filter,
    search_lightcurve,
    template_bank,
    to_uniform_grid,
)
from solo.stages.s3_search.templates import (
    comet_template,
    duration_grid_h,
    template_from_event,
)

CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
SIGMA_PPM = 200.0
T_START = 1325.0


def _comet_profile(dt_h: np.ndarray, d_in_h: float, tau_h: float, extent: float) -> np.ndarray:
    out = np.zeros(dt_h.shape)
    rising = (dt_h >= -d_in_h) & (dt_h < 0.0)
    out[rising] = 1.0 + dt_h[rising] / d_in_h
    tail = (dt_h >= 0.0) & (dt_h <= extent * tau_h)
    out[tail] = np.exp(-dt_h[tail] / tau_h)
    return out


def _records(
    time: np.ndarray,
    flux: np.ndarray,
    *,
    gaps: list[Interval] | None = None,
    dumps: list[Interval] | None = None,
) -> tuple[LightCurveRecord, DetrendRecord]:
    n = time.size
    usable = np.ones(n, dtype=bool)
    lc = LightCurveRecord(
        tic_id=777,
        sector=3,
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
        tic_id=777,
        sector=3,
        method="none",
        trend=np.ones(n),
        flux_flat=flux,
        usable=usable,
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=SIGMA_PPM,
    )
    return lc, det


def _search_cfg(families: list[str]) -> SoloConfig:
    return load_config(
        overrides={
            "search": {
                "families": families,
                "n_durations": 5,
                "duration_min_h": 2.0,
                "duration_max_h": 10.125,
            }
        }
    )


@pytest.fixture
def comet_series(cfg: SoloConfig) -> dict[str, object]:
    del cfg
    rng = np.random.default_rng(1)
    n = round(10.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    t_max = float(time[n // 2])
    d_in_h, tau_h, depth = 1.5, 3.0, 1000e-6
    dip = depth * _comet_profile((time - t_max) * 24.0, d_in_h, tau_h, 5.0)
    flux = 1.0 - dip + rng.normal(0.0, SIGMA_PPM * 1e-6, n)
    lc, det = _records(time, flux)
    return {
        "lc": lc,
        "det": det,
        "t_max": t_max,
        "d_in_h": d_in_h,
        "tau_h": tau_h,
        "depth_ppm": depth * 1e6,
    }


def test_comet_profile_geometry() -> None:
    tpl = Template("comet", 4.5, 1.0 / 3.0, 2.0)
    assert tpl.ingress_h == pytest.approx(1.5)
    assert tpl.tau_h == pytest.approx(3.0)
    assert tpl.ingress_h + tpl.tau_h == pytest.approx(tpl.duration_h)
    hours = np.array([-2.0, -1.5, -0.75, 0.0, 3.0, 6.0, 15.0, 15.5])
    p = tpl.profile(hours / 24.0)
    assert np.allclose(p, [0.0, 0.0, 0.5, 1.0, np.exp(-1.0), np.exp(-2.0), np.exp(-5.0), 0.0])
    lo, hi = tpl.support_d
    assert lo == pytest.approx(-1.5 / 24.0) and hi == pytest.approx(15.0 / 24.0)


def test_comet_profile_truncation_follows_extent() -> None:
    short = Template("comet", 4.5, 1.0 / 3.0, 2.0, 3.0)
    hours = np.array([8.9, 9.0, 9.1])
    assert np.allclose(short.profile(hours / 24.0), [np.exp(-8.9 / 3.0), np.exp(-3.0), 0.0])
    assert short.support_d[1] == pytest.approx(9.0 / 24.0)


def test_comet_profile_matches_independent_formula() -> None:
    tpl = Template("comet", 7.0, 0.25, 3.0)
    d_in_h, tau_h = 1.75, 5.25
    dt_h = np.linspace(-3.0, 40.0, 1717)
    assert np.allclose(tpl.profile(dt_h / 24.0), _comet_profile(dt_h, d_in_h, tau_h, 5.0))


@pytest.mark.parametrize(("duration_h", "tau_frac"), [(0.5, 1.0), (4.5, 2.0), (30.0, 4.0)])
def test_comet_kernel_properties(duration_h: float, tau_frac: float) -> None:
    tpl = comet_template(duration_h, tau_frac, 5.0)
    k = tpl.kernel(CADENCE_D)
    mid = k.size // 2
    assert k.ndim == 1 and k.size % 2 == 1
    assert np.all(k >= 0.0) and k.max() == 1.0 and k[mid] == 1.0
    assert int(np.argmax(k)) == mid
    assert k[0] == 0.0 and k[-1] == 0.0
    assert not np.allclose(k, k[::-1])
    left, right = k[:mid], k[mid + 1 :]
    assert np.count_nonzero(left) < np.count_nonzero(right)
    assert np.all(np.diff(k[mid:]) <= 1e-15)
    lo, hi = tpl.support_d
    expected_half = int(np.ceil(max(-lo, hi) / CADENCE_D - 1e-9)) + 1
    assert k.size == 2 * expected_half + 1
    offsets = (np.arange(k.size) - mid) * CADENCE_D
    interior = (np.abs(offsets - lo) > 1e-9) & (np.abs(offsets - hi) > 1e-9)
    assert np.array_equal((k > 0.0)[interior], ((offsets > lo) & (offsets < hi))[interior])


def test_comet_kernel_correlation_matches_brute_force() -> None:
    rng = np.random.default_rng(4)
    n = 600
    y = rng.normal(0.0, 1.0, n)
    w = rng.uniform(0.5, 2.0, n)
    w[100:140] = 0.0
    y[100:140] = 0.0
    kernel = Template("comet", 1.0, 0.25, 3.0).kernel(CADENCE_D)
    num, den = correlate(w * y, w, kernel)
    h = kernel.size // 2
    num_bf = np.zeros(n)
    den_bf = np.zeros(n)
    for i in range(n):
        for d in range(-h, h + 1):
            j = i + d
            if 0 <= j < n:
                num_bf[i] += w[j] * y[j] * kernel[h + d]
                den_bf[i] += w[j] * kernel[h + d] ** 2
    assert np.allclose(num, num_bf, rtol=1e-8, atol=1e-8 * np.abs(num_bf).max())
    assert np.allclose(den, den_bf, rtol=1e-8, atol=1e-8 * np.abs(den_bf).max())


def test_comet_response_peaks_at_max_depth_time(cfg: SoloConfig) -> None:
    n = 3000
    time = T_START + CADENCE_D * np.arange(n)
    i_inj = 1700
    t_max = float(time[i_inj])
    tpl = comet_template(4.5, 2.0, cfg.search.comet_extent_taus)
    dip = 1e-3 * tpl.profile(time - t_max)
    flux = 1.0 - dip
    grid = to_uniform_grid(time, flux, np.ones(n, dtype=bool), CADENCE_D)
    resp = run_matched_filter(grid, [tpl], cfg)[0]
    assert int(np.argmax(resp.snr_white)) == i_inj
    assert resp.depth[i_inj] == pytest.approx(1e-3, rel=1e-6)


def test_bank_default_config_has_no_comets(cfg: SoloConfig) -> None:
    bank = template_bank(cfg)
    assert len(bank) == 96
    assert {t.family for t in bank} == {"box", "trapezoid"}


def test_bank_with_comet_family(cfg: SoloConfig) -> None:
    del cfg
    comet_cfg = load_config(overrides={"search": {"families": ["box", "trapezoid", "comet"]}})
    s = comet_cfg.search
    bank = template_bank(comet_cfg)
    comets = [t for t in bank if t.family == "comet"]
    assert len(bank) == 96 + s.n_durations * len(s.comet_tau_fracs) == 168
    assert len(comets) == 72 and len(set(bank)) == len(bank)
    assert np.allclose(sorted({t.duration_h for t in comets}), duration_grid_h(comet_cfg))
    assert {t.egress_tau_frac for t in comets} == set(s.comet_tau_fracs)
    for t in comets:
        assert t.ingress_frac == pytest.approx(1.0 / (1.0 + t.egress_tau_frac))
        assert t.ingress_frac <= 0.5
        assert t.ingress_h + t.tau_h == pytest.approx(t.duration_h)
        assert t.extent_taus == s.comet_extent_taus
        assert (1.0 - t.ingress_frac) / t.ingress_frac == pytest.approx(t.egress_tau_frac)
    only = load_config(overrides={"search": {"families": ["comet"]}})
    assert {t.family for t in template_bank(only)} == {"comet"}


def test_bank_rejects_bad_comet_config() -> None:
    too_short = load_config(overrides={"search": {"families": ["comet"], "comet_tau_fracs": [0.5]}})
    with pytest.raises(ValueError, match="comet_tau_fracs"):
        template_bank(too_short)
    empty = load_config(overrides={"search": {"families": ["box", "comet"], "comet_tau_fracs": []}})
    with pytest.raises(ValueError, match="comet_tau_fracs"):
        template_bank(empty)


def test_template_from_event_round_trip(cfg: SoloConfig, comet_series: dict[str, object]) -> None:
    del cfg
    lc, det = comet_series["lc"], comet_series["det"]
    assert isinstance(lc, LightCurveRecord) and isinstance(det, DetrendRecord)
    comet_cfg = _search_cfg(["comet"])
    event = search_lightcurve(lc, det, comet_cfg)[0]
    assert event.template_family == "comet"
    rebuilt = template_from_event(event, comet_cfg)
    assert rebuilt.family == "comet" and rebuilt.duration_h == event.duration_h
    assert rebuilt.ingress_frac == event.ingress_frac
    assert rebuilt.egress_tau_frac == pytest.approx(2.0)
    assert rebuilt.extent_taus == comet_cfg.search.comet_extent_taus
    box = event.model_copy(update={"template_family": "box", "ingress_frac": 0.0})
    assert template_from_event(box, comet_cfg) == Template("box", event.duration_h, 0.0)
    trap = event.model_copy(update={"template_family": "trapezoid", "ingress_frac": 0.25})
    assert template_from_event(trap, comet_cfg) == Template("trapezoid", event.duration_h, 0.25)
    bad = event.model_copy(update={"ingress_frac": 0.0})
    with pytest.raises(ValueError):
        template_from_event(bad, comet_cfg)


def test_comet_dip_recovered_and_beats_symmetric_families(
    cfg: SoloConfig, comet_series: dict[str, object]
) -> None:
    del cfg
    lc, det = comet_series["lc"], comet_series["det"]
    assert isinstance(lc, LightCurveRecord) and isinstance(det, DetrendRecord)
    t_max = float(comet_series["t_max"])  # type: ignore[arg-type]
    d_in_h = float(comet_series["d_in_h"])  # type: ignore[arg-type]
    depth_ppm = float(comet_series["depth_ppm"])  # type: ignore[arg-type]
    all_cfg = _search_cfg(["box", "trapezoid", "comet"])
    grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, CADENCE_D)
    near = np.abs(grid.t - t_max) < 8.0 / 24.0
    best_dlogl: dict[str, float] = {}
    best_template: dict[str, Template] = {}
    best_t0: dict[str, float] = {}
    for resp in run_matched_filter(grid, template_bank(all_cfg), all_cfg):
        peak = int(np.argmax(np.where(near, resp.snr_white, 0.0)))
        dlogl = 0.5 * float(resp.snr_white[peak]) ** 2
        fam = resp.template.family
        if dlogl > best_dlogl.get(fam, 0.0):
            best_dlogl[fam] = dlogl
            best_template[fam] = resp.template
            best_t0[fam] = float(grid.t[peak])
    assert best_dlogl["comet"] > best_dlogl["trapezoid"] + 40.0
    assert best_dlogl["comet"] > best_dlogl["box"] + 40.0
    winner = best_template["comet"]
    assert winner.duration_h == pytest.approx(4.5)
    assert winner.egress_tau_frac == pytest.approx(2.0)
    assert abs(best_t0["comet"] - t_max) <= d_in_h / 24.0

    events = search_lightcurve(lc, det, _search_cfg(["comet"]))
    top = events[0]
    assert top.template_family == "comet" and top.above_threshold
    assert abs(top.t0 - t_max) <= d_in_h / 24.0
    assert (1.0 - top.ingress_frac) / top.ingress_frac == pytest.approx(2.0)
    assert abs(top.depth_ppm / depth_ppm - 1.0) < 0.25
    assert top.dlogl == pytest.approx(0.5 * top.snr_white**2)
    symmetric = search_lightcurve(lc, det, _search_cfg(["box", "trapezoid"]))
    assert symmetric[0].template_family in {"box", "trapezoid"}
    assert top.dlogl > symmetric[0].dlogl


def test_find_peaks_excludes_comet_tail(cfg: SoloConfig) -> None:
    del cfg
    rng = np.random.default_rng(21)
    n = round(8.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    t_max = float(time[n // 3])
    d_in_h, tau_h = 2.0, 8.0
    flux = 1.0 - 5e-3 * _comet_profile((time - t_max) * 24.0, d_in_h, tau_h, 5.0)
    flux += rng.normal(0.0, 50e-6, n)
    cfg_all = _search_cfg(["comet"])
    grid = to_uniform_grid(time, flux, np.ones(n, dtype=bool), CADENCE_D)
    peaks = find_peaks(run_matched_filter(grid, template_bank(cfg_all), cfg_all), grid, cfg_all)
    first = peaks[0]
    assert first.template.family == "comet" and abs(first.t0 - t_max) <= 2.0 / 24.0
    tail_end = first.t0 + first.template.support_d[1]
    left_edge = first.t0 - cfg_all.search.peak_exclusion_durations * first.template.duration_d
    for other in peaks[1:]:
        assert other.t0 > tail_end or other.t0 < left_edge


def _peaks_for(
    time: np.ndarray, flux: np.ndarray, families: list[str]
) -> tuple[list[Peak], GridData]:
    cfg_all = _search_cfg(families)
    grid = to_uniform_grid(time, flux, np.ones(time.size, dtype=bool), CADENCE_D)
    responses = run_matched_filter(grid, template_bank(cfg_all), cfg_all)
    return find_peaks(responses, grid, cfg_all), grid


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_find_peaks_strong_box_dip_leaves_no_comet_ghost(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = round(10.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    t_mid = float(time[n // 2])
    flux = 1.0 - 5000e-6 * (np.abs(time - t_mid) < 3.0 / 24.0) + rng.normal(0.0, 200e-6, n)
    peaks, _ = _peaks_for(time, flux, ["box", "trapezoid", "comet"])
    assert peaks[0].template.family in {"box", "trapezoid"}
    assert abs(peaks[0].t0 - t_mid) <= 2.0 / 24.0
    assert [p for p in peaks[1:] if p.above_threshold] == []
    symmetric, _ = _peaks_for(time, flux, ["box", "trapezoid"])
    assert [p for p in symmetric[1:] if p.above_threshold] == []


@pytest.mark.parametrize("seed", [1, 4])
def test_find_peaks_keeps_a_real_dip_left_of_a_strong_one(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = round(12.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    t_strong = float(time[int(0.7 * n)])
    t_weak = t_strong - 45.0 / 24.0
    flux = 1.0 - 5000e-6 * (np.abs(time - t_strong) < 3.0 / 24.0)
    flux -= 700e-6 * (np.abs(time - t_weak) < 2.5 / 24.0)
    flux += rng.normal(0.0, 200e-6, n)
    peaks, _ = _peaks_for(time, flux, ["box", "trapezoid", "comet"])
    above = [p for p in peaks if p.above_threshold]
    assert len(above) == 2
    assert abs(above[0].t0 - t_strong) <= 2.0 / 24.0
    assert abs(above[1].t0 - t_weak) <= 4.0 / 24.0
    assert above[1].template.family in {"box", "trapezoid"}


@pytest.mark.parametrize(("seed", "d_in_h", "tau_h"), [(21, 2.0, 8.0), (5, 1.0, 2.0)])
def test_find_peaks_comet_peak_leaves_no_comet_ghost_on_its_left(
    seed: int, d_in_h: float, tau_h: float
) -> None:
    rng = np.random.default_rng(seed)
    n = round(8.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    t_max = float(time[n // 3])
    flux = 1.0 - 5e-3 * _comet_profile((time - t_max) * 24.0, d_in_h, tau_h, 5.0)
    flux += rng.normal(0.0, 50e-6, n)
    peaks, _ = _peaks_for(time, flux, ["comet"])
    first = peaks[0]
    assert first.template.family == "comet" and abs(first.t0 - t_max) <= 2.0 / 24.0
    assert [p for p in peaks[1:] if p.above_threshold and p.t0 < first.t0] == []


def _legacy_find_peaks(
    responses: list[TemplateResponse], grid: GridData, cfg: SoloConfig
) -> list[Peak]:
    s = cfg.search
    n = grid.n
    stat = np.stack([r.snr_emp for r in responses])
    valid = np.stack([r.coverage >= s.min_coverage for r in responses])
    stat = np.where(valid & (stat > 0.0), stat, 0.0)
    peaks: list[Peak] = []
    for _ in range(s.max_events_per_star):
        row, idx = divmod(int(np.argmax(stat)), n)
        best = float(stat[row, idx])
        if not best > 0.0:
            break
        resp = responses[row]
        tpl = resp.template
        den = float(resp.den[idx])
        cov = float(resp.coverage[idx])
        threshold = s.snr_threshold + (s.partial_penalty if cov < s.partial_coverage else 0.0)
        t0 = float(grid.t[idx])
        peaks.append(
            Peak(
                t0=t0,
                template=tpl,
                depth=float(resp.depth[idx]),
                depth_err=float(den**-0.5) if den > 0.0 else float("inf"),
                snr_white=float(resp.snr_white[idx]),
                snr_emp=best,
                coverage=cov,
                index=idx,
                above_threshold=best >= threshold,
            )
        )
        before_d = after_d = s.peak_exclusion_durations * tpl.duration_d
        if tpl.family == "comet":
            after_d = max(after_d, tpl.support_d[1])
        offset = grid.t - t0
        for other_row, other in enumerate(responses):
            pad_d = 0.5 * other.template.duration_d
            stat[other_row, (offset > -(before_d + pad_d)) & (offset < after_d + pad_d)] = 0.0
    return peaks


@pytest.mark.parametrize("seed", [31, 32])
def test_find_peaks_symmetric_bank_is_unchanged_by_comet_support_rule(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = round(14.0 / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + rng.normal(0.0, 200e-6, n)
    for frac, dur_h, depth in ((0.2, 5.0, 4000e-6), (0.45, 3.0, 900e-6), (0.7, 8.0, 500e-6)):
        flux -= depth * (np.abs(time - float(time[int(frac * n)])) < 0.5 * dur_h / 24.0)
    cfg_sym = _search_cfg(["box", "trapezoid"])
    grid = to_uniform_grid(time, flux, np.ones(n, dtype=bool), CADENCE_D)
    responses = run_matched_filter(grid, template_bank(cfg_sym), cfg_sym)
    new = find_peaks(responses, grid, cfg_sym)
    assert len(new) == cfg_sym.search.max_events_per_star
    assert new == _legacy_find_peaks(responses, grid, cfg_sym)


def test_peaks_to_events_uses_template_support_for_comets(cfg: SoloConfig) -> None:
    n = 4000
    time = T_START + CADENCE_D * np.arange(n)
    t0 = float(time[1000])
    tpl = Template("comet", 4.5, 1.0 / 3.0, 2.0, 5.0)

    def peak() -> Peak:
        return Peak(
            t0=t0,
            template=tpl,
            depth=1e-3,
            depth_err=1e-4,
            snr_white=10.0,
            snr_emp=9.0,
            coverage=1.0,
            index=1000,
            above_threshold=True,
        )

    def run(gap_start_h: float, gap_end_h: float, *, dump: bool = False) -> EventRecord:
        iv = Interval(start=t0 + gap_start_h / 24.0, end=t0 + gap_end_h / 24.0, kind="gap")
        dv = Interval(start=t0 + gap_start_h / 24.0, end=t0 + gap_end_h / 24.0, kind="dump")
        lc, det = _records(time, np.ones(n), gaps=[] if dump else [iv], dumps=[dv] if dump else [])
        return peaks_to_events([peak()], lc, det, cfg)[0]

    far_tail = run(20.0, 22.0)
    assert far_tail.nearest_gap_h == pytest.approx(5.0)
    assert not far_tail.gap_adjacent
    in_tail = run(16.0, 18.0)
    assert in_tail.nearest_gap_h == pytest.approx(1.0)
    assert in_tail.gap_adjacent
    assert in_tail.template_family == "comet" and in_tail.ingress_frac == pytest.approx(1.0 / 3.0)
    assert in_tail.duration_h == 4.5
    before = run(-6.0, -3.0)
    assert before.nearest_gap_h == pytest.approx(1.5)
    assert before.gap_adjacent
    on_tail_dump = run(10.0, 12.0, dump=True)
    assert on_tail_dump.nearest_dump_h == 0.0 and on_tail_dump.nearest_gap_h is None
    symmetric = Peak(**{**peak().__dict__, "template": Template("trapezoid", 4.5, 0.25)})
    lc, det = _records(
        time,
        np.ones(n),
        gaps=[Interval(start=t0 + 16.0 / 24.0, end=t0 + 18.0 / 24.0, kind="gap")],
    )
    sym_event = peaks_to_events([symmetric], lc, det, cfg)[0]
    assert sym_event.nearest_gap_h == pytest.approx(16.0 - 2.25)
    assert not sym_event.gap_adjacent


@pytest.mark.parametrize(
    ("family", "duration_h", "ingress", "size", "total", "total_sq"),
    [
        ("box", 0.5, 0.0, 19, 15.0, 15.0),
        ("box", 6.0, 0.0, 183, 181.0, 181.0),
        ("trapezoid", 3.0, 0.1, 93, 81.0, 78.03703703703704),
        ("trapezoid", 8.0, 0.25, 243, 180.0, 160.00555555555556),
        ("trapezoid", 12.0, 0.5, 363, 180.0, 120.00185185185185),
        ("trapezoid", 30.0, 0.25, 903, 675.0, 600.0014814814815),
    ],
)
def test_symmetric_kernels_unchanged(
    family: str, duration_h: float, ingress: float, size: int, total: float, total_sq: float
) -> None:
    tpl = Template(family, duration_h, ingress)
    k = tpl.kernel(CADENCE_D)
    assert k.size == size
    assert float(k.sum()) == pytest.approx(total, rel=1e-12)
    assert float((k * k).sum()) == pytest.approx(total_sq, rel=1e-12)
    assert np.allclose(k, k[::-1])
    lo, hi = tpl.support_d
    assert lo == -hi == -0.5 * duration_h / 24.0
    half = 0.5 * duration_h / 24.0
    mid = k.size // 2
    offsets = (np.arange(k.size) - mid) * CADENCE_D
    if ingress == 0.0:
        expected = (np.abs(offsets) <= half + 1e-12).astype(float)
    else:
        expected = np.clip((half - np.abs(offsets)) / (ingress * duration_h / 24.0), 0.0, 1.0)
        expected[np.abs(offsets) > half + 1e-12] = 0.0
    assert np.allclose(k, expected, atol=1e-12)
