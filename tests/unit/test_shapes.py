from __future__ import annotations

import json
import logging
import math
import os
import time as _time
from collections.abc import Iterator

import numpy as np
import pytest
import structlog
from solo.config import SoloConfig
from solo.logging import configure_logging
from solo.models import DetrendRecord, EventRecord, LightCurveRecord
from solo.stages.s3_search import shapes
from solo.stages.s3_search.shapes import attach_level1, fit_shapes

CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
SIGMA = 200e-6
T_START = 1325.0
COST_BUDGET_S = 0.06
MODELS = ("trap", "v", "gauss", "flat", "step", "ramp")

EXPECTED_KEYS = {
    "n_points",
    "sigma_ppm",
    "trap_t0",
    "trap_depth_ppm",
    "trap_duration_h",
    "trap_ingress_frac",
    "v_depth_ppm",
    "gauss_depth_ppm",
    "gauss_sigma_h",
    "step_amp_ppm",
    "ramp_slope_ppm_per_d",
    "dbic_v_trap",
    "dbic_gauss_trap",
    "dbic_flat_trap",
    "dbic_step_trap",
    "dbic_ramp_trap",
    "dbic_u_v",
    "u_t0",
    "u_depth_ppm",
    "u_duration_h",
    "u_ingress_frac",
    "sigma_levels_ppm",
    "sigma_white_ppm",
    "n_edges",
    *(f"{kind}_{m}" for kind in ("chi2", "bic", "k") for m in (*MODELS, "u")),
}


def _time_axis(n_days: float = 10.0) -> np.ndarray:
    n = round(n_days / CADENCE_D)
    return T_START + CADENCE_D * np.arange(n)


def _trapezoid(
    time: np.ndarray, t0: float, duration_h: float, frac: float, depth: float
) -> np.ndarray:
    half = 0.5 * duration_h / 24.0
    ramp = frac * duration_h / 24.0
    return depth * np.clip((half - np.abs(time - t0)) / ramp, 0.0, 1.0)


def _event(
    t0: float,
    duration_h: float,
    *,
    family: str = "trapezoid",
    ingress: float = 0.25,
    band: tuple[float, float] | None = None,
) -> EventRecord:
    return EventRecord(
        event_id="42-S001-01",
        tic_id=42,
        sector=1,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=500.0,
        depth_err_ppm=50.0,
        snr_white=10.0,
        snr_emp=10.0,
        dlogl=50.0,
        template_family=family,  # type: ignore[arg-type]
        ingress_frac=ingress,
        coverage_frac=1.0,
        rank_in_star=1,
        scale_band_h=band,
    )


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, SIGMA, n)


def _best(result: dict[str, float]) -> str:
    return min(MODELS, key=lambda m: result[f"bic_{m}"])


def _json_events(err: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in err.strip().splitlines() if line]


@pytest.fixture
def _reset_logging_state() -> Iterator[None]:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == "solo":
            root.removeHandler(handler)
            handler.close()
    structlog.reset_defaults()


@pytest.fixture
def axis() -> np.ndarray:
    return _time_axis()


def test_trapezoid_dip_prefers_trapezoid(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.1, 900e-6) + _noise(axis.size, 1)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0 + 0.001, 4.6, ingress=0.1), cfg)
    assert "failed" not in r
    assert _best(r) == "trap"
    assert r["dbic_v_trap"] > 20.0 and r["dbic_gauss_trap"] > 20.0
    assert r["dbic_flat_trap"] > 200.0 and r["dbic_step_trap"] > 100.0
    assert r["dbic_ramp_trap"] > 200.0
    assert abs(r["trap_t0"] - t0) < 10.0 / 1440.0
    assert abs(r["trap_depth_ppm"] / 900.0 - 1.0) < 0.1
    assert abs(r["trap_duration_h"] / 5.0 - 1.0) < 0.1
    assert r["trap_ingress_frac"] < 0.25
    assert r["k_trap"] == 5.0 and r["k_v"] == 4.0 and r["k_gauss"] == 4.0
    assert r["k_flat"] == 1.0 and r["k_ramp"] == 2.0 and r["k_step"] == 3.0
    assert r["sigma_ppm"] == pytest.approx(SIGMA * 1e6, rel=0.1)


def test_v_shaped_dip_prefers_v_over_trapezoid(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[5200])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.5, 900e-6) + _noise(axis.size, 2)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 5.0, ingress=0.5), cfg)
    assert "failed" not in r
    assert r["dbic_v_trap"] <= 0.5
    assert r["bic_v"] == pytest.approx(r["bic_trap"] + r["dbic_v_trap"])
    assert abs(r["v_depth_ppm"] / 900.0 - 1.0) < 0.12
    assert r["dbic_flat_trap"] > 100.0 and r["dbic_step_trap"] > 50.0
    assert r["dbic_ramp_trap"] > 100.0
    assert r["trap_ingress_frac"] > 0.3


def test_trapezoid_never_worse_than_v_in_chi2(cfg: SoloConfig, axis: np.ndarray) -> None:
    usable = np.ones(axis.size, dtype=bool)
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        t0 = float(axis[int(rng.integers(2500, axis.size - 2500))])
        frac = float(rng.choice([0.05, 0.25, 0.5]))
        flux = 1.0 - _trapezoid(axis, t0, 3.0, frac, 700e-6) + _noise(axis.size, 200 + seed)
        r = fit_shapes(axis, flux, usable, _event(t0, 3.0, ingress=0.25), cfg)
        assert r["chi2_trap"] <= r["chi2_v"] + 1e-9
        assert r["chi2_flat"] >= r["chi2_trap"] - 1e-9


def test_pure_step_prefers_step_model(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[6000])
    flux = 1.0 - 700e-6 * (axis >= t0) + _noise(axis.size, 3)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 5.0, family="box", ingress=0.0), cfg)
    assert "failed" not in r
    assert _best(r) == "step"
    assert r["dbic_step_trap"] < -10.0
    assert abs(r["step_amp_ppm"] / 700.0 - 1.0) < 0.2
    assert r["dbic_flat_trap"] > 0.0 and r["dbic_ramp_trap"] > r["dbic_step_trap"]


def test_flat_window_prefers_flat(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[4100])
    flux = 1.0 + _noise(axis.size, 4)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 4.0), cfg)
    assert "failed" not in r
    assert _best(r) == "flat"
    assert r["dbic_flat_trap"] < 0.0
    assert r["sigma_ppm"] == pytest.approx(SIGMA * 1e6, rel=0.08)
    assert r["chi2_flat"] / r["n_points"] == pytest.approx(1.0, abs=0.12)


def test_linear_ramp_prefers_ramp(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[6500])
    slope_per_d = 800e-6 / 0.25
    flux = 1.0 - slope_per_d * (axis - t0) + _noise(axis.size, 5)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 5.0), cfg)
    assert _best(r) == "ramp"
    assert r["dbic_ramp_trap"] < -10.0
    assert r["ramp_slope_ppm_per_d"] == pytest.approx(slope_per_d * 1e6, rel=0.1)


def test_ramp_ending_at_gap_edge(cfg: SoloConfig, axis: np.ndarray) -> None:
    t_gap = float(axis[6000])
    flux = 1.0 - 2.0e-3 * np.clip((axis - (t_gap - 0.3)) / 0.3, 0.0, 1.0) + _noise(axis.size, 6)
    usable = axis < t_gap
    r = fit_shapes(axis, flux, usable, _event(t_gap - 0.1, 6.0), cfg)
    assert "failed" not in r
    assert r["bic_ramp"] < r["bic_flat"]
    assert r["ramp_slope_ppm_per_d"] > 0.0
    assert r["dbic_ramp_trap"] < r["dbic_flat_trap"]


def test_gaussian_dip_parameters(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3700])
    sigma_h = 2.0
    dip = 1000e-6 * np.exp(-0.5 * ((axis - t0) / (sigma_h / 24.0)) ** 2)
    flux = 1.0 - dip + _noise(axis.size, 7)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 4.7, ingress=0.5), cfg)
    assert abs(r["gauss_depth_ppm"] / 1000.0 - 1.0) < 0.1
    assert abs(r["gauss_sigma_h"] / sigma_h - 1.0) < 0.12
    assert r["dbic_flat_trap"] > 100.0


def test_result_keys_and_values_are_finite_floats(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 8)
    usable = np.ones(axis.size, dtype=bool)
    r = fit_shapes(axis, flux, usable, _event(t0, 5.0), cfg)
    assert set(r) >= EXPECTED_KEYS
    assert all(type(v) is float for v in r.values())
    assert all(math.isfinite(v) for v in r.values())
    ln_n = math.log(r["n_points"])
    for m in MODELS:
        assert r[f"bic_{m}"] == pytest.approx(r[f"chi2_{m}"] + r[f"k_{m}"] * ln_n)
    for m in ("v", "gauss", "flat", "step", "ramp"):
        assert r[f"dbic_{m}_trap"] == pytest.approx(r[f"bic_{m}"] - r["bic_trap"])
    window = np.abs(axis - t0) <= cfg.shapes.window_durations * 5.0 / 24.0
    assert r["n_points"] == float(window.sum())


def test_deterministic(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 9)
    usable = np.ones(axis.size, dtype=bool)
    ev = _event(t0, 5.0)
    assert fit_shapes(axis, flux, usable, ev, cfg) == fit_shapes(axis, flux, usable, ev, cfg)


def test_nan_and_unusable_cadences_are_excluded(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 10)
    usable = np.ones(axis.size, dtype=bool)
    base = fit_shapes(axis, flux, usable, _event(t0, 5.0), cfg)
    flux_nan = flux.copy()
    flux_nan[3590:3595] = np.nan
    usable_cut = usable.copy()
    usable_cut[3700:3720] = False
    r = fit_shapes(axis, flux_nan, usable_cut, _event(t0, 5.0), cfg)
    assert r["n_points"] == base["n_points"] - 25.0
    assert "failed" not in r and math.isfinite(r["bic_trap"])


def test_window_scales_with_config(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 + _noise(axis.size, 11)
    usable = np.ones(axis.size, dtype=bool)
    narrow = cfg.model_copy(
        update={"shapes": cfg.shapes.model_copy(update={"window_durations": 2.0})}
    )
    r_default = fit_shapes(axis, flux, usable, _event(t0, 4.0), cfg)
    r_narrow = fit_shapes(axis, flux, usable, _event(t0, 4.0), narrow)
    ratio = r_narrow["n_points"] / r_default["n_points"]
    assert ratio == pytest.approx(2.0 / 3.0, abs=0.01)


def test_comet_event_window_uses_template_support(cfg: SoloConfig, axis: np.ndarray) -> None:
    t_max = float(axis[3600])
    d_in, tau = 1.5 / 24.0, 3.0 / 24.0
    dt = axis - t_max
    profile = np.where(
        (dt < 0.0) & (dt >= -d_in), 1.0 + dt / d_in, np.exp(-np.maximum(dt, 0.0) / tau)
    )
    profile = np.where(dt < -d_in, 0.0, profile)
    flux = 1.0 - 800e-6 * profile + _noise(axis.size, 12)
    usable = np.ones(axis.size, dtype=bool)
    ev = _event(t_max, 4.5, family="comet", ingress=1.0 / 3.0)
    r = fit_shapes(axis, flux, usable, ev, cfg)
    pad_h = (cfg.shapes.window_durations - 0.5) * 4.5
    lo_h, hi_h = -1.5 - pad_h, 15.0 + pad_h
    expected = int(np.sum((dt * 24.0 >= lo_h) & (dt * 24.0 <= hi_h)))
    assert "failed" not in r
    assert r["n_points"] == pytest.approx(expected, abs=1.0)
    symmetric = fit_shapes(axis, flux, usable, _event(t_max, 4.5), cfg)
    assert r["n_points"] > symmetric["n_points"]
    assert r["dbic_flat_trap"] > 100.0
    assert abs(r["trap_t0"] - t_max) < 3.0 / 24.0


def test_too_few_points_returns_failure(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 + _noise(axis.size, 13)
    usable = np.zeros(axis.size, dtype=bool)
    keep = np.flatnonzero(np.abs(axis - t0) < 0.02)[: cfg.shapes.min_points - 1]
    usable[keep] = True
    r = fit_shapes(axis, flux, usable, _event(t0, 4.0), cfg)
    assert r == {"n_points": float(cfg.shapes.min_points - 1), "failed": 1.0}
    outside = fit_shapes(
        axis, flux, np.ones(axis.size, dtype=bool), _event(axis[-1] + 30.0, 4.0), cfg
    )
    assert outside == {"n_points": 0.0, "failed": 1.0}


def test_constant_flux_returns_failure(cfg: SoloConfig, axis: np.ndarray) -> None:
    r = fit_shapes(
        axis, np.ones(axis.size), np.ones(axis.size, dtype=bool), _event(axis[5000], 4.0), cfg
    )
    assert r["failed"] == 1.0 and r["n_points"] > 0


def test_shape_mismatch_raises(cfg: SoloConfig, axis: np.ndarray) -> None:
    with pytest.raises(ValueError):
        fit_shapes(
            axis, np.ones(axis.size - 1), np.ones(axis.size, dtype=bool), _event(1330.0, 4.0), cfg
        )


def test_cost_per_event_is_small(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 14)
    usable = np.ones(axis.size, dtype=bool)
    ev = _event(t0, 5.0)
    fit_shapes(axis, flux, usable, ev, cfg)
    elapsed = []
    for _ in range(5):
        start = _time.perf_counter()
        fit_shapes(axis, flux, usable, ev, cfg)
        elapsed.append(_time.perf_counter() - start)
    budget_s = COST_BUDGET_S * float(os.environ.get("SOLO_TIMING_SLACK", "1.5"))
    assert float(np.median(elapsed)) < budget_s, f"median {np.median(elapsed) * 1e3:.1f} ms"


def _records(
    time: np.ndarray, flux: np.ndarray, bands: list[tuple[float, float] | None]
) -> tuple[LightCurveRecord, list[DetrendRecord]]:
    n = time.size
    usable = np.ones(n, dtype=bool)
    lc = LightCurveRecord(
        tic_id=42,
        sector=1,
        author="synthetic",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, SIGMA),
        quality=np.zeros(n, dtype=np.int32),
        usable=usable,
    )
    dets = []
    for k, band in enumerate(bands):
        series = flux if k == len(bands) - 1 else 1.0 + _noise(n, 50 + k)
        dets.append(
            DetrendRecord(
                tic_id=42,
                sector=1,
                method="none",
                scale_band_h=band,
                trend=np.ones(n),
                flux_flat=series,
                usable=usable,
                transit_mask=np.zeros(n, dtype=bool),
                point_scatter_ppm=SIGMA * 1e6,
            )
        )
    return lc, dets


def test_attach_level1_selects_detrend_by_band(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 15)
    bands: list[tuple[float, float] | None] = [(0.5, 4.0), (4.0, 12.0)]
    lc, dets = _records(axis, flux, bands)
    matched = _event(t0, 5.0, band=(4.0, 12.0))
    other = _event(t0, 5.0, band=(0.5, 4.0))
    unknown = _event(t0, 5.0, band=(12.0, 30.0))
    out = attach_level1([matched, other, unknown], lc, dets, cfg)
    assert [e.event_id for e in out] == [matched.event_id] * 3
    assert all(e is not src for e, src in zip(out, [matched, other, unknown], strict=True))
    assert matched.level1_shape == {} and other.level1_shape == {}
    assert out[0].level1_shape["dbic_flat_trap"] > 100.0
    assert out[1].level1_shape["dbic_flat_trap"] < 0.0
    assert out[2].level1_shape == out[0].level1_shape
    for src, e in zip([matched, other, unknown], out, strict=True):
        assert e.model_dump(exclude={"level1_shape"}) == src.model_dump(exclude={"level1_shape"})
    assert attach_level1([], lc, dets, cfg) == []
    with pytest.raises(ValueError):
        attach_level1([matched], lc, [], cfg)


def test_attach_level1_single_detrend_without_band(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 16)
    lc, dets = _records(axis, flux, [None])
    out = attach_level1([_event(t0, 5.0)], lc, dets, cfg)
    assert out[0].level1_shape["n_points"] > 0
    assert out[0].level1_shape == fit_shapes(axis, flux, dets[0].usable, _event(t0, 5.0), cfg)


def _scene_12d() -> tuple[np.ndarray, float]:
    time = _time_axis(12.0)
    return time, float(time[time.size // 2])


def _gap_event(t0: float, duration_h: float) -> EventRecord:
    return _event(t0, duration_h, ingress=0.25)


def test_flat_bottom_model_is_bounded_and_nested_in_the_trapezoid(
    cfg: SoloConfig, axis: np.ndarray
) -> None:
    t0 = float(axis[3600])
    usable = np.ones(axis.size, dtype=bool)
    for seed, frac in ((70, 0.1), (71, 0.5)):
        flux = 1.0 - _trapezoid(axis, t0, 5.0, frac, 4000e-6) + _noise(axis.size, seed)
        r = fit_shapes(axis, flux, usable, _event(t0, 5.0, ingress=frac), cfg)
        assert r["k_u"] == 5.0
        assert r["bic_u"] == pytest.approx(r["chi2_u"] + 5.0 * math.log(r["n_points"]))
        assert r["dbic_u_v"] == pytest.approx(r["bic_u"] - r["bic_v"])
        assert 0.02 - 1e-9 <= r["u_ingress_frac"] <= 0.35 + 1e-9
        assert r["chi2_trap"] <= r["chi2_u"] + 1e-9
        assert r["chi2_trap"] <= r["chi2_v"] + 1e-9
        assert r["u_depth_ppm"] > 0.0 and r["u_duration_h"] > 0.0
    flat = fit_shapes(
        axis,
        1.0 - _trapezoid(axis, t0, 5.0, 0.1, 4000e-6) + _noise(axis.size, 70),
        usable,
        _event(t0, 5.0, ingress=0.1),
        cfg,
    )
    assert flat["u_ingress_frac"] == pytest.approx(flat["trap_ingress_frac"])
    assert flat["chi2_u"] == pytest.approx(flat["chi2_trap"])


def test_high_snr_v_dip_is_preferred_over_every_flat_bottomed_shape(
    cfg: SoloConfig, axis: np.ndarray
) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 6.0, 0.5, 0.01) + _noise(axis.size, 72)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 6.0, ingress=0.5), cfg)
    assert r["dbic_u_v"] > 100.0
    assert r["dbic_u_v"] > cfg.vetting.shape.delta_bic_fail
    assert r["u_ingress_frac"] > 0.2
    assert r["dbic_v_trap"] >= -math.log(r["n_points"]) - 1e-9


def test_high_snr_flat_bottomed_dip_is_preferred_over_v(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 6.0, 0.08, 0.01) + _noise(axis.size, 73)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 6.0, ingress=0.1), cfg)
    assert r["dbic_u_v"] < -100.0
    assert r["u_ingress_frac"] == pytest.approx(0.08, abs=0.03)


@pytest.mark.parametrize("seed", [74, 75, 76, 77])
def test_low_snr_v_dip_leaves_the_shape_undecided(
    cfg: SoloConfig, axis: np.ndarray, seed: int
) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 3.0, 0.5, 150e-6) + _noise(axis.size, seed)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 3.0, ingress=0.5), cfg)
    assert abs(r["dbic_u_v"]) < cfg.vetting.shape.delta_bic_fail


def test_brightening_never_gives_a_negative_depth(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 + _trapezoid(axis, t0, 5.0, 0.25, 800e-6) + _noise(axis.size, 78)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 5.0), cfg)
    assert "failed" not in r
    for key in ("trap_depth_ppm", "v_depth_ppm", "u_depth_ppm", "gauss_depth_ppm"):
        assert r[key] == 0.0
    assert r["chi2_trap"] == pytest.approx(r["chi2_flat"])
    assert r["dbic_flat_trap"] < 0.0


def test_dip_far_from_the_reported_epoch_needs_the_multistart(
    cfg: SoloConfig, axis: np.ndarray
) -> None:
    t0 = float(axis[4000])
    t_dip = t0 + 1.83 / 24.0
    rng = np.random.default_rng(116)
    flux = 1.0 - _trapezoid(axis, t_dip, 2.0, 0.02, 800e-6) + rng.normal(0.0, SIGMA, axis.size)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 2.0, ingress=0.5), cfg)
    assert abs(r["trap_t0"] - t_dip) < 0.25 / 24.0
    assert r["trap_ingress_frac"] < 0.1
    assert abs(r["trap_depth_ppm"] / 800.0 - 1.0) < 0.15
    assert abs(r["trap_duration_h"] / 2.0 - 1.0) < 0.1


def test_comet_zone_offset_is_the_profile_centroid(cfg: SoloConfig) -> None:
    comet = _event(1330.0, 10.0, family="comet", ingress=0.2)
    zone = shapes._zone(comet, cfg)
    d_in, tau = 2.0 / 24.0, 8.0 / 24.0
    grid = np.linspace(-d_in, 5.0 * tau, 200001)
    profile = np.where(grid < 0.0, 1.0 + grid / d_in, np.exp(-np.maximum(grid, 0.0) / tau))
    expected = float((grid * profile).sum() / profile.sum()) / (10.0 / 24.0)
    assert zone.offset0 == pytest.approx(expected, rel=0.02)
    assert zone.offset0 > 0.5
    assert shapes._zone(_event(1330.0, 10.0), cfg).offset0 == 0.0


def test_step_search_ignores_an_outlier_at_the_window_edge(
    cfg: SoloConfig, axis: np.ndarray
) -> None:
    t0 = float(axis[3600])
    flux = 1.0 + _noise(axis.size, 79)
    usable = np.ones(axis.size, dtype=bool)
    ev = _event(t0, 4.0)
    last = int(np.searchsorted(axis, t0 + 3.0 * 4.0 / 24.0, side="right")) - 1
    flux[last] -= 5e-3
    r = fit_shapes(axis, flux, usable, ev, cfg)
    n = int(r["n_points"])
    guard = max(5, n // 10)
    window_end = float(axis[last])
    assert (window_end - r["step_t0"]) / CADENCE_D >= guard - 1.0


def test_cost_with_a_gap_edge_in_the_window_stays_bounded(cfg: SoloConfig) -> None:
    time, t_gap = _scene_12d()
    rng = np.random.default_rng(80)
    flux = 1.0 - 1500e-6 * np.clip((time - (t_gap - 0.2)) / 0.2, 0.0, 1.0)
    flux += rng.normal(0.0, SIGMA, time.size)
    usable = time < t_gap
    ev = _gap_event(t_gap - 0.1, 6.0)
    fit_shapes(time, flux, usable, ev, cfg)
    elapsed = []
    for _ in range(5):
        start = _time.perf_counter()
        fit_shapes(time, flux, usable, ev, cfg)
        elapsed.append(_time.perf_counter() - start)
    budget_s = 2.0 * COST_BUDGET_S * float(os.environ.get("SOLO_TIMING_SLACK", "1.5"))
    assert float(np.median(elapsed)) < budget_s, f"median {np.median(elapsed) * 1e3:.1f} ms"


def test_hinge_ramp_at_a_gap_edge_is_explained_by_the_edge_ramp(cfg: SoloConfig) -> None:
    time, t_gap = _scene_12d()
    rng = np.random.default_rng(3)
    hinge = 2e-3 * np.clip((time - (t_gap - 0.3)) / 0.3, 0.0, 1.0)
    flux = 1.0 - hinge + rng.normal(0.0, SIGMA, time.size)
    usable = time < t_gap
    r = fit_shapes(time, flux, usable, _gap_event(t_gap - 0.1, 3.0), cfg)
    assert "failed" not in r
    assert r["n_edges"] >= 1.0
    assert r["dbic_ramp_trap"] > 0.0
    assert r["dbic_edge_ramp_trap"] < -20.0
    assert r["k_edge_ramp"] == 4.0
    assert r["bic_edge_ramp"] == pytest.approx(r["chi2_edge_ramp"] + 4.0 * math.log(r["n_points"]))
    assert r["edge_ramp_side"] == -1.0
    assert r["edge_ramp_exponential"] == 0.0
    assert r["edge_ramp_t_edge"] == pytest.approx(float(time[usable][-1]))
    assert r["edge_ramp_amp_ppm"] == pytest.approx(2000.0, rel=0.25)
    assert r["edge_ramp_length_h"] == pytest.approx(0.3 * 24.0, rel=0.35)


def test_exponential_settle_after_a_gap_is_explained_by_the_edge_ramp(cfg: SoloConfig) -> None:
    time, t_gap = _scene_12d()
    rng = np.random.default_rng(4)
    settle = 2e-3 * np.exp(-(time - t_gap) / 0.15)
    flux = 1.0 - settle + rng.normal(0.0, SIGMA, time.size)
    usable = time >= t_gap
    r = fit_shapes(time, flux, usable, _gap_event(t_gap + 0.1, 3.0), cfg)
    assert "failed" not in r
    assert r["dbic_ramp_trap"] > 0.0
    assert r["dbic_edge_ramp_trap"] < -20.0
    assert r["edge_ramp_side"] == 1.0
    assert r["edge_ramp_exponential"] == 1.0
    assert r["edge_ramp_length_h"] == pytest.approx(0.15 * 24.0, rel=0.35)
    assert r["edge_ramp_amp_ppm"] == pytest.approx(2000.0, rel=0.25)


@pytest.mark.parametrize("coverage", [0.8, 1.0])
@pytest.mark.parametrize("side", ["pre", "post"])
def test_transit_next_to_a_gap_is_not_explained_by_the_edge_ramp(
    cfg: SoloConfig, side: str, coverage: float
) -> None:
    time, t_gap = _scene_12d()
    duration_h = 4.0
    shift = (coverage - 0.5) * duration_h / 24.0
    t_mid = t_gap - shift if side == "pre" else t_gap + shift
    rng = np.random.default_rng(81)
    flux = (
        1.0 - _trapezoid(time, t_mid, duration_h, 0.1, 1000e-6) + rng.normal(0.0, SIGMA, time.size)
    )
    usable = time < t_gap if side == "pre" else time >= t_gap
    r = fit_shapes(time, flux, usable, _event(t_mid, duration_h, ingress=0.1), cfg)
    assert "failed" not in r
    assert r["n_edges"] >= 1.0
    assert r["dbic_edge_ramp_trap"] > 20.0
    assert r["dbic_ramp_trap"] > 0.0


def test_window_without_a_data_edge_has_no_edge_ramp(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 82)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 5.0), cfg)
    assert r["n_edges"] == 0.0
    assert not any(key.startswith("edge_ramp") or "edge_ramp" in key for key in r)


def test_dump_sized_gap_gives_two_edges_and_a_single_dropout_none(cfg: SoloConfig) -> None:
    time, t_mid = _scene_12d()
    rng = np.random.default_rng(83)
    flux = 1.0 + rng.normal(0.0, SIGMA, time.size)
    i_mid = int(np.searchsorted(time, t_mid))
    ev = _gap_event(t_mid, 4.0)
    usable = np.ones(time.size, dtype=bool)
    usable[i_mid + 40] = False
    assert fit_shapes(time, flux, usable, ev, cfg)["n_edges"] == 0.0
    usable[i_mid + 40 : i_mid + 46] = False
    r = fit_shapes(time, flux, usable, ev, cfg)
    assert r["n_edges"] == 2.0
    assert r["edge_ramp_side"] in (-1.0, 1.0)
    assert r["edge_ramp_t_edge"] in (float(time[i_mid + 39]), float(time[i_mid + 46]))


def test_start_of_the_light_curve_counts_as_an_edge(cfg: SoloConfig) -> None:
    time = _time_axis(8.0)
    rng = np.random.default_rng(84)
    settle = 3e-3 * np.exp(-(time - time[0]) / 0.1)
    flux = 1.0 - settle + rng.normal(0.0, SIGMA, time.size)
    r = fit_shapes(
        time, flux, np.ones(time.size, dtype=bool), _gap_event(float(time[0]) + 0.1, 3.0), cfg
    )
    assert r["n_edges"] >= 1.0
    assert r["edge_ramp_side"] == 1.0
    assert r["edge_ramp_t_edge"] == pytest.approx(float(time[0]))
    assert r["dbic_edge_ramp_trap"] < -20.0


@pytest.mark.parametrize("step_ppm", [0.0, 300.0, 700.0, 1500.0])
def test_noise_level_is_not_inflated_by_a_step(
    cfg: SoloConfig, axis: np.ndarray, step_ppm: float
) -> None:
    t0 = float(axis[6000])
    rng = np.random.default_rng(3)
    flux = 1.0 - step_ppm * 1e-6 * (axis >= t0) + rng.normal(0.0, SIGMA, axis.size)
    r = fit_shapes(
        axis,
        flux,
        np.ones(axis.size, dtype=bool),
        _event(t0, 5.0, family="box", ingress=0.0),
        cfg,
    )
    assert r["sigma_ppm"] == pytest.approx(200.0, rel=0.12)
    assert r["sigma_white_ppm"] == pytest.approx(200.0, rel=0.12)
    assert r["chi2_step"] / r["n_points"] == pytest.approx(1.0, abs=0.15)
    if step_ppm >= 700.0:
        assert r["sigma_levels_ppm"] > 2.5 * r["sigma_ppm"]
        assert r["dbic_step_trap"] < -1000.0


def test_noise_level_is_not_inflated_by_a_linear_ramp(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[6500])
    rng = np.random.default_rng(85)
    flux = 1.0 - 8e-3 * (axis - t0) + rng.normal(0.0, SIGMA, axis.size)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 5.0), cfg)
    assert r["sigma_ppm"] == pytest.approx(200.0, rel=0.12)
    assert r["sigma_levels_ppm"] > 2.0 * r["sigma_ppm"]
    assert r["chi2_ramp"] / r["n_points"] == pytest.approx(1.0, abs=0.15)


def test_variable_star_noise_level_stays_conservative(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    wobble = 2000e-6 * np.sin(2.0 * np.pi * (axis - axis[0]) / 0.9)
    flux = 1.0 + wobble + _noise(axis.size, 86)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 4.0), cfg)
    assert r["sigma_white_ppm"] == pytest.approx(200.0, rel=0.12)
    assert r["sigma_ppm"] > 1.5 * r["sigma_white_ppm"]
    assert r["sigma_ppm"] <= r["sigma_levels_ppm"] + 1e-9


def test_noise_level_is_robust_to_outliers(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    rng = np.random.default_rng(87)
    flux = 1.0 + rng.normal(0.0, SIGMA, axis.size)
    spikes = rng.choice(axis.size, 100, replace=False)
    flux[spikes] += rng.choice([-1.0, 1.0], 100) * 5e-3
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 4.0), cfg)
    assert r["sigma_ppm"] == pytest.approx(200.0, rel=0.15)
    assert r["sigma_white_ppm"] == pytest.approx(200.0, rel=0.15)


def test_noise_level_ignores_level_jumps_across_gaps(cfg: SoloConfig, axis: np.ndarray) -> None:
    t0 = float(axis[3600])
    t_gap = float(axis[3800])
    keep = ~((axis > t_gap) & (axis < t_gap + 0.1))
    time = axis[keep]
    rng = np.random.default_rng(88)
    flux = 1.0 - 3000e-6 * (time > t_gap) + rng.normal(0.0, SIGMA, time.size)
    r = fit_shapes(time, flux, np.ones(time.size, dtype=bool), _event(t0, 4.0), cfg)
    assert r["sigma_white_ppm"] == pytest.approx(200.0, rel=0.12)
    assert r["sigma_ppm"] == pytest.approx(200.0, rel=0.15)


def test_min_points_below_the_step_minimum_fails_with_a_log(
    cfg: SoloConfig,
    axis: np.ndarray,
    capsys: pytest.CaptureFixture[str],
    _reset_logging_state: None,
) -> None:
    configure_logging("DEBUG", json_logs=True)
    small = cfg.model_copy(update={"shapes": cfg.shapes.model_copy(update={"min_points": 5})})
    t0 = float(axis[3600])
    flux = 1.0 + _noise(axis.size, 90)
    usable = np.zeros(axis.size, dtype=bool)
    usable[3600:3607] = True
    r = fit_shapes(axis, flux, usable, _event(t0, 4.0), small)
    assert r == {"n_points": 7.0, "failed": 1.0}
    events = _json_events(capsys.readouterr().err)
    skipped = [e for e in events if "too few cadences" in str(e.get("event"))]
    assert len(skipped) == 1 and skipped[0]["level"] == "debug" and skipped[0]["n_points"] == 7


def test_unusable_noise_level_fails_with_a_log(
    cfg: SoloConfig,
    axis: np.ndarray,
    capsys: pytest.CaptureFixture[str],
    _reset_logging_state: None,
) -> None:
    configure_logging("DEBUG", json_logs=True)
    r = fit_shapes(
        axis, np.ones(axis.size), np.ones(axis.size, dtype=bool), _event(axis[5000], 4.0), cfg
    )
    assert r["failed"] == 1.0
    events = _json_events(capsys.readouterr().err)
    assert any("no usable noise level" in str(e.get("event")) for e in events)


def test_model_without_a_solution_fails_with_a_log(
    cfg: SoloConfig,
    axis: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _reset_logging_state: None,
) -> None:
    configure_logging("DEBUG", json_logs=True)
    monkeypatch.setattr(shapes, "_fit_dip", lambda *a, **k: None)
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 91)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 5.0), cfg)
    assert r["failed"] == 1.0
    events = _json_events(capsys.readouterr().err)
    assert any("no solution for a model" in str(e.get("event")) for e in events)


def test_evaluation_limit_is_logged(
    cfg: SoloConfig,
    axis: np.ndarray,
    capsys: pytest.CaptureFixture[str],
    _reset_logging_state: None,
) -> None:
    configure_logging("DEBUG", json_logs=True)
    tight = cfg.model_copy(update={"shapes": cfg.shapes.model_copy(update={"max_nfev": 10})})
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 92)
    r = fit_shapes(axis, flux, np.ones(axis.size, dtype=bool), _event(t0, 5.0), tight)
    assert "failed" not in r
    events = _json_events(capsys.readouterr().err)
    limited = [e for e in events if "evaluation limit" in str(e.get("event"))]
    assert limited and limited[0]["max_nfev"] == 10


def test_attach_level1_warns_when_no_band_matches(
    cfg: SoloConfig,
    axis: np.ndarray,
    capsys: pytest.CaptureFixture[str],
    _reset_logging_state: None,
) -> None:
    configure_logging("DEBUG", json_logs=True)
    t0 = float(axis[3600])
    flux = 1.0 - _trapezoid(axis, t0, 5.0, 0.25, 900e-6) + _noise(axis.size, 93)
    bands: list[tuple[float, float] | None] = [(0.5, 4.0), (4.0, 12.0)]
    lc, dets = _records(axis, flux, bands)
    attach_level1([_event(t0, 5.0, band=(4.0, 12.0))], lc, dets, cfg)
    events = _json_events(capsys.readouterr().err)
    assert not any("no detrend matches" in str(e.get("event")) for e in events)
    attach_level1([_event(t0, 5.0, band=(12.0, 30.0))], lc, dets, cfg)
    events = _json_events(capsys.readouterr().err)
    warned = [e for e in events if "no detrend matches" in str(e.get("event"))]
    assert len(warned) == 1 and warned[0]["level"] == "warning"
    assert warned[0]["event_id"] == "42-S001-01" and warned[0]["n_detrends"] == 2
    lc1, dets1 = _records(axis, flux, [None])
    attach_level1([_event(t0, 5.0, band=(12.0, 30.0))], lc1, dets1, cfg)
    events = _json_events(capsys.readouterr().err)
    assert not any("no detrend matches" in str(e.get("event")) for e in events)
