from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import threading
import time as clock
from typing import Any

import batman
import numpy as np
import pytest
import requests
import structlog
from solo.config import SoloConfig
from solo.data.bulk import tables_dir
from solo.io import atomic
from solo.models import EventRecord, TargetRecord
from solo.stages.s1_ingest import clean
from solo.stages.s2_detrend import detrend_lightcurve
from solo.stages.s3_search import evidence as ev_mod
from solo.stages.s3_search.evidence import attach_level2, level2_evidence, limb_darkening
from solo.stages.s3_search.templates import Template

CADENCE_D = 120.0 / 86400.0
SIGMA = 300e-6
T_START = 1325.0
T_DIP = 1338.0
LD = (0.4, 0.25)
NLIVE = 60
DLOGZ = 0.8
TIC = 90210001


def _grid(n_days: float = 27.4) -> np.ndarray:
    n = round(n_days / CADENCE_D)
    return T_START + CADENCE_D * np.arange(n)


def _noise(t: np.ndarray, seed: int, sigma: float = SIGMA) -> np.ndarray:
    return 1.0 + np.random.default_rng(seed).normal(0.0, sigma, t.size)


def _transit(t: np.ndarray, t0: float, k: float, a: float, b: float, period: float = 60.0) -> Any:
    p = batman.TransitParams()
    p.t0 = t0
    p.per = period
    p.rp = k
    p.a = a
    p.inc = float(np.degrees(np.arccos(b / a)))
    p.ecc = 0.0
    p.w = 90.0
    p.u = list(LD)
    p.limb_dark = "quadratic"
    return batman.TransitModel(p, t).light_curve(p)


def _t14_hours(k: float, a: float, b: float, period: float = 60.0) -> float:
    inc = np.arccos(b / a)
    arg = np.sqrt((1.0 + k) ** 2 - b**2) / (a * np.sin(inc))
    return float(24.0 * period / np.pi * np.arcsin(arg))


def _event(
    t0: float = T_DIP,
    duration_h: float = 5.8,
    depth_ppm: float = 1000.0,
    **kw: Any,
) -> EventRecord:
    fields: dict[str, Any] = {
        "event_id": f"{TIC}-S001-01",
        "tic_id": TIC,
        "sector": 1,
        "t0": t0,
        "duration_h": duration_h,
        "depth_ppm": depth_ppm,
        "depth_err_ppm": 30.0,
        "snr_white": 12.0,
        "snr_emp": 10.0,
        "dlogl": 70.0,
        "template_family": "trapezoid",
        "ingress_frac": 0.1,
        "coverage_frac": 1.0,
        "rank_in_star": 1,
    }
    fields.update(kw)
    return EventRecord(**fields)


def _target(**kw: Any) -> TargetRecord:
    fields: dict[str, Any] = {
        "tic_id": TIC,
        "teff_k": 5800.0,
        "logg": 4.4,
        "radius_rsun": 1.0,
        "mass_msun": 1.0,
        "rho_star_cgs": 1.41,
        "rho_star_err_cgs": 0.3,
    }
    fields.update(kw)
    return TargetRecord(**fields)


def _err(t: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    return np.full(t.size, sigma)


def _with_evidence(cfg: SoloConfig, **kw: Any) -> SoloConfig:
    return cfg.model_copy(update={"evidence": cfg.evidence.model_copy(update=kw)})


class _Response:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text = text
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


class _Session:
    def __init__(self, text: str | None = None, error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, data: dict[str, str] | None = None, timeout: Any = None) -> _Response:
        self.calls.append({"url": url, "data": data, "timeout": timeout})
        if self.error is not None:
            raise self.error
        return _Response(self.text or "")


def _claret_csv() -> str:
    rows = ["logg,Teff,aLSM,bLSM"]
    for teff in (5000.0, 5500.0, 6000.0, 6500.0):
        for logg in (4.0, 4.5, 5.0):
            a = 0.6 - (teff - 5000.0) / 10000.0 + 0.02 * (logg - 4.0)
            b = 0.1 + (teff - 5000.0) / 20000.0 - 0.01 * (logg - 4.0)
            rows.append(f"{logg},{teff},{a:.6f},{b:.6f}")
    return "\n".join(rows) + "\n"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    attempts: list[tuple[Any, ...]] = []

    def refuse(self: socket.socket, *args: Any) -> None:
        attempts.append(args)
        raise ConnectionRefusedError("network access is disabled in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return attempts


def test_limb_darkening_missing_parameters_use_defaults(cfg: SoloConfig) -> None:
    session = _Session(error=AssertionError("must not be called"))
    assert limb_darkening(None, 4.4, cfg, session=session) == (0.4, 0.25, "default")
    assert limb_darkening(float("nan"), None, cfg, session=session) == (0.4, 0.25, "default")
    assert session.calls == []


def test_limb_darkening_fetches_interpolates_and_caches(cfg: SoloConfig) -> None:
    session = _Session(text=_claret_csv())
    u1, u2, source = limb_darkening(5750.0, 4.25, cfg, session=session)
    assert source == "claret2017"
    assert u1 == pytest.approx(0.6 - 0.075 + 0.005, abs=1e-6)
    assert u2 == pytest.approx(0.1 + 0.0375 - 0.0025, abs=1e-6)
    assert len(session.calls) == 1
    assert "J/A+A/600/A30/table25" in session.calls[0]["data"]["QUERY"]

    csv_path = tables_dir(cfg) / "claret2017_tess_ld.csv"
    meta = json.loads((tables_dir(cfg) / "claret2017_tess_ld.json").read_text(encoding="utf-8"))
    assert csv_path.is_file()
    assert meta["n_rows"] == 12
    assert set(meta) >= {"fetched_at", "url", "n_rows", "sha256"}

    offline = _Session(error=requests.ConnectionError("down"))
    again = limb_darkening(5750.0, 4.25, cfg, session=offline)
    assert again == (u1, u2, "claret2017")
    assert offline.calls == []


def test_limb_darkening_outside_the_grid_uses_the_nearest_node(cfg: SoloConfig) -> None:
    session = _Session(text=_claret_csv())
    u1, u2, source = limb_darkening(9000.0, 4.5, cfg, session=session)
    assert source == "claret2017"
    assert u1 == pytest.approx(0.6 - 0.15 + 0.01, abs=1e-6)
    assert u2 == pytest.approx(0.1 + 0.075 - 0.005, abs=1e-6)


def test_limb_darkening_falls_back_to_the_approximation(cfg: SoloConfig) -> None:
    down = _Session(error=requests.ConnectionError("down"))
    u1, u2, source = limb_darkening(5800.0, 4.4, cfg, session=down)
    assert source == "approx"
    assert 0.2 < u1 < 0.4 and 0.2 < u2 < 0.35
    assert len(down.calls) == 1
    assert (tables_dir(cfg) / "claret2017_tess_ld.failed").is_file()

    hot = limb_darkening(15000.0, 4.0, cfg, session=down)
    assert hot[2] == "approx" and hot[0] < u1
    assert len(down.calls) == 1


def test_limb_darkening_retries_after_the_failure_marker_expires(cfg: SoloConfig) -> None:
    down = _Session(error=requests.ConnectionError("down"))
    limb_darkening(5800.0, 4.4, cfg, session=down)
    marker = tables_dir(cfg) / "claret2017_tess_ld.failed"
    old = clock.time() - 2 * ev_mod.CLARET_RETRY_AFTER_S
    os.utime(marker, (old, old))
    up = _Session(text=_claret_csv())
    assert limb_darkening(5500.0, 4.5, cfg, session=up)[2] == "claret2017"
    assert len(up.calls) == 1
    assert not marker.exists()


def test_limb_darkening_rejects_a_non_table_response(cfg: SoloConfig) -> None:
    page = _Session(text="<html><body>please verify you are human</body></html>")
    assert limb_darkening(5800.0, 4.4, cfg, session=page)[2] == "approx"
    broken = _Session(text="logg,Teff\n4.5,5000\n")
    assert limb_darkening(5800.0, 4.4, cfg, session=broken)[2] == "approx"


def test_limb_darkening_approximation_is_smooth_in_teff() -> None:
    teffs = np.linspace(3500.0, 20000.0, 200)
    u1 = np.array([ev_mod._approx_ld(float(x))[0] for x in teffs])
    assert np.all(np.abs(np.diff(u1)) < 0.02)
    assert ev_mod._approx_ld(1000.0) == ev_mod._approx_ld(3500.0)


def test_rho_prior_sources(cfg: SoloConfig) -> None:
    floor = cfg.evidence.rho_floor_frac
    mu, sigma = ev_mod._rho_prior(_target(rho_star_cgs=1.0, rho_star_err_cgs=0.5), cfg)
    assert (mu, sigma) == (1.0, 0.5)
    mu, sigma = ev_mod._rho_prior(_target(rho_star_cgs=1.0, rho_star_err_cgs=0.01), cfg)
    assert sigma == pytest.approx(floor)
    bare = {"rho_star_cgs": None, "rho_star_err_cgs": None}
    mu, sigma = ev_mod._rho_prior(_target(**bare, mass_msun=0.5, radius_rsun=0.5), cfg)
    assert mu == pytest.approx(1.4097 * 4.0)
    assert sigma == pytest.approx(floor * mu)
    no_mass = {**bare, "mass_msun": None, "logg": 4.438, "radius_rsun": 1.0}
    mu, _ = ev_mod._rho_prior(_target(**no_mass), cfg)
    assert mu == pytest.approx(1.41, rel=0.02)
    nothing = {**bare, "mass_msun": None, "logg": None, "radius_rsun": None}
    mu, sigma = ev_mod._rho_prior(_target(**nothing), cfg)
    assert mu == pytest.approx(1.4097) and sigma >= 1.0


def test_rho_prior_propagates_mass_and_radius_errors(cfg: SoloConfig) -> None:
    star = _target(
        rho_star_cgs=None,
        rho_star_err_cgs=None,
        mass_msun=1.0,
        mass_err_msun=0.1,
        radius_rsun=1.0,
        radius_err_rsun=0.2,
    )
    mu, sigma = ev_mod._rho_prior(star, cfg)
    assert mu == pytest.approx(1.4097)
    assert sigma == pytest.approx(mu * np.hypot(0.1, 0.6))


def test_period_min_is_the_shortest_period_without_a_second_transit() -> None:
    t = np.linspace(1325.0, 1352.0, 500)
    event = _event(t0=1340.0, duration_h=6.0)
    assert ev_mod._period_min_d(t, event) == pytest.approx(15.0 + 0.125)
    early = _event(t0=1327.0, duration_h=6.0)
    assert ev_mod._period_min_d(t, early) == pytest.approx(25.0 + 0.125)
    assert ev_mod._period_min_d(np.array([np.nan]), event) == pytest.approx(0.5)


def test_support_halfwidth_extends_for_comet_events(cfg: SoloConfig) -> None:
    sym = _event(duration_h=6.0)
    comet = _event(duration_h=6.0, template_family="comet", ingress_frac=0.2)
    base = cfg.evidence.window_durations * 6.0 / 24.0
    assert ev_mod._support_halfwidth_d(sym, cfg) == pytest.approx(base)
    tau_d = 6.0 * 0.8 / 24.0
    assert ev_mod._support_halfwidth_d(comet, cfg) == pytest.approx(
        1.5 * cfg.search.comet_extent_taus * tau_d
    )
    short = _event(duration_h=6.0, template_family="comet", ingress_frac=0.5)
    assert ev_mod._support_halfwidth_d(short, cfg) == pytest.approx(base)


@pytest.mark.parametrize("use_core", [True, False])
def test_transit_flux_matches_batman(use_core: bool) -> None:
    if use_core and ev_mod._batman_quadratic_ld is None:
        pytest.skip("batman core not importable")
    rng = np.random.default_rng(11)
    t = np.linspace(1335.0, 1341.0, 900)
    for _ in range(12):
        k = rng.uniform(0.005, 0.4)
        b = rng.uniform(0.0, 1.0 + k)
        a = rng.uniform(4.0, 120.0)
        period = rng.uniform(15.0, 800.0)
        t0 = 1338.0 + rng.uniform(-0.2, 0.2)
        u1, u2 = rng.uniform(0.2, 0.5), rng.uniform(0.0, 0.3)
        if b >= a:
            continue
        p = batman.TransitParams()
        p.t0, p.per, p.rp, p.a = t0, period, k, a
        p.inc = float(np.degrees(np.arccos(b / a)))
        p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, [u1, u2], "quadratic"
        expected = batman.TransitModel(p, t).light_curve(p)
        got = ev_mod._transit_flux(t, t0, k, b, a, period, u1, u2, use_core=use_core)
        assert np.allclose(got, expected, atol=1e-9)


def test_transit_flux_outside_the_transit_is_unity() -> None:
    t = np.linspace(1335.0, 1341.0, 300)
    assert np.all(ev_mod._transit_flux(t, 1300.0, 0.05, 0.3, 50.0, 40.0, 0.4, 0.25) == 1.0)
    assert np.all(ev_mod._transit_flux(t, 1338.0, 0.05, 1.2, 50.0, 40.0, 0.4, 0.25) == 1.0)


def test_strong_transit_beats_flat_and_the_alternatives(cfg: SoloConfig) -> None:
    t = _grid()
    k, a, b = 0.03, 80.0, 0.2
    flux = _noise(t, 3) + (_transit(t, T_DIP, k, a, b) - 1.0)
    dur = _t14_hours(k, a, b)
    started = clock.perf_counter()
    out = level2_evidence(
        t,
        flux,
        _err(t),
        _event(duration_h=dur),
        _target(),
        cfg,
        seed=7,
        nlive=NLIVE,
        dlogz=DLOGZ,
        ld=LD,
    )
    elapsed = clock.perf_counter() - started
    assert "failed" not in out
    assert out["lnbf_transit_flat"] > 100.0
    assert out["lnbf_transit_v"] > 10.0
    assert out["lnbf_transit_gauss"] > 10.0
    assert out["logz_transit"] - out["logz_flat"] == pytest.approx(out["lnbf_transit_flat"])
    assert 0.025 < out["k_median"] < 0.036
    assert out["k_lo"] < out["k_median"] < out["k_hi"]
    assert 0.9 * dur < out["duration_h_median"] < 1.1 * dur
    assert out["period_d_median"] >= out["prior_period_min_d"]
    assert out["u1"] == LD[0] and out["u2"] == LD[1] and out["ld_is_approx"] == 0.0
    assert out["nlive"] == NLIVE and out["dlogz"] == DLOGZ
    assert out["rho_prior_cgs"] == pytest.approx(1.41)
    assert out["logz_err"] > 0.0
    assert elapsed < 60.0


def test_noise_is_not_strongly_preferred_over_flat(cfg: SoloConfig) -> None:
    t = _grid()
    out = level2_evidence(
        t,
        _noise(t, 5),
        _err(t),
        _event(duration_h=4.0, depth_ppm=500.0),
        _target(),
        cfg,
        seed=2,
        nlive=NLIVE,
        dlogz=DLOGZ,
        ld=LD,
    )
    assert "failed" not in out
    assert -12.0 < out["lnbf_transit_flat"] < 3.0
    assert -6.0 < out["lnbf_transit_v"] < 6.0
    assert -6.0 < out["lnbf_transit_gauss"] < 6.0


def test_v_shaped_dip_disfavours_the_transit_model_relative_to_a_u_shaped_one(
    cfg: SoloConfig,
) -> None:
    t = _grid()
    base = _noise(t, 5)
    u_flux = base + (_transit(t, T_DIP, 0.03, 80.0, 0.2) - 1.0)
    half_width = 3.0 / 24.0
    v_flux = base - 1000e-6 * np.clip(1.0 - np.abs(t - T_DIP) / half_width, 0.0, 1.0)

    def run(flux: np.ndarray, dur: float, depth: float) -> dict[str, float]:
        return level2_evidence(
            t,
            flux,
            _err(t),
            _event(duration_h=dur, depth_ppm=depth),
            _target(),
            cfg,
            seed=4,
            nlive=NLIVE,
            dlogz=DLOGZ,
            ld=LD,
        )

    u_out = run(u_flux, 5.8, 1000.0)
    v_out = run(v_flux, 4.0, 600.0)
    assert u_out["lnbf_transit_v"] > 20.0
    assert v_out["lnbf_transit_v"] < u_out["lnbf_transit_v"] - 20.0
    assert v_out["lnbf_transit_v"] < 5.0
    assert v_out["lnbf_transit_flat"] > 50.0


def test_results_are_reproducible_for_a_seed(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    flux = _noise(t, 9)
    kwargs: dict[str, Any] = {"nlive": 50, "dlogz": 1.0, "ld": LD}
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    first = level2_evidence(t, flux, _err(t), event, _target(), cfg, seed=11, **kwargs)
    second = level2_evidence(t, flux, _err(t), event, _target(), cfg, seed=11, **kwargs)
    other = level2_evidence(t, flux, _err(t), event, _target(), cfg, seed=12, **kwargs)
    assert first == second
    assert other["logz_flat"] != first["logz_flat"]
    tol = 6.0 * max(first["logz_err"], other["logz_err"])
    assert abs(other["logz_flat"] - first["logz_flat"]) < tol
    assert abs(other["logz_transit"] - first["logz_transit"]) < tol


def test_output_is_floats_with_the_documented_keys(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t, _noise(t, 1), None, event, _target(), cfg, seed=1, nlive=50, dlogz=1.0, ld=LD
    )
    expected = {
        "logz_transit",
        "logz_v",
        "logz_gauss",
        "logz_flat",
        "logz_err",
        "lnbf_transit_flat",
        "lnbf_transit_v",
        "lnbf_transit_gauss",
        "k_median",
        "k_lo",
        "k_hi",
        "b_median",
        "duration_h_median",
        "period_d_median",
        "u1",
        "u2",
        "ld_is_approx",
        "n_points",
        "nlive",
        "dlogz",
        "rho_prior_cgs",
        "rho_prior_sigma_cgs",
        "rho_prior_branch",
        "n_calls",
    }
    assert expected <= set(out)
    assert all(isinstance(v, float) and np.isfinite(v) for v in out.values())
    assert out["sigma_ppm"] == pytest.approx(SIGMA * 1e6, rel=0.1)
    assert out["err_scale"] == 1.0
    assert out["prior_depth_max_ppm"] == pytest.approx(5.0 * 300.0)
    assert out["prior_k_max"] == pytest.approx(2.0 * np.sqrt(5.0 * 300e-6))
    assert out["prior_t0_halfwidth_d"] == pytest.approx(0.5 * 3.0 / 24.0)
    assert out["prior_period_max_d"] == pytest.approx(2000.0)


def test_underestimated_errors_are_inflated_to_the_local_scatter(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t,
        _noise(t, 1),
        _err(t, 0.5 * SIGMA),
        event,
        _target(),
        cfg,
        seed=1,
        nlive=50,
        dlogz=1.0,
        ld=LD,
    )
    assert 1.8 < out["err_scale"] < 2.2


def test_long_windows_are_binned_to_the_point_cap(cfg: SoloConfig) -> None:
    capped = _with_evidence(cfg, max_points=300)
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=6.0, depth_ppm=300.0)
    out = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), capped, seed=1, nlive=50, dlogz=1.0, ld=LD
    )
    assert "failed" not in out
    assert out["n_points"] <= 300
    assert out["bin_factor"] >= 2.0
    assert out["n_window_points"] > 300


def test_failure_paths_return_the_failed_marker(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    flux = _noise(t, 1)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    kwargs: dict[str, Any] = {"seed": 1, "nlive": 50, "dlogz": 1.0, "ld": LD}

    near = np.sort(np.argsort(np.abs(t - event.t0))[:20])
    few = level2_evidence(t[near], flux[near], _err(near), event, _target(), cfg, **kwargs)
    assert few == {"failed": 1.0, "n_points": 20.0}

    far = _event(t0=T_START + 400.0, duration_h=3.0)
    out = level2_evidence(t, flux, _err(t), far, _target(), cfg, **kwargs)
    assert out["failed"] == 1.0 and out["n_points"] == 0.0

    nan_flux = np.full(t.size, np.nan)
    assert level2_evidence(t, nan_flux, _err(t), event, _target(), cfg, **kwargs)["failed"] == 1.0

    gap = np.abs(t - event.t0) > 0.3
    sparse = level2_evidence(t[gap], flux[gap], _err(t[gap]), event, _target(), cfg, **kwargs)
    assert sparse["failed"] == 1.0 and sparse["n_points"] > 0.0

    constant = level2_evidence(t, np.ones(t.size), None, event, _target(), cfg, **kwargs)
    assert constant["failed"] == 1.0

    mismatched = level2_evidence(t, flux[:-1], _err(t), event, _target(), cfg, **kwargs)
    assert mismatched["failed"] == 1.0


def test_sampler_errors_are_reported_as_failures(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sampler broke")

    monkeypatch.setattr(ev_mod, "_run_nested", boom)
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0, ld=LD
    )
    assert out == {"failed": 1.0, "n_points": float(out["n_points"])}
    assert out["n_points"] > 0.0


def test_limb_darkening_falls_back_when_the_network_is_unavailable(
    cfg: SoloConfig, no_network: list[tuple[Any, ...]]
) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0
    )
    assert "failed" not in out
    assert out["ld_is_approx"] == 1.0
    assert 0.2 < out["u1"] < 0.4
    assert len(no_network) >= 1

    attempts = len(no_network)
    again = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0
    )
    assert again["ld_is_approx"] == 1.0
    assert len(no_network) == attempts


def _built_light_curve(cfg: SoloConfig, gap: tuple[float, float] | None = None) -> Any:
    t = _grid()
    flux = _noise(t, 21) + (_transit(t, T_DIP, 0.03, 80.0, 0.2) - 1.0)
    keep = np.ones(t.size, dtype=bool)
    if gap is not None:
        keep = (t < gap[0]) | (t > gap[1])
    t, flux = t[keep], flux[keep]
    level = 2000.0
    lc = clean(
        t,
        flux * level,
        np.full(t.size, SIGMA * level),
        np.zeros(t.size, dtype=np.int32),
        cfg=cfg,
        tic_id=TIC,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
    )
    return lc, detrend_lightcurve(lc, cfg)


def test_attach_level2_returns_copies_with_evidence(cfg: SoloConfig) -> None:
    fast = _with_evidence(cfg, nlive=50, dlogz=1.0)
    lc, det = _built_light_curve(fast, gap=(1348.0, 1349.5))
    dur = _t14_hours(0.03, 80.0, 0.2)
    good = _event(duration_h=dur)
    empty = _event(t0=1348.7, duration_h=3.0, event_id=f"{TIC}-S001-02", rank_in_star=2)
    events = [good, empty]
    out = attach_level2(events, lc, [det], _target(), fast, seed=5)
    assert len(out) == 2
    assert out[0] is not good and out[1] is not empty
    assert good.level2_evidence == {} and empty.level2_evidence == {}
    assert out[0].level2_evidence["lnbf_transit_flat"] > 50.0
    assert out[0].level2_evidence["nlive"] == 50.0
    assert out[0].t0 == good.t0 and out[0].event_id == good.event_id
    assert out[1].level2_evidence["failed"] == 1.0

    again = attach_level2(list(reversed(events)), lc, [det], _target(), fast, seed=5)
    assert again[1].level2_evidence == out[0].level2_evidence


def test_attach_level2_selects_the_detrend_by_scale_band(cfg: SoloConfig) -> None:
    fast = _with_evidence(cfg, nlive=50, dlogz=1.0)
    _, det = _built_light_curve(fast)
    other = det.model_copy(update={"scale_band_h": (4.0, 12.0)})
    event = _event(scale_band_h=(4.0, 12.0))
    assert ev_mod.select_detrend(event, [det, other]) is other
    assert ev_mod.select_detrend(_event(scale_band_h=(1.0, 2.0)), [det, other]) is other
    assert ev_mod.select_detrend(_event(), [det]) is det
    with pytest.raises(ValueError):
        ev_mod.select_detrend(event, [])


def test_attach_level2_validates_inputs(cfg: SoloConfig) -> None:
    fast = _with_evidence(cfg, nlive=50, dlogz=1.0)
    lc, det = _built_light_curve(fast)
    assert attach_level2([], lc, [det], _target(), fast, seed=1) == []
    short = det.model_copy(update={"flux_flat": det.flux_flat[:-1]})
    with pytest.raises(ValueError):
        attach_level2([_event()], lc, [short], _target(), fast, seed=1)


def test_event_seed_is_stable_and_event_specific() -> None:
    assert ev_mod._event_seed(3, "a") == ev_mod._event_seed(3, "a")
    assert ev_mod._event_seed(3, "a") != ev_mod._event_seed(3, "b")
    assert ev_mod._event_seed(3, "a") != ev_mod._event_seed(4, "a")


def test_claret_cache_is_written_as_unix_text(cfg: SoloConfig) -> None:
    session = _Session(text=_claret_csv())
    limb_darkening(5500.0, 4.5, cfg, session=session)
    raw = (tables_dir(cfg) / "claret2017_tess_ld.csv").read_bytes()
    assert b"\r\n" not in raw
    assert raw.splitlines()[0] == b"logg,teff_k,u1,u2"


def test_cached_limb_darkening_is_used_and_flagged_as_tabulated(cfg: SoloConfig) -> None:
    limb_darkening(5800.0, 4.4, cfg, session=_Session(text=_claret_csv()))
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0
    )
    assert out["ld_is_approx"] == 0.0
    assert out["u1"] == pytest.approx(0.6 - 0.08 + 0.008, abs=1e-6)
    assert out["u2"] == pytest.approx(0.1 + 0.04 - 0.004, abs=1e-6)
    assert out["prior_level_center"] == pytest.approx(1.0, abs=1e-4)


def test_comet_events_use_a_wider_evidence_window(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    flux = _noise(t, 1)
    kwargs: dict[str, Any] = {"seed": 1, "nlive": 50, "dlogz": 1.0, "ld": LD}
    base = {"t0": T_START + 4.0, "duration_h": 3.0, "depth_ppm": 300.0}
    symmetric = level2_evidence(t, flux, _err(t), _event(**base), _target(), cfg, **kwargs)
    comet_event = _event(**base, template_family="comet", ingress_frac=0.2)
    comet = level2_evidence(t, flux, _err(t), comet_event, _target(), cfg, **kwargs)
    assert "failed" not in comet
    assert comet["n_window_points"] > 1.3 * symmetric["n_window_points"]


def _window_for(
    cfg: SoloConfig, event: EventRecord, t: np.ndarray, flux: np.ndarray
) -> ev_mod._Window:
    return ev_mod._prepare_window(t, flux, _err(t), event, cfg)


def _bare_star(**kw: Any) -> TargetRecord:
    fields: dict[str, Any] = {
        "rho_star_cgs": None,
        "rho_star_err_cgs": None,
        "mass_msun": None,
        "logg": None,
    }
    fields.update(kw)
    return _target(**fields)


def test_rho_prior_uses_the_radius_when_mass_and_logg_are_missing(cfg: SoloConfig) -> None:
    floor = cfg.evidence.rho_floor_frac
    mu, sigma, branch = ev_mod._rho_prior_branch(_bare_star(radius_rsun=0.3), cfg)
    assert mu == pytest.approx(1.4097 * 0.3 / 0.3**3)
    assert sigma >= 0.5 * mu and branch == ev_mod.RHO_BRANCH_RADIUS_ONLY
    mu, sigma, _ = ev_mod._rho_prior_branch(_bare_star(radius_rsun=1.0), cfg)
    assert mu == pytest.approx(1.4097) and sigma >= 0.5 * mu
    giant, _, _ = ev_mod._rho_prior_branch(_bare_star(radius_rsun=8.0), cfg)
    assert giant == pytest.approx(1.4097 * 1.5 / 8.0**3)
    assert (
        ev_mod._rho_prior(_bare_star(radius_rsun=0.3), cfg)
        == ev_mod._rho_prior_branch(_bare_star(radius_rsun=0.3), cfg)[:2]
    )
    mu, base_sigma, _ = ev_mod._rho_prior_branch(_bare_star(radius_rsun=0.3), cfg)
    _, wider, _ = ev_mod._rho_prior_branch(_bare_star(radius_rsun=0.3, radius_err_rsun=0.03), cfg)
    assert base_sigma == pytest.approx(0.5 * mu) and base_sigma > floor * mu
    assert wider == pytest.approx(mu * np.hypot(0.5, 0.3))


def test_rho_prior_branch_codes_identify_the_source(cfg: SoloConfig) -> None:
    bare = _bare_star(radius_rsun=None)
    assert ev_mod._rho_prior_branch(bare, cfg)[2] == ev_mod.RHO_BRANCH_FALLBACK
    assert ev_mod._rho_prior_branch(_target(), cfg)[2] == ev_mod.RHO_BRANCH_CATALOGUE
    both = _bare_star(mass_msun=0.5, radius_rsun=0.5)
    assert ev_mod._rho_prior_branch(both, cfg)[2] == ev_mod.RHO_BRANCH_MASS_RADIUS
    surface = _bare_star(logg=4.4, radius_rsun=1.0)
    assert ev_mod._rho_prior_branch(surface, cfg)[2] == ev_mod.RHO_BRANCH_LOGG_RADIUS
    only = _bare_star(radius_rsun=0.6)
    assert ev_mod._rho_prior_branch(only, cfg)[2] == ev_mod.RHO_BRANCH_RADIUS_ONLY


@pytest.mark.parametrize(("radius", "true_rho"), [(0.3, 15.7), (8.0, 0.0041), (1.0, 1.41)])
def test_radius_only_prior_support_contains_the_true_stellar_density(
    cfg: SoloConfig, radius: float, true_rho: float
) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    window = _window_for(cfg, event, t, _noise(t, 1))
    pr = ev_mod._build_priors(window, event, _bare_star(radius_rsun=radius), cfg, t, LD)
    assert pr.rho_lo < true_rho < pr.rho_hi
    assert pr.rho_branch == ev_mod.RHO_BRANCH_RADIUS_ONLY


def test_radius_only_target_reports_its_density_prior_in_the_output(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    out = level2_evidence(
        t,
        _noise(t, 1),
        _err(t),
        event,
        _bare_star(radius_rsun=0.3),
        cfg,
        seed=1,
        nlive=50,
        dlogz=1.0,
        ld=LD,
    )
    assert "failed" not in out
    assert out["rho_prior_cgs"] == pytest.approx(1.4097 / 0.3**2)
    assert out["rho_prior_branch"] == float(ev_mod.RHO_BRANCH_RADIUS_ONLY)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_comet_tail_does_not_contaminate_the_level_or_the_scatter(
    cfg: SoloConfig, seed: int
) -> None:
    t = _grid(8.0)
    f = 0.2
    profile = Template("comet", 3.0, f, (1.0 - f) / f, cfg.search.comet_extent_taus)
    flux = _noise(t, seed) - 20000e-6 * profile.profile(t - (T_START + 4.0))
    event = _event(
        t0=T_START + 4.0,
        duration_h=3.0,
        depth_ppm=20000.0,
        template_family="comet",
        ingress_frac=f,
    )
    window = _window_for(cfg, event, t, flux)
    assert abs(window.level_center - 1.0) < 0.2 * SIGMA
    assert window.err_scale < 1.15
    assert window.sigma_loc < 1.15 * SIGMA


def test_dip_support_covers_the_comet_tail_and_the_symmetric_half_duration(
    cfg: SoloConfig,
) -> None:
    sym = _event(duration_h=6.0)
    assert ev_mod._dip_support_d(sym, cfg) == pytest.approx(3.0 / 24.0)
    comet = _event(duration_h=6.0, template_family="comet", ingress_frac=0.2)
    tau_d = 6.0 * 0.8 / 24.0
    assert ev_mod._dip_support_d(comet, cfg) == pytest.approx(cfg.search.comet_extent_taus * tau_d)
    assert ev_mod._dip_support_d(comet, cfg) * ev_mod.COMET_SUPPORT_MARGIN == pytest.approx(
        ev_mod._support_halfwidth_d(comet, cfg)
    )


class _SlowSession(_Session):
    def __init__(self, text: str | None = None, error: Exception | None = None) -> None:
        super().__init__(text=text, error=error)
        self.guard = threading.Lock()

    def post(self, url: str, data: dict[str, str] | None = None, timeout: Any = None) -> _Response:
        with self.guard:
            self.calls.append({"url": url, "data": data, "timeout": timeout})
        clock.sleep(0.4)
        if self.error is not None:
            raise self.error
        return _Response(self.text or "")


@pytest.mark.parametrize("fails", [False, True])
def test_cold_cache_fetch_is_single_flight_across_threads(cfg: SoloConfig, fails: bool) -> None:
    session = (
        _SlowSession(error=requests.ConnectionError("down"))
        if fails
        else _SlowSession(text=_claret_csv())
    )
    sources: list[str] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            sources.append(limb_darkening(5800.0, 4.4, cfg, session=session)[2])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert errors == []
    assert len(session.calls) == 1
    assert set(sources) == {"approx" if fails else "claret2017"}
    assert len(sources) == 8
    assert not list(tables_dir(cfg).glob("*.tmp"))


WORKER_SCRIPT = """
import os
import sys
import time
from pathlib import Path

from solo.config import load_config
from solo.stages.s3_search.evidence import limb_darkening

CSV, START, LOG = sys.argv[1], float(sys.argv[2]), sys.argv[3]


class Response:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        return None


class Session:
    def post(self, url, data=None, timeout=None):
        Path(LOG, str(os.getpid())).write_text("post")
        time.sleep(1.5)
        return Response(Path(CSV).read_text())


cfg = load_config()
while time.time() < START:
    time.sleep(0.001)
print(limb_darkening(5800.0, 4.4, cfg, session=Session())[2])
"""


def test_cold_cache_fetch_is_single_flight_across_processes(tmp_path: Any) -> None:
    root = tmp_path / "shared_data"
    table = tmp_path / "claret.csv"
    table.write_text(_claret_csv(), encoding="utf-8")
    posts = tmp_path / "posts"
    posts.mkdir()
    script = tmp_path / "worker.py"
    script.write_text(WORKER_SCRIPT, encoding="utf-8")
    env = {**os.environ, "SOLO_DATA_DIR": str(root)}
    start = clock.time() + 6.0
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(table), str(start), str(posts)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    outputs = [proc.communicate(timeout=180) for proc in procs]
    assert [proc.returncode for proc in procs] == [0, 0, 0], outputs
    assert [out.strip() for out, _ in outputs] == ["claret2017"] * 3
    assert len(list(posts.iterdir())) == 1
    assert not list((root / "cache" / "tables").glob("*.tmp"))


def test_cache_write_survives_a_transient_sharing_violation(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace = os.replace
    failures = {"left": 2}

    def flaky(src: Any, dst: Any) -> None:
        if failures["left"] > 0:
            failures["left"] -= 1
            raise PermissionError(13, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with structlog.testing.capture_logs() as logs:
        source = limb_darkening(5800.0, 4.4, cfg, session=_Session(text=_claret_csv()))[2]
    assert source == "claret2017"
    assert (tables_dir(cfg) / "claret2017_tess_ld.csv").is_file()
    assert (tables_dir(cfg) / "claret2017_tess_ld.json").is_file()
    assert not list(tables_dir(cfg).glob("*.tmp"))
    assert not [e for e in logs if e["event"] == "could not cache the limb-darkening table"]


def test_failed_cache_write_leaves_no_temporary_files(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(src: Any, dst: Any) -> None:
        raise PermissionError(13, "Access is denied")

    original = atomic.replace_with_retry
    monkeypatch.setattr(os, "replace", denied)
    monkeypatch.setattr(
        atomic, "replace_with_retry", lambda src, dst: original(src, dst, sleep=lambda s: None)
    )
    with structlog.testing.capture_logs() as logs:
        u1, u2, source = limb_darkening(5800.0, 4.4, cfg, session=_Session(text=_claret_csv()))
    assert source == "claret2017" and 0.0 < u1 < 1.0 and 0.0 < u2 < 1.0
    assert [e for e in logs if e["event"] == "could not cache the limb-darkening table"]
    assert not list(tables_dir(cfg).glob("*.tmp"))
    assert not (tables_dir(cfg) / "claret2017_tess_ld.csv").exists()


def test_exhausted_budget_returns_a_flagged_partial_result(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    flux = _noise(t, 1)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    kwargs: dict[str, Any] = {"seed": 1, "nlive": 50, "dlogz": 1.0, "ld": LD}
    full = level2_evidence(t, flux, _err(t), event, _target(), cfg, **kwargs)
    assert "failed" not in full and "budget_exceeded" not in full
    assert full["n_calls"] > 1000.0

    none_left = level2_evidence(t, flux, _err(t), event, _target(), cfg, budget_s=0.0, **kwargs)
    assert none_left["failed"] == 1.0 and none_left["budget_exceeded"] == 1.0
    assert none_left["models_completed"] == 0.0 and none_left["n_calls"] == 1.0
    assert none_left["n_points"] > 0.0 and none_left["elapsed_s"] >= 0.0
    assert not [k for k in none_left if k.startswith("logz_") or k.startswith("lnbf_")]

    cap = int(0.9 * full["n_calls"])
    capped = level2_evidence(t, flux, _err(t), event, _target(), cfg, max_calls=cap, **kwargs)
    assert capped["failed"] == 1.0 and capped["budget_exceeded"] == 1.0
    assert capped["n_calls"] == cap + 1.0
    done = int(capped["models_completed"])
    assert 0 <= done < len(ev_mod.MODEL_NAMES)
    kept = {k for k in capped if k.startswith("logz_")}
    assert kept == {f"logz_{name}" for name in ev_mod.MODEL_NAMES[:done]}
    assert not [k for k in capped if k.startswith("lnbf_")]


def test_default_budget_is_applied_and_attach_level2_forwards_it(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ev_mod.LEVEL2_BUDGET_S == 120.0
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    monkeypatch.setattr(ev_mod, "LEVEL2_BUDGET_S", 0.0)
    out = level2_evidence(
        t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0, ld=LD
    )
    assert out["failed"] == 1.0 and out["budget_exceeded"] == 1.0
    monkeypatch.undo()

    fast = _with_evidence(cfg, nlive=50, dlogz=1.0)
    lc, det = _built_light_curve(fast)
    good = _event(duration_h=_t14_hours(0.03, 80.0, 0.2))
    result = attach_level2([good], lc, [det], _target(), fast, seed=5, budget_s=0.0)
    assert result[0].level2_evidence["failed"] == 1.0
    assert result[0].level2_evidence["budget_exceeded"] == 1.0


def test_budget_overrun_is_logged_once(cfg: SoloConfig) -> None:
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    with structlog.testing.capture_logs() as logs:
        level2_evidence(
            t,
            _noise(t, 1),
            _err(t),
            event,
            _target(),
            cfg,
            seed=1,
            nlive=50,
            dlogz=1.0,
            ld=LD,
            budget_s=0.0,
        )
    entries = [e for e in logs if e["event"] == "level-2 evidence budget exceeded"]
    assert len(entries) == 1 and entries[0]["log_level"] == "warning"
    assert entries[0]["event_id"] == event.event_id


def test_sampler_errors_are_logged_with_a_traceback(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sampler broke")

    monkeypatch.setattr(ev_mod, "_run_nested", boom)
    t = _grid(8.0)
    event = _event(t0=T_START + 4.0, duration_h=3.0, depth_ppm=300.0)
    with structlog.testing.capture_logs() as logs:
        out = level2_evidence(
            t, _noise(t, 1), _err(t), event, _target(), cfg, seed=1, nlive=50, dlogz=1.0, ld=LD
        )
    entries = [e for e in logs if e["event"] == "level-2 evidence failed"]
    assert len(entries) == 1
    assert entries[0]["log_level"] == "warning" and entries[0]["exc_info"]
    assert out["failed"] == 1.0


def test_single_flight_lock_times_out_and_proceeds_when_held_elsewhere(tmp_path: Any) -> None:
    path = tmp_path / "held.lock"
    outsider = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        assert ev_mod._try_lock(outsider) is True
        started = clock.perf_counter()
        with ev_mod._single_flight(path, 0.3) as locked:
            waited = clock.perf_counter() - started
            assert locked is False
        assert 0.25 <= waited < 5.0
    finally:
        os.close(outsider)
    with ev_mod._single_flight(path, 5.0) as locked:
        assert locked is True


def test_single_flight_lock_serialises_threads(tmp_path: Any) -> None:
    path = tmp_path / "threads.lock"
    inside = {"now": 0, "max": 0}
    guard = threading.Lock()

    def work() -> None:
        with ev_mod._single_flight(path, 30.0):
            with guard:
                inside["now"] += 1
                inside["max"] = max(inside["max"], inside["now"])
            clock.sleep(0.05)
            with guard:
                inside["now"] -= 1

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60.0)
    assert inside == {"now": 0, "max": 1}


def test_single_flight_gives_up_at_once_when_locking_is_unsupported(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unsupported(fd: int) -> bool:
        raise OSError(errno.ENOLCK, "locking is not supported here")

    monkeypatch.setattr(ev_mod, "_try_lock", unsupported)
    started = clock.perf_counter()
    with ev_mod._single_flight(tmp_path / "nolock.lock", 60.0) as locked:
        assert locked is False
    assert clock.perf_counter() - started < 5.0
