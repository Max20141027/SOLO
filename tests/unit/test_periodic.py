from __future__ import annotations

import socket
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
import structlog
from solo.config import SoloConfig
from solo.data.bulk import tables_dir
from solo.models import EventRecord, TargetRecord
from solo.stages.s1_ingest import clean
from solo.stages.s2_detrend import detrend_lightcurve
from solo.stages.s3_search import evidence as ev_mod
from solo.stages.s3_search import periodic as per_mod
from solo.stages.s3_search.periodic import attach_periodic, periodic_comparison

CADENCE_D = 120.0 / 86400.0
SIGMA = 300e-6
T_START = 1325.0
TIC = 90210002
PIMEN_TIC = 261136679
PIMEN_PERIOD_D = 6.2679
PIMEN_EPOCH_BTJD = 1325.504

PERIODIC_KEYS = {
    "tls_period",
    "tls_sde",
    "tls_t0",
    "tls_duration_h",
    "tls_depth_ppm",
    "tls_n_transits_observed",
    "tls_n_epochs_covered",
    "tls_grid_fallback",
    "bls_period",
    "bls_snr",
    "event_in_solution",
    "event_match",
    "event_offset_h",
    "event_duration_ratio",
    "event_depth_ratio",
    "event_chance_match_prob",
    "sde_above_threshold",
    "enough_transits",
    "would_detect",
    "reason",
    "failed",
}
REASONS = {"sde-below-threshold", "event-not-in-solution", "too-few-transits"}


def _grid(n_days: float = 14.0) -> np.ndarray:
    n = round(n_days / CADENCE_D)
    return T_START + CADENCE_D * np.arange(n)


def _noise(t: np.ndarray, seed: int = 1, sigma: float = SIGMA) -> np.ndarray:
    return 1.0 + np.random.default_rng(seed).normal(0.0, sigma, t.size)


def _inject(
    t: np.ndarray, flux: np.ndarray, t0: float, period: float, depth_ppm: float, dur_h: float
) -> np.ndarray:
    out = flux.copy()
    n_first = int(np.ceil((t[0] - t0) / period))
    n_last = int(np.floor((t[-1] - t0) / period))
    for n in range(n_first, n_last + 1):
        out[np.abs(t - (t0 + n * period)) < 0.5 * dur_h / 24.0] -= depth_ppm * 1e-6
    return out


def _event(t0: float, duration_h: float = 3.0, depth_ppm: float = 1500.0, **kw: Any) -> EventRecord:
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
    }
    fields.update(kw)
    return TargetRecord(**fields)


def _seed_limb_darkening_cache(cfg: SoloConfig) -> None:
    rows = [
        {"logg": g, "teff_k": teff, "u1": 0.6 - (teff - 5000.0) / 10000.0, "u2": 0.1}
        for teff in (5000.0, 5500.0, 6000.0, 6500.0)
        for g in (4.0, 4.5, 5.0)
    ]
    pd.DataFrame(rows).to_csv(
        tables_dir(cfg) / "claret2017_tess_ld.csv", index=False, lineterminator="\n"
    )


@pytest.fixture
def offline(cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    _seed_limb_darkening_cache(cfg)
    attempts: list[str] = []

    def refuse(self: socket.socket, *args: Any) -> None:
        attempts.append(f"socket {args}")
        raise ConnectionRefusedError("network access is disabled in unit tests")

    def refuse_request(self: requests.Session, method: str, url: str, **kw: Any) -> None:
        attempts.append(f"{method} {url}")
        raise requests.ConnectionError("network access is disabled in unit tests")

    def refuse_catalogue(*args: Any, **kw: Any) -> None:
        attempts.append("catalogue query")
        raise RuntimeError("catalogue access is disabled in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(requests.Session, "request", refuse_request)
    from astroquery.mast import Catalogs
    from astroquery.vizier import Vizier

    monkeypatch.setattr(Catalogs, "query_criteria", refuse_catalogue)
    monkeypatch.setattr(Vizier, "query_constraints", refuse_catalogue)
    return attempts


def test_injected_periodic_signal_would_be_detected(cfg: SoloConfig, offline: list[str]) -> None:
    t = _grid()
    period, epoch = 3.1, 1326.5
    flux = _inject(t, _noise(t), epoch, period, 1500.0, 3.0)
    event = _event(epoch + 2 * period)
    out = periodic_comparison(t, flux, np.ones(t.size, dtype=bool), event, _target(), cfg)
    assert set(out) >= PERIODIC_KEYS
    assert out["would_detect"] is True
    assert out["event_in_solution"] is True
    assert out["sde_above_threshold"] is True
    assert out["enough_transits"] is True
    assert out["reason"] == "periodic-detectable"
    assert out["tls_period"] == pytest.approx(period, abs=0.05)
    assert out["tls_sde"] >= cfg.periodic.sde_threshold
    assert out["tls_n_transits_observed"] >= 3
    assert out["tls_depth_ppm"] == pytest.approx(1500.0, rel=0.35)
    assert out["tls_duration_h"] == pytest.approx(3.0, rel=0.35)
    assert out["bls_period"] == pytest.approx(period, abs=0.05)
    assert out["bls_snr"] > 10.0
    assert offline == []


def test_single_transit_would_not_be_detected(cfg: SoloConfig, offline: list[str]) -> None:
    t = _grid()
    flux = _noise(t)
    flux[np.abs(t - 1335.0) < 1.5 / 24.0] -= 1500e-6
    event = _event(1335.0)
    out = periodic_comparison(t, flux, np.ones(t.size, dtype=bool), event, _target(), cfg)
    assert out["would_detect"] is False
    assert out["reason"] in REASONS
    assert out["would_detect"] == (
        out["sde_above_threshold"] and out["event_in_solution"] and out["enough_transits"]
    )
    assert offline == []


def test_noise_only_is_not_detected(cfg: SoloConfig, offline: list[str]) -> None:
    t = _grid()
    out = periodic_comparison(
        t, _noise(t, 7), np.ones(t.size, dtype=bool), _event(1335.0), _target(), cfg
    )
    assert out["would_detect"] is False
    assert out["sde_above_threshold"] is False
    assert out["reason"] == "sde-below-threshold"
    assert out["tls_sde"] < cfg.periodic.sde_threshold


def test_pimen_ephemeris_event_is_periodic_detectable(
    cfg: SoloConfig, pimen_lc: Any, offline: list[str]
) -> None:
    det = detrend_lightcurve(pimen_lc, cfg)
    star = _target(tic_id=PIMEN_TIC, teff_k=5992.0, logg=4.359, radius_rsun=1.149, mass_msun=None)
    t0 = PIMEN_EPOCH_BTJD + 3 * PIMEN_PERIOD_D
    event = _event(t0, tic_id=PIMEN_TIC, sector=1, depth_ppm=290.0)
    out = periodic_comparison(pimen_lc.time, det.flux_flat, det.usable, event, star, cfg)
    assert out["tls_sde"] >= cfg.periodic.sde_threshold, out
    assert out["event_in_solution"] is True
    assert out["would_detect"] is True
    assert out["reason"] == "periodic-detectable"
    assert out["tls_period"] == pytest.approx(PIMEN_PERIOD_D, abs=0.03)
    assert out["tls_n_transits_observed"] >= 4
    assert offline == []


def test_event_off_the_solution_is_reported(cfg: SoloConfig, offline: list[str]) -> None:
    t = _grid()
    period, epoch = 3.1, 1326.5
    flux = _inject(t, _noise(t), epoch, period, 1500.0, 3.0)
    stray = _event(epoch + 1.4)
    out = periodic_comparison(t, flux, np.ones(t.size, dtype=bool), stray, _target(), cfg)
    assert out["sde_above_threshold"] is True
    assert out["event_in_solution"] is False
    assert out["would_detect"] is False
    assert out["reason"] == "event-not-in-solution"


@pytest.mark.parametrize("case", ["few", "nan", "unusable", "short", "shape", "flat"])
def test_failures_return_the_minimal_failed_record(
    cfg: SoloConfig, offline: list[str], case: str
) -> None:
    t = _grid(6.0)
    flux = _noise(t)
    usable = np.ones(t.size, dtype=bool)
    if case == "few":
        t, flux, usable = t[:50], flux[:50], usable[:50]
    elif case == "nan":
        flux = np.full(t.size, np.nan)
    elif case == "unusable":
        usable = np.zeros(t.size, dtype=bool)
    elif case == "short":
        t = T_START + np.linspace(0.0, 0.3, 400)
        flux = _noise(t)
        usable = np.ones(t.size, dtype=bool)
    elif case == "shape":
        flux = flux[:-1]
    elif case == "flat":
        flux = np.ones(t.size)
    out = periodic_comparison(t, flux, usable, _event(T_START + 3.0), _target(), cfg)
    assert set(out) == {"would_detect", "failed", "reason"}
    assert out["would_detect"] is False
    assert out["failed"] is True
    assert isinstance(out["reason"], str) and out["reason"].startswith("failed: ")
    assert len(out["reason"]) <= 130


def test_tls_exception_is_reported_as_failure(
    cfg: SoloConfig, offline: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("tls exploded")

    monkeypatch.setattr(per_mod, "_run_tls", boom)
    t = _grid(6.0)
    out = periodic_comparison(
        t, _noise(t), np.ones(t.size, dtype=bool), _event(1330.0), _target(), cfg
    )
    assert out == {
        "would_detect": False,
        "failed": True,
        "reason": "failed: ValueError: tls exploded",
    }


def _fake_tls(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "period": 3.0,
        "SDE": 14.0,
        "T0": 1326.0,
        "duration": 0.125,
        "depth": 0.9985,
        "transit_times": [1326.0, 1329.0, 1332.0, 1335.0],
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _FakeSearch:
    def __init__(self) -> None:
        self.result = _fake_tls()
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, t: Any, y: Any, dy: Any, ld: Any, stellar: Any, cfg: Any, n_threads: int
    ) -> Any:
        self.calls.append({"n_threads": n_threads, "ld": ld, "stellar": stellar, "n": t.size})
        return self.result


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> _FakeSearch:
    fake = _FakeSearch()
    monkeypatch.setattr(per_mod, "_run_tls", fake)
    monkeypatch.setattr(per_mod, "_run_bls", lambda t, y, dy, cfg: (3.01, 21.0))
    return fake


FAKE_EPOCHS = (1326.0, 1329.0, 1332.0, 1335.0)


def _dip_at(t: np.ndarray, flux: np.ndarray, centre: float, depth_ppm: float, dur_h: float) -> None:
    flux[np.abs(t - centre) < 0.5 * dur_h / 24.0] -= depth_ppm * 1e-6


def _fake_inputs(
    n_days: float = 12.0,
    epochs: tuple[float, ...] = FAKE_EPOCHS,
    depth_ppm: float = 1500.0,
    dur_h: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = _grid(n_days)
    flux = _noise(t)
    for epoch in epochs:
        _dip_at(t, flux, epoch, depth_ppm, dur_h)
    return t, flux, np.ones(t.size, dtype=bool)


def test_three_conditions_are_stored_separately(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs()

    def run(event_t0: float, **tls: Any) -> dict[str, Any]:
        fake_search.result = _fake_tls(**tls)
        return dict(periodic_comparison(t, flux, usable, _event(event_t0), _target(), cfg))

    good = run(1329.0)
    assert good["would_detect"] is True and good["reason"] == "periodic-detectable"
    assert good["tls_depth_ppm"] == pytest.approx(1500.0)
    assert good["tls_duration_h"] == pytest.approx(3.0)
    assert good["bls_period"] == 3.01 and good["bls_snr"] == 21.0
    assert good["tls_n_transits_observed"] == 4.0

    weak = run(1329.0, SDE=cfg.periodic.sde_threshold - 0.1)
    assert (weak["sde_above_threshold"], weak["event_in_solution"], weak["enough_transits"]) == (
        False,
        True,
        True,
    )
    assert weak["would_detect"] is False and weak["reason"] == "sde-below-threshold"

    edge = run(1329.0, SDE=cfg.periodic.sde_threshold)
    assert edge["sde_above_threshold"] is True and edge["would_detect"] is True

    elsewhere = run(1330.5)
    assert (elsewhere["sde_above_threshold"], elsewhere["event_in_solution"]) == (True, False)
    assert elsewhere["reason"] == "event-not-in-solution"

    boundary = run(1329.0 + cfg.periodic.match_tolerance_durations * 3.0 / 24.0 * 0.99)
    assert boundary["event_in_solution"] is True
    beyond = run(1329.0 + cfg.periodic.match_tolerance_durations * 3.0 / 24.0 * 1.05)
    assert beyond["event_in_solution"] is False

    single = run(1329.0, transit_times=[1329.0])
    assert single["tls_n_transits_observed"] == 1.0
    assert single["enough_transits"] is False
    assert single["would_detect"] is False and single["reason"] == "too-few-transits"

    both = run(1330.5, SDE=2.0, transit_times=[1329.0])
    assert both["reason"] == "sde-below-threshold"
    assert both["enough_transits"] is False and both["event_in_solution"] is False


def test_no_solution_from_tls_is_a_failure(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs()
    fake_search.result = _fake_tls(period=float("nan"), SDE=0.0)
    out = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert out["would_detect"] is False
    assert str(out["reason"]).startswith("failed: ")


def test_search_receives_threads_limb_darkening_and_stellar_priors(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs()
    star = _target(radius_rsun=0.6, mass_msun=0.65, teff_k=5500.0, logg=4.5)
    periodic_comparison(t, flux, usable, _event(1329.0), star, cfg, n_threads=3)
    call = fake_search.calls[0]
    assert call["n_threads"] == 3
    assert call["stellar"].r_star == 0.6 and call["stellar"].m_star == 0.65
    assert call["ld"][0] == pytest.approx(0.6 - 0.05)
    assert call["n"] < t.size
    assert offline == []


def test_bls_failure_leaves_the_tls_result_intact(
    cfg: SoloConfig,
    offline: list[str],
    fake_search: _FakeSearch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(per_mod, "_run_bls", lambda t, y, dy, cfg: (None, None))
    t, flux, usable = _fake_inputs()
    out = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert out["bls_period"] is None and out["bls_snr"] is None
    assert out["would_detect"] is True


def test_attach_periodic_shares_one_search_per_detrend(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    lc, det = _built_light_curve(
        cfg, _inject(_grid(12.0), _noise(_grid(12.0)), 1326.0, 3.0, 1500.0, 3.0)
    )
    other = det.model_copy(update={"scale_band_h": (4.0, 12.0)})
    first = _event(1329.0)
    second = _event(1332.0, event_id=f"{TIC}-S001-02", rank_in_star=2)
    third = _event(1335.0, event_id=f"{TIC}-S001-03", rank_in_star=3, scale_band_h=(4.0, 12.0))
    events = [first, second, third]
    out = attach_periodic(events, lc, [det, other], _target(), cfg, n_threads=2)
    searches = fake_search.calls
    assert len(searches) == 2
    assert all(c["n_threads"] == 2 for c in searches)
    assert [e.event_id for e in out] == [e.event_id for e in events]
    assert all(o is not e for o, e in zip(out, events, strict=True))
    assert all(e.periodic == {} for e in events)
    assert all(set(o.periodic) >= PERIODIC_KEYS for o in out)
    assert out[0].periodic["event_in_solution"] is True
    assert out[1].periodic["event_in_solution"] is True


def test_attach_periodic_validates_inputs(cfg: SoloConfig, offline: list[str]) -> None:
    lc, det = _built_light_curve(cfg, _noise(_grid(12.0)))
    assert attach_periodic([], lc, [det], _target(), cfg) == []
    short = det.model_copy(update={"usable": det.usable[:-1]})
    with pytest.raises(ValueError):
        attach_periodic([_event(1330.0)], lc, [short], _target(), cfg)
    with pytest.raises(ValueError):
        attach_periodic([_event(1330.0)], lc, [], _target(), cfg)


def test_attach_periodic_matches_the_single_event_call(cfg: SoloConfig, offline: list[str]) -> None:
    t = _grid(12.0)
    flux = _inject(t, _noise(t, 4), 1326.5, 3.1, 1500.0, 3.0)
    lc, det = _built_light_curve(cfg, flux)
    event = _event(1326.5 + 2 * 3.1)
    out = attach_periodic([event], lc, [det], _target(), cfg)
    direct = periodic_comparison(lc.time, det.flux_flat, det.usable, event, _target(), cfg)
    assert out[0].periodic == direct
    assert out[0].periodic["would_detect"] is True


def _built_light_curve(cfg: SoloConfig, flux: np.ndarray) -> Any:
    t = T_START + CADENCE_D * np.arange(flux.size)
    level = 3000.0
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


def test_bin_lightcurve_averages_cadences_in_time_bins() -> None:
    t = np.arange(20) * CADENCE_D
    y = np.arange(20, dtype=float)
    tb, yb, counts = per_mod._bin_lightcurve(t, y, 5 * CADENCE_D)
    assert counts.tolist() == [5.0, 5.0, 5.0, 5.0]
    assert yb.tolist() == [2.0, 7.0, 12.0, 17.0]
    assert tb == pytest.approx(t.reshape(4, 5).mean(axis=1))
    gappy = np.concatenate([t[:5], t[15:]])
    _, _, c2 = per_mod._bin_lightcurve(gappy, np.zeros(gappy.size), 5 * CADENCE_D)
    assert c2.sum() == gappy.size


def test_epoch_coverage_ignores_transits_in_gaps_and_partial_edges() -> None:
    t = np.arange(0.0, 10.0, CADENCE_D)
    keep = ~((t > 3.0) & (t < 5.0))
    t = t[keep]
    y = np.ones(t.size)
    times = np.array([1.0, 4.0, 6.0, 10.03, 20.0])
    covered, _, _ = per_mod._epoch_dips(times, t, y, 0.125, 5.0, CADENCE_D, SIGMA)
    assert covered.tolist() == [True, False, True, False, False]
    empty, _, _ = per_mod._epoch_dips(np.array([]), t, y, 0.125, 5.0, CADENCE_D, SIGMA)
    assert empty.size == 0
    none, _, _ = per_mod._epoch_dips(times, t, y, 0.0, 5.0, CADENCE_D, SIGMA)
    assert not none.any()


def test_stellar_priors_fall_back_and_stay_consistent() -> None:
    bare = per_mod._stellar_priors(_target(radius_rsun=None, mass_msun=None, logg=None))
    assert (bare.r_star, bare.m_star) == (1.0, 1.0)
    from_logg = per_mod._stellar_priors(_target(mass_msun=None, radius_rsun=1.149, logg=4.359))
    assert from_logg.m_star == pytest.approx(1.1, rel=0.05)
    radius_only = per_mod._stellar_priors(_target(mass_msun=None, logg=None, radius_rsun=0.3))
    assert radius_only.m_star == pytest.approx(0.3)
    giant = per_mod._stellar_priors(_target(radius_rsun=12.0, mass_msun=1.5))
    for p in (bare, from_logg, radius_only, giant):
        assert 0.0 < p.r_min <= p.r_star <= p.r_max
        assert 0.0 < p.m_min <= p.m_star <= p.m_max


def _single_dip_result(
    cfg: SoloConfig,
    t: np.ndarray,
    flux: np.ndarray,
    usable: np.ndarray,
    t_dip: float,
    depth_ppm: float,
    dur_h: float,
    star: TargetRecord,
    **event_kw: Any,
) -> dict[str, Any]:
    event = _event(t_dip, duration_h=dur_h, depth_ppm=depth_ppm, **event_kw)
    return dict(periodic_comparison(t, flux, usable, event, star, cfg))


def test_single_deep_transit_is_not_periodic_detectable(
    cfg: SoloConfig, offline: list[str]
) -> None:
    t = _grid(27.4)
    flux = _noise(t, 5)
    _dip_at(t, flux, 1338.0, 50000.0, 4.0)
    out = _single_dip_result(
        cfg, t, flux, np.ones(t.size, dtype=bool), 1338.0, 50000.0, 4.0, _target()
    )
    assert out["tls_sde"] >= cfg.periodic.sde_threshold
    assert out["event_in_solution"] is True
    assert out["would_detect"] is False
    assert out["reason"] == "too-few-transits"
    assert out["enough_transits"] is False
    assert out["tls_n_transits_observed"] == 1.0
    assert out["tls_n_epochs_covered"] >= 2.0
    assert offline == []


def test_single_dip_in_real_noise_is_not_periodic_detectable(
    cfg: SoloConfig, pimen_lc: Any, offline: list[str]
) -> None:
    det = detrend_lightcurve(pimen_lc, cfg)
    star = _target(tic_id=PIMEN_TIC, teff_k=5992.0, logg=4.359, radius_rsun=1.149, mass_msun=None)
    flux = det.flux_flat.copy()
    flux[np.abs(pimen_lc.time - 1340.0) < 1.5 / 24.0] *= 1.0 - 3000e-6
    out = _single_dip_result(
        cfg, pimen_lc.time, flux, det.usable, 1340.0, 3000.0, 3.0, star, tic_id=PIMEN_TIC
    )
    assert out["tls_sde"] >= cfg.periodic.sde_threshold
    assert out["would_detect"] is False
    assert out["reason"] == "too-few-transits"
    assert out["tls_n_transits_observed"] == 1.0


def test_periodic_signal_with_one_transit_in_a_gap_is_counted_correctly(
    cfg: SoloConfig, offline: list[str]
) -> None:
    t = _grid()
    period, epoch = 3.1, 1326.5
    flux = _inject(t, _noise(t), epoch, period, 1500.0, 3.0)
    keep = ~((t > epoch + 2 * period - 0.4) & (t < epoch + 2 * period + 0.4))
    out = periodic_comparison(
        t[keep],
        flux[keep],
        np.ones(int(keep.sum()), dtype=bool),
        _event(epoch + 3 * period),
        _target(),
        cfg,
    )
    assert out["tls_period"] == pytest.approx(period, abs=0.05)
    assert out["tls_n_epochs_covered"] == out["tls_n_transits_observed"]
    assert out["tls_n_transits_observed"] == 4.0
    assert out["would_detect"] is True


def test_epoch_dips_separate_a_real_dip_from_an_empty_epoch() -> None:
    t = _grid(27.4)
    flux = _noise(t, 3)
    _dip_at(t, flux, 1332.0, 50000.0, 3.0)
    times = np.array([1332.0, 1345.2])
    covered, depth, snr = per_mod._epoch_dips(times, t, flux, 0.125, 13.2, CADENCE_D, SIGMA)
    assert covered.tolist() == [True, True]
    assert depth[0] == pytest.approx(50000e-6, rel=0.05)
    assert abs(depth[1]) < 4.0 * SIGMA / np.sqrt(90.0)
    assert snr[0] > 100.0 and abs(snr[1]) < 4.0
    counts = per_mod._count_dip_epochs(times, t, flux, 0.125, 13.2, CADENCE_D, 27000e-6, SIGMA)
    assert counts == (2, 1)


def test_dip_epochs_need_half_the_fitted_depth_and_a_signal_to_noise_floor() -> None:
    t = _grid(27.4)
    times = np.array([1330.0, 1335.0, 1340.0, 1345.0])
    sigma = 1000e-6
    flux = _noise(t, 4, sigma)
    for centre, depth in zip(times, (1000.0, 700.0, 300.0, 0.0), strict=True):
        _dip_at(t, flux, float(centre), depth, 3.0)
    counts = per_mod._count_dip_epochs(times, t, flux, 0.125, 5.0, CADENCE_D, 1000e-6, sigma)
    assert counts == (4, 2)
    assert per_mod._count_dip_epochs(times, t, flux, 0.125, 5.0, CADENCE_D, 0.0, sigma) == (4, 0)

    quiet = _noise(t, 4, 300e-6)
    noisy = _noise(t, 4, 4000e-6)
    for arr in (quiet, noisy):
        _dip_at(t, arr, 1335.0, 300.0, 3.0)
    one = np.array([1335.0])
    assert per_mod._count_dip_epochs(one, t, quiet, 0.125, 5.0, CADENCE_D, 400e-6, 300e-6) == (1, 1)
    assert per_mod._count_dip_epochs(one, t, noisy, 0.125, 5.0, CADENCE_D, 400e-6, 4000e-6) == (
        1,
        0,
    )


def test_dip_epochs_inside_gaps_are_not_covered() -> None:
    t = _grid(27.4)
    flux = _noise(t, 5)
    for centre in (1330.0, 1340.0):
        _dip_at(t, flux, centre, 2000.0, 3.0)
    keep = ~((t > 1334.0) & (t < 1337.0))
    times = np.array([1330.0, 1335.5, 1340.0])
    counts = per_mod._count_dip_epochs(
        times, t[keep], flux[keep], 0.125, 5.0, CADENCE_D, 2000e-6, SIGMA
    )
    assert counts == (2, 2)


def _short_period_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = _grid(27.4)
    flux = _noise(t, 8)
    train = 1325.3 + np.arange(28.0)
    for epoch in train:
        _dip_at(t, flux, float(epoch), 3000.0, 1.5)
    _dip_at(t, flux, 1338.43, 2000.0, 12.0)
    return t, flux, np.ones(t.size, dtype=bool), train


def _short_period_tls(train: np.ndarray) -> SimpleNamespace:
    return _fake_tls(
        period=1.0,
        SDE=36.2,
        T0=1325.3,
        duration=1.692 / 24.0,
        depth=1.0 - 3127e-6,
        transit_times=list(train),
    )


def test_short_period_solution_does_not_claim_an_unrelated_long_event(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable, train = _short_period_inputs()
    fake_search.result = _short_period_tls(train)
    event = _event(1338.43, duration_h=12.0, depth_ppm=2000.0)
    out = periodic_comparison(t, flux, usable, event, _target(), cfg)
    assert out["sde_above_threshold"] is True and out["enough_transits"] is True
    assert out["would_detect"] is False
    assert out["event_in_solution"] is False
    assert out["reason"] == "event-not-in-solution"
    assert out["tls_n_transits_observed"] >= 20.0
    assert out["event_match"] == "period-too-short"
    assert out["event_chance_match_prob"] == 1.0
    assert out["event_offset_h"] == pytest.approx(3.12, abs=0.01)
    assert out["event_duration_ratio"] == pytest.approx(12.0 / 1.692, rel=1e-3)


def test_short_period_solution_still_matches_an_event_on_its_own_signal(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable, train = _short_period_inputs()
    fake_search.result = _short_period_tls(train)
    event = _event(float(train[5]) + 0.01, duration_h=1.5, depth_ppm=3000.0)
    out = periodic_comparison(t, flux, usable, event, _target(), cfg)
    assert out["event_in_solution"] is True and out["event_match"] == "ok"
    assert out["would_detect"] is True and out["reason"] == "periodic-detectable"
    assert out["event_chance_match_prob"] == pytest.approx(2.0 * 1.5 / 24.0)


@pytest.mark.parametrize(
    ("t0", "duration_h", "depth_ppm", "match"),
    [
        (1330.0, 6.0, 3000.0, "ok"),
        (1330.0, 18.0, 3000.0, "ok"),
        (1330.0, 20.0, 3000.0, "duration-mismatch"),
        (1330.0, 2.4, 3000.0, "ok"),
        (1330.0, 1.0, 3000.0, "duration-mismatch"),
        (1330.0, 6.0, 11000.0, "ok"),
        (1330.0, 6.0, 13000.0, "depth-mismatch"),
        (1330.0, 6.0, 800.0, "ok"),
        (1330.0, 6.0, 700.0, "depth-mismatch"),
        (1330.0, 30.0, 3000.0, "period-too-short"),
        (1331.0, 6.0, 3000.0, "offset"),
    ],
)
def test_event_match_requires_comparable_duration_and_depth(
    cfg: SoloConfig,
    offline: list[str],
    fake_search: _FakeSearch,
    t0: float,
    duration_h: float,
    depth_ppm: float,
    match: str,
) -> None:
    t, flux, usable = _fake_inputs(epochs=(1326.0, 1330.0, 1334.0), depth_ppm=3000.0, dur_h=6.0)
    fake_search.result = _fake_tls(
        period=4.0,
        T0=1326.0,
        duration=6.0 / 24.0,
        depth=1.0 - 3000e-6,
        transit_times=[1326.0, 1330.0, 1334.0],
    )
    event = _event(t0, duration_h=duration_h, depth_ppm=depth_ppm)
    out = periodic_comparison(t, flux, usable, event, _target(), cfg)
    assert out["would_detect"] is (match == "ok")
    assert out["event_in_solution"] is (match == "ok")
    assert out["event_match"] == match
    if match != "ok":
        assert out["reason"] == "event-not-in-solution"


def test_long_duration_periodic_event_is_still_detectable(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t = _grid(27.4)
    flux = _noise(t, 6)
    for epoch in (1328.0, 1338.0, 1348.0):
        _dip_at(t, flux, epoch, 3000.0, 12.0)
    fake_search.result = _fake_tls(
        period=10.0,
        T0=1328.0,
        duration=0.5,
        depth=1.0 - 3000e-6,
        transit_times=[1328.0, 1338.0, 1348.0],
    )
    out = periodic_comparison(
        t, flux, np.ones(t.size, dtype=bool), _event(1338.0, 12.0, 3000.0), _target(), cfg
    )
    assert out["tls_n_transits_observed"] == 3.0
    assert out["event_match"] == "ok" and out["would_detect"] is True


def test_epoch_without_a_dip_is_not_an_observed_transit(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs(epochs=(1329.0,))
    fake_search.result = _fake_tls(transit_times=[1329.0, 1332.0])
    out = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert out["tls_n_epochs_covered"] == 2.0
    assert out["tls_n_transits_observed"] == 1.0
    assert out["enough_transits"] is False
    assert out["would_detect"] is False
    assert out["reason"] == "too-few-transits"


def test_giant_stars_keep_the_requested_period_grid(cfg: SoloConfig) -> None:
    import warnings

    from transitleastsquares.grid import period_grid

    giant = per_mod._stellar_priors(_target(radius_rsun=8.0, mass_msun=1.5))
    radius = per_mod._grid_radius(giant, 27.4, cfg)
    assert radius < giant.r_star
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid = period_grid(
            radius,
            giant.m_star,
            27.4,
            period_min=cfg.periodic.period_min_d,
            period_max=27.4,
            oversampling_factor=cfg.periodic.oversampling_factor,
            n_transits_min=1,
        )
    assert grid.size >= 100 and float(grid.max()) > 0.9 * 27.4
    sun = per_mod._stellar_priors(_target())
    assert per_mod._grid_radius(sun, 27.4, cfg) == sun.r_star
    subgiant = per_mod._stellar_priors(_target(radius_rsun=4.0, mass_msun=1.2))
    assert per_mod._grid_radius(subgiant, 13.0, cfg) < 4.0


def test_tls_receives_the_corrected_grid_radius(
    cfg: SoloConfig, offline: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import transitleastsquares

    captured: dict[str, Any] = {}

    class _Model:
        def __init__(self, t: Any, y: Any, dy: Any, verbose: bool = False) -> None:
            pass

        def power(self, **kwargs: Any) -> SimpleNamespace:
            captured.update(kwargs)
            return _fake_tls()

    monkeypatch.setattr(transitleastsquares, "transitleastsquares", _Model)
    monkeypatch.setattr(per_mod, "_run_bls", lambda t, y, dy, cfg: (None, None))
    t, flux, usable = _fake_inputs(27.4)
    periodic_comparison(
        t, flux, usable, _event(1329.0), _target(radius_rsun=8.0, mass_msun=1.5), cfg
    )
    assert captured["R_star"] < 7.0
    assert captured["R_star_max"] >= 12.0
    assert captured["M_star"] == 1.5


def test_fallback_period_grid_is_flagged(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs(27.4)
    fake_search.result = _fake_tls(periods=np.linspace(0.6, 13.7, 500))
    flagged = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert flagged["tls_grid_fallback"] is True
    fake_search.result = _fake_tls(periods=np.linspace(0.6, 27.2, 500))
    native = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert native["tls_grid_fallback"] is False
    fake_search.result = _fake_tls()
    unknown = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert unknown["tls_grid_fallback"] is False


def test_swallowed_tls_errors_are_logged_with_a_traceback(
    cfg: SoloConfig, offline: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("tls exploded")

    monkeypatch.setattr(per_mod, "_run_tls", boom)
    t = _grid(6.0)
    with structlog.testing.capture_logs() as logs:
        out = periodic_comparison(
            t, _noise(t), np.ones(t.size, dtype=bool), _event(1330.0), _target(), cfg
        )
    entries = [e for e in logs if e["event"] == "periodic search failed"]
    assert len(entries) == 1
    assert entries[0]["log_level"] == "warning" and entries[0]["exc_info"]
    assert out["failed"] is True and out["would_detect"] is False


def test_failures_are_distinguishable_from_not_detectable(
    cfg: SoloConfig, offline: list[str], fake_search: _FakeSearch
) -> None:
    t, flux, usable = _fake_inputs()
    fake_search.result = _fake_tls(SDE=2.0)
    weak = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert weak["would_detect"] is False and weak["failed"] is False
    assert weak["reason"] == "sde-below-threshold"
    fake_search.result = _fake_tls(period=float("nan"), SDE=0.0)
    broken = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert broken["would_detect"] is False and broken["failed"] is True


def test_cold_limb_darkening_cache_is_fetched_once_by_the_periodic_comparison(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch, fake_search: _FakeSearch
) -> None:
    attempts: list[str] = []

    class _Down:
        def post(self, url: str, data: Any = None, timeout: Any = None) -> Any:
            attempts.append(url)
            raise requests.ConnectionError("down")

    monkeypatch.setattr(ev_mod, "new_session", lambda: _Down())
    t, flux, usable = _fake_inputs()
    first = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    second = periodic_comparison(t, flux, usable, _event(1329.0), _target(), cfg)
    assert first["failed"] is False and second["failed"] is False
    assert first["would_detect"] is True
    assert len(attempts) == 1
    assert not list(tables_dir(cfg).glob("*.tmp"))


def test_radius_only_stars_share_the_evidence_mass_estimate() -> None:
    for radius in (0.1, 0.3, 1.0, 1.4, 3.0, 12.0):
        star = per_mod._stellar_priors(_target(mass_msun=None, logg=None, radius_rsun=radius))
        assert star.m_star == ev_mod.radius_only_mass(radius)
