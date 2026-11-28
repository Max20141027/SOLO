from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from solo.config import SapConcordanceVetConfig, SoloConfig
from solo.models import EventRecord
from solo.stages.s4_vetting import background
from solo.stages.s4_vetting.background import (
    TEST_BKG_EXCURSION,
    TEST_SAP_CONCORDANCE,
    WideFit,
    _strict_status,
    background_rows,
    bkg_excursion,
    measure_excursion,
    sap_concordance,
)

START = 1325.0
T0 = START + 3.0
DURATION_H = 3.5
FLUX = 20000.0
BKG = 500.0
CROWD = 0.8
FLFRAC = 0.9
H = 1.0 / 24.0

BULK_GLOB = "D:/SOLO_data/cache/bulk/s0002/*0000000069818173*_lc.fits"


def _event(
    t0: float = T0, duration_h: float = DURATION_H, event_id: str = "42-S001-01"
) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        tic_id=42,
        sector=1,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=1000.0,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=10.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.2,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def _axis(cadence_s: float = 120.0, days: float = 6.0, start: float = START) -> np.ndarray:
    n = round(days * 86400.0 / cadence_s)
    return start + cadence_s / 86400.0 * np.arange(n)


def _box(time: np.ndarray, t0: float = T0, duration_h: float = DURATION_H) -> np.ndarray:
    return (np.abs(time - t0) <= duration_h / 48.0).astype(np.float64)


def _noisy(time: np.ndarray, level: float, sigma: float, seed: int) -> np.ndarray:
    return level + np.random.default_rng(seed).normal(0.0, sigma, time.size)


def _curves(
    time: np.ndarray, flux_sigma: float = 5.0, bkg_sigma: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    return _noisy(time, FLUX, flux_sigma, 1), _noisy(time, BKG, bkg_sigma, 2)


def _pdcsap(sap: np.ndarray) -> np.ndarray:
    return (sap - (1.0 - CROWD) * float(np.median(sap))) / FLFRAC


def test_mirror_artifact_fails_with_plain_note() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 52.0 * _box(t)
    bkg = bkg + 55.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.test == TEST_BKG_EXCURSION
    assert res.tier == 0
    assert res.status == "fail"
    assert res.metrics["reason"] == "bkg_mirror"
    assert res.metrics["nside"] == 2
    assert 0.9 < float(res.metrics["r"] or 0.0) < 1.2
    assert float(res.metrics["zBKG"] or 0.0) > 20.0
    assert abs(float(res.metrics["dRAW"] or 0.0)) < 3.0
    assert "mirrors a rise in the sky-background estimate" in res.note
    assert "so the star itself did not dim" in res.note
    assert "the background went up by 55 e/s while the flux went down by 5" in res.note


def test_background_drop_larger_than_the_dip_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 10.0 * _box(t)
    bkg = bkg - 40.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "bkg_dominated_neg"


def test_real_transit_with_flat_background_passes() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 50.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "pass"
    assert res.metrics["reason"] == "clean"
    assert abs(float(res.metrics["dBKG"] or 0.0)) < 3.0
    assert math.isclose(float(res.metrics["dFLUX"] or 0.0), -50.0, abs_tol=3.0)
    assert res.metrics["mirror_excluded_2sig"] is True
    assert "no sign of a background artifact" in res.note


def test_partial_mirror_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 50.0 * _box(t)
    bkg = bkg + 16.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "partial_mirror"
    assert "part of the dip may mirror a rise" in res.note


def test_background_dominated_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 5.0 * _box(t)
    bkg = bkg + 80.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "bkg_dominated_pos"
    assert "times the" in res.note


def test_no_sap_dip_with_background_move_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap + 3.0 * _box(t)
    bkg = bkg + 30.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "no_sap_dip_bkg_moves"


def test_no_sap_dip_quiet_background_passes() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap + 3.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "pass"
    assert res.metrics["reason"] == "no_sap_dip"
    assert res.metrics["r"] is None


def test_one_sided_baseline_still_tests() -> None:
    t = _axis(start=T0 - 2.0 * H)
    sap, bkg = _curves(t)
    sap = sap - 50.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.metrics["nside"] == 1
    assert res.status == "pass"
    sap2, bkg2 = _curves(t)
    sap2 = sap2 - 52.0 * _box(t)
    bkg2 = bkg2 + 55.0 * _box(t)
    res2 = bkg_excursion(_event(), t, sap2, bkg2)
    assert res2.metrics["nside"] == 1
    assert res2.status == "fail"


def test_window_gap_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    keep = np.abs(t - T0) > 1.0 * H
    res = bkg_excursion(_event(), t[keep], sap[keep], bkg[keep])
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "window_gap"
    assert "window" in res.note


def test_baseline_gap_is_uncertain() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    dist = np.abs(t - T0)
    keep = (dist <= 2.7 * H) | (dist > 13.0 * H)
    res = bkg_excursion(_event(), t[keep], sap[keep], bkg[keep])
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "baseline_gap"


def test_quality_flags_remove_window_cadences() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    quality = np.zeros(t.size, dtype=np.int32)
    quality[np.abs(t - T0) <= 1.5 * H] = 4096
    res = bkg_excursion(_event(), t, sap, bkg, quality)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "window_gap"
    ok = bkg_excursion(_event(), t, sap, bkg, np.zeros(t.size, dtype=np.int32))
    assert ok.metrics["reason"] != "window_gap"


def test_noisy_background_passes_with_low_power_note() -> None:
    t = _axis()
    sap, bkg = _curves(t, bkg_sigma=200.0)
    sap = sap - 30.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert res.status == "pass"
    assert res.metrics["mirror_excluded_2sig"] is False
    assert float(res.metrics["r_upper95"] or 0.0) > background.LOW_POWER_R_UPPER
    assert "too noisy to exclude" in res.note


def test_missing_background_column_is_not_run() -> None:
    t = _axis()
    sap, _ = _curves(t)
    res = bkg_excursion(_event(), t, sap, None)
    assert res.status == "not_run"
    assert "SAP_BKG" in res.note


def test_all_nan_background_is_uncertain_no_bkg() -> None:
    t = _axis()
    sap, _ = _curves(t)
    res = bkg_excursion(_event(), t, sap, np.full(t.size, np.nan))
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "no_bkg"


def test_missing_flux_and_bad_timing_are_not_run() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    assert bkg_excursion(_event(), t, None, bkg).status == "not_run"
    assert bkg_excursion(_event(duration_h=0.0), t, sap, bkg).status == "not_run"
    assert bkg_excursion(_event(), t[:0], sap[:0], bkg[:0]).status == "not_run"


def _edge_curves(t: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
    sap = _noisy(t, FLUX, 1.0, 7) - 5.0 * _box(t, t0)
    bkg = _noisy(t, BKG, 600.0, 8)
    return sap, bkg


def test_edge_ramp_flags_noisy_background_near_data_edge_only() -> None:
    results = {}
    for name, t in (
        ("near", _axis(days=6.0, start=T0 - 20.0 * H)),
        ("far", _axis(days=8.0, start=T0 - 4.0)),
    ):
        sap, bkg = _edge_curves(t, T0)
        results[name] = bkg_excursion(_event(), t, sap, bkg)
    near, far = results["near"], results["far"]
    assert near.status == "uncertain"
    assert near.metrics["reason"] == "edge_ramp"
    assert near.metrics["edge_kind"] == "start"
    assert float(near.metrics["bkg_swing_ratio"] or 0.0) > background.EDGE_SWING_FACTOR
    assert "ramps" in near.note
    assert far.status == "pass"
    assert float(far.metrics["bkg_swing_ratio"] or 0.0) > background.EDGE_SWING_FACTOR
    assert float(far.metrics["edge_margin_h"] or 0.0) > background.EDGE_NEAR_H


def test_edge_ramp_applies_after_a_gap_and_at_an_orbit_end() -> None:
    first = _axis(days=3.0, start=START)
    second = _axis(days=3.0, start=START + 4.0)
    t = np.concatenate([first, second])
    t0_start = START + 4.0 + 18.0 * H
    sap, bkg = _edge_curves(t, t0_start)
    after_gap = bkg_excursion(_event(t0=t0_start), t, sap, bkg)
    assert after_gap.metrics["edge_kind"] == "start"
    assert after_gap.metrics["reason"] == "edge_ramp"
    t0_end = float(t[-1]) - 15.0 * H
    sap, bkg = _edge_curves(t, t0_end)
    end = bkg_excursion(_event(t0=t0_end), t, sap, bkg)
    assert end.metrics["edge_kind"] == "end"
    assert end.metrics["reason"] == "edge_ramp"


def test_edge_ramp_never_overrides_a_quiet_background() -> None:
    t = _axis(days=6.0, start=T0 - 20.0 * H)
    sap, bkg = _curves(t)
    sap = sap - 50.0 * _box(t)
    res = bkg_excursion(_event(), t, sap, bkg)
    assert float(res.metrics["edge_margin_h"] or 99.0) <= background.EDGE_NEAR_H
    assert res.status == "pass"


def test_20_second_cadence() -> None:
    t = _axis(cadence_s=20.0, days=3.0)
    t0 = START + 1.5
    sap, bkg = _curves(t, flux_sigma=12.0, bkg_sigma=7.0)
    mirrored = bkg_excursion(_event(t0=t0), t, sap - 52.0 * _box(t, t0), bkg + 55.0 * _box(t, t0))
    assert mirrored.status == "fail"
    assert mirrored.metrics["reason"] == "bkg_mirror"
    assert mirrored.metrics["nwin"] == int(np.sum(_box(t, t0)))
    assert float(mirrored.metrics["nwin"] or 0) > 500
    real = bkg_excursion(_event(t0=t0), t, sap - 52.0 * _box(t, t0), bkg)
    assert real.status == "pass"
    gap = np.abs(t - t0) > 1.0 * H
    short = bkg_excursion(_event(t0=t0), t[gap], sap[gap], bkg[gap])
    assert short.metrics["reason"] == "window_gap"


def test_unsorted_input_gives_the_same_verdict() -> None:
    t = _axis()
    sap, bkg = _curves(t)
    sap = sap - 52.0 * _box(t)
    bkg = bkg + 55.0 * _box(t)
    order = np.random.default_rng(5).permutation(t.size)
    ref = bkg_excursion(_event(), t, sap, bkg)
    shuffled = bkg_excursion(_event(), t[order], sap[order], bkg[order])
    assert shuffled.status == ref.status == "fail"
    assert shuffled.metrics["dBKG"] == pytest.approx(ref.metrics["dBKG"])
    pdc = _pdcsap(sap)
    a = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD)
    b = sap_concordance(_event(), t[order], sap[order], pdc[order], crowdsap=CROWD)
    assert a.metrics["depth_sap_ppm"] == pytest.approx(b.metrics["depth_sap_ppm"])


def test_measure_excursion_recovers_injected_depth_on_a_slope() -> None:
    t = _axis()
    y = 100.0 + 4.0 * (t - T0) - 7.0 * _box(t) + np.random.default_rng(3).normal(0.0, 1.0, t.size)
    out = measure_excursion(t, {"y": y}, T0, DURATION_H)
    assert out.status == "ok"
    assert out.nside == 2
    fit = out.fits["y"]
    assert math.isclose(fit.delta, -7.0, abs_tol=0.5)
    assert fit.sigma < 0.5
    assert out.cad_d == pytest.approx(120.0 / 86400.0)


def test_sap_concordance_passes_when_both_products_show_the_dip() -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap - CROWD * FLUX * 0.01 * _box(t)
    res = sap_concordance(_event(), t, sap, _pdcsap(sap), crowdsap=CROWD)
    assert res.test == TEST_SAP_CONCORDANCE
    assert res.tier == 0
    assert res.status == "pass"
    assert math.isclose(float(res.metrics["depth_sap_ppm"] or 0.0), 10000.0, rel_tol=0.1)
    assert math.isclose(float(res.metrics["depth_pdcsap_ppm"] or 0.0), 10000.0, rel_tol=0.1)
    assert math.isclose(float(res.metrics["ratio"] or 0.0), 1.0, abs_tol=0.1)
    assert float(res.metrics["sigma_sap_ppm"] or 0.0) > 0.0
    assert float(res.metrics["sigma_pdcsap_ppm"] or 0.0) > 0.0
    assert "present in both products" in res.note


def test_sap_concordance_fails_for_a_pdcsap_only_dip() -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    pdc = _pdcsap(sap) - FLUX * 0.012 * _box(t)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD)
    assert res.status == "fail"
    assert res.metrics["reason"] == "sap_absent"
    assert float(res.metrics["ratio"] or 1.0) < 0.2
    assert float(res.metrics["z_deficit_fail"] or 0.0) > 4.5
    assert "introduced by the PDC correction" in res.note


def test_sap_concordance_partial_dip_is_uncertain() -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap - CROWD * FLUX * 0.0065 * _box(t)
    pdc = _pdcsap(sap) - FLUX * 0.0035 * _box(t)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "sap_shallow"


def test_sap_concordance_weak_pdcsap_dip_is_uncertain() -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    res = sap_concordance(_event(), t, sap, _pdcsap(sap), crowdsap=CROWD)
    assert res.status == "uncertain"
    assert res.metrics["reason"] == "pdcsap_dip_weak"


def test_sap_concordance_uses_crowding_correction() -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap - CROWD * FLUX * 0.01 * _box(t)
    corrected = sap_concordance(_event(), t, sap, _pdcsap(sap), crowdsap=CROWD)
    uncorrected = sap_concordance(_event(), t, sap, _pdcsap(sap), crowdsap=None)
    assert float(uncorrected.metrics["depth_sap_ppm"] or 0.0) < float(
        corrected.metrics["depth_sap_ppm"] or 0.0
    )
    assert uncorrected.metrics["crowdsap"] is None
    assert "CROWDSAP unavailable" in uncorrected.note


def test_sap_concordance_gaps_and_missing_columns() -> None:
    t = _axis()
    sap, _ = _curves(t)
    pdc = _pdcsap(sap)
    keep = np.abs(t - T0) > 1.0 * H
    assert sap_concordance(_event(), t[keep], sap[keep], pdc[keep]).metrics["reason"] == (
        "window_gap"
    )
    dist = np.abs(t - T0)
    keep = (dist <= 2.7 * H) | (dist > 13.0 * H)
    assert sap_concordance(_event(), t[keep], sap[keep], pdc[keep]).status == "uncertain"
    assert sap_concordance(_event(), t, sap, None).status == "not_run"
    assert sap_concordance(_event(), t, None, pdc).status == "not_run"
    assert sap_concordance(_event(duration_h=-1.0), t, sap, pdc).status == "not_run"
    only_sap = np.where(np.arange(t.size) < 0, pdc, np.nan)
    assert sap_concordance(_event(), t, sap, only_sap).status == "not_run"


def _write_fits(
    path: Path,
    t: np.ndarray,
    sap: np.ndarray,
    pdc: np.ndarray,
    bkg: np.ndarray,
    drop: tuple[str, ...] = (),
) -> None:
    quality = np.zeros(t.size, dtype=np.int32)
    columns = {
        "TIME": t,
        "SAP_FLUX": sap,
        "PDCSAP_FLUX": pdc,
        "SAP_BKG": bkg,
        "QUALITY": quality,
    }
    cols = [
        fits.Column(name=name, format="J" if name == "QUALITY" else "D", array=values)
        for name, values in columns.items()
        if name not in drop
    ]
    table = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    table.header["CROWDSAP"] = CROWD
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)


def _star_events() -> list[EventRecord]:
    return [_event(event_id="42-S001-01"), _event(t0=START + 4.5, event_id="42-S001-02")]


def test_background_rows_reads_fits_once_and_returns_both_tests(tmp_path: Path) -> None:
    t = _axis()
    sap, bkg = _curves(t, flux_sigma=20.0)
    sap = sap - 50.0 * _box(t) - 50.0 * _box(t, START + 4.5)
    bkg = bkg + 55.0 * _box(t)
    path = tmp_path / "star_lc.fits"
    _write_fits(path, t, sap, _pdcsap(sap), bkg)
    rows = background_rows(_star_events(), path)
    assert [(r.event_id, r.test) for r in rows] == [
        ("42-S001-01", TEST_BKG_EXCURSION),
        ("42-S001-01", TEST_SAP_CONCORDANCE),
        ("42-S001-02", TEST_BKG_EXCURSION),
        ("42-S001-02", TEST_SAP_CONCORDANCE),
    ]
    assert rows[0].status == "fail"
    assert rows[2].status == "pass"
    assert rows[3].status == "pass"
    assert rows[3].metrics["crowdsap"] == pytest.approx(CROWD)
    assert all(r.tier == 0 and r.tic_id == 42 and r.sector == 1 for r in rows)


def test_background_rows_missing_file_is_not_run(tmp_path: Path) -> None:
    rows = background_rows(_star_events(), tmp_path / "absent.fits")
    assert len(rows) == 4
    assert {r.status for r in rows} == {"not_run"}
    assert all("missing" in r.note for r in rows)
    none_rows = background_rows(_star_events(), None)
    assert {r.status for r in none_rows} == {"not_run"}
    assert background_rows([], tmp_path / "absent.fits") == []


def test_background_rows_unreadable_file_is_not_run(tmp_path: Path) -> None:
    path = tmp_path / "bad_lc.fits"
    path.write_bytes(b"not a fits file")
    rows = background_rows(_star_events(), path)
    assert {r.status for r in rows} == {"not_run"}
    assert all("could not be read" in r.note for r in rows)


def test_background_rows_tolerate_missing_columns(tmp_path: Path) -> None:
    t = _axis()
    sap, bkg = _curves(t, flux_sigma=20.0)
    sap = sap - CROWD * FLUX * 0.01 * _box(t)
    pdc = _pdcsap(sap)
    events = [_event()]

    no_bkg = tmp_path / "no_bkg.fits"
    _write_fits(no_bkg, t, sap, pdc, bkg, drop=("SAP_BKG",))
    a, b = background_rows(events, no_bkg)
    assert a.status == "not_run"
    assert "SAP_BKG" in a.note
    assert b.status == "pass"

    no_pdc = tmp_path / "no_pdc.fits"
    _write_fits(no_pdc, t, sap, pdc, bkg, drop=("PDCSAP_FLUX",))
    a, b = background_rows(events, no_pdc)
    assert a.status in ("pass", "uncertain", "fail")
    assert b.status == "not_run"
    assert "PDCSAP_FLUX" in b.note

    no_sap = tmp_path / "no_sap.fits"
    _write_fits(no_sap, t, sap, pdc, bkg, drop=("SAP_FLUX",))
    a, b = background_rows(events, no_sap)
    assert a.status == "not_run"
    assert "SAP_FLUX" in a.note
    assert b.status == "not_run"

    no_quality = tmp_path / "no_quality.fits"
    _write_fits(no_quality, t, sap, pdc, bkg, drop=("QUALITY",))
    assert {r.status for r in background_rows(events, no_quality)} == {"not_run"}

    no_time = tmp_path / "no_time.fits"
    _write_fits(no_time, t, sap, pdc, bkg, drop=("TIME",))
    assert {r.status for r in background_rows(events, no_time)} == {"not_run"}


def _real_file() -> str | None:
    found = sorted(glob.glob(BULK_GLOB))
    return found[0] if found else None


@pytest.mark.skipif(_real_file() is None, reason="TIC 69818173 sector 2 light curve not on disk")
def test_real_light_curve_tic_69818173_is_a_background_mirror() -> None:
    path = _real_file()
    event = _event(t0=1378.2181, duration_h=3.5431551, event_id="69818173-S002-01")
    bkg_row, conc_row = background_rows([event], path)
    assert bkg_row.status == "fail"
    assert bkg_row.metrics["reason"] == "bkg_mirror"
    assert math.isclose(float(bkg_row.metrics["dBKG"] or 0.0), 55.8, abs_tol=1.5)
    assert math.isclose(float(bkg_row.metrics["dFLUX"] or 0.0), -51.6, abs_tol=1.5)
    assert float(bkg_row.metrics["zBKG"] or 0.0) > 25.0
    assert math.isclose(float(bkg_row.metrics["r"] or 0.0), 1.08, abs_tol=0.05)
    assert "mirrors a rise in the sky-background estimate" in bkg_row.note
    assert conc_row.status == "pass"


def _strict(cfg: SoloConfig) -> SapConcordanceVetConfig:
    return cfg.vetting.sap_concordance


def test_strict_rejects_a_dip_made_by_the_pdc_correction(cfg: SoloConfig) -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=60.0)
    pdc = _pdcsap(sap) - FLUX * 0.0012 * _box(t)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC)
    assert res.status == "fail" and res.metrics["reason"] == "pdc_made"
    assert float(res.metrics["pdc_model_fraction"] or 0.0) > 0.5
    assert float(res.metrics["pdc_model_bump_z"] or 0.0) >= _strict(cfg).model_fail_sigma
    assert "made by the systematics correction" in res.note
    assert res.thresholds["wide_baseline_degree"] == _strict(cfg).wide_baseline_degree


def test_strict_passes_a_real_dip_on_a_curved_raw_baseline(cfg: SoloConfig) -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap + FLUX * 0.004 * ((t - T0) / 3.0) ** 2 - CROWD * FLUX * 0.01 * _box(t)
    res = sap_concordance(
        _event(), t, sap, _pdcsap(sap), crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC
    )
    assert res.status == "pass" and res.metrics["reason"] == "concordant"
    assert abs(float(res.metrics["pdc_model_fraction"] or 1.0)) < 0.2
    assert res.metrics["wide_status"] == "ok"


def test_strict_marks_a_common_mode_dip_uncertain_and_needs_crowding(cfg: SoloConfig) -> None:
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap - CROWD * FLUX * 0.02 * _box(t)
    pdc = _pdcsap(sap) + FLUX * 0.01 * _box(t)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC)
    assert res.status == "uncertain" and res.metrics["reason"] == "common_mode"
    assert float(res.metrics["pdc_model_fraction"] or 0.0) < -0.5
    assert "detector-wide systematic" in res.note
    without = sap_concordance(
        _event(), t, sap, pdc, crowdsap=None, cfg=_strict(cfg), flfrcsap=FLFRAC
    )
    assert without.metrics["reason"] in ("concordant", "pdcsap_dip_weak")


def _fit(depth_with_step: float, sigma: float = 1.0, level: float = 1.0) -> WideFit:
    return WideFit(
        depth=depth_with_step,
        depth_sigma=sigma,
        depth_with_step=depth_with_step,
        depth_with_step_sigma=sigma,
        step=0.0,
        step_sigma=sigma,
        n_bins=80,
        n_in=4,
        n_before=30,
        n_after=30,
        level=level,
        empirical_sigma=sigma,
        null_n=30,
    )


def _judge(cfg: SoloConfig, fraction: float, raw_depth: float = 0.0, raw_ratio: float | None = 0.0):
    pdc = _fit(1000.0, sigma=20.0)
    sap = _fit(raw_depth, sigma=20.0)
    model = _fit(-fraction * 1000.0, sigma=20.0)
    status, reason, _ = _strict_status(_strict(cfg), sap, pdc, model, 1.0, 1.0, raw_ratio, 0.0)
    return status, reason


def test_a_correction_bump_equal_to_the_dip_fails_but_a_much_larger_one_is_uncertain(
    cfg: SoloConfig,
) -> None:
    assert _judge(cfg, 1.0) == ("fail", "pdc_made")
    assert _judge(cfg, 3.4) == ("uncertain", "pdc_removed_bump")
    cap = _strict(cfg).model_fail_max_fraction
    assert cap == 1.5
    assert _judge(cfg, cap) == ("fail", "pdc_made")
    assert _judge(cfg, cap - 0.01) == ("fail", "pdc_made")
    assert _judge(cfg, cap + 0.01) == ("uncertain", "pdc_removed_bump")
    assert _judge(cfg, 0.4, raw_depth=1000.0, raw_ratio=1.0) == (None, "")


def test_the_raw_flux_guard_still_wins_over_the_cap(cfg: SoloConfig) -> None:
    assert _judge(cfg, 3.4, raw_depth=900.0, raw_ratio=0.9) == (
        "uncertain",
        "pdc_made_contradicted",
    )
    assert _judge(cfg, 1.0, raw_depth=900.0, raw_ratio=0.9) == (
        "uncertain",
        "pdc_made_contradicted",
    )


def test_a_removed_bump_is_explained_in_the_note(cfg: SoloConfig) -> None:
    t = _axis()
    base, _ = _curves(t, flux_sigma=20.0)
    sap = base + CROWD * FLUX * 0.03 * _box(t)
    pdc = _pdcsap(base) - FLUX * 0.01 * _box(t)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC)
    assert float(res.metrics["pdc_model_fraction"] or 0.0) > _strict(cfg).model_fail_max_fraction
    assert res.thresholds["model_fail_max_fraction"] == _strict(cfg).model_fail_max_fraction
    note = background._conc_note(
        "pdc_removed_bump", 0.0, 1.0, 1000.0, 20.0, None, 5.0, False, res.metrics
    )
    assert "brightening there that the correction took out" in note
    assert "times the PDCSAP dip" in note


def _step(time: np.ndarray, at: float) -> np.ndarray:
    return (time >= at).astype(np.float64)


def test_a_level_step_across_the_window_widens_every_box_uncertainty() -> None:
    fit = _fit(1000.0, sigma=20.0)
    assert fit.ambiguity == 0.0 and fit.sigma == 20.0 and fit.floor_sigma == 20.0
    stepped = WideFit(**{**fit.__dict__, "step": 3000.0})
    assert stepped.ambiguity == 1500.0
    assert stepped.floor_plain == 20.0
    assert math.isclose(stepped.sigma, math.hypot(20.0, 1500.0))
    assert math.isclose(stepped.floor_sigma, math.hypot(20.0, 1500.0))


def test_a_bump_that_could_be_a_level_step_is_uncertain_not_a_rejection(cfg: SoloConfig) -> None:
    pdc = _fit(1000.0, sigma=20.0)
    sap = _fit(0.0, sigma=20.0)
    clean = _fit(-900.0, sigma=20.0)
    assert _strict_status(_strict(cfg), sap, pdc, clean, 1.0, 1.0, 0.0, 0.0)[:2] == (
        "fail",
        "pdc_made",
    )
    stepped = WideFit(**{**clean.__dict__, "step": 4000.0})
    stepped_sap = WideFit(**{**sap.__dict__, "step": 4000.0})
    status, reason, extra = _strict_status(
        _strict(cfg), stepped_sap, pdc, stepped, 1.0, 1.0, 0.0, 0.0
    )
    assert (status, reason) == ("uncertain", "pdc_made_ambiguous")
    assert float(extra["pdc_model_bump_z"] or 0.0) > _strict(cfg).model_fail_sigma
    assert float(extra["pdc_model_bump_z_empirical"] or 9.0) < _strict(cfg).model_fail_sigma
    note = background._conc_note(
        "pdc_made_ambiguous",
        0.0,
        1.0,
        1000.0,
        20.0,
        0.0,
        5.0,
        False,
        {"pdc_model_fraction": 0.9, "pdc_model_bump_ppm": 900.0, "pdc_model_step_ppm": 4000.0},
    )
    assert "masquerade as a box" in note
    stepped_sap = WideFit(**{**sap.__dict__, "step": 4000.0})
    status, reason, _ = _strict_status(_strict(cfg), stepped_sap, pdc, None, 1.0, 1.0, 0.0, 0.0)
    assert (status, reason) == ("uncertain", "sap_absent_ambiguous")
    t = _axis()
    sap, _ = _curves(t, flux_sigma=20.0)
    sap = sap + FLUX * 0.02 * _step(t, T0 - DURATION_H / 48.0)
    wide = background.wide_fit(t, sap, T0, DURATION_H, 2.0, degree=2)
    assert wide is not None
    assert math.isclose(wide.step, 20000.0, rel_tol=0.1)
    assert abs(wide.depth_with_step) < wide.sigma


def test_strict_keeps_a_real_transit_whose_raw_flux_jumps_during_the_event(
    cfg: SoloConfig,
) -> None:
    t = _axis()
    base, _ = _curves(t, flux_sigma=20.0)
    dip = CROWD * FLUX * 0.015 * _box(t)
    sap = base - dip + FLUX * 0.02 * _step(t, T0 + 1.0 / 24.0)
    pdc = _pdcsap(base - dip)
    res = sap_concordance(_event(), t, sap, pdc, crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC)
    assert res.status != "fail"
    assert res.metrics["raw_dip_seen"] is True
    assert float(res.metrics["pdc_model_step_ppm"] or 0.0) > 10000.0
    assert float(res.metrics["pdc_model_bump_z"] or 9.0) < _strict(cfg).model_fail_sigma
    flat = sap_concordance(
        _event(), t, base - dip, pdc, crowdsap=CROWD, cfg=_strict(cfg), flfrcsap=FLFRAC
    )
    assert flat.status == "pass" and flat.metrics["reason"] == "concordant"


def test_half_of_the_dip_in_the_raw_flux_blocks_a_pdc_made_rejection(cfg: SoloConfig) -> None:
    assert _judge(cfg, 0.6, raw_depth=200.0, raw_ratio=0.2) == ("fail", "pdc_made")
    assert _judge(cfg, 0.6, raw_depth=600.0, raw_ratio=0.2) == (
        "uncertain",
        "pdc_made_contradicted",
    )
