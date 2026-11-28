from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from solo.config import SoloConfig, load_config
from solo.models import Interval, LightCurveRecord
from solo.stages.s1_ingest import (
    HEADER_KEYS,
    clean,
    dilution_state_for,
    ingest_file,
    intervals_from_mask,
    median_cadence_d,
)

TIC = 261136679
SECTOR = 1
SIGMA_PPM = 200.0
DIP = (1330.0, 3.0, 1000.0)
GAP = (1345.0, 1347.0)
FLARE = (1340.0, 8.0 * SIGMA_PPM, 3)
DUMP = (1350.0, 3)
NAN_AT = [1335.0, 1352.5]


def _clean(
    arrays: dict[str, np.ndarray], cfg: SoloConfig, cadence_s: float = 120.0, **kw: Any
) -> LightCurveRecord:
    return clean(
        arrays["time"],
        arrays["flux"],
        arrays["flux_err"],
        arrays["quality"],
        cfg=cfg,
        tic_id=TIC,
        sector=SECTOR,
        author="SPOC",
        cadence_s=cadence_s,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        **kw,
    )


def _covered(t: np.ndarray, intervals: list[Interval]) -> np.ndarray:
    out = np.zeros(t.size, dtype=bool)
    for iv in intervals:
        out |= (t >= iv.start) & (t <= iv.end)
    return out


@pytest.fixture
def raw(synthetic_lc: Callable[..., dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return synthetic_lc(
        dip=DIP, gap=GAP, flare_at=FLARE, dump_at=DUMP, nan_at=NAN_AT, sigma_ppm=SIGMA_PPM
    )


@pytest.fixture
def rec(raw: dict[str, np.ndarray], cfg: SoloConfig) -> LightCurveRecord:
    return _clean(raw, cfg)


def test_intervals_from_mask_runs_and_padding() -> None:
    t = 1325.0 + np.arange(20) / 720.0
    mask = np.zeros(20, dtype=bool)
    mask[0] = True
    mask[5:8] = True
    mask[19] = True
    ivs = intervals_from_mask(t, mask, "dump")
    assert [iv.kind for iv in ivs] == ["dump"] * 3
    assert ivs[1].start == pytest.approx(t[5]) and ivs[1].end == pytest.approx(t[7])
    padded = intervals_from_mask(t, mask, "dump", pad_cadences=1)
    dt = 1.0 / 720.0
    assert padded[0].start == pytest.approx(t[0]) and padded[0].end == pytest.approx(t[0] + dt)
    assert padded[1].start == pytest.approx(t[5] - dt) and padded[1].end == pytest.approx(t[7] + dt)
    assert padded[2].start == pytest.approx(t[19] - dt) and padded[2].end == pytest.approx(t[19])
    m2 = np.zeros(20, dtype=bool)
    m2[3] = True
    m2[5] = True
    assert len(intervals_from_mask(t, m2, "clipped")) == 2
    assert len(intervals_from_mask(t, m2, "clipped", pad_cadences=1)) == 1


def test_intervals_from_mask_empty_and_errors() -> None:
    t = np.linspace(0, 1, 10)
    assert intervals_from_mask(t, np.zeros(10, dtype=bool), "gap") == []
    assert intervals_from_mask(np.array([]), np.array([], dtype=bool), "gap") == []
    with pytest.raises(ValueError):
        intervals_from_mask(t, np.zeros(9, dtype=bool), "gap")
    with pytest.raises(ValueError):
        intervals_from_mask(t, np.zeros(10, dtype=bool), "gap", pad_cadences=-1)


def test_median_cadence_d() -> None:
    t = np.array([0.0, 1.0, 2.0, np.nan, 10.0, 11.0]) / 720.0
    assert median_cadence_d(t) == pytest.approx(1.0 / 720.0)
    assert median_cadence_d(np.array([1.0])) == 0.0


def test_nothing_deleted_and_arrays_consistent(
    raw: dict[str, np.ndarray], rec: LightCurveRecord
) -> None:
    assert rec.time.size == raw["time"].size
    assert np.array_equal(rec.time, raw["time"])
    assert np.array_equal(rec.quality, raw["quality"])
    assert rec.cadence_s == 120.0
    assert rec.quality_bitmask_applied == load_config().ingest.quality_bitmask
    assert rec.dilution_state == "crowding_corrected"
    assert rec.n_usable > 0.95 * rec.time.size


def test_dip_cadences_stay_usable(raw: dict[str, np.ndarray], rec: LightCurveRecord) -> None:
    t0, dur_h, depth_ppm = DIP
    in_transit = np.abs(rec.time - t0) < 0.5 * dur_h / 24.0
    assert in_transit.sum() > 80
    assert rec.usable[in_transit].all()
    assert not _covered(rec.time[in_transit], rec.clipped).any()
    out = rec.usable & ~in_transit & (np.abs(rec.time - t0) < 1.0)
    measured = 1e6 * (np.median(rec.flux[out]) - np.mean(rec.flux[in_transit]))
    assert measured == pytest.approx(depth_ppm, abs=100.0)


def test_flare_is_clipped_upward_only(raw: dict[str, np.ndarray], rec: LightCurveRecord) -> None:
    t_f, _, n_c = FLARE
    i0 = int(np.searchsorted(rec.time, t_f))
    flare_idx = np.arange(i0, i0 + n_c)
    assert not rec.usable[flare_idx].any()
    assert _covered(rec.time[flare_idx], rec.clipped).all()
    assert all(iv.kind == "clipped" for iv in rec.clipped)
    assert np.isfinite(rec.flux[flare_idx]).all()
    clipped_mask = _covered(rec.time, rec.clipped) & ~rec.usable & np.isfinite(rec.flux)
    assert (rec.flux[clipped_mask] > 1.0).all()


def test_downward_outliers_are_never_clipped(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    arrays = synthetic_lc(sigma_ppm=SIGMA_PPM)
    i0 = int(np.searchsorted(arrays["time"], 1338.0))
    arrays["flux"][i0 : i0 + 3] *= 1.0 - 10.0 * SIGMA_PPM * 1e-6
    out = _clean(arrays, cfg)
    assert out.usable[i0 : i0 + 3].all()
    assert not _covered(out.time[i0 : i0 + 3], out.clipped).any()
    clipped = _covered(out.time, out.clipped) & ~out.usable
    assert (out.flux[clipped] > 1.0).all()


def test_five_sigma_flare_peak_is_clipped(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    t_f, n_c = 1340.0, 3
    arrays = synthetic_lc(sigma_ppm=SIGMA_PPM, flare_at=(t_f, 5.0 * SIGMA_PPM, n_c))
    out = _clean(arrays, cfg)
    i0 = int(np.searchsorted(out.time, t_f))
    peak = i0 + int(np.argmax(out.flux[i0 : i0 + n_c]))
    assert not out.usable[peak]
    assert _covered(out.time[[peak]], out.clipped).all()


def test_flare_at_segment_start_is_clipped(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    arrays = synthetic_lc(sigma_ppm=SIGMA_PPM)
    arrays["flux"][0:3] *= 1.0 + 8.0 * SIGMA_PPM * 1e-6
    out = _clean(arrays, cfg)
    assert not out.usable[0:3].any()
    assert _covered(out.time[0:3], out.clipped).all()


def test_flare_at_segment_end_is_clipped(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    arrays = synthetic_lc(sigma_ppm=SIGMA_PPM)
    arrays["flux"][-3:] *= 1.0 + 8.0 * SIGMA_PPM * 1e-6
    out = _clean(arrays, cfg)
    assert not out.usable[-3:].any()
    assert _covered(out.time[-3:], out.clipped).all()


def test_flare_at_internal_segment_boundary_is_clipped(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    arrays = synthetic_lc(sigma_ppm=SIGMA_PPM, gap=GAP)
    i0 = int(np.searchsorted(arrays["time"], GAP[1]))
    arrays["flux"][i0 : i0 + 3] *= 1.0 + 8.0 * SIGMA_PPM * 1e-6
    out = _clean(arrays, cfg)
    assert len(out.segments) == 2
    assert not out.usable[i0 : i0 + 3].any()
    assert _covered(out.time[i0 : i0 + 3], out.clipped).all()


def test_dump_cadences_marked_not_deleted(
    raw: dict[str, np.ndarray], rec: LightCurveRecord
) -> None:
    dump_idx = np.flatnonzero(raw["quality"] & 32)
    assert dump_idx.size == DUMP[1]
    assert np.array_equal(rec.quality[dump_idx] & 32, np.full(dump_idx.size, 32))
    assert not rec.usable[dump_idx].any()
    assert len(rec.dumps) == 1
    assert rec.dumps[0].kind == "dump"
    assert _covered(rec.time[dump_idx], rec.dumps).all()
    dt = 120.0 / 86400.0
    assert rec.dumps[0].start == pytest.approx(rec.time[dump_idx[0]] - dt)
    assert rec.dumps[0].end == pytest.approx(rec.time[dump_idx[-1]] + dt)
    assert rec.straylight == []


def test_gap_recorded_and_splits_segments(rec: LightCurveRecord) -> None:
    big = [g for g in rec.gaps if g.start <= GAP[0] and g.end >= GAP[1]]
    assert len(big) == 1
    assert big[0].kind == "gap"
    assert big[0].duration_d > 2.0 * load_config().ingest.gap_min_h / 24.0
    assert len(rec.segments) == 2
    assert all(s.kind == "segment" for s in rec.segments)
    assert rec.segments[0].end <= GAP[0] < GAP[1] <= rec.segments[1].start
    assert rec.segments[0].start == pytest.approx(rec.time[rec.usable][0])
    assert rec.segments[1].end == pytest.approx(rec.time[rec.usable][-1])
    assert _covered(rec.time[rec.usable], rec.segments).all()


def test_nan_flux_kept_unusable(raw: dict[str, np.ndarray], rec: LightCurveRecord) -> None:
    nan_idx = np.flatnonzero(~np.isfinite(raw["flux"]))
    assert nan_idx.size == len(NAN_AT)
    assert np.isnan(rec.flux[nan_idx]).all()
    assert not rec.usable[nan_idx].any()


def test_non_finite_times_are_dropped(raw: dict[str, np.ndarray], cfg: SoloConfig) -> None:
    arrays = {k: v.copy() for k, v in raw.items()}
    arrays["time"][100] = np.nan
    arrays["time"][200] = np.inf
    out = _clean(arrays, cfg)
    assert out.time.size == raw["time"].size - 2
    assert np.isfinite(out.time).all()
    assert np.all(np.diff(out.time) > 0)


def test_per_segment_median_normalization(rec: LightCurveRecord) -> None:
    for seg in rec.segments:
        m = rec.usable & (rec.time >= seg.start) & (rec.time <= seg.end)
        assert np.median(rec.flux[m]) == pytest.approx(1.0, abs=1e-6)
    assert np.median(rec.flux_err[rec.usable]) * 1e6 == pytest.approx(SIGMA_PPM, rel=0.05)


def test_quality_bitmask_from_config(
    raw: dict[str, np.ndarray], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path))
    arrays = {k: v.copy() for k, v in raw.items()}
    arrays["quality"][500] |= 256
    hard = _clean(arrays, load_config(overrides={"ingest": {"quality_mask": "hard"}}))
    hardest = _clean(arrays, load_config(overrides={"ingest": {"quality_mask": "hardest"}}))
    none = _clean(arrays, load_config(overrides={"ingest": {"quality_mask": 0}}))
    assert hard.usable[500] and not hardest.usable[500]
    assert hard.quality_bitmask_applied == 24319 and hardest.quality_bitmask_applied == 65535
    dump_idx = np.flatnonzero(arrays["quality"] & 32)
    assert none.usable[dump_idx].all()
    assert len(none.dumps) == 1


def test_bad_inputs_raise(raw: dict[str, np.ndarray], cfg: SoloConfig) -> None:
    with pytest.raises(ValueError):
        clean(
            raw["time"],
            raw["flux"][:-1],
            raw["flux_err"],
            raw["quality"],
            cfg=cfg,
            tic_id=TIC,
            sector=SECTOR,
            author="SPOC",
            cadence_s=120.0,
            flux_column="pdcsap_flux",
            dilution_state="crowding_corrected",
        )
    with pytest.raises(ValueError):
        clean(
            raw["time"],
            raw["flux"],
            raw["flux_err"],
            raw["quality"],
            cfg=cfg,
            tic_id=TIC,
            sector=SECTOR,
            author="SPOC",
            cadence_s=120.0,
            flux_column="pdcsap_flux",
            dilution_state="whatever",
        )
    dup = {k: v.copy() for k, v in raw.items()}
    dup["time"][10] = dup["time"][9]
    with pytest.raises(ValueError):
        _clean(dup, cfg)


def test_empty_input(cfg: SoloConfig) -> None:
    e = np.array([], dtype=np.float64)
    out = clean(
        e,
        e,
        e,
        np.array([], dtype=np.int32),
        cfg=cfg,
        tic_id=TIC,
        sector=SECTOR,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
    )
    assert out.time.size == 0 and out.segments == [] and out.gaps == []


def test_fast_cadence_is_binned(
    synthetic_lc: Callable[..., dict[str, np.ndarray]], cfg: SoloConfig
) -> None:
    arrays = synthetic_lc(
        n_days=4.0, cadence_s=20.0, sigma_ppm=SIGMA_PPM, dump_at=(1327.0, 3), nan_at=[1326.0]
    )
    n_raw = arrays["time"].size
    assert n_raw % 6 == 0
    out = _clean(arrays, cfg, cadence_s=20.0)
    assert out.cadence_s == 120.0
    assert out.time.size == n_raw // 6
    assert np.all(np.diff(out.time) > 0)
    assert median_cadence_d(out.time) * 86400.0 == pytest.approx(120.0, rel=1e-6)
    dump_t = arrays["time"][arrays["quality"] & 32 != 0]
    dump_bins = np.flatnonzero(out.quality & 32)
    assert 1 <= dump_bins.size <= 2
    assert _covered(dump_t, out.dumps).all()
    full = out.usable & (out.flux_err > 0)
    assert np.median(out.flux_err[full]) * 1e6 == pytest.approx(SIGMA_PPM / np.sqrt(6.0), rel=0.05)
    assert np.median(out.flux[out.usable]) == pytest.approx(1.0, abs=2e-5)
    assert np.std(out.flux[out.usable]) * 1e6 == pytest.approx(SIGMA_PPM / np.sqrt(6.0), rel=0.1)
    i_nan = int(np.argmin(np.abs(out.time - 1326.0)))
    assert out.usable[i_nan]
    assert out.flux_err[i_nan] > np.median(out.flux_err[full])


def test_fast_cadence_binning_can_be_disabled(
    synthetic_lc: Callable[..., dict[str, np.ndarray]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path))
    cfg = load_config(overrides={"ingest": {"bin_fast_cadence": False}})
    arrays = synthetic_lc(n_days=2.0, cadence_s=20.0)
    out = _clean(arrays, cfg, cadence_s=20.0)
    assert out.time.size == arrays["time"].size
    assert out.cadence_s == 20.0


def test_two_minute_cadence_is_not_binned(
    rec: LightCurveRecord, raw: dict[str, np.ndarray]
) -> None:
    assert rec.time.size == raw["time"].size


def test_pimen_fixture_ingests_all_cadences(
    pimen_lc: LightCurveRecord, pimen_arrays: dict[str, Any]
) -> None:
    n = pimen_arrays["time"].size
    assert pimen_lc.time.size == n
    assert n == 19261
    assert pimen_arrays["meta"].get("n_cadences", n) == n
    assert pimen_lc.tic_id == TIC and pimen_lc.sector == 1
    q = pimen_lc.quality
    flagged = (q & pimen_lc.quality_bitmask_applied) != 0
    assert flagged.any()
    assert not pimen_lc.usable[flagged].any()
    assert not pimen_lc.usable[~np.isfinite(pimen_lc.flux)].any()
    clean_cadence = np.isfinite(pimen_lc.flux) & ~flagged & (pimen_lc.flux_err > 0)
    assert clean_cadence.sum() == 18264
    n_clipped = int((clean_cadence & ~pimen_lc.usable).sum())
    assert pimen_lc.n_usable + n_clipped == 18264
    assert n_clipped < 0.01 * 18264
    assert len(pimen_lc.segments) >= 2
    for seg in pimen_lc.segments:
        m = pimen_lc.usable & (pimen_lc.time >= seg.start) & (pimen_lc.time <= seg.end)
        assert np.median(pimen_lc.flux[m]) == pytest.approx(1.0, abs=1e-6)


def test_pimen_all_flagged_cadences_unusable_under_hardest(
    pimen_arrays: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path))
    cfg = load_config(overrides={"ingest": {"quality_mask": "hardest"}})
    a = pimen_arrays
    out = clean(
        a["time"],
        a["flux"],
        a["flux_err"],
        a["quality"],
        cfg=cfg,
        tic_id=TIC,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        meta=a["meta"],
    )
    assert out.time.size == a["time"].size
    assert not out.usable[out.quality != 0].any()
    assert len(out.dumps) >= 1


def _write_spoc_like_fits(path: Path, *, drop_logg: bool = False) -> dict[str, np.ndarray]:
    fits = pytest.importorskip("astropy.io.fits")
    rng = np.random.default_rng(1)
    n = 600
    t = 1325.0 + np.arange(n) * 120.0 / 86400.0
    pdc = (1000.0 * (1.0 + rng.normal(0.0, 2e-4, n))).astype(np.float32)
    pdc[5] = np.nan
    err = np.full(n, 0.2, dtype=np.float32)
    q = np.zeros(n, dtype=np.int32)
    q[10:13] = 32
    q[300] = 1024
    t[7] = np.nan
    cols = [
        fits.Column("TIME", "D", array=t, unit="BJD - 2457000, days"),
        fits.Column("SAP_FLUX", "E", array=pdc * 1.1, unit="e-/s"),
        fits.Column("SAP_FLUX_ERR", "E", array=err, unit="e-/s"),
        fits.Column("PDCSAP_FLUX", "E", array=pdc, unit="e-/s"),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=err, unit="e-/s"),
        fits.Column("QUALITY", "J", array=q),
    ]
    prim = fits.PrimaryHDU()
    h = prim.header
    h["TELESCOP"] = "TESS"
    h["CREATOR"] = "LightCurveExporterPipelineModule"
    h["ORIGIN"] = "NASA/Ames"
    h["TICID"] = TIC
    h["SECTOR"] = SECTOR
    h["CAMERA"] = 4
    h["CCD"] = 2
    h["TESSMAG"] = 5.1
    h["TEFF"] = 6037.0
    h["RADIUS"] = 1.1
    if not drop_logg:
        h["LOGG"] = 4.3
    tab = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    tab.header["BJDREFI"] = 2457000
    tab.header["BJDREFF"] = 0.0
    tab.header["TIMEUNIT"] = "d"
    tab.header["EXPOSURE"] = 0.0264
    tab.header["TIMEDEL"] = 120.0 / 86400.0
    tab.header["CROWDSAP"] = 0.99
    tab.header["FLFRCSAP"] = 0.9
    fits.HDUList([prim, tab]).writeto(path, overwrite=True)
    return {"time": t, "pdc": pdc, "quality": q}


def test_ingest_file_reads_headers_and_cleans(tmp_path: Path, cfg: SoloConfig) -> None:
    pytest.importorskip("lightkurve")
    path = tmp_path / "tess-fake-s0001_lc.fits"
    raw = _write_spoc_like_fits(path, drop_logg=True)
    rec = ingest_file(path, cfg)
    assert rec.tic_id == TIC and rec.sector == SECTOR and rec.author == "SPOC"
    assert rec.cadence_s == 120.0
    assert rec.flux_column == "pdcsap_flux" and rec.dilution_state == "crowding_corrected"
    assert set(rec.meta) == set(HEADER_KEYS)
    assert rec.meta["LOGG"] is None
    assert rec.meta["TESSMAG"] == pytest.approx(5.1) and rec.meta["CROWDSAP"] == pytest.approx(0.99)
    assert rec.meta["CAMERA"] == 4 and rec.meta["TICID"] == TIC
    assert rec.source_file == str(path)
    assert rec.source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rec.time.size == raw["time"].size - 1
    assert np.isnan(rec.flux).sum() == 1 and not rec.usable[np.isnan(rec.flux)].any()
    assert (rec.quality & 32 != 0).sum() == 3 and not rec.usable[rec.quality & 32 != 0].any()
    assert len(rec.dumps) == 1
    assert not rec.usable[rec.quality == 1024].any()
    assert np.median(rec.flux[rec.usable]) == pytest.approx(1.0, abs=1e-6)
    assert rec.quality_bitmask_applied == cfg.ingest.quality_bitmask


def test_ingest_file_sap_flux_is_uncorrected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("lightkurve")
    monkeypatch.setenv("SOLO_DATA_DIR", str(tmp_path))
    cfg = load_config(overrides={"data": {"flux_column": "sap_flux"}})
    path = tmp_path / "tess-fake-s0001_lc.fits"
    _write_spoc_like_fits(path)
    rec = ingest_file(path, cfg)
    assert rec.flux_column == "sap_flux" and rec.dilution_state == "uncorrected"
    assert rec.meta["LOGG"] == pytest.approx(4.3)


def test_ingest_file_missing_raises(tmp_path: Path, cfg: SoloConfig) -> None:
    pytest.importorskip("lightkurve")
    with pytest.raises((FileNotFoundError, OSError)):
        ingest_file(tmp_path / "missing_lc.fits", cfg)


@pytest.mark.parametrize(
    ("column", "state"),
    [
        ("pdcsap_flux", "crowding_corrected"),
        ("PDCSAP_FLUX", "crowding_corrected"),
        ("sap_flux", "uncorrected"),
        ("kspsap_flux", "unknown"),
    ],
)
def test_dilution_state_for(column: str, state: str) -> None:
    assert dilution_state_for(column) == state
