from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from solo.io.records import (
    EVENT_COLUMNS,
    events_to_frame,
    load_detrend,
    load_lightcurve,
    read_events,
    save_detrend,
    save_lightcurve,
    write_events,
)
from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord

RUN_ID = "01ARZ3NDEKTSV4RRFFQ69G5FAV"
LC_ARRAYS = {"time", "flux", "flux_err", "quality", "usable"}
DETREND_ARRAYS = {"trend", "flux_flat", "usable", "transit_mask"}


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True))


@pytest.fixture
def lc_record(synthetic_lc: Callable[..., dict[str, np.ndarray]]) -> LightCurveRecord:
    raw = synthetic_lc(
        n_days=3.0,
        dip=(1326.5, 3.0, 1000.0),
        gap=(1326.9, 1327.0),
        dump_at=(1325.4, 3),
        nan_at=[1325.2],
        seed=1,
    )
    time, quality = raw["time"], raw["quality"]
    dump_bits = quality & 32
    usable = np.isfinite(raw["flux"]) & (dump_bits == 0)
    median = float(np.median(raw["flux"][usable]))
    flux = raw["flux"] / median
    flux_err = raw["flux_err"] / median
    dump_idx = np.flatnonzero(dump_bits)
    return LightCurveRecord(
        tic_id=261136679,
        sector=1,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        dilution_state="crowding_corrected",
        time=time,
        flux=flux,
        flux_err=flux_err,
        quality=quality,
        usable=usable,
        segments=[Interval(start=float(time[0]), end=float(time[-1]), kind="segment")],
        gaps=[Interval(start=1326.9, end=1327.0, kind="gap", note="synthetic gap")],
        dumps=[
            Interval(start=float(time[dump_idx[0]]), end=float(time[dump_idx[-1]]), kind="dump")
        ],
        source_file="synthetic.fits",
        source_sha256="0" * 64,
        quality_bitmask_applied=24319,
        meta={"TESSMAG": 5.105, "TEFF": 6037, "OBJECT": "pi Men", "CROWDSAP": None},
    )


def test_lightcurve_round_trip_is_exact(lc_record: LightCurveRecord, tmp_path: Path) -> None:
    path = tmp_path / "lc" / "TIC261136679_S001.npz"

    save_lightcurve(lc_record, path)
    loaded = load_lightcurve(path)

    assert isinstance(loaded, LightCurveRecord)
    for name in LC_ARRAYS:
        assert _arrays_equal(getattr(loaded, name), getattr(lc_record, name)), name
    assert loaded.time.dtype == np.float64
    assert loaded.quality.dtype == np.int32
    assert loaded.usable.dtype == np.bool_
    assert int(np.isnan(loaded.flux).sum()) == 1
    assert loaded.model_dump(mode="json", exclude=LC_ARRAYS) == lc_record.model_dump(
        mode="json", exclude=LC_ARRAYS
    )
    assert loaded.meta == {"TESSMAG": 5.105, "TEFF": 6037, "OBJECT": "pi Men", "CROWDSAP": None}
    assert loaded.dumps[0].kind == "dump" and loaded.gaps[0].note == "synthetic gap"

    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_lightcurve_npz_has_arrays_plus_a_json_header(
    lc_record: LightCurveRecord, tmp_path: Path
) -> None:
    path = tmp_path / "lc.npz"
    save_lightcurve(lc_record, path)

    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == LC_ARRAYS | {"header"}
        header = json.loads(str(z["header"].item()))

    assert set(header) == set(LightCurveRecord.model_fields) - LC_ARRAYS
    assert header["schema_version"] == 1
    assert header == lc_record.model_dump(mode="json", exclude=LC_ARRAYS)


def _detrend(**overrides: Any) -> DetrendRecord:
    rng = np.random.default_rng(3)
    n = 500
    trend = 1.0 + 1e-3 * np.sin(np.arange(n) / 40.0)
    trend[:5] = np.nan
    flux_flat = 1.0 + rng.normal(0.0, 2e-4, n)
    flux_flat[:5] = np.nan
    usable = np.ones(n, dtype=bool)
    usable[100:103] = False
    transit_mask = np.zeros(n, dtype=bool)
    transit_mask[250:260] = True
    fields: dict[str, Any] = dict(
        tic_id=261136679,
        sector=1,
        method="biweight",
        params={"window_d": 0.5, "cval": 5.0, "edge_cutoff_d": 0.0, "note": "wotan", "ok": True},
        scale_band_h=(0.5, 4.0),
        iteration=1,
        trend=trend,
        flux_flat=flux_flat,
        usable=usable,
        transit_mask=transit_mask,
        cdpp_ppm={"0.5": 123.4, "1.0": 98.7, "6.0": 41.2},
        point_scatter_ppm=201.5,
        red_noise_beta=1.15,
    )
    fields.update(overrides)
    return DetrendRecord(**fields)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"scale_band_h": None, "red_noise_beta": None, "iteration": 0, "params": {}},
    ],
    ids=["banded", "single-scale"],
)
def test_detrend_round_trip_is_exact(tmp_path: Path, overrides: dict[str, Any]) -> None:
    rec = _detrend(**overrides)
    path = tmp_path / "detrend" / "TIC261136679_S001_b0_i1.npz"

    save_detrend(rec, path)
    loaded = load_detrend(path)

    assert isinstance(loaded, DetrendRecord)
    for name in DETREND_ARRAYS:
        assert _arrays_equal(getattr(loaded, name), getattr(rec, name)), name
    assert loaded.model_dump(mode="json", exclude=DETREND_ARRAYS) == rec.model_dump(
        mode="json", exclude=DETREND_ARRAYS
    )
    assert loaded.scale_band_h == rec.scale_band_h
    if rec.scale_band_h is not None:
        assert isinstance(loaded.scale_band_h, tuple)
    assert loaded.params == rec.params
    assert loaded.cdpp_ppm == rec.cdpp_ppm
    assert loaded.red_noise_beta == rec.red_noise_beta

    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == DETREND_ARRAYS | {"header"}


def test_load_rejects_foreign_or_future_files(tmp_path: Path) -> None:
    no_header = tmp_path / "plain.npz"
    np.savez_compressed(no_header, x=np.arange(3))
    with pytest.raises(ValueError, match="header"):
        load_lightcurve(no_header)

    rec = _detrend()
    future = tmp_path / "future.npz"
    save_detrend(rec, future)
    with np.load(future, allow_pickle=False) as z:
        header = json.loads(str(z["header"].item()))
        arrays = {k: z[k] for k in z.files if k != "header"}
    header["schema_version"] = 99
    np.savez_compressed(future, header=json.dumps(header), **arrays)
    with pytest.raises(ValueError, match="schema_version"):
        load_detrend(future)


def _event(**overrides: Any) -> EventRecord:
    fields: dict[str, Any] = dict(
        event_id="261136679-S001-01",
        tic_id=261136679,
        sector=1,
        run_id=RUN_ID,
        t0=1325.504,
        t0_err=None,
        duration_h=3.0,
        depth_ppm=290.0,
        depth_err_ppm=35.0,
        snr_white=8.3,
        snr_emp=7.1,
        dlogl=34.445,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )
    fields.update(overrides)
    return EventRecord(**fields)


@pytest.fixture
def events() -> list[EventRecord]:
    return [
        _event(),
        _event(
            event_id="261136679-S001-02",
            rank_in_star=2,
            t0=1331.7719,
            t0_err=0.0123,
            duration_h=4.5,
            depth_ppm=210.0,
            depth_err_ppm=40.0,
            snr_white=5.25,
            snr_emp=4.9,
            dlogl=13.78125,
            template_family="trapezoid",
            ingress_frac=0.25,
            coverage_frac=0.82,
            partial=True,
            gap_adjacent=True,
            nearest_gap_h=1.5,
            nearest_dump_h=None,
            scale_band_h=(4.0, 12.0),
            detrend_iteration=1,
            above_threshold=False,
            level1_shape={"trap": -12.5, "v": -10.1, "gauss": -9.75, "flat": 0.0, "ramp": -3.0},
            level2_evidence={"logz_transit": -1234.5, "logz_flat": -1250.0, "logz_err": 0.3},
            periodic={
                "tls_period": 6.2679,
                "tls_sde": 12.3,
                "would_detect": True,
                "reason": "3 transits in sector",
                "bls_period": None,
            },
        ),
        _event(
            event_id="261136679-S004-01",
            sector=4,
            t0=1416.9,
            duration_h=1.25,
            scale_band_h=(0.5, 4.0),
            nearest_dump_h=0.0,
            nearest_gap_h=30.25,
            periodic={"would_detect": False, "reason": "single event"},
        ),
    ]


def test_events_round_trip_is_exact(events: list[EventRecord], tmp_path: Path) -> None:
    path = tmp_path / "run" / "s3_events.parquet"

    write_events(events, path, run_id=RUN_ID)
    back = read_events(path)

    assert back == events
    assert back[0].scale_band_h is None
    assert isinstance(back[1].scale_band_h, tuple) and back[1].scale_band_h == (4.0, 12.0)
    assert back[2].scale_band_h == (0.5, 4.0)
    assert back[0].t0_err is None and back[1].t0_err == 0.0123
    assert back[1].nearest_dump_h is None and back[2].nearest_dump_h == 0.0
    assert back[1].periodic["would_detect"] is True
    assert back[1].periodic["bls_period"] is None
    assert back[1].level1_shape == events[1].level1_shape
    assert back[0].level1_shape == {} and back[0].periodic == {}

    schema = pq.read_schema(path)
    assert schema.metadata[b"schema_version"] == b"1"
    assert schema.metadata[b"run_id"] == RUN_ID.encode()
    assert schema.names == list(EVENT_COLUMNS)
    assert schema.field("scale_band_lo_h").type == pa.float64()
    assert schema.field("periodic").type == pa.string()
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_events_to_frame_flattens_bands_and_json_encodes_dicts(events: list[EventRecord]) -> None:
    df = events_to_frame(events)

    assert list(df.columns) == list(EVENT_COLUMNS)
    assert "scale_band_h" not in df.columns
    assert len(df) == 3
    assert np.isnan(df.loc[0, "scale_band_lo_h"]) and np.isnan(df.loc[0, "scale_band_hi_h"])
    assert (df.loc[1, "scale_band_lo_h"], df.loc[1, "scale_band_hi_h"]) == (4.0, 12.0)
    assert df["tic_id"].dtype == np.int64
    assert df["partial"].dtype == np.bool_
    assert df["t0_err"].dtype == np.float64 and np.isnan(df.loc[0, "t0_err"])
    for column in ("level1_shape", "level2_evidence", "periodic"):
        assert all(isinstance(v, str) for v in df[column])
    assert json.loads(df.loc[1, "periodic"]) == events[1].periodic
    assert json.loads(df.loc[0, "level1_shape"]) == {}
    assert df.loc[1, "template_family"] == "trapezoid"


def test_event_columns_track_the_model() -> None:
    expected = (set(EventRecord.model_fields) - {"scale_band_h"}) | {
        "scale_band_lo_h",
        "scale_band_hi_h",
    }
    assert set(EVENT_COLUMNS) == expected
    assert len(EVENT_COLUMNS) == len(set(EVENT_COLUMNS))


def test_empty_event_list(tmp_path: Path) -> None:
    df = events_to_frame([])
    assert list(df.columns) == list(EVENT_COLUMNS) and len(df) == 0
    assert df["t0"].dtype == np.float64

    path = tmp_path / "s3_events.parquet"
    write_events([], path, run_id=RUN_ID)
    assert read_events(path) == []
    schema = pq.read_schema(path)
    assert schema.names == list(EVENT_COLUMNS)
    assert schema.metadata[b"run_id"] == RUN_ID.encode()


def test_read_events_rejects_another_schema_version(
    events: list[EventRecord], tmp_path: Path
) -> None:
    path = tmp_path / "s3_events.parquet"
    write_events(events, path, run_id=RUN_ID)
    table = pq.read_table(path)
    table = table.replace_schema_metadata({b"schema_version": b"99", b"run_id": b"x"})
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="schema_version"):
        read_events(path)
