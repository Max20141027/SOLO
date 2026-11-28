from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from solo.config import SoloConfig
from solo.data.tables import TOI_SCHEMA, KnownSources
from solo.io import write_events, write_verdicts
from solo.io.rundir import RunDir
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, Verdict
from solo.recovery import (
    MISS_REASONS,
    diagnose_misses,
    match_transits,
    recover_tois,
    sector_toi_transits,
)

DTYPES = {"int64": "int64", "float64": "float64", "str": "object"}
DEFAULTS: dict[str, Any] = {"int64": 0, "float64": np.nan, "str": ""}
SPAN = (1325.0, 1352.0)


def toi_frame(*rows: dict[str, Any]) -> pd.DataFrame:
    data = {
        name: pd.Series([row.get(name, DEFAULTS[dtype]) for row in rows], dtype=DTYPES[dtype])
        for name, dtype in TOI_SCHEMA.items()
    }
    return pd.DataFrame(data)


def toi_row(tic: int, toi: float, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "tic_id": tic,
        "toi": toi,
        "tfopwg_disposition": "PC",
        "source": "spoc",
        "epoch_btjd": 1326.0,
        "period_d": 4.0,
        "duration_h": 3.0,
        "depth_ppm": 2000.0,
        "alerted_utc": "2019-01-01T00:00:00Z",
    }
    row.update(over)
    return row


def stars_frame(*rows: tuple[int, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tic_id": [tic for tic, _ in rows],
            "sector": 2,
            "t_start": SPAN[0],
            "t_end": SPAN[1],
            "status": [status for _, status in rows],
        }
    )


def make_event(
    tic: int,
    rank: int,
    t0: float,
    snr: float,
    *,
    above: bool | None = None,
    duration_h: float = 3.0,
) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S002-{rank:02d}",
        tic_id=tic,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=1800.0,
        depth_err_ppm=100.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=snr**2 / 2.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=rank,
        above_threshold=snr >= 7.0 if above is None else above,
    )


def events_frame(*events: EventRecord) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [e.event_id for e in events],
            "tic_id": [e.tic_id for e in events],
            "t0": [e.t0 for e in events],
            "duration_h": [e.duration_h for e in events],
            "depth_ppm": [e.depth_ppm for e in events],
            "snr_emp": [e.snr_emp for e in events],
            "above_threshold": [e.above_threshold for e in events],
        }
    )


def test_sector_transits_for_periodic_toi(cfg: SoloConfig) -> None:
    tois = toi_frame(toi_row(100, 1.01, epoch_btjd=1326.0, period_d=4.0))
    out = sector_toi_transits(tois, stars_frame((100, "ok")), 2)
    assert out["transit_btjd"].tolist() == [1326.0, 1330.0, 1334.0, 1338.0, 1342.0, 1346.0, 1350.0]
    assert out["n"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert set(out["tic_id"]) == {100}
    assert set(out["sector"]) == {2}
    assert list(out.columns)[:10] == [
        "toi",
        "tic_id",
        "tfopwg_disposition",
        "transit_btjd",
        "n",
        "period_d",
        "duration_h",
        "depth_ppm",
        "source",
        "alerted_utc",
    ]


def test_sector_transits_with_epoch_far_from_the_sector(cfg: SoloConfig) -> None:
    period = 104.872
    stars = stars_frame((100, "ok"))
    outside = toi_frame(toi_row(100, 1.01, epoch_btjd=3877.951, period_d=period))
    assert len(sector_toi_transits(outside, stars, 2)) == 0
    inside = toi_frame(toi_row(100, 1.01, epoch_btjd=1340.0 + 24 * period, period_d=period))
    single = sector_toi_transits(inside, stars, 2)
    assert len(single) == 1
    assert single["transit_btjd"].iloc[0] == pytest.approx(1340.0)
    assert single["n"].iloc[0] == -24


def test_sector_transits_period_less_and_span_edges(cfg: SoloConfig) -> None:
    tois = toi_frame(
        toi_row(100, 1.01, epoch_btjd=1340.0, period_d=np.nan),
        toi_row(100, 2.01, epoch_btjd=1360.0, period_d=np.nan),
        toi_row(100, 3.01, epoch_btjd=SPAN[0], period_d=np.nan),
        toi_row(100, 4.01, epoch_btjd=SPAN[1], period_d=0.0),
        toi_row(100, 5.01, epoch_btjd=np.nan, period_d=3.0),
    )
    out = sector_toi_transits(tois, stars_frame((100, "ok")), 2)
    assert sorted(out["toi"].tolist()) == [1.01, 3.01, 4.01]
    assert (out["n"] == 0).all()


def test_sector_transits_skip_stars_outside_and_absurd_periods(cfg: SoloConfig) -> None:
    tois = toi_frame(
        toi_row(100, 1.01),
        toi_row(999, 2.01),
        toi_row(100, 3.01, period_d=0.001),
    )
    out = sector_toi_transits(tois, stars_frame((100, "ok")), 2)
    assert set(out["tic_id"]) == {100}
    assert 3.01 not in set(out["toi"])
    empty = sector_toi_transits(tois, stars_frame((555, "ok")), 2)
    assert len(empty) == 0
    assert "transit_btjd" in empty.columns


def test_sector_transits_ignore_other_sectors_in_stars_table(cfg: SoloConfig) -> None:
    stars = stars_frame((100, "ok"))
    stars["sector"] = 3
    assert len(sector_toi_transits(toi_frame(toi_row(100, 1.01)), stars, 2)) == 0


def one_transit(moment: float, *, duration_h: float = 3.0, depth: float = 2000.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "toi": [1.01],
            "tic_id": [100],
            "tfopwg_disposition": ["PC"],
            "transit_btjd": [moment],
            "n": [0],
            "period_d": [np.nan],
            "duration_h": [duration_h],
            "depth_ppm": [depth],
            "source": ["spoc"],
            "alerted_utc": [""],
            "sector": [2],
        }
    )


def test_match_recovered_with_depth_ratio_and_verdict(cfg: SoloConfig) -> None:
    transits = one_transit(1340.0)
    events = events_frame(make_event(100, 1, 1340.05, 11.0))
    verdicts = pd.DataFrame(
        {"event_id": ["100-S002-01"], "verdict": ["rejected"], "stopped_at": ["shape"]}
    )
    out = match_transits(transits, events, verdicts, cfg)
    row = out.iloc[0]
    assert bool(row["recovered"]) is True
    assert bool(row["recovered_below_threshold"]) is False
    assert row["event_id"] == "100-S002-01"
    assert row["dt_d"] == pytest.approx(0.05)
    assert row["snr_emp"] == pytest.approx(11.0)
    assert row["depth_ratio"] == pytest.approx(0.9)
    assert row["verdict"] == "rejected"
    assert row["stopped_at"] == "shape"
    assert row["match_tolerance_d"] == pytest.approx(0.1875)


def test_match_tolerance_edges(cfg: SoloConfig) -> None:
    tol = 1.5 * 3.0 / 24.0
    for offset, expected in ((tol - 1e-6, True), (-(tol - 1e-6), True), (tol + 1e-3, False)):
        out = match_transits(
            one_transit(1340.0), events_frame(make_event(100, 1, 1340.0 + offset, 9.0)), None, cfg
        )
        assert bool(out["recovered"].iloc[0]) is expected


def test_match_minimum_tolerance_and_missing_duration(cfg: SoloConfig) -> None:
    floor = cfg.recovery.min_match_tolerance_d
    short = one_transit(1340.0, duration_h=0.5)
    assert match_transits(
        short, events_frame(make_event(100, 1, 1340.0 + floor - 1e-6, 9.0)), None, cfg
    )["recovered"].iloc[0]
    assert not match_transits(
        short, events_frame(make_event(100, 1, 1340.0 + floor + 1e-3, 9.0)), None, cfg
    )["recovered"].iloc[0]
    unknown = one_transit(1340.0, duration_h=np.nan)
    out = match_transits(unknown, events_frame(make_event(100, 1, 1340.05, 9.0)), None, cfg)
    assert bool(out["recovered"].iloc[0]) is True
    assert out["match_tolerance_d"].iloc[0] == pytest.approx(floor)


def test_match_below_threshold_only(cfg: SoloConfig) -> None:
    events = events_frame(make_event(100, 1, 1340.02, 5.5, above=False))
    out = match_transits(one_transit(1340.0), events, None, cfg)
    row = out.iloc[0]
    assert bool(row["recovered"]) is False
    assert bool(row["recovered_below_threshold"]) is True
    assert row["event_id"] == "100-S002-01"
    assert row["verdict"] == "none"
    assert row["stopped_at"] == ""


def test_match_prefers_above_threshold_then_highest_snr(cfg: SoloConfig) -> None:
    events = events_frame(
        make_event(100, 1, 1340.01, 6.0, above=False),
        make_event(100, 2, 1340.10, 8.0),
        make_event(100, 3, 1340.12, 15.0),
    )
    out = match_transits(one_transit(1340.0), events, None, cfg)
    assert out["event_id"].iloc[0] == "100-S002-03"
    assert bool(out["recovered"].iloc[0]) is True


def test_match_ignores_other_stars_and_handles_no_events(cfg: SoloConfig) -> None:
    events = events_frame(make_event(101, 1, 1340.0, 12.0))
    out = match_transits(one_transit(1340.0), events, None, cfg)
    row = out.iloc[0]
    assert bool(row["recovered"]) is False
    assert bool(row["recovered_below_threshold"]) is False
    assert row["event_id"] == ""
    assert math.isnan(row["snr_emp"])
    assert row["verdict"] == "none"
    empty = match_transits(one_transit(1340.0).iloc[0:0], events, None, cfg)
    assert len(empty) == 0
    assert "recovered" in empty.columns


def test_match_requires_event_columns(cfg: SoloConfig) -> None:
    with pytest.raises(ValueError, match="events lacks"):
        match_transits(one_transit(1340.0), pd.DataFrame({"tic_id": [100]}), None, cfg)


def make_products(
    *,
    tic: int = 100,
    sigma: float = 1.0e-4,
    gaps: tuple[tuple[float, float], ...] = (),
    unusable: tuple[tuple[float, float], ...] = (),
    cadence_s: float = 600.0,
) -> SimpleNamespace:
    step = cadence_s / 86400.0
    time = np.arange(SPAN[0], SPAN[1], step)
    keep = np.ones(time.size, dtype=bool)
    for lo, hi in gaps:
        keep &= ~((time >= lo) & (time <= hi))
    time = time[keep]
    rng = np.random.default_rng(tic)
    flat = 1.0 + rng.normal(0.0, sigma, time.size)
    usable = np.ones(time.size, dtype=bool)
    for lo, hi in unusable:
        usable &= ~((time >= lo) & (time <= hi))
    lc = LightCurveRecord(
        tic_id=tic,
        sector=2,
        author="SPOC",
        cadence_s=cadence_s,
        flux_column="pdcsap_flux",
        time=time,
        flux=flat,
        flux_err=np.full(time.size, sigma),
        quality=np.zeros(time.size, dtype=np.int32),
        usable=usable,
    )
    det = DetrendRecord(
        tic_id=tic,
        sector=2,
        method="biweight",
        trend=np.ones(time.size),
        flux_flat=flat,
        usable=usable,
        transit_mask=np.zeros(time.size, dtype=bool),
        point_scatter_ppm=sigma * 1e6,
    )
    return SimpleNamespace(lc=lc, detrends=[det])


class Rebuilder:
    def __init__(
        self, products: dict[int, SimpleNamespace], *, fail: set[int] | None = None
    ) -> None:
        self.products = products
        self.fail = fail or set()
        self.calls: list[int] = []

    def __call__(self, path: Path, cfg: SoloConfig) -> SimpleNamespace:
        tic = int(path.stem.split("_")[0])
        self.calls.append(tic)
        if tic in self.fail:
            raise RuntimeError("corrupt light curve")
        return self.products[tic]


@pytest.fixture
def run_dir(tmp_path: Path) -> RunDir:
    rd = RunDir.create(tmp_path / "data", "rec_test")
    rows = []
    for tic in (100, 200, 300, 400):
        path = tmp_path / "files" / f"{tic}_lc.fits"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"")
        rows.append({"path": str(path), "tic_id": tic, "sector": 2})
    pd.DataFrame(rows).to_parquet(rd.manifest_subset_path)
    return rd


def miss_row(
    tic: int, moment: float, *, duration_h: float = 3.0, depth: float = 2000.0, **extra: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "toi": 1.01,
        "tic_id": tic,
        "transit_btjd": moment,
        "duration_h": duration_h,
        "depth_ppm": depth,
        "sector": 2,
        "recovered": False,
        "recovered_below_threshold": False,
    }
    row.update(extra)
    return row


def test_diagnose_each_reason(run_dir: RunDir, cfg: SoloConfig) -> None:
    table = pd.DataFrame(
        [
            miss_row(100, 1340.0),
            miss_row(100, 1342.0, depth=40.0),
            miss_row(100, 1344.0, duration_h=40.0),
            miss_row(100, 1346.0, duration_h=0.2),
            miss_row(100, 1348.0, depth=np.nan),
            miss_row(100, 1349.0, duration_h=np.nan),
            miss_row(200, 1340.0),
            miss_row(300, 1340.0),
            miss_row(400, 1340.0),
            miss_row(500, 1340.0, detail="not_in_run"),
            miss_row(100, 1330.0, recovered=True),
            miss_row(100, 1331.0, recovered_below_threshold=True),
        ]
    )
    table["searched"] = True
    table.loc[table["tic_id"] == 500, "searched"] = False
    rebuild = Rebuilder(
        {
            100: make_products(tic=100),
            200: make_products(tic=200, gaps=((1339.8, 1340.2),)),
            300: make_products(tic=300, unusable=((1339.9375, 1340.03),)),
            400: make_products(tic=400),
        },
    )
    out = diagnose_misses(table, run_dir, cfg, rebuild=rebuild)
    assert len(out) == 10
    reasons = dict(
        zip(zip(out["tic_id"], out["transit_btjd"], strict=True), out["reason"], strict=True)
    )
    assert reasons[(100, 1340.0)] == "below_threshold_snr"
    assert reasons[(100, 1342.0)] == "depth_below_noise"
    assert reasons[(100, 1344.0)] == "duration_out_of_range"
    assert reasons[(100, 1346.0)] == "duration_out_of_range"
    assert reasons[(100, 1348.0)] == "other"
    assert reasons[(100, 1349.0)] == "other"
    assert reasons[(200, 1340.0)] == "transit_in_gap"
    assert reasons[(300, 1340.0)] == "partial_coverage"
    assert reasons[(400, 1340.0)] == "below_threshold_snr"
    assert reasons[(500, 1340.0)] == "star_not_searched"
    assert set(reasons.values()) <= set(MISS_REASONS)
    assert sorted(rebuild.calls) == [100, 200, 300, 400]

    detail = out.set_index(["tic_id", "transit_btjd"])
    strong = detail.loc[(100, 1340.0)]
    assert strong["n_in_transit"] == pytest.approx(18, abs=1)
    assert strong["coverage_frac"] == pytest.approx(1.0)
    assert strong["local_sigma_ppm"] == pytest.approx(100.0, rel=0.1)
    assert strong["expected_snr"] == pytest.approx(2000.0 / (100.0 / math.sqrt(18)), rel=0.15)
    weak = detail.loc[(100, 1342.0)]
    assert weak["expected_snr"] < 3.0
    assert "S/N" in weak["detail"]
    assert detail.loc[(200, 1340.0)]["n_in_transit"] == 0
    assert detail.loc[(300, 1340.0)]["coverage_frac"] < 0.5
    assert detail.loc[(500, 1340.0)]["detail"] == "not_in_run"
    assert "40.00 h" in detail.loc[(100, 1344.0)]["detail"]
    assert "depth" in detail.loc[(100, 1348.0)]["detail"]
    assert "duration" in detail.loc[(100, 1349.0)]["detail"]


def test_diagnose_rebuilds_each_star_once(run_dir: RunDir, cfg: SoloConfig) -> None:
    table = pd.DataFrame([miss_row(100, 1330.0 + k) for k in range(6)])
    rebuild = Rebuilder({100: make_products(tic=100)})
    out = diagnose_misses(table, run_dir, cfg, rebuild=rebuild)
    assert rebuild.calls == [100]
    assert len(out) == 6


def test_diagnose_rebuild_failures_and_limits(
    run_dir: RunDir, cfg: SoloConfig, tmp_path: Path
) -> None:
    table = pd.DataFrame(
        [miss_row(100, 1340.0), miss_row(200, 1340.0), miss_row(600, 1340.0), miss_row(300, 1340.0)]
    )
    rebuild = Rebuilder({100: make_products(tic=100), 300: make_products(tic=300)}, fail={200})
    out = diagnose_misses(table, run_dir, cfg, rebuild=rebuild)
    by_tic = out.set_index("tic_id")
    assert by_tic.loc[100, "reason"] == "below_threshold_snr"
    assert by_tic.loc[200, "reason"] == "rebuild_failed"
    assert "corrupt light curve" in by_tic.loc[200, "detail"]
    assert by_tic.loc[600, "reason"] == "rebuild_failed"
    assert by_tic.loc[600, "detail"] == "light-curve file not found"
    assert by_tic.loc[300, "reason"] == "below_threshold_snr"

    limited_calls = Rebuilder({100: make_products(tic=100), 200: make_products(tic=200)})
    limited = diagnose_misses(
        pd.DataFrame([miss_row(100, 1340.0), miss_row(200, 1340.0)]),
        run_dir,
        cfg,
        rebuild=limited_calls,
        max_rebuilds=1,
    )
    assert limited_calls.calls == [100]
    row = limited.set_index("tic_id").loc[200]
    assert row["reason"] == "other"
    assert "rebuild limit" in row["detail"]


def test_diagnose_finds_files_in_the_bulk_directory(cfg: SoloConfig, tmp_path: Path) -> None:
    rd = RunDir.create(tmp_path / "data2", "rec_bulk")
    directory = cfg.data.root / "cache" / "bulk" / "s0002"
    directory.mkdir(parents=True)
    name = "tess2018234235059-s0002-0000000000000100-0121-s_lc.fits"
    (directory / name).write_bytes(b"")
    seen: list[str] = []

    def rebuild(path: Path, config: SoloConfig) -> SimpleNamespace:
        seen.append(path.name)
        return make_products(tic=100)

    out = diagnose_misses(pd.DataFrame([miss_row(100, 1340.0)]), rd, cfg, rebuild=rebuild)
    assert seen == [name]
    assert out["reason"].iloc[0] == "below_threshold_snr"


def test_diagnose_without_misses(run_dir: RunDir, cfg: SoloConfig) -> None:
    table = pd.DataFrame([miss_row(100, 1340.0, recovered=True)])
    out = diagnose_misses(table, run_dir, cfg, rebuild=Rebuilder({}))
    assert len(out) == 0
    assert "reason" in out.columns


def test_diagnose_picks_detrend_by_duration_band(run_dir: RunDir, cfg: SoloConfig) -> None:
    products = make_products(tic=100, sigma=1.0e-4)
    noisy = make_products(tic=101, sigma=5.0e-3).detrends[0]
    products.detrends = [products.detrends[0], noisy, noisy]
    table = pd.DataFrame([miss_row(100, 1340.0, duration_h=3.0, depth=2000.0)])
    low = diagnose_misses(table, run_dir, cfg, rebuild=Rebuilder({100: products}))
    assert low["reason"].iloc[0] == "below_threshold_snr"
    table_long = pd.DataFrame([miss_row(100, 1340.0, duration_h=20.0, depth=2000.0)])
    high = diagnose_misses(table_long, run_dir, cfg, rebuild=Rebuilder({100: products}))
    assert high["local_sigma_ppm"].iloc[0] == pytest.approx(5000.0, rel=0.15)


@pytest.fixture
def scenario(tmp_path: Path, cfg: SoloConfig) -> dict[str, Any]:
    rd = RunDir.create(tmp_path / "data", "rec_e2e")
    stars = stars_frame((100, "ok"), (200, "ok"), (300, "failed"), (700, "ok"))
    stars.to_parquet(rd.stars_path)
    events = [
        make_event(100, 1, 1326.02, 12.0),
        make_event(100, 2, 1330.0, 9.0),
        make_event(100, 3, 1334.0, 6.0, above=False),
        make_event(100, 4, 1338.05, 8.0),
        make_event(100, 5, 1342.5, 10.0),
        make_event(200, 1, 1347.0, 20.0),
    ]
    write_events(events, rd.events_path, run_id=rd.run_id)
    write_verdicts(
        [
            Verdict(event_id="100-S002-01", tic_id=100, sector=2, verdict="survivor"),
            Verdict(event_id="100-S002-02", tic_id=100, sector=2, verdict="known", n_known=1),
            Verdict(
                event_id="100-S002-04",
                tic_id=100,
                sector=2,
                verdict="rejected",
                stopped_at="shape",
            ),
        ],
        rd.verdicts_path,
    )
    files = []
    for tic in (100, 200):
        path = tmp_path / "files" / f"{tic}_lc.fits"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"")
        files.append({"path": str(path), "tic_id": tic, "sector": 2})
    pd.DataFrame(files).to_parquet(rd.manifest_subset_path)
    directory = cfg.data.root / "cache" / "bulk" / "s0002"
    directory.mkdir(parents=True)
    (directory / "tess2018234235059-s0002-0000000000000400-0121-s_lc.fits").write_bytes(b"")
    tois = toi_frame(
        toi_row(100, 1.01, tfopwg_disposition="PC", epoch_btjd=1326.0, period_d=4.0),
        toi_row(200, 2.01, tfopwg_disposition="CP", epoch_btjd=1340.0, period_d=np.nan),
        toi_row(300, 3.01),
        toi_row(400, 4.01),
        toi_row(500, 5.01, sectors="1,2"),
        toi_row(600, 6.01, sectors="10"),
        toi_row(700, 7.01, epoch_btjd=1500.0, period_d=np.nan),
        toi_row(800, 8.01),
    )
    target_list = pd.DataFrame({"tic_id": [100, 200, 300, 400, 700, 800]})
    rebuild = Rebuilder(
        {100: make_products(tic=100), 200: make_products(tic=200, gaps=((1339.8, 1340.2),))}
    )
    return {"rd": rd, "known": KnownSources(toi=tois), "targets": target_list, "rebuild": rebuild}


def test_recover_tois_end_to_end(scenario: dict[str, Any], cfg: SoloConfig) -> None:
    rd: RunDir = scenario["rd"]
    result = recover_tois(
        rd,
        cfg,
        known=scenario["known"],
        target_list=scenario["targets"],
        rebuild=scenario["rebuild"],
    )
    assert result["run_id"] == "rec_e2e"
    assert result["sector"] == 2
    assert result["n_tois_in_table"] == 8
    assert result["n_tois_in_sector"] == 7
    assert result["n_tois_searched"] == 3
    assert result["n_tois_not_searched"] == 4
    assert result["not_searched_by_detail"] == {
        "not_in_sector_target_list": 1,
        "no_light_curve_file": 1,
        "not_in_run": 1,
        "analysis_failed": 1,
        "no_usable_data": 0,
    }
    assert result["n_tois_with_transits"] == 2
    assert result["n_tois_recovered"] == 1
    assert result["n_transits"] == 8
    assert result["n_recovered"] == 3
    assert result["n_below_threshold"] == 1
    assert result["n_missed"] == 4
    assert result["recovered_fraction"] == pytest.approx(3 / 8)
    assert (
        result["n_recovered"] + result["n_below_threshold"] + result["n_missed"]
        == result["n_transits"]
    )
    reasons = result["misses_by_reason"]
    assert set(reasons) == set(MISS_REASONS)
    assert sum(reasons.values()) == result["n_missed"]
    assert reasons["below_threshold_snr"] == 3
    assert reasons["transit_in_gap"] == 1
    assert result["recovered_by_verdict"] == {"survivor": 1, "known": 1, "rejected": 1, "none": 0}
    assert result["by_disposition"]["PC"]["n"] == 7
    assert result["by_disposition"]["PC"]["recovered"] == 3
    assert result["by_disposition"]["CP"]["n"] == 1
    assert result["by_disposition"]["CP"]["recovered"] == 0
    assert result["by_disposition"]["PC"]["err"] == pytest.approx(math.sqrt(3 / 7 * 4 / 7 / 7))
    assert result["single_transit"]["n"] == 1
    assert result["single_transit"]["recovered"] == 0
    assert result["median_depth_ratio"] == pytest.approx(0.9)
    assert result["toi_snapshot"] is None
    assert len(scenario["rebuild"].calls) == 2


def test_recover_tois_writes_files(scenario: dict[str, Any], cfg: SoloConfig) -> None:
    rd: RunDir = scenario["rd"]
    result = recover_tois(
        rd,
        cfg,
        known=scenario["known"],
        target_list=scenario["targets"],
        rebuild=scenario["rebuild"],
    )
    directory = rd.recovery_dir
    table = pd.read_csv(directory / "toi_recovery.csv")
    assert len(table) == result["n_transits"]
    assert table["recovered"].sum() == 3
    assert {"reason", "detail", "verdict", "event_id", "expected_snr"} <= set(table.columns)
    misses = pd.read_csv(directory / "misses.csv")
    assert len(misses) == result["n_missed"]
    assert set(misses["reason"]) == {"below_threshold_snr", "transit_in_gap"}
    not_searched = pd.read_csv(directory / "not_searched.csv")
    assert sorted(not_searched["tic_id"]) == [300, 400, 500, 800]
    saved = json.loads(
        (directory / "toi_recovery.json").read_text(encoding="utf-8"),
        parse_constant=lambda name: pytest.fail(f"non-finite constant {name}"),
    )
    assert saved["n_recovered"] == result["n_recovered"]
    assert saved["misses_by_reason"] == result["misses_by_reason"]
    assert not list(directory.glob("*.tmp"))


def test_recover_tois_without_any_transit(tmp_path: Path, cfg: SoloConfig) -> None:
    rd = RunDir.create(tmp_path / "data", "rec_none")
    stars_frame((700, "ok")).to_parquet(rd.stars_path)
    write_events([], rd.events_path, run_id=rd.run_id)
    known = KnownSources(toi=toi_frame(toi_row(700, 7.01, epoch_btjd=1500.0, period_d=np.nan)))
    result = recover_tois(rd, cfg, known=known, target_list=pd.DataFrame({"tic_id": [700]}))
    assert result["n_transits"] == 0
    assert result["recovered_fraction"] is None
    assert result["n_tois_with_transits"] == 0
    assert all(v == 0 for v in result["misses_by_reason"].values())
    assert (rd.recovery_dir / "toi_recovery.csv").is_file()


def test_recover_tois_missing_inputs(tmp_path: Path, cfg: SoloConfig) -> None:
    rd = RunDir.create(tmp_path / "data", "rec_missing")
    with pytest.raises(FileNotFoundError, match="s3_stars"):
        recover_tois(rd, cfg, known=KnownSources())
    stars_frame((100, "ok")).to_parquet(rd.stars_path)
    with pytest.raises(FileNotFoundError, match="s3_events"):
        recover_tois(rd, cfg, known=KnownSources())


def test_recover_tois_survives_unavailable_target_list(
    scenario: dict[str, Any], cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise RuntimeError("offline")

    monkeypatch.setattr("solo.data.bulk.sector_target_list", broken)
    result = recover_tois(scenario["rd"], cfg, known=scenario["known"], rebuild=scenario["rebuild"])
    assert result["n_transits"] == 8
    assert result["not_searched_by_detail"]["not_in_sector_target_list"] == 0


def test_recover_tois_loads_toi_table_when_not_injected(
    scenario: dict[str, Any], cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = scenario["known"].toi
    calls: list[int] = []

    def fake_table(config: SoloConfig, **kwargs: Any) -> pd.DataFrame:
        calls.append(1)
        return frame

    monkeypatch.setattr("solo.recovery.toi_table", fake_table)
    monkeypatch.setattr("solo.recovery.table_snapshot", lambda config, stem, **kw: None)
    result = recover_tois(
        scenario["rd"], cfg, target_list=scenario["targets"], rebuild=scenario["rebuild"]
    )
    assert calls == [1]
    assert result["n_transits"] == 8


def _capped_event(tic: int, rank: int, t0: float) -> EventRecord:
    return EventRecord(
        event_id=f"{tic}-S002-{rank:02d}",
        tic_id=tic,
        sector=2,
        t0=t0,
        duration_h=3.0,
        depth_ppm=900.0,
        depth_err_ppm=50.0,
        snr_white=20.0,
        snr_emp=20.0,
        dlogl=200.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=rank,
        scale_band_h=(0.5, 4.0),
    )


def test_diagnose_names_the_event_cap(run_dir: RunDir, cfg: SoloConfig) -> None:
    products = make_products(tic=100, sigma=1.0e-4)
    cap = cfg.search.max_events_per_star
    products.events = [_capped_event(100, i + 1, 1330.0 + i) for i in range(cap)]
    table = pd.DataFrame([miss_row(100, 1340.0, duration_h=3.0, depth=2000.0)])
    out = diagnose_misses(table, run_dir, cfg, rebuild=Rebuilder({100: products}))
    assert out["reason"].iloc[0] == "event_cap"
    assert "stronger events" in out["detail"].iloc[0]
    products.events = products.events[:-1]
    fewer = diagnose_misses(table, run_dir, cfg, rebuild=Rebuilder({100: products}))
    assert fewer["reason"].iloc[0] == "below_threshold_snr"
    long_table = pd.DataFrame([miss_row(100, 1340.0, duration_h=20.0, depth=20000.0)])
    products.events = [_capped_event(100, i + 1, 1330.0 + i) for i in range(cap)]
    other_band = diagnose_misses(long_table, run_dir, cfg, rebuild=Rebuilder({100: products}))
    assert other_band["reason"].iloc[0] != "event_cap"
