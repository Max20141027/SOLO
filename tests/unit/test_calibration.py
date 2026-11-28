from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from solo.calibration import (
    CURVE_COLUMNS,
    calibrate,
    false_alarm_curve,
    plot_false_alarm_curve,
    poisson_interval,
    recommend_threshold,
)
from solo.config import SoloConfig
from solo.io import write_events
from solo.io.rundir import RunDir
from solo.models import EventRecord

GRID = [5.0, 6.0, 7.0, 8.0, 10.0]


def frame(
    snr: np.ndarray,
    *,
    partial: np.ndarray | None = None,
    band: tuple[float, float] | None = (0.5, 4.0),
    family: str = "box",
    tmag: np.ndarray | None = None,
) -> pd.DataFrame:
    n = len(snr)
    data: dict[str, object] = {
        "snr_emp": np.asarray(snr, dtype=float),
        "partial": np.zeros(n, dtype=bool) if partial is None else partial,
        "scale_band_lo_h": np.full(n, np.nan if band is None else band[0]),
        "scale_band_hi_h": np.full(n, np.nan if band is None else band[1]),
        "template_family": [family] * n,
    }
    if tmag is not None:
        data["tmag"] = tmag
    return pd.DataFrame(data)


def noise_snr(rng: np.random.Generator, n: int) -> np.ndarray:
    return 5.0 + rng.exponential(0.6, size=n)


def test_identical_curves_have_zero_purity() -> None:
    rng = np.random.default_rng(1)
    snr = noise_snr(rng, 20000)
    curve = false_alarm_curve(frame(snr), frame(snr), 10000, GRID)
    assert list(curve.columns) == list(CURVE_COLUMNS)
    assert (curve["excess"] == 0).all()
    populated = curve[curve["n_real"] > 0]
    assert (populated["purity"] == 0.0).all()
    assert curve["fa_per_star"].iloc[0] == pytest.approx(curve["real_per_star"].iloc[0])


def test_independent_noise_has_purity_near_zero() -> None:
    rng = np.random.default_rng(2)
    curve = false_alarm_curve(
        frame(noise_snr(rng, 40000)), frame(noise_snr(rng, 40000)), 20000, [5.0, 5.5, 6.0]
    )
    assert np.all(np.abs(curve["purity"].to_numpy()) < 0.05)


def test_injected_population_has_purity_near_one_above_noise() -> None:
    rng = np.random.default_rng(3)
    noise = noise_snr(rng, 20000)
    signal = rng.uniform(9.0, 20.0, size=300)
    real = frame(np.concatenate([noise, signal]))
    inverted = frame(noise_snr(rng, 20000))
    curve = false_alarm_curve(real, inverted, 10000, [5.0, 9.0, 12.0])
    assert curve["purity"].iloc[0] < 0.1
    assert curve["purity"].iloc[1] > 0.9
    assert curve["purity"].iloc[2] > 0.99
    assert curve["n_real"].iloc[2] >= 200


def test_poisson_interval_values() -> None:
    lo, hi = poisson_interval(np.array([0, 1, 10, 100]))
    assert lo[0] == 0.0
    assert hi[0] == pytest.approx(1.841, abs=0.01)
    counts = np.array([0, 1, 10, 100])
    assert np.all(lo <= counts)
    assert np.all(hi >= counts)
    assert lo[3] == pytest.approx(90.0, abs=1.5)
    assert hi[3] == pytest.approx(110.5, abs=1.5)


def test_rates_and_intervals_are_per_star() -> None:
    real = frame(np.array([5.5, 6.5, 7.5, 8.5, 9.5]))
    inverted = frame(np.array([5.2, 7.2]))
    curve = false_alarm_curve(real, inverted, 4, [5.0, 7.0, 9.0, 11.0])
    assert curve["n_real"].tolist() == [5, 3, 1, 0]
    assert curve["n_inverted"].tolist() == [2, 1, 0, 0]
    assert curve["fa_per_star"].tolist() == [0.5, 0.25, 0.0, 0.0]
    assert curve["real_per_star"].tolist() == [1.25, 0.75, 0.25, 0.0]
    assert curve["excess"].tolist() == [3, 2, 1, 0]
    assert curve["purity"].iloc[:3].tolist() == pytest.approx([0.6, 2 / 3, 1.0])
    assert math.isnan(curve["purity"].iloc[3])
    assert (curve["fa_lo_per_star"] <= curve["fa_per_star"]).all()
    assert (curve["fa_hi_per_star"] >= curve["fa_per_star"]).all()
    assert curve["fa_hi_per_star"].iloc[3] > 0.0


def test_threshold_is_inclusive_and_grid_is_sorted() -> None:
    real = frame(np.array([7.0, 7.0, 6.9]))
    curve = false_alarm_curve(real, frame(np.array([7.0])), 1, [8.0, 7.0, 7.0, 6.0])
    assert curve["threshold"].tolist() == [6.0, 7.0, 8.0]
    assert curve["n_real"].tolist() == [3, 2, 0]
    assert curve["n_inverted"].tolist() == [1, 1, 0]


def test_partial_events_are_counted_by_stat_and_reported_separately() -> None:
    real = frame(np.array([6.0, 7.5, 8.0]), partial=np.array([True, False, True]))
    inverted = frame(np.array([6.5, 7.2]), partial=np.array([True, True]))
    curve = false_alarm_curve(real, inverted, 10, [6.0, 7.0, 7.9])
    assert curve["n_real"].tolist() == [3, 2, 1]
    assert curve["n_real_partial"].tolist() == [2, 1, 1]
    assert curve["n_inverted"].tolist() == [2, 1, 0]
    assert curve["n_inverted_partial"].tolist() == [2, 1, 0]


def test_other_statistic_and_missing_statistic() -> None:
    real = frame(np.array([6.0]))
    real["dlogl"] = [30.0]
    inverted = frame(np.array([6.0]))
    inverted["dlogl"] = [10.0]
    curve = false_alarm_curve(real, inverted, 1, [20.0], stat="dlogl")
    assert curve["n_real"].tolist() == [1]
    assert curve["n_inverted"].tolist() == [0]
    with pytest.raises(ValueError, match="missing"):
        false_alarm_curve(real, inverted, 1, [20.0], stat="nope")


def test_empty_frames_give_zero_counts() -> None:
    curve = false_alarm_curve(pd.DataFrame(), pd.DataFrame(), 100, GRID)
    assert (curve["n_real"] == 0).all()
    assert (curve["n_inverted"] == 0).all()
    assert curve["purity"].isna().all()
    assert (curve["fa_per_star"] == 0.0).all()
    zero_stars = false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), 0, [5.0])
    assert zero_stars["fa_per_star"].isna().all()


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="grid"):
        false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), 1, [])
    with pytest.raises(ValueError, match="grid"):
        false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), 1, [float("nan")])
    with pytest.raises(ValueError, match="negative"):
        false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), -1, [5.0])
    with pytest.raises(ValueError, match="by must"):
        false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), 1, [5.0], by="colour")
    with pytest.raises(ValueError, match="grouping"):
        false_alarm_curve(frame(np.array([6.0])), frame(np.array([6.0])), {"a": 1}, [5.0])


def test_grouped_by_scale_band() -> None:
    real = pd.concat(
        [
            frame(np.array([6.0, 7.0, 9.0]), band=(0.5, 4.0)),
            frame(np.array([8.0]), band=(4.0, 12.0)),
        ],
        ignore_index=True,
    )
    inverted = pd.concat(
        [frame(np.array([6.5]), band=(0.5, 4.0)), frame(np.array([5.5, 7.5]), band=(4.0, 12.0))],
        ignore_index=True,
    )
    curve = false_alarm_curve(real, inverted, 10, [5.0, 7.0], by="scale_band")
    assert set(curve["by"]) == {"scale_band"}
    assert curve["group"].drop_duplicates().tolist() == ["0.5-4 h", "4-12 h"]
    low = curve[curve["group"] == "0.5-4 h"]
    assert low["n_real"].tolist() == [3, 2]
    assert low["n_inverted"].tolist() == [1, 0]
    high = curve[curve["group"] == "4-12 h"]
    assert high["n_real"].tolist() == [1, 1]
    assert high["n_inverted"].tolist() == [2, 1]
    overall = false_alarm_curve(real, inverted, 10, [5.0, 7.0])
    summed = curve.groupby("threshold")[["n_real", "n_inverted"]].sum()
    assert summed["n_real"].tolist() == overall["n_real"].tolist()
    assert summed["n_inverted"].tolist() == overall["n_inverted"].tolist()


def test_grouped_by_band_without_band_and_by_family() -> None:
    real = pd.concat(
        [frame(np.array([6.0]), band=None), frame(np.array([6.0]), family="trapezoid")],
        ignore_index=True,
    )
    curve = false_alarm_curve(real, frame(np.array([], dtype=float)), 5, [5.0], by="scale_band")
    assert curve["group"].tolist() == ["0.5-4 h", "none"]
    by_family = false_alarm_curve(
        real, frame(np.array([], dtype=float)), 5, [5.0], by="template_family"
    )
    assert by_family["group"].tolist() == ["box", "trapezoid"]
    assert by_family["n_real"].tolist() == [1, 1]


def test_grouped_by_tmag_bin_with_per_bin_star_counts() -> None:
    real = frame(np.array([6.0, 6.5, 7.0, 7.5]), tmag=np.array([7.9, 8.1, 9.5, np.nan]))
    inverted = frame(np.array([6.2]), tmag=np.array([9.9]))
    curve = false_alarm_curve(
        real, inverted, {"6-8": 100, "8-10": 50, "unknown": 0, "12-14": 10}, [5.0], by="tmag_bin"
    )
    assert curve["group"].tolist() == ["6-8", "8-10", "12-14", "unknown"]
    by_group = curve.set_index("group")
    assert by_group.loc["6-8", "n_real"] == 1
    assert by_group.loc["8-10", "n_real"] == 2
    assert by_group.loc["8-10", "n_inverted"] == 1
    assert by_group.loc["8-10", "fa_per_star"] == pytest.approx(1 / 50)
    assert by_group.loc["12-14", "n_real"] == 0
    assert by_group.loc["unknown", "n_real"] == 1
    assert math.isnan(by_group.loc["unknown", "fa_per_star"])


def test_recommend_threshold_edge_cases() -> None:
    curve = pd.DataFrame(
        {"threshold": [5.0, 6.0, 7.0, 8.0], "fa_per_star": [0.5, 0.01, 0.001, 0.0]}
    )
    assert recommend_threshold(curve, 0.001) == 7.0
    assert recommend_threshold(curve, 0.0) == 8.0
    assert recommend_threshold(curve, 0.02) == 6.0
    assert recommend_threshold(curve, 10.0) == 5.0
    assert recommend_threshold(curve.iloc[:2], 0.001) is None
    assert recommend_threshold(curve.iloc[0:0], 0.001) is None
    nan_curve = pd.DataFrame({"threshold": [5.0, 6.0], "fa_per_star": [np.nan, np.nan]})
    assert recommend_threshold(nan_curve, 0.5) is None
    unsorted = pd.DataFrame({"threshold": [8.0, 6.0, 7.0], "fa_per_star": [0.0, 0.01, 0.001]})
    assert recommend_threshold(unsorted, 0.001) == 7.0
    with pytest.raises(ValueError, match="target"):
        recommend_threshold(curve, -1.0)


def test_recommend_threshold_uses_overall_block_of_combined_curve() -> None:
    real = frame(np.array([6.0, 7.0]))
    inverted = frame(np.array([5.5]))
    overall = false_alarm_curve(real, inverted, 1000, [5.0, 6.0])
    by_band = false_alarm_curve(real, inverted, 1000, [5.0, 6.0], by="scale_band")
    combined = pd.concat([overall, by_band], ignore_index=True)
    assert recommend_threshold(combined, 0.0005) == 6.0
    assert recommend_threshold(by_band, 0.0005) == 6.0
    mixed = pd.concat([by_band, by_band.assign(group="other")], ignore_index=True)
    with pytest.raises(ValueError, match="single block"):
        recommend_threshold(mixed, 0.5)


def test_figure_is_written(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    real = frame(np.concatenate([noise_snr(rng, 5000), rng.uniform(8, 15, 50)]))
    inverted = frame(noise_snr(rng, 5000))
    combined = pd.concat(
        [
            false_alarm_curve(real, inverted, 2000, GRID),
            false_alarm_curve(real, inverted, 2000, GRID, by="scale_band"),
        ],
        ignore_index=True,
    )
    path = plot_false_alarm_curve(
        combined,
        tmp_path / "sub" / "curve.png",
        recommended=7.0,
        current=7.0,
        target_fa_per_star=0.001,
        title="test",
    )
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not list((tmp_path / "sub").glob("*.tmp"))
    only_overall = plot_false_alarm_curve(
        false_alarm_curve(real, inverted, 2000, GRID),
        tmp_path / "overall.png",
        recommended=None,
        current=7.0,
        target_fa_per_star=0.001,
        title="no bands",
    )
    assert only_overall.stat().st_size > 1000
    empty = plot_false_alarm_curve(
        false_alarm_curve(
            frame(np.array([], dtype=float)), frame(np.array([], dtype=float)), 5, GRID
        ),
        tmp_path / "empty.png",
        recommended=None,
        current=7.0,
        target_fa_per_star=0.001,
        title="empty",
    )
    assert empty.is_file()


def make_event(
    tic: int,
    rank: int,
    snr: float,
    *,
    prefix: str = "",
    band: tuple[float, float] = (0.5, 4.0),
    above: bool | None = None,
    partial: bool = False,
) -> EventRecord:
    return EventRecord(
        event_id=f"{prefix}{tic}-S002-{rank:02d}",
        tic_id=tic,
        sector=2,
        t0=1330.0 + rank,
        duration_h=2.0,
        depth_ppm=1000.0,
        depth_err_ppm=50.0,
        snr_white=snr,
        snr_emp=snr,
        dlogl=snr**2 / 2.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        partial=partial,
        rank_in_star=rank,
        scale_band_h=band,
        above_threshold=snr >= 7.0 if above is None else above,
    )


@pytest.fixture
def run_dir(cfg: SoloConfig, tmp_path: Path) -> RunDir:
    rd = RunDir.create(tmp_path / "data", "calib_test")
    rng = np.random.default_rng(5)
    n_stars = 400
    tics = list(range(1000, 1000 + n_stars))
    stars = pd.DataFrame(
        {
            "tic_id": [*tics, 9000, 9001],
            "sector": 2,
            "tmag": [*rng.uniform(6.0, 13.0, n_stars).tolist(), 10.0, 10.0],
            "status": ["ok"] * n_stars + ["failed", "no_data"],
        }
    )
    stars.to_parquet(rd.stars_path)
    real: list[EventRecord] = []
    inverted: list[EventRecord] = []
    for tic in tics:
        for rank, snr in enumerate(5.0 + rng.exponential(0.5, size=2), start=1):
            real.append(make_event(tic, rank, float(snr)))
        if rng.random() < 0.9:
            inverted.append(make_event(tic, 1, float(5.0 + rng.exponential(0.5)), prefix="inv-"))
    for k in range(20):
        real.append(make_event(tics[k], 3, 12.0 + k, band=(4.0, 12.0)))
    write_events(real, rd.events_path, run_id=rd.run_id)
    write_events(inverted, rd.events_inverted_path, run_id=rd.run_id)
    return rd


def test_calibrate_end_to_end(run_dir: RunDir, cfg: SoloConfig) -> None:
    default_text = (
        Path("configs/default.yaml").read_bytes() if Path("configs/default.yaml").exists() else b""
    )
    result = calibrate(run_dir, cfg)
    assert result["run_id"] == "calib_test"
    assert result["sector"] == 2
    assert result["n_stars"] == 400
    assert result["n_stars_not_ok"] == 2
    assert result["current_threshold"] == cfg.search.snr_threshold
    assert result["target_fa_per_star"] == cfg.calibration.target_fa_per_star
    assert result["grid"] == sorted(cfg.calibration.snr_grid)
    assert len(result["curve"]) == len(cfg.calibration.snr_grid)
    assert result["n_real_above_current"] > result["n_inverted_above_current"]
    assert result["fa_at_current"] == pytest.approx(result["n_inverted_above_current"] / 400)
    assert result["n_real_flagged_above_threshold"] >= result["n_real_above_current"] - 1
    recommended = result["recommended_threshold"]
    assert recommended is None or recommended in cfg.calibration.snr_grid
    if recommended is not None:
        row = next(r for r in result["curve"] if r["threshold"] == recommended)
        assert row["fa_per_star"] <= cfg.calibration.target_fa_per_star

    directory = run_dir.calibration_dir
    assert (directory / "false_alarm_curve.png").read_bytes()[:4] == b"\x89PNG"
    csv = pd.read_csv(directory / "false_alarm_curve.csv")
    assert list(csv.columns) == list(CURVE_COLUMNS)
    assert {"all", "scale_band", "tmag_bin", "template_family"} <= set(csv["by"])
    overall = csv[csv["by"] == "all"]
    assert len(overall) == len(cfg.calibration.snr_grid)
    bins = csv[csv["by"] == "tmag_bin"]
    assert bins["group"].str.match(r"^\d+-\d+$").all()
    saved = json.loads(
        (directory / "calibration.json").read_text(encoding="utf-8"),
        parse_constant=lambda name: pytest.fail(f"non-finite constant {name}"),
    )
    assert saved["n_stars"] == 400
    assert saved["recommended_threshold"] == recommended
    assert set(saved["recommended_by_scale_band"]) == {"0.5-4 h", "4-12 h"}
    assert not list(directory.glob("*.tmp"))
    if default_text:
        assert Path("configs/default.yaml").read_bytes() == default_text


def test_calibrate_handles_empty_inverted_and_missing_files(
    run_dir: RunDir, cfg: SoloConfig
) -> None:
    write_events([], run_dir.events_inverted_path, run_id=run_dir.run_id)
    result = calibrate(run_dir, cfg)
    assert result["n_inverted_above_current"] == 0
    assert result["fa_at_current"] == 0.0
    assert result["recommended_threshold"] == min(cfg.calibration.snr_grid)
    run_dir.events_inverted_path.unlink()
    with pytest.raises(FileNotFoundError, match="s3_events_inverted"):
        calibrate(run_dir, cfg)


def test_calibrate_requires_searched_stars(run_dir: RunDir, cfg: SoloConfig) -> None:
    stars = pd.read_parquet(run_dir.stars_path)
    stars["status"] = "failed"
    stars.to_parquet(run_dir.stars_path)
    with pytest.raises(ValueError, match="no star has status"):
        calibrate(run_dir, cfg)
