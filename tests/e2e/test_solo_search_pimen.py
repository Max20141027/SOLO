from __future__ import annotations

import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.network

DATA_ROOT = Path("C:/SOLO_data")
PIMEN_TIC = 261136679
PIMEN_C_PERIOD_D = 6.2679
PIMEN_C_EPOCH_BTJD = 1325.504
TOLERANCE_D = 0.05
MIN_MATCHED_EVENTS = 3


def _matches_ephemeris(t0: float, predicted: list[float]) -> bool:
    return any(abs(t0 - tp) <= TOLERANCE_D for tp in predicted)


@pytest.mark.network
def test_solo_search_pimen_sector_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from solo.cli import app
    from solo.io.records import load_lightcurve, read_events
    from typer.testing import CliRunner

    monkeypatch.setenv("SOLO_DATA_DIR", str(DATA_ROOT))
    runs_dir = DATA_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in runs_dir.iterdir() if p.is_dir()}

    research_log = tmp_path / "rl.jsonl"
    result = CliRunner().invoke(
        app,
        ["search", "--tic", str(PIMEN_TIC), "--sectors", "1", "--research-log", str(research_log)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    new_runs = sorted({p.name for p in runs_dir.iterdir() if p.is_dir()} - before)
    assert len(new_runs) == 1, new_runs
    run_dir = runs_dir / new_runs[-1]
    assert run_dir.name in result.output

    for name in (
        "provenance.json",
        "config.yaml",
        "s3_events.parquet",
        "manifest_subset.parquet",
        f"lc/TIC{PIMEN_TIC}_S001.npz",
    ):
        assert (run_dir / name).exists(), name
    figures = sorted((run_dir / "figures").glob("*.png"))
    assert figures, "no figure written"
    assert all(str(p) in result.output for p in figures)

    lc = load_lightcurve(run_dir / f"lc/TIC{PIMEN_TIC}_S001.npz")
    t_min, t_max = float(lc.time[0]), float(lc.time[-1])
    n_min = math.ceil((t_min - PIMEN_C_EPOCH_BTJD) / PIMEN_C_PERIOD_D)
    n_max = math.floor((t_max - PIMEN_C_EPOCH_BTJD) / PIMEN_C_PERIOD_D)
    predicted = [PIMEN_C_EPOCH_BTJD + n * PIMEN_C_PERIOD_D for n in range(n_min, n_max + 1)]
    assert len(predicted) >= MIN_MATCHED_EVENTS

    events = read_events(run_dir / "s3_events.parquet")
    assert events, "no events in s3_events.parquet"
    assert all(ev.tic_id == PIMEN_TIC and ev.sector == 1 for ev in events)
    assert all(ev.run_id == run_dir.name for ev in events)

    matched = [ev for ev in events if _matches_ephemeris(ev.t0, predicted)]
    summary = [(ev.rank_in_star, round(ev.t0, 4), round(ev.snr_emp, 1)) for ev in events]
    assert len(matched) >= MIN_MATCHED_EVENTS, f"events (rank, t0, snr_emp): {summary}"

    top = min(events, key=lambda ev: ev.rank_in_star)
    assert _matches_ephemeris(top.t0, predicted), f"top event at {top.t0:.4f}; {summary}"
