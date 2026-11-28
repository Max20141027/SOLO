from __future__ import annotations

from pathlib import Path

import pytest
from solo.io.rundir import RunDir

RUN_ID = "01ARZ3NDEKTSV4RRFFQ69G5FAV"
TEN_DIGIT_TIC = 9_999_999_999


def test_create_makes_the_layout(tmp_path: Path) -> None:
    rd = RunDir.create(tmp_path, RUN_ID)

    assert rd.root == tmp_path / "runs" / RUN_ID
    assert rd.run_id == RUN_ID
    assert rd.root.is_dir()
    assert (rd.root / "lc").is_dir()
    assert (rd.root / "detrend").is_dir()
    assert (rd.root / "figures").is_dir()
    assert RunDir.create(tmp_path, RUN_ID) == rd


def test_open_requires_an_existing_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RunDir.open(tmp_path, RUN_ID)
    created = RunDir.create(tmp_path, RUN_ID)
    assert RunDir.open(tmp_path, RUN_ID) == created


def test_locate_does_not_touch_the_filesystem(tmp_path: Path) -> None:
    rd = RunDir.locate(tmp_path, RUN_ID)
    assert rd.root == tmp_path / "runs" / RUN_ID
    assert not rd.root.exists()


def test_fixed_file_paths(tmp_path: Path) -> None:
    rd = RunDir.locate(tmp_path, RUN_ID)
    root = rd.root
    assert rd.config_path == root / "config.yaml"
    assert rd.provenance_path == root / "provenance.json"
    assert rd.events_path == root / "s3_events.parquet"
    assert rd.manifest_subset_path == root / "manifest_subset.parquet"
    assert rd.log_path == root / "log.jsonl"


def test_per_star_paths(tmp_path: Path) -> None:
    rd = RunDir.locate(tmp_path, RUN_ID)
    root = rd.root
    assert rd.lc_path(261136679, 1) == root / "lc" / "TIC261136679_S001.npz"
    assert rd.lc_path(261136679, 27) == root / "lc" / "TIC261136679_S027.npz"
    assert rd.detrend_path(261136679, 1) == root / "detrend" / "TIC261136679_S001_b0_i0.npz"
    assert (
        rd.detrend_path(261136679, 1, band=2, iteration=1)
        == root / "detrend" / "TIC261136679_S001_b2_i1.npz"
    )
    assert rd.figure_path("TIC261136679_S001") == root / "figures" / "TIC261136679_S001.png"


@pytest.mark.parametrize("bad", ["", "a/b", "a\\b", "..", "run id", "ünïcode", "x" * 65])
def test_invalid_run_ids_are_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        RunDir.locate(tmp_path, bad)
    with pytest.raises(ValueError, match="run_id"):
        RunDir(root=tmp_path / bad, run_id=bad)


def test_longest_path_stays_under_200_chars_on_the_windows_data_root() -> None:
    rd = RunDir.locate(Path(r"C:\SOLO_data"), RUN_ID)
    assert not rd.root.exists()

    longest = rd.longest_path_length(tic_id=TEN_DIGIT_TIC, sector=999, band=9, iteration=9)

    assert longest < 200
    assert longest == rd.longest_path_length()
    produced = [
        rd.config_path,
        rd.provenance_path,
        rd.events_path,
        rd.manifest_subset_path,
        rd.log_path,
        rd.lc_path(TEN_DIGIT_TIC, 999),
        rd.detrend_path(TEN_DIGIT_TIC, 999, band=9, iteration=9),
        rd.figure_path("TIC9999999999_S999_b9_i9"),
    ]
    assert longest == max(len(str(p)) for p in produced)
    assert longest >= len(str(rd.detrend_path(TEN_DIGIT_TIC, 999, band=9, iteration=9)))
    assert all(str(p).isascii() for p in produced)
