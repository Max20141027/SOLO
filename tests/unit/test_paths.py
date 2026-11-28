from __future__ import annotations

from pathlib import Path

from solo.io.rundir import RunDir

DATA_ROOT = Path(r"C:\SOLO_data")
RUN_ID = "01ARZ3NDEKTSV4RRFFQ69G5FAV"
TEN_DIGIT_TIC = 9_999_999_999
THREE_DIGIT = 999
PATH_BUDGET = 200


def test_longest_run_dir_path_stays_under_200_characters() -> None:
    rd = RunDir.locate(DATA_ROOT, RUN_ID)
    assert not rd.root.exists(), "the test must never create the real data root"

    detrend_stem = f"TIC{TEN_DIGIT_TIC}_S{THREE_DIGIT:03d}_b{THREE_DIGIT}_i{THREE_DIGIT}"
    produced = [
        rd.config_path,
        rd.provenance_path,
        rd.events_path,
        rd.manifest_subset_path,
        rd.log_path,
        rd.lc_path(TEN_DIGIT_TIC, THREE_DIGIT),
        rd.detrend_path(TEN_DIGIT_TIC, THREE_DIGIT, THREE_DIGIT, THREE_DIGIT),
        rd.figure_path(detrend_stem),
        rd.figure_path(f"TIC{TEN_DIGIT_TIC}_S{THREE_DIGIT}"),
    ]
    longest = max(len(str(p)) for p in produced)

    assert longest < PATH_BUDGET, (
        f"{longest} characters: {max(produced, key=lambda p: len(str(p)))}"
    )
    assert (
        rd.longest_path_length(
            tic_id=TEN_DIGIT_TIC, sector=THREE_DIGIT, band=THREE_DIGIT, iteration=THREE_DIGIT
        )
        == longest
    )
    assert rd.longest_path_length() <= longest
