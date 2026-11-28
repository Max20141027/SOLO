from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from solo.config import SoloConfig
from solo.validate import (
    ValidationInputs,
    frame_from_rows,
    parse_times,
    summarise,
    validate_list,
)

CADENCE_S = 120.0
T_START = 1325.0
DIP_T0 = 1329.0


def write_star(path: Path, tic: int) -> Path:
    rng = np.random.default_rng(tic)
    n = round(8.0 * 86400.0 / CADENCE_S)
    time_d = T_START + np.arange(n) * CADENCE_S / 86400.0
    rel = 1.0 + rng.normal(0.0, 200e-6, n)
    rel -= np.where(np.abs(time_d - DIP_T0) < 2.0 / 24.0, 0.004, 0.0)
    flux = 1000.0 * rel
    err = np.full(n, 0.2)
    columns = [
        fits.Column("TIME", "D", array=time_d),
        fits.Column("SAP_FLUX", "E", array=flux * 1.1),
        fits.Column("SAP_FLUX_ERR", "E", array=err),
        fits.Column("SAP_BKG", "E", array=np.full(n, 50.0)),
        fits.Column("PDCSAP_FLUX", "E", array=flux),
        fits.Column("PDCSAP_FLUX_ERR", "E", array=err),
        fits.Column("QUALITY", "J", array=np.zeros(n, dtype=np.int32)),
    ]
    primary = fits.PrimaryHDU()
    head = primary.header
    head["TELESCOP"] = "TESS"
    head["CREATOR"] = "LightCurveExporterPipelineModule"
    head["ORIGIN"] = "NASA/Ames"
    head["TICID"] = tic
    head["SECTOR"] = 2
    head["CAMERA"] = 1
    head["CCD"] = 2
    head["TESSMAG"] = 9.0
    head["TEFF"] = 5800.0
    head["RADIUS"] = 1.0
    head["LOGG"] = 4.4
    head["RA_OBJ"] = 84.0
    head["DEC_OBJ"] = -80.0
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header["TIMEDEL"] = CADENCE_S / 86400.0
    table.header["CROWDSAP"] = 0.95
    table.header["FLFRCSAP"] = 0.9
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


def test_parse_times_accepts_lists_and_blanks() -> None:
    assert parse_times("1.5; 2.5,3") == [1.5, 2.5, 3.0]
    assert parse_times("") == []
    assert parse_times(float("nan")) == []
    assert parse_times(None) == []


def test_validate_list_runs_the_search_and_matches_the_known_time(
    tmp_path: Path, cfg: SoloConfig
) -> None:
    star = write_star(tmp_path / "star.fits", 900001)
    frame = frame_from_rows(
        [
            {
                "object": "Fake b",
                "tic_id": 900001,
                "sector": 2,
                "role": "positive",
                "cadence": "2min",
                "phase": 3,
                "file": str(star),
                "expected_btjd": f"{DIP_T0};1331.0",
                "expected_duration_h": 4.0,
                "expected_source": "test",
            },
            {
                "object": "Later",
                "tic_id": 900002,
                "sector": 3,
                "role": "positive",
                "cadence": "ffi",
                "phase": 7,
            },
            {
                "object": "Missing",
                "tic_id": 900003,
                "sector": 4,
                "role": "control_eb",
                "cadence": "2min",
                "phase": 3,
                "file": str(tmp_path / "absent.fits"),
            },
        ]
    )
    known = tmp_path / "known"
    known.mkdir()
    inputs = ValidationInputs(known_dir=known, tce=lambda sector: None, run_roots={}, deep=False)
    table, events = validate_list(frame, cfg, inputs)
    by = table.set_index(["object", table["expected_btjd"].fillna(0.0)])
    hit = by.loc[("Fake b", DIP_T0)]
    assert bool(hit["detected"]) is True
    assert hit["snr"] > 20
    assert abs(hit["t0"] - DIP_T0) < 0.1
    assert hit["spoc_tce"] is None or pd.isna(hit["spoc_tce"])
    assert bool(hit["tce_table_checked"]) is False
    miss = by.loc[("Fake b", 1331.0)]
    assert bool(miss["detected"]) is False
    statuses = dict(zip(table["object"], table["status"], strict=False))
    assert statuses["Later"] == "later_phase"
    assert statuses["Missing"] == "not_on_disk"
    assert not events.empty
    assert set(events["lc_verdict"]) <= {"survivor", "rejected", "known"}
    summary = summarise(table)
    assert summary["positive_detected"] == "1 of 2"
    assert summary["later_phase_objects"] == ["Later"]


def test_summarise_handles_an_empty_table() -> None:
    summary = summarise(pd.DataFrame({"status": pd.Series(dtype=str)}))
    assert summary["n_searched_transits"] == 0


@pytest.mark.parametrize("value", ["1.0", 1.0])
def test_parse_times_single_value(value: object) -> None:
    assert parse_times(value) == [1.0]
