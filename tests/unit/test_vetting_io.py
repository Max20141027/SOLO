from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from solo.io import (
    flags_to_frame,
    read_flags,
    read_verdicts,
    read_vetting,
    verdicts_to_frame,
    vetting_to_frame,
    write_flags,
    write_verdicts,
    write_vetting,
)
from solo.models import PipelineFlags, Verdict, VettingResult


def _result(event_id: str = "1-S002-01", status: str = "pass") -> VettingResult:
    return VettingResult.model_validate(
        {
            "event_id": event_id,
            "tic_id": 1,
            "sector": 2,
            "tier": 0,
            "test": "shape",
            "status": status,
            "metrics": {"delta_bic": 3.5, "label": "v", "flag": True, "missing": None},
            "thresholds": {"delta_bic_fail": 10.0},
            "note": "ok",
        }
    )


def test_vetting_roundtrip(tmp_path: Path) -> None:
    results = [_result("1-S002-01", "pass"), _result("1-S002-02", "fail")]
    path = tmp_path / "s4" / "vetting.parquet"
    write_vetting(results, path)
    assert read_vetting(path) == results
    assert list(vetting_to_frame(results)["status"]) == ["pass", "fail"]
    assert not path.with_name(path.name + ".tmp").exists()


def test_empty_tables_roundtrip(tmp_path: Path) -> None:
    write_vetting([], tmp_path / "v.parquet")
    write_verdicts([], tmp_path / "d.parquet")
    write_flags([], tmp_path / "f.parquet")
    assert read_vetting(tmp_path / "v.parquet") == []
    assert read_verdicts(tmp_path / "d.parquet") == []
    assert read_flags(tmp_path / "f.parquet") == []
    assert len(vetting_to_frame([])) == 0


def test_verdict_and_flags_roundtrip(tmp_path: Path) -> None:
    verdicts = [
        Verdict(
            event_id="1-S002-01",
            tic_id=1,
            sector=2,
            verdict="rejected",
            stopped_at="shape",
            n_fail=1,
            reasons=["shape: V-shaped"],
        ),
        Verdict(event_id="1-S002-02", tic_id=1, sector=2, verdict="survivor"),
    ]
    write_verdicts(verdicts, tmp_path / "d.parquet")
    assert read_verdicts(tmp_path / "d.parquet") == verdicts
    assert list(verdicts_to_frame(verdicts)["verdict"]) == ["rejected", "survivor"]

    flags = [
        PipelineFlags(
            event_id="1-S002-01",
            tic_id=1,
            sector=2,
            spoc_tce=True,
            spoc_tce_planet=1,
            spoc_tce_dt_d=0.02,
            qlp_public=None,
            toi_at_time=False,
        ),
        PipelineFlags(event_id="1-S002-02", tic_id=1, sector=2),
    ]
    write_flags(flags, tmp_path / "f.parquet")
    assert read_flags(tmp_path / "f.parquet") == flags
    assert flags_to_frame(flags)["spoc_tce"].tolist() == [True, False]


def test_records_reject_bad_status_tier_and_extra_fields() -> None:
    base = {"event_id": "e", "tic_id": 1, "sector": 2, "tier": 0, "test": "t", "status": "pass"}
    with pytest.raises(ValidationError):
        VettingResult.model_validate({**base, "status": "maybe"})
    with pytest.raises(ValidationError):
        VettingResult.model_validate({**base, "tier": 4})
    with pytest.raises(ValidationError):
        Verdict.model_validate(
            {"event_id": "e", "tic_id": 1, "sector": 2, "verdict": "survivor", "extra": 1}
        )
