from __future__ import annotations

import json
from pathlib import Path

from solo.io.rundir import RunDir
from solo.run_record import run_record, run_record_text


def test_record_without_run_has_version_and_time() -> None:
    record = run_record(None)
    assert record["exported_by_solo_version"]
    assert record["exported_at_utc"].endswith("+00:00")


def test_record_reads_provenance_and_vetting_and_holds_no_paths(tmp_path: Path) -> None:
    rd = RunDir.create(tmp_path, "r1")
    rd.provenance_path.write_text(
        json.dumps(
            {
                "created_at": "2026-10-31T12:00:00Z",
                "solo_version": "0.1.0",
                "git_sha": "abc123",
                "git_dirty": False,
                "config_hash": "deadbeef",
                "seed": 7,
                "config_snapshot": {"data": {"data_dir": str(tmp_path)}},
                "command": f"solo search --data-dir {tmp_path}",
            }
        ),
        encoding="utf-8",
    )
    (rd.root / "vet_run.json").write_text(
        json.dumps({"rules_tag": "rules-x", "rules_version": 4}), encoding="utf-8"
    )
    record = run_record(rd)
    assert record["code_commit"] == "abc123"
    assert record["vetting_rules_version"] == 4
    text = run_record_text(record, comment="# ")
    assert "Code had unsaved local changes: no" in text
    assert "not proof" in text and "credit SOLO" in text
    assert "How to cite: Gergely, M." in text and "https://doi.org/10.5281/zenodo." in text
    assert str(tmp_path) not in text
    assert all(line.startswith("# ") for line in text.splitlines())
