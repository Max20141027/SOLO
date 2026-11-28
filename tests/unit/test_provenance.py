from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import solo
import yaml
from solo import provenance
from solo.config import SoloConfig, load_config
from solo.io.rundir import RunDir
from solo.models import RunRecord
from solo.provenance import (
    git_state,
    make_run_record,
    new_run_id,
    read_provenance,
    science_packages,
    write_provenance,
)

_CROCKFORD_ULID = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SCIENCE_KEYS = {
    "numpy",
    "scipy",
    "astropy",
    "lightkurve",
    "astroquery",
    "wotan",
    "celerite2",
    "batman",
    "transitleastsquares",
    "numba",
}
_REPO_ROOT = Path(solo.__file__).resolve().parent.parent


def test_new_run_id_is_a_26_char_sortable_ulid() -> None:
    a = new_run_id()
    time.sleep(0.01)
    b = new_run_id()
    assert _CROCKFORD_ULID.match(a) and _CROCKFORD_ULID.match(b)
    assert a != b
    assert a < b


def test_git_state_of_this_checkout() -> None:
    sha, dirty = git_state()
    if shutil.which("git") is None or not (_REPO_ROOT / ".git").exists():
        assert (sha, dirty) == (None, None)
        pytest.skip("git or the .git directory is unavailable")
    assert sha is not None and _SHA1.match(sha)
    assert isinstance(dirty, bool)


def test_git_state_outside_a_repository(tmp_path: Path) -> None:
    assert git_state(tmp_path) == (None, None)
    assert git_state(tmp_path / "does-not-exist") == (None, None)


def test_git_state_never_raises_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance.shutil, "which", lambda *a, **k: None)
    assert git_state() == (None, None)


def test_git_state_never_raises_when_git_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("simulated launch failure")

    monkeypatch.setattr(provenance.subprocess, "run", boom)
    assert git_state() == (None, None)

    def slow(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="git", timeout=0.0)

    monkeypatch.setattr(provenance.subprocess, "run", slow)
    assert git_state() == (None, None)


def test_science_packages_reports_installed_versions() -> None:
    packages = science_packages()
    assert set(packages) <= _SCIENCE_KEYS
    assert packages["numpy"] == np.__version__
    assert packages["batman"] == version("batman-package")
    assert all(isinstance(v, str) and v for v in packages.values())


def test_make_run_record_fills_every_provenance_field(cfg: SoloConfig) -> None:
    run = make_run_record(cfg, "solo search --tic 261136679 --sectors 1")

    assert isinstance(run, RunRecord)
    assert _CROCKFORD_ULID.match(run.run_id)
    assert run.command == "solo search --tic 261136679 --sectors 1"
    assert run.config_hash == cfg.hash()
    assert run.config_snapshot == cfg.to_dict()
    assert run.solo_version == solo.__version__
    assert run.python_version == platform.python_version()
    assert run.platform == platform.platform()
    assert run.cpu_count >= 1
    assert run.seed == cfg.compute.seed
    assert run.packages == science_packages()
    assert run.created_at.tzinfo is not None and run.created_at.utcoffset() == timedelta(0)
    assert run.status == "running" and run.stages == []
    assert (run.git_sha, run.git_dirty) == git_state()


def test_make_run_record_honours_an_explicit_run_id(cfg: SoloConfig) -> None:
    run = make_run_record(cfg, "solo search", run_id="01ARZ3NDEKTSV4RRFFQ69G5FAV")
    assert run.run_id == "01ARZ3NDEKTSV4RRFFQ69G5FAV"


def test_write_and_read_provenance_round_trip(cfg: SoloConfig, tmp_path: Path) -> None:
    run = make_run_record(cfg, "solo search --tic 261136679 --sectors 1")
    run_dir = RunDir.create(tmp_path / "data", run.run_id)

    out = write_provenance(run, run_dir)

    assert out == run_dir.provenance_path and out.is_file()
    assert run_dir.config_path.is_file()
    assert b"\r\n" not in out.read_bytes()
    assert b"\r\n" not in run_dir.config_path.read_bytes()

    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["run_id"] == run.run_id
    assert raw["created_at"].endswith("Z")
    assert raw["config_snapshot"] == cfg.to_dict()

    assert read_provenance(run_dir) == run

    reloaded = load_config(run_dir.config_path)
    assert reloaded.hash() == run.config_hash
    assert reloaded.to_dict() == run.config_snapshot
    assert SoloConfig.model_validate(run.config_snapshot) == cfg


def test_read_provenance_missing_file_raises(tmp_path: Path) -> None:
    run_dir = RunDir.create(tmp_path, "01ARZ3NDEKTSV4RRFFQ69G5FAV")
    with pytest.raises(FileNotFoundError):
        read_provenance(run_dir)


def test_write_provenance_config_yaml_matches_snapshot_data_dir_despite_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_dir = tmp_path / "env_data"
    override_dir = tmp_path / "override_data"
    monkeypatch.setenv("SOLO_DATA_DIR", str(env_dir))

    cfg = load_config()
    assert cfg.data.data_dir == env_dir

    cfg.data.data_dir = override_dir

    run = make_run_record(cfg, f"solo search --tic 261136679 --data-dir {override_dir}")
    assert run.config_snapshot["data"]["data_dir"] == str(override_dir)

    run_dir = RunDir.create(tmp_path / "data", run.run_id)
    write_provenance(run, run_dir)

    written_provenance = json.loads(run_dir.provenance_path.read_text(encoding="utf-8"))
    assert written_provenance["config_snapshot"]["data"]["data_dir"] == str(override_dir)

    written_config = yaml.safe_load(run_dir.config_path.read_text(encoding="utf-8"))
    assert written_config["data"]["data_dir"] == str(override_dir)

    assert os.environ["SOLO_DATA_DIR"] == str(env_dir)


def test_restore_config_leaves_solo_data_dir_env_var_exactly_as_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from solo.provenance import _restore_config

    snapshot = SoloConfig().to_dict()

    monkeypatch.delenv("SOLO_DATA_DIR", raising=False)
    _restore_config(snapshot)
    assert "SOLO_DATA_DIR" not in os.environ

    monkeypatch.setenv("SOLO_DATA_DIR", "C:/somewhere")
    restored = _restore_config(snapshot)
    assert os.environ["SOLO_DATA_DIR"] == "C:/somewhere"
    assert isinstance(restored, SoloConfig)
