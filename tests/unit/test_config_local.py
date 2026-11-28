from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from solo import config as config_module
from solo.config import DEFAULT_CONFIG_PATH, SoloConfig, load_config


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "configs"
    directory.mkdir()
    shutil.copy(DEFAULT_CONFIG_PATH, directory / "default.yaml")
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", directory / "default.yaml")
    monkeypatch.setattr(config_module, "LOCAL_CONFIG_NAME", "local.yaml")
    monkeypatch.delenv("SOLO_DATA_DIR", raising=False)
    monkeypatch.delenv("SOLO_DRIVE_LABEL", raising=False)
    monkeypatch.delenv("SOLO_IGNORE_LOCAL_CONFIG", raising=False)
    return directory


def write_local(directory: Path, content: dict) -> None:
    (directory / "local.yaml").write_text(yaml.safe_dump(content), encoding="utf-8")


def test_local_yaml_is_merged_over_the_defaults(config_dir: Path) -> None:
    write_local(
        config_dir,
        {
            "data": {"data_dir": "D:/SOLO_data", "drive_label": "Elements"},
            "search": {"snr_threshold": 8.0},
        },
    )
    cfg = load_config()
    assert cfg.data.drive_label == "Elements"
    assert cfg.data.root == Path("D:/SOLO_data")
    assert cfg.search.snr_threshold == 8.0
    assert cfg.search.n_durations == 24


def test_explicit_config_path_ignores_the_local_file(config_dir: Path) -> None:
    write_local(config_dir, {"data": {"drive_label": "Elements"}})
    cfg = load_config(config_dir / "default.yaml")
    assert cfg.data.drive_label is None


def test_environment_switch_ignores_the_local_file(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_local(config_dir, {"data": {"drive_label": "Elements"}})
    monkeypatch.setenv("SOLO_IGNORE_LOCAL_CONFIG", "1")
    assert load_config().data.drive_label is None


def test_missing_local_file_changes_nothing(config_dir: Path) -> None:
    cfg = load_config()
    assert cfg.data.drive_label is None
    assert cfg.notify.enabled is True


def test_environment_overrides_local_file(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_local(config_dir, {"data": {"data_dir": "D:/SOLO_data", "drive_label": "Elements"}})
    monkeypatch.setenv("SOLO_DRIVE_LABEL", "Backup")
    monkeypatch.setenv("SOLO_DATA_DIR", str(config_dir / "elsewhere"))
    cfg = load_config()
    assert cfg.data.drive_label == "Backup"
    assert cfg.data.root == config_dir / "elsewhere"


def test_unknown_local_keys_are_rejected(config_dir: Path) -> None:
    write_local(config_dir, {"notify": {"loud": True}})
    with pytest.raises(ValueError):
        load_config()


def test_machine_specific_settings_do_not_change_the_config_hash(tmp_path: Path) -> None:
    base = SoloConfig()
    other = SoloConfig.model_validate(
        {
            "data": {"data_dir": str(tmp_path), "drive_label": "Elements"},
            "notify": {"path": str(tmp_path / "n.jsonl")},
        }
    )
    assert base.hash() == other.hash()
    dumped = other.to_dict(include_machine_paths=False)
    assert "drive_label" not in dumped["data"]
    assert "path" not in dumped["notify"]


def test_notify_defaults() -> None:
    notify = SoloConfig().notify
    assert (notify.enabled, notify.desktop, notify.path, notify.progress_gb) == (
        True,
        True,
        None,
        2.0,
    )
