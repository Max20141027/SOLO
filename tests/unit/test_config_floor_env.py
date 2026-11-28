from __future__ import annotations

import pytest
from solo.config import load_config


def test_the_disk_floor_can_be_set_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOLO_DISK_FLOOR_GB", raising=False)
    assert load_config().data.disk_floor_gb == 50.0
    monkeypatch.setenv("SOLO_DISK_FLOOR_GB", "10")
    assert load_config().data.disk_floor_gb == 10.0
    monkeypatch.setenv("SOLO_DISK_FLOOR_GB", "-3")
    assert load_config().data.disk_floor_gb == 0.0
    monkeypatch.setenv("SOLO_DISK_FLOOR_GB", "lots")
    assert load_config().data.disk_floor_gb == 50.0
