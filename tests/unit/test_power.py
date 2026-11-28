from __future__ import annotations

import pytest
from solo import power


def test_keep_awake_sets_and_clears_the_execution_state(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake(flags: int) -> bool:
        calls.append(flags)
        return True

    monkeypatch.setattr(power, "_set_execution_state", fake)
    with power.keep_awake("long run") as held:
        assert held is True
        assert calls == [power.ES_CONTINUOUS | power.ES_SYSTEM_REQUIRED]
    assert calls[-1] == power.ES_CONTINUOUS
    assert len(calls) == 2


def test_keep_awake_clears_the_state_when_the_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(power, "_set_execution_state", lambda flags: calls.append(flags) or True)
    with pytest.raises(RuntimeError), power.keep_awake():
        raise RuntimeError("boom")
    assert calls[-1] == power.ES_CONTINUOUS


def test_keep_awake_is_a_no_op_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(power, "_set_execution_state", lambda flags: calls.append(flags) or False)
    with power.keep_awake() as held:
        assert held is False
    assert len(calls) == 1


def test_execution_state_is_false_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(power.sys, "platform", "linux")
    assert power._set_execution_state(power.ES_CONTINUOUS) is False
