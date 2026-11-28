from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

from solo.logging import get_logger

__all__ = ["keep_awake"]

log = get_logger(__name__)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_execution_state(flags: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        result = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
    except (AttributeError, OSError):
        return False
    return bool(result)


@contextmanager
def keep_awake(reason: str = "") -> Iterator[bool]:
    held = _set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if held:
        log.info("power.keep_awake_on", reason=reason)
    else:
        log.debug("power.keep_awake_unavailable", reason=reason)
    try:
        yield held
    finally:
        if held:
            _set_execution_state(ES_CONTINUOUS)
            log.info("power.keep_awake_off", reason=reason)
