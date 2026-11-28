from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

__all__ = ["atomic_write_bytes", "atomic_write_text", "replace_with_retry", "unique_tmp_path"]

REPLACE_ATTEMPTS = 8
REPLACE_BASE_DELAY_S = 0.05


def unique_tmp_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def replace_with_retry(
    src: Path,
    dst: Path,
    *,
    attempts: int = REPLACE_ATTEMPTS,
    base_delay_s: float = REPLACE_BASE_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            sleep(base_delay_s * 2**attempt)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    atomic_write_bytes(Path(path), text.encode(encoding))
