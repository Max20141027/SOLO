from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import structlog
from solo.jobs import ItemOutcome, JobItem, JobRunner


def _marker_dir(params: dict[str, Any]) -> Path:
    directory = Path(params["dir"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def echo(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "tic": item.tic_id,
        "sector": item.sector,
        "payload": item.payload,
        "params": params,
        "pid": os.getpid(),
    }


def numpy_result(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "mean": np.float64(item.tic_id) / 2.0,
        "count": np.int64(item.tic_id),
        "values": np.arange(3) + item.sector,
        "where": Path("a") / "b",
    }


def nothing(item: JobItem, params: dict[str, Any]) -> None:
    return None


def statuses(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    kind = item.tic_id % 3
    if kind == 0:
        return ItemOutcome(status="skipped", result={"why": "not needed"}, error="not needed")
    if kind == 1:
        return ItemOutcome(status="failed", error="declined by worker")
    return ItemOutcome(result={"ok": item.tic_id})


def fail_always(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    raise ValueError(f"bad item {item.tic_id}")


def fail_long(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    raise ValueError("x" * 20000)


def flaky(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    marker = _marker_dir(params) / f"{item.tic_id}_{item.sector}"
    if not marker.exists():
        marker.write_text("seen", encoding="utf-8")
        raise RuntimeError(f"first attempt for {item.tic_id} fails")
    return {"ok": True}


def _record_call(params: dict[str, Any], item: JobItem) -> None:
    name = f"call_{time.perf_counter_ns():020d}_{os.getpid()}_{item.tic_id}"
    (_marker_dir(params) / name).write_text("call", encoding="utf-8")


def count_calls(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    _record_call(params, item)
    time.sleep(float(params.get("delay", 0.0)))
    return {"tic": item.tic_id}


def fail_first_once(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    _record_call(params, item)
    marker = _marker_dir(params) / "failed_once"
    if item.tic_id == params["flaky"] and not marker.exists():
        marker.write_text("failed", encoding="utf-8")
        raise RuntimeError("planned failure")
    return {"tic": item.tic_id}


def bad_return(item: JobItem, params: dict[str, Any]) -> list[int]:
    return [item.tic_id]


def unserialisable(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {"handle": object()}


def report_env(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "numba": os.environ.get("NUMBA_NUM_THREADS"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "mkl": os.environ.get("MKL_NUM_THREADS"),
        "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def crash_once(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id == params["poison"]:
        marker = _marker_dir(params) / "crashed"
        if not marker.exists():
            marker.write_text("crashed", encoding="utf-8")
            os._exit(7)
    return {"tic": item.tic_id}


def crash_always(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id == params["poison"]:
        os._exit(7)
    return {"tic": item.tic_id}


def sleeper(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    time.sleep(float(params.get("delay", 0.0)))
    return {"tic": item.tic_id}


def interrupt_at(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id == params["at"]:
        raise KeyboardInterrupt
    return {"tic": item.tic_id}


def _pid_marker(params: dict[str, Any], item: JobItem) -> None:
    (_marker_dir(params) / f"pid_{os.getpid()}_{item.tic_id}").write_text("pid", encoding="utf-8")


def hang_on(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id == params["poison"]:
        _pid_marker(params, item)
        time.sleep(3600.0)
    time.sleep(float(params.get("delay", 0.0)))
    return {"tic": item.tic_id}


def crash_after(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    _record_call(params, item)
    if item.tic_id == params["poison"]:
        time.sleep(float(params["crash_delay"]))
        os._exit(7)
    time.sleep(float(params.get("delay", 0.0)))
    return {"tic": item.tic_id}


def retry_is_slow(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    directory = _marker_dir(params)
    if item.tic_id == params["poison"]:
        deadline = time.monotonic() + 60.0
        while not (directory / "slow_started").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os._exit(7)
    if item.tic_id == params["retried"]:
        marker = directory / "retried_once"
        if not marker.exists():
            marker.write_text("seen", encoding="utf-8")
            raise RuntimeError("original failure of the retried item")
        (directory / "slow_started").write_text("go", encoding="utf-8")
        time.sleep(float(params["slow"]))
    return {"tic": item.tic_id}


def crash_unless_ready(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if not (_marker_dir(params) / "ready").exists():
        os._exit(9)
    return {"tic": item.tic_id}


def raise_surrogate(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id == params["poison"]:
        raise ValueError(f"bad file name {chr(0xDC80)}.fits")
    return {"tic": item.tic_id}


def outcome_surrogate(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    if item.tic_id == params["poison"]:
        return ItemOutcome(status="failed", error="bad \ud800 text")
    return ItemOutcome(result={"tic": item.tic_id})


def outcome_non_string_error(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    error: Any = ValueError("not a string")
    return ItemOutcome(status="failed", error=error)


def nan_result(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "plain": float("nan"),
        "inf": float("inf"),
        "nested": {"values": [1.0, float("-inf"), 2.0]},
        "array": np.array([1.0, np.nan, np.inf]),
        "scalar": np.float64("nan"),
        "ok": 1.5,
    }


def unserialisable_counted(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    _record_call(params, item)
    return {"handle": object()}


def thread_env(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    return {name: os.environ.get(name) for name in params["names"]}


def initializer_probe() -> dict[str, Any]:
    names = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    return {name: os.environ.get(name) for name in names}


def report_logging(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    root = logging.getLogger()
    named = [h for h in root.handlers if h.get_name() == "solo"]
    processors = getattr(named[0].formatter, "processors", []) if named else []
    return {
        "level": root.level,
        "handlers": [h.get_name() for h in named],
        "json": any(isinstance(p, structlog.processors.JSONRenderer) for p in processors),
    }


def pid_then_sleep(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    directory = _marker_dir(params)
    if (directory / "fast").exists():
        return {"tic": item.tic_id}
    _pid_marker(params, item)
    time.sleep(120.0)
    return {"tic": item.tic_id}


def child_main() -> None:
    db_path, job_id, workers, pid_file = sys.argv[1:5]
    Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")
    with JobRunner(Path(db_path), workers=int(workers)) as runner:
        runner.run(job_id, progress_every_s=0.2)


def _drive_error() -> Exception:
    from solo.data.guard import DriveNotConnected

    hint = "uv run solo sector --sector 2 --resume"
    return DriveNotConnected(
        f"Connect the drive 'Elements' (D:) and run: {hint}",
        label="Elements",
        root=Path("D:/SOLO_data"),
        resume_hint=hint,
    )


def drive_unless_ready(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if item.tic_id >= int(params["from_tic"]) and not (_marker_dir(params) / "ready").exists():
        raise _drive_error()
    _record_call(params, item)
    return {"tic": item.tic_id}


def drive_then_sleep(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if not (_marker_dir(params) / "ready").exists():
        if item.tic_id == int(params["from_tic"]):
            raise _drive_error()
        time.sleep(float(params["delay"]))
    _record_call(params, item)
    return {"tic": item.tic_id}


def root_unavailable_unless_ready(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    from solo.data.cache import DataRootUnavailable

    if not (_marker_dir(params) / "ready").exists():
        raise DataRootUnavailable(r"data root D:\SOLO_data is not available: disk I/O error")
    return {"tic": item.tic_id}


def wrapped_drive_error(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if not (_marker_dir(params) / "ready").exists():
        try:
            raise _drive_error()
        except Exception as exc:
            raise RuntimeError("could not open the manifest") from exc
    return {"tic": item.tic_id}


def hidden_drive_error(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    if not (_marker_dir(params) / "ready").exists():
        with contextlib.suppress(Exception):
            raise _drive_error()
        raise RuntimeError("unrelated failure after a handled drive problem")
    return {"tic": item.tic_id}


def crash_outside_parent(item: JobItem, params: dict[str, Any]) -> dict[str, Any]:
    """Dies in any helper process, works in the main one (like bug report #6)."""
    if os.getpid() != params["parent"]:
        os._exit(9)
    return {"tic": item.tic_id}
