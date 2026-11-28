"""Look at this computer and suggest how many sectors SOLO can safely search at once.

The per-sector costs come from measured runs on a 2026 desktop PC: five sector
searches at once peaked at 23.9 GB of memory (about 4.8 GB each), each sector
downloaded about 26 GB, and more than five at once ran hot and was barely
faster than running them one after another. They are estimates, not promises.
"""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any

__all__ = ["PER_SECTOR", "device_report", "recommend"]

GB = 1024**3

# Measured costs of one whole-sector search (see the module note).
PER_SECTOR = {
    "memory_gb": 5.0,  # peak memory of one search
    "download_gb": 26.0,  # light curves downloaded for one sector
    "cores": 3,  # physical cores one search keeps busy
    "system_reserve_gb": 4.0,  # left free for Windows and other programs
    "hard_cap": 5,  # more than this at once was not faster on the test PC
}


def _cpu_name() -> str:
    name = platform.processor() or ""
    if os.name != "nt" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Darwin":
        try:
            import subprocess

            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=3,
            ).stdout.strip()
            return out or name
        except Exception:
            return name
    return name


def _existing(path: Path) -> Path:
    p = Path(path).expanduser()
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def device_report(data_root: Path, *, disk_floor_gb: float = 50.0) -> dict[str, Any]:
    """What this computer has, read fresh each time."""
    import psutil

    vm = psutil.virtual_memory()
    disk_at = _existing(Path(data_root))
    du = shutil.disk_usage(disk_at)
    battery = None
    try:
        b = psutil.sensors_battery()
        if b is not None:
            battery = {"percent": round(b.percent), "plugged_in": bool(b.power_plugged)}
    except Exception:
        battery = None
    freq = None
    try:
        f = psutil.cpu_freq()
        freq = round(f.max or f.current) if f else None
    except Exception:
        freq = None
    info = {
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cores_physical": psutil.cpu_count(logical=False) or psutil.cpu_count() or 1,
        "cores_logical": psutil.cpu_count() or 1,
        "cpu_mhz": freq,
        "cpu_busy_percent": psutil.cpu_percent(interval=0.3),
        "memory_total_gb": round(vm.total / GB, 1),
        "memory_free_gb": round(vm.available / GB, 1),
        "disk_path": str(Path(data_root)),
        "disk_total_gb": round(du.total / GB, 1),
        "disk_free_gb": round(du.free / GB, 1),
        "disk_floor_gb": disk_floor_gb,
        "battery": battery,
    }
    info["advice"] = recommend(info)
    return info


def recommend(info: dict[str, Any]) -> dict[str, Any]:
    """How many whole-sector searches at once, and why. Pure arithmetic on `info`."""
    c = PER_SECTOR
    usable_mem = info["memory_total_gb"] - c["system_reserve_gb"]
    by_memory = int(max(0.0, usable_mem) // c["memory_gb"])
    by_cpu = int(info["cores_physical"] // c["cores"])
    room = info["disk_free_gb"] - info["disk_floor_gb"]
    by_disk = int(max(0.0, room) // c["download_gb"])
    limits = {
        "memory": by_memory,
        "processor": by_cpu,
        "disk": by_disk,
        "tested limit": c["hard_cap"],
    }
    n = max(0, min(limits.values()))
    on_battery = bool(info.get("battery") and not info["battery"]["plugged_in"])
    if on_battery:
        n = min(n, 1)
    tightest = min(limits, key=lambda k: limits[k])
    workers = max(1, (info["cores_logical"] - 2) // max(1, n)) if n else 1
    notes: list[str] = []
    if by_disk == 0:
        notes.append(
            f"Not enough free disk space: a sector needs about {c['download_gb']:.0f} GB and "
            f"SOLO keeps {info['disk_floor_gb']:.0f} GB free. Free up space or pick another "
            "data folder."
        )
    if by_memory == 0:
        notes.append(
            f"This computer has less memory than one sector search uses "
            f"(about {c['memory_gb']:.0f} GB). Search a few stars at a time instead."
        )
    if on_battery:
        notes.append("Running on battery: plug in before a long search.")
    if n >= 2:
        notes.append(
            "Several searches at once make the computer hot. If the fans get loud or the "
            "computer slows down, run fewer."
        )
    return {
        "sectors_at_once": n,
        "workers_each": workers,
        "limits": limits,
        "tightest": tightest,
        "per_sector": dict(c),
        "notes": notes,
    }
