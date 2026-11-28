"""Is SOLO's data folder on a spinning hard drive?

A search reads thousands of small files and a download writes thousands more. On a
spinning drive (for example a USB "Elements" or "Passport" disk) doing both at once
makes the read/write arm jump back and forth, and both slow to a crawl: measured on
7 Nov 2026, two downloads fell from about 12 MB/s each to 0.25-0.64 MB/s within a
minute of a search starting on the same USB hard drive, and their time left jumped
to 7-20 hours. On an SSD the two get along fine.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_PS = (
    "$ErrorActionPreference='Stop';"
    "$p=Get-Partition -DriveLetter '{letter}';"
    "$d=Get-PhysicalDisk | Where-Object {{ $_.DeviceId -eq [string]$p.DiskNumber }} | Select-Object -First 1;"
    "Write-Output ([string]$d.MediaType + '|' + [string]$d.BusType)"
)


def _windows(path: Path) -> bool | None:
    letter = os.path.splitdrive(str(path.resolve()))[0].rstrip(":")
    if len(letter) != 1 or not letter.isalpha():
        return None  # a network share or similar: don't guess
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        out = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _PS.format(letter=letter),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=flags,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return classify(out)


def classify(text: str) -> bool | None:
    """'HDD|USB' -> True, 'SSD|NVMe' -> False. A USB drive that won't say is taken as
    spinning, because most large USB backup drives are."""
    media, _, bus = text.partition("|")
    media, bus = media.strip().upper(), bus.strip().upper()
    if media == "HDD":
        return True
    if media == "SSD" or bus == "NVME":
        return False
    if bus == "USB":
        return True
    return None


def _linux(path: Path) -> bool | None:
    try:
        dev = os.stat(path).st_dev
        major = os.major(dev)  # type: ignore[attr-defined, unused-ignore]
        minor = os.minor(dev)  # type: ignore[attr-defined, unused-ignore]
        block = Path(f"/sys/dev/block/{major}:{minor}").resolve()
    except OSError:
        return None
    for folder in (block, block.parent):
        flag = folder / "queue" / "rotational"
        if flag.is_file():
            try:
                return flag.read_text().strip() == "1"
            except OSError:
                return None
    return None


_SEEN: dict[str, bool | None] = {}


def on_spinning_disk(path: Path) -> bool:
    """True when ``path`` is (or very likely is) on a spinning hard drive. Unknown is False."""
    key = str(path)
    if key not in _SEEN:
        if not path.exists():
            return False  # the drive may be unplugged: ask again next time
        if sys.platform == "win32":
            _SEEN[key] = _windows(path)
        elif sys.platform.startswith("linux"):
            _SEEN[key] = _linux(path)
        else:
            _SEEN[key] = None  # Macs have SSDs inside; external drives are rare for this
    return bool(_SEEN[key])
