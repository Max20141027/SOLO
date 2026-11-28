"""Neighbour light leak: a nearby star dims much more at the same moment.

A dip on our star can be light from a neighbour that dims a lot (an eclipsing
star, say) and spills into our star's pixels. When a star within ``MAX_SEP_PX``
pixels has its own strong dip overlapping ours, and only a small share of the
light it lost would have to reach our star to explain our dip, the dip is
rejected. Closer than one pixel the two stars can't be told apart, so the result
is only ``uncertain``. Only neighbours searched in the same run are seen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

import numpy as np

from solo.models import EventRecord, VettingResult

__all__ = [
    "LEAK_MARGIN",
    "LEAK_SCALE_PX",
    "MAX_LOSS_SHARE",
    "MAX_SEP_PX",
    "MIN_NEIGHBOUR_SNR",
    "MIN_OVERLAP",
    "MIN_SEP_PX",
    "PIXEL_ARCSEC",
    "TEST_NAME",
    "apply_neighbour_leaks",
    "leak_share",
    "neighbour_leaks",
    "separation_arcsec",
]

TEST_NAME = "neighbour_leak"
TEST_VERSION = "1"
PIXEL_ARCSEC = 21.0
MAX_SEP_PX = 6.0
MIN_SEP_PX = 1.0
MIN_NEIGHBOUR_SNR = 10.0
MIN_OVERLAP = 0.5
MAX_LOSS_SHARE = 0.5
LEAK_SCALE_PX = 1.0
LEAK_MARGIN = 3.0
CORE_PX = 1.0


def leak_share(sep_px: float) -> float:
    return float(math.exp(-max(sep_px - CORE_PX, 0.0) / LEAK_SCALE_PX))


def separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    dra = math.radians(ra1 - ra2) * math.cos(math.radians(0.5 * (dec1 + dec2)))
    ddec = math.radians(dec1 - dec2)
    return math.degrees(math.hypot(dra, ddec)) * 3600.0


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _position(star: Mapping[str, Any] | None) -> tuple[float, float, float] | None:
    if star is None:
        return None
    ra, dec, tmag = (
        _number(star.get("ra_deg")),
        _number(star.get("dec_deg")),
        _number(star.get("tmag")),
    )
    if ra is None or dec is None or tmag is None:
        return None
    return ra, dec, tmag


def _overlap(a: EventRecord, b: EventRecord) -> float:
    half_a, half_b = a.duration_h / 48.0, b.duration_h / 48.0
    shared = min(a.t0 + half_a, b.t0 + half_b) - max(a.t0 - half_a, b.t0 - half_b)
    shorter = 2.0 * min(half_a, half_b)
    return max(shared, 0.0) / shorter if shorter > 0.0 else 0.0


def neighbour_leaks(
    events: Sequence[EventRecord], stars: Mapping[int, Mapping[str, Any]]
) -> dict[str, VettingResult]:
    usable = [
        e
        for e in events
        if math.isfinite(e.t0)
        and math.isfinite(e.depth_ppm)
        and e.depth_ppm > 0.0
        and e.duration_h > 0.0
        and _position(stars.get(e.tic_id)) is not None
    ]
    if len(usable) < 2:
        return {}
    usable.sort(key=lambda e: e.t0)
    times = np.array([e.t0 for e in usable], dtype=np.float64)
    longest = max(e.duration_h for e in usable) / 24.0
    out: dict[str, VettingResult] = {}
    for event in usable:
        target = _position(stars[event.tic_id])
        assert target is not None
        lo = int(np.searchsorted(times, event.t0 - longest, side="left"))
        hi = int(np.searchsorted(times, event.t0 + longest, side="right"))
        loss = event.depth_ppm * 10.0 ** (-0.4 * target[2])
        best: tuple[bool, float, EventRecord, float, float] | None = None
        for other in usable[lo:hi]:
            if other.tic_id == event.tic_id or other.snr_emp < MIN_NEIGHBOUR_SNR:
                continue
            if _overlap(event, other) < MIN_OVERLAP:
                continue
            source = _position(stars[other.tic_id])
            assert source is not None
            sep = separation_arcsec(target[0], target[1], source[0], source[1])
            sep_px = sep / PIXEL_ARCSEC
            if sep_px > MAX_SEP_PX:
                continue
            share = loss / (other.depth_ppm * 10.0 ** (-0.4 * source[2]))
            if share > MAX_LOSS_SHARE or share > LEAK_MARGIN * leak_share(sep_px):
                continue
            found = (sep_px < MIN_SEP_PX, share, other, sep, source[2])
            if best is None or found[:2] < best[:2]:
                best = found
        if best is None:
            continue
        too_close, share, other, sep, tmag = best
        out[event.event_id] = VettingResult(
            event_id=event.event_id,
            tic_id=event.tic_id,
            sector=event.sector,
            tier=0,
            test=TEST_NAME,
            status="uncertain" if too_close else "fail",
            metrics={
                "source_tic": other.tic_id,
                "source_event_id": other.event_id,
                "source_depth_ppm": round(float(other.depth_ppm), 1),
                "source_tmag": round(float(tmag), 3),
                "separation_arcsec": round(float(sep), 1),
                "needed_leak_share": round(float(share), 4),
                "expected_leak_share": round(leak_share(sep / PIXEL_ARCSEC), 4),
            },
            thresholds={
                "max_sep_px": MAX_SEP_PX,
                "min_sep_px": MIN_SEP_PX,
                "max_loss_share": MAX_LOSS_SHARE,
                "leak_margin": LEAK_MARGIN,
                "min_neighbour_snr": MIN_NEIGHBOUR_SNR,
                "min_overlap": MIN_OVERLAP,
            },
            note=(
                f"TIC {other.tic_id}, {sep:.0f} arcsec away, dips "
                f"{other.depth_ppm:,.0f} ppm at the same time; {share:.1%} of its lost light "
                "reaching this star would explain this dip"
                + ("; too close to tell which star dims" if too_close else "")
            ),
            test_version=TEST_VERSION,
        )
    return out


def apply_neighbour_leaks(
    results: Mapping[str, MutableMapping[str, VettingResult]],
    flagged: Mapping[str, VettingResult],
) -> int:
    changed = 0
    for event_id, row in flagged.items():
        slot = results.get(event_id)
        if slot is None:
            continue
        slot[row.test] = row
        changed += 1
    return changed
