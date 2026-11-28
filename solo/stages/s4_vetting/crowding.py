from __future__ import annotations

import math
from collections.abc import Mapping, MutableMapping, Sequence

import numpy as np

from solo.config import SoloConfig
from solo.models import EventRecord, VettingResult

__all__ = ["apply_crowding", "time_crowding"]

TEST_NAME = "sector_coincidence"
TEST_VERSION = "2"
HALF_WINDOW_D = 0.1
GRID_STEP_D = 0.1
MIN_EVENTS_FOR_RATE = 50
RATE_FLOOR = 0.5
MAD_TO_SIGMA = 1.4826
STRONG_FACTOR = 3.0


def time_crowding(events: Sequence[EventRecord], cfg: SoloConfig) -> dict[str, VettingResult]:
    finite = [e for e in events if math.isfinite(e.t0)]
    if len(finite) < MIN_EVENTS_FOR_RATE:
        return {}
    times = np.sort(np.array([e.t0 for e in finite], dtype=np.float64))
    grid = np.arange(times[0], times[-1] + GRID_STEP_D, GRID_STEP_D)
    counts = np.searchsorted(times, grid + HALF_WINDOW_D, side="right") - np.searchsorted(
        times, grid - HALF_WINDOW_D, side="left"
    )
    occupied = counts[counts > 0]
    rate = max(float(np.median(occupied)) if occupied.size else 0.0, RATE_FLOOR)
    spread = (
        MAD_TO_SIGMA * float(np.median(np.abs(occupied - np.median(occupied))))
        if occupied.size
        else 0.0
    )
    dispersion = max(1.0, spread * spread / rate)
    sigma_fail = cfg.vetting.coincidence.sigma_fail
    min_count = cfg.vetting.coincidence.min_count
    thresholds: dict[str, float | int | str | bool | None] = {
        "sigma_fail": sigma_fail,
        "min_count": min_count,
        "half_window_d": HALF_WINDOW_D,
        "strong_factor": STRONG_FACTOR,
        "scope": "whole sector, all cameras",
    }
    ordered = sorted(finite, key=lambda e: e.t0)
    strength = np.array([e.snr_emp for e in ordered], dtype=np.float64)
    out: dict[str, VettingResult] = {}
    for event in finite:
        low = int(np.searchsorted(times, event.t0 - HALF_WINDOW_D, side="left"))
        high = int(np.searchsorted(times, event.t0 + HALF_WINDOW_D, side="right"))
        n_window = high - low
        z = (n_window - rate) / math.sqrt(rate * dispersion)
        crowded = z >= sigma_fail and n_window >= min_count
        typical = float(np.median(strength[low:high])) if crowded and high > low else 0.0
        stands_out = crowded and event.snr_emp >= STRONG_FACTOR * typical
        status = "pass"
        note = "no sector-wide pile-up at this time"
        if stands_out:
            status = "uncertain"
            note = (
                f"{n_window} events within {2 * HALF_WINDOW_D:g} d of this time against about "
                f"{rate:.0f} expected, but this one is much stronger than the rest "
                f"(S/N {event.snr_emp:.0f} against a typical {typical:.0f})"
            )
        elif crowded:
            status = "fail"
            note = (
                f"{n_window} events within {2 * HALF_WINDOW_D:g} d of this time against about "
                f"{rate:.0f} expected: a sector-wide instrument pile-up"
            )
        out[event.event_id] = VettingResult(
            event_id=event.event_id,
            tic_id=event.tic_id,
            sector=event.sector,
            tier=0,
            test=TEST_NAME,
            status=status,  # type: ignore[arg-type]
            metrics={
                "n_window": n_window,
                "expected_per_window": round(rate, 3),
                "dispersion": round(dispersion, 3),
                "z": round(z, 3),
                "n_events": len(finite),
            },
            thresholds=thresholds,
            note=note,
            test_version=TEST_VERSION,
        )
    return out


def apply_crowding(
    results: Mapping[str, MutableMapping[str, VettingResult]],
    crowding: Mapping[str, VettingResult],
) -> int:
    changed = 0
    for event_id, row in crowding.items():
        slot = results.get(event_id)
        if slot is None or row.status == "pass":
            continue
        current = slot.get(row.test)
        if current is not None and (
            current.status == "fail" or (row.status == "uncertain" and current.status != "pass")
        ):
            continue
        slot[row.test] = row
        changed += 1
    return changed
