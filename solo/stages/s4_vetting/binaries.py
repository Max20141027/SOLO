from __future__ import annotations

import csv
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path

from solo.logging import get_logger
from solo.models import EventRecord, VettingResult

log = get_logger(__name__)

__all__ = [
    "EXCLUSIONS_NAME",
    "MIN_COMPANION_SNR",
    "TEST_NAME",
    "apply_stellar_companions",
    "load_exclusions",
    "stellar_companions",
]

TEST_NAME = "stellar_companion"
TEST_VERSION = "1"
EXCLUSIONS_NAME = "excluded_stars.csv"
MIN_COMPANION_SNR = 30.0
NO_REASON = "no reason given"


def _parse_tic(text: str) -> int | None:
    cleaned = text.strip()
    if "e" in cleaned.lower():
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not value.is_integer():
        return None
    number = int(value)
    return number if number > 0 else None


def load_exclusions(root: Path | str) -> dict[int, str]:
    path = Path(root) / EXCLUSIONS_NAME
    if not path.is_file():
        return {}
    found: dict[int, str] = {}
    ignored = 0
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        for number, row in enumerate(csv.reader(handle), start=1):
            cells = [cell.strip() for cell in row]
            if not any(cells) or cells[0].startswith("#"):
                continue
            tic = _parse_tic(cells[0])
            if tic is None:
                if number > 1 or cells[0].lower() != "tic_id":
                    ignored += 1
                    log.warning(
                        "vet.exclusion_line_ignored",
                        path=str(path),
                        line=number,
                        text=",".join(row),
                    )
                continue
            found[tic] = ", ".join(cell for cell in cells[1:] if cell) or NO_REASON
    if ignored:
        log.warning("vet.exclusion_lines_ignored", path=str(path), n_ignored=ignored)
    return found


def _evidence(
    events: Sequence[EventRecord],
    results: Mapping[str, Mapping[str, VettingResult]],
    min_snr: float,
) -> dict[int, EventRecord]:
    best: dict[int, EventRecord] = {}
    for event in events:
        row = results.get(event.event_id, {}).get("depth_radius")
        if row is None or row.status != "fail" or event.snr_emp < min_snr:
            continue
        current = best.get(event.tic_id)
        if current is None or event.snr_emp > current.snr_emp:
            best[event.tic_id] = event
    return best


def _row(
    event: EventRecord, note: str, metrics: dict[str, float | int | str | bool | None]
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=0,
        test=TEST_NAME,
        status="fail",
        metrics=metrics,
        thresholds={"min_companion_snr": MIN_COMPANION_SNR},
        note=note,
        test_version=TEST_VERSION,
    )


def stellar_companions(
    events: Sequence[EventRecord],
    results: Mapping[str, Mapping[str, VettingResult]],
    exclusions: Mapping[int, str],
    min_snr: float = MIN_COMPANION_SNR,
) -> dict[str, VettingResult]:
    evidence = _evidence(events, results, min_snr)
    out: dict[str, VettingResult] = {}
    for event in events:
        reason = exclusions.get(event.tic_id)
        if reason is not None:
            out[event.event_id] = _row(
                event, f"excluded by hand: {reason}", {"source": "exclusion file"}
            )
            continue
        big = evidence.get(event.tic_id)
        if big is None or big.event_id == event.event_id:
            continue
        note = (
            f"this star also shows a dip too deep for a planet ({big.depth_ppm:,.0f} ppm at "
            f"signal-to-noise {big.snr_emp:.0f}): likely an eclipsing binary, not a planet host"
        )
        out[event.event_id] = _row(
            event,
            note,
            {
                "source": "deep sibling event",
                "sibling_event_id": big.event_id,
                "sibling_depth_ppm": round(float(big.depth_ppm), 1),
                "sibling_snr": round(float(big.snr_emp), 1),
            },
        )
    return out


def apply_stellar_companions(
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
