from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from solo.config import SoloConfig, load_config
from solo.data.tables import spoc_tce_files_needed, spoc_tce_table
from solo.logging import configure_logging
from solo.validate import ValidationInputs, summarise, validate_list

NEVER_STALE_DAYS = 1.0e9


def _tce_loader(cfg: SoloConfig) -> Callable[[int], pd.DataFrame | None]:
    memo: dict[int, pd.DataFrame | None] = {}

    def load(sector: int) -> pd.DataFrame | None:
        if sector not in memo:
            needed = spoc_tce_files_needed(sector, cfg)
            if needed and all(info.cached for info in needed):
                memo[sector] = spoc_tce_table(sector, cfg, max_age_days=NEVER_STALE_DAYS)
            else:
                memo[sector] = None
        return memo[sector]

    return load


def _roots(values: list[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for value in values:
        sector, _, path = value.partition("=")
        out[int(sector)] = Path(path)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SOLO on the published single-transit objects."
    )
    parser.add_argument("list_csv", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--known-dir", type=Path, required=True)
    parser.add_argument("--run-root", action="append", default=[], help="SECTOR=run folder")
    parser.add_argument("--no-deep", action="store_true")
    args = parser.parse_args(argv)
    configure_logging(level="WARNING")
    cfg = load_config(overrides={"data": {"data_dir": str(args.data_dir), "fetch_missing": False}})
    frame = pd.read_csv(args.list_csv)
    inputs = ValidationInputs(
        known_dir=args.known_dir,
        tce=_tce_loader(cfg),
        run_roots=_roots(args.run_root),
        deep=not args.no_deep,
    )
    table, events = validate_list(frame, cfg, inputs)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "validation_table.csv", index=False)
    events.to_csv(out / "validation_events.csv", index=False)
    summary = summarise(table)
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
