from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["RunDir"]

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_WORST_TIC = 9_999_999_999
_WORST_SECTOR = 999
_WORST_BAND = 9
_WORST_ITERATION = 9


@dataclass(frozen=True)
class RunDir:
    root: Path
    run_id: str

    def __post_init__(self) -> None:
        if not _RUN_ID_RE.match(self.run_id):
            raise ValueError(
                f"run_id {self.run_id!r} must be 1-64 ASCII letters, digits, '_' or '-' "
                "(ULIDs qualify); path separators are not allowed"
            )
        object.__setattr__(self, "root", Path(self.root))

    @classmethod
    def locate(cls, data_root: Path, run_id: str) -> RunDir:
        return cls(root=Path(data_root) / "runs" / run_id, run_id=run_id)

    @classmethod
    def create(cls, data_root: Path, run_id: str) -> RunDir:
        rd = cls.locate(data_root, run_id)
        for d in (rd.root, rd.lc_dir, rd.detrend_dir, rd.figures_dir):
            d.mkdir(parents=True, exist_ok=True)
        return rd

    @classmethod
    def open(cls, data_root: Path, run_id: str) -> RunDir:
        rd = cls.locate(data_root, run_id)
        if not rd.root.is_dir():
            raise FileNotFoundError(f"run directory not found: {rd.root}")
        return rd

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def provenance_path(self) -> Path:
        return self.root / "provenance.json"

    @property
    def events_path(self) -> Path:
        return self.root / "s3_events.parquet"

    @property
    def manifest_subset_path(self) -> Path:
        return self.root / "manifest_subset.parquet"

    @property
    def log_path(self) -> Path:
        return self.root / "log.jsonl"

    @property
    def jobs_path(self) -> Path:
        return self.root / "jobs.sqlite"

    @property
    def sector_path(self) -> Path:
        return self.root / "sector.json"

    @property
    def stars_path(self) -> Path:
        return self.root / "s3_stars.parquet"

    @property
    def events_inverted_path(self) -> Path:
        return self.root / "s3_events_inverted.parquet"

    @property
    def tier0_path(self) -> Path:
        return self.root / "s4_tier0.parquet"

    @property
    def vetting_path(self) -> Path:
        return self.root / "s4_vetting.parquet"

    @property
    def verdicts_path(self) -> Path:
        return self.root / "s4_verdicts.parquet"

    @property
    def flags_path(self) -> Path:
        return self.root / "s4_flags.parquet"

    @property
    def enriched_events_path(self) -> Path:
        return self.root / "s4_events.parquet"

    @property
    def summary_path(self) -> Path:
        return self.root / "summary.json"

    @property
    def calibration_dir(self) -> Path:
        return self.root / "calibration"

    @property
    def recovery_dir(self) -> Path:
        return self.root / "recovery"

    @property
    def lc_dir(self) -> Path:
        return self.root / "lc"

    @property
    def detrend_dir(self) -> Path:
        return self.root / "detrend"

    @property
    def figures_dir(self) -> Path:
        return self.root / "figures"

    def lc_path(self, tic_id: int, sector: int) -> Path:
        return self.lc_dir / f"TIC{tic_id}_S{sector:03d}.npz"

    def detrend_path(self, tic_id: int, sector: int, band: int = 0, iteration: int = 0) -> Path:
        return self.detrend_dir / f"TIC{tic_id}_S{sector:03d}_b{band}_i{iteration}.npz"

    def figure_path(self, name: str) -> Path:
        return self.figures_dir / f"{name}.png"

    def longest_path_length(
        self,
        *,
        tic_id: int = _WORST_TIC,
        sector: int = _WORST_SECTOR,
        band: int = _WORST_BAND,
        iteration: int = _WORST_ITERATION,
    ) -> int:
        figure_name = f"TIC{tic_id}_S{sector:03d}_b{band}_i{iteration}"
        candidates = (
            self.config_path,
            self.provenance_path,
            self.events_path,
            self.manifest_subset_path,
            self.log_path,
            self.jobs_path,
            self.stars_path,
            self.events_inverted_path,
            self.tier0_path,
            self.vetting_path,
            self.verdicts_path,
            self.flags_path,
            self.enriched_events_path,
            self.summary_path,
            self.calibration_dir / "false_alarm_curve.png",
            self.recovery_dir / "toi_recovery.csv",
            self.lc_path(tic_id, sector),
            self.detrend_path(tic_id, sector, band, iteration),
            self.figure_path(figure_name),
        )
        return max(len(str(p)) for p in candidates)
