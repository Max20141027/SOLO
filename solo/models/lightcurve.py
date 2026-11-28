from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from solo.models.arrays import BoolArray, FloatArray, IntArray

IntervalKind = Literal["segment", "gap", "dump", "straylight", "masked", "clipped"]


class Interval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float
    end: float
    kind: IntervalKind
    note: str = ""

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if self.end < self.start:
            raise ValueError(f"interval end {self.end} < start {self.start}")
        return self

    @property
    def duration_d(self) -> float:
        return self.end - self.start


class LightCurveRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    schema_version: int = 1
    tic_id: int
    sector: int
    author: str
    cadence_s: float
    flux_column: str
    dilution_state: Literal["crowding_corrected", "uncorrected", "unknown"] = "unknown"

    time: FloatArray
    flux: FloatArray
    flux_err: FloatArray
    quality: IntArray
    usable: BoolArray

    segments: list[Interval] = Field(default_factory=list)
    gaps: list[Interval] = Field(default_factory=list)
    dumps: list[Interval] = Field(default_factory=list)
    straylight: list[Interval] = Field(default_factory=list)
    clipped: list[Interval] = Field(default_factory=list)

    source_file: str = ""
    source_sha256: str = ""
    quality_bitmask_applied: int = 0
    meta: dict[str, float | int | str | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> LightCurveRecord:
        n = self.time.size
        for name in ("flux", "flux_err", "quality", "usable"):
            a = getattr(self, name)
            if a.shape != (n,):
                raise ValueError(f"{name} has shape {a.shape}, expected ({n},)")
        if n and np.any(np.diff(self.time) <= 0):
            raise ValueError("time must be strictly increasing")
        if n and not np.all(np.isfinite(self.time)):
            raise ValueError("time must be finite")
        return self

    @property
    def n_usable(self) -> int:
        return int(self.usable.sum())

    @property
    def baseline_d(self) -> float:
        return float(self.time[-1] - self.time[0]) if self.time.size else 0.0

    def usable_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.usable
        return self.time[m], self.flux[m], self.flux_err[m]
