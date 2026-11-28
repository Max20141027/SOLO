from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TemplateFamily = Literal["box", "trapezoid", "comet"]


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    event_id: str = Field()
    tic_id: int
    sector: int
    run_id: str = ""

    t0: float = Field()
    t0_err: float | None = None
    duration_h: float
    depth_ppm: float
    depth_err_ppm: float
    snr_white: float
    snr_emp: float
    dlogl: float

    template_family: TemplateFamily
    ingress_frac: float = Field()
    coverage_frac: float = Field(ge=0, le=1)
    partial: bool = False
    gap_adjacent: bool = False
    nearest_gap_h: float | None = None
    nearest_dump_h: float | None = None

    rank_in_star: int = Field(ge=1)
    scale_band_h: tuple[float, float] | None = None
    detrend_iteration: int = 0
    above_threshold: bool = True

    level1_shape: dict[str, float] = Field(default_factory=dict)
    level2_evidence: dict[str, float] = Field(default_factory=dict)
    periodic: dict[str, float | bool | str | None] = Field(default_factory=dict)
