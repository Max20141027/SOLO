from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VettingStatus = Literal["pass", "fail", "uncertain", "not_run", "known"]
VerdictLabel = Literal["survivor", "rejected", "known"]
MetricValue = float | int | str | bool | None


class VettingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    event_id: str
    tic_id: int
    sector: int
    tier: int = Field(ge=0, le=3)
    test: str
    status: VettingStatus
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    thresholds: dict[str, MetricValue] = Field(default_factory=dict)
    note: str = ""
    test_version: str = "1"
    rules_tag: str = ""


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    event_id: str
    tic_id: int
    sector: int
    verdict: VerdictLabel
    stopped_at: str | None = None
    n_fail: int = 0
    n_uncertain: int = 0
    n_known: int = 0
    reasons: list[str] = Field(default_factory=list)
    rules_tag: str = ""


class PipelineFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    event_id: str
    tic_id: int
    sector: int
    spoc_tce: bool = False
    spoc_tce_planet: int | None = None
    spoc_tce_dt_d: float | None = None
    spoc_tce_period_d: float | None = None
    qlp_public: bool | None = None
    qlp_note: str = ""
    toi_at_time: bool | None = None
    toi_id: float | None = None
    toi_disposition: str = ""
    toi_alerted_utc: str = ""
