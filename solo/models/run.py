from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StageTiming(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    started_at: datetime
    finished_at: datetime | None = None
    n_items: int = 0
    status: Literal["running", "done", "failed"] = "running"
    note: str = ""


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    run_id: str = Field()
    created_at: datetime
    command: str = ""
    config_hash: str
    config_snapshot: dict[str, Any]
    git_sha: str | None = None
    git_dirty: bool | None = None
    solo_version: str
    python_version: str
    packages: dict[str, str] = Field(default_factory=dict)
    platform: str
    cpu_count: int
    seed: int
    stages: list[StageTiming] = Field(default_factory=list)
    data_manifest_path: str | None = None
    status: Literal["running", "done", "failed"] = "running"


class LogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ts: datetime
    actor: Literal["system", "user"] = "system"
    kind: str = Field()
    message: str
    run_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
