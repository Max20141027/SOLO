from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from solo.models.arrays import BoolArray, FloatArray


class DetrendRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    schema_version: int = 1
    tic_id: int
    sector: int
    method: str = Field()
    params: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    scale_band_h: tuple[float, float] | None = Field(default=None)
    iteration: int = 0

    trend: FloatArray
    flux_flat: FloatArray
    usable: BoolArray
    transit_mask: BoolArray = Field()

    cdpp_ppm: dict[str, float] = Field(default_factory=dict)
    point_scatter_ppm: float = Field()
    red_noise_beta: float | None = Field(default=None)
