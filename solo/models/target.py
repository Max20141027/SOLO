from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ProductAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sector: int
    author: str
    cadence_s: float
    available: bool = True
    product_uri: str | None = None


class TargetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    tic_id: int
    ra_deg: float | None = None
    dec_deg: float | None = None
    tmag: float | None = None
    teff_k: float | None = None
    teff_err_k: float | None = None
    logg: float | None = None
    logg_err: float | None = None
    radius_rsun: float | None = None
    radius_err_rsun: float | None = None
    mass_msun: float | None = None
    mass_err_msun: float | None = None
    rho_star_cgs: float | None = None
    rho_star_err_cgs: float | None = None
    lum_lsun: float | None = None
    contratio: float | None = Field(default=None)
    gaia_source_id: int | None = None
    parallax_mas: float | None = None
    ruwe: float | None = None
    bp_rp: float | None = None
    stellar_source: str = "TIC 8.2"

    products: list[ProductAvailability] = Field(default_factory=list)
    needs_ffi_extraction: bool = False
    selection_id: str = ""
