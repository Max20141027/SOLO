from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QUALITY_MASK_NAMES: dict[str, int] = {
    "none": 0,
    "default": 17087,
    "hard": 24319,
    "hardest": 65535,
}

_REPO_DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
# An installed copy (pip / uv tool) carries the same file inside the package.
_PACKAGED_DEFAULT = Path(__file__).resolve().parent / "configs" / "default.yaml"
DEFAULT_CONFIG_PATH = _REPO_DEFAULT if _REPO_DEFAULT.is_file() else _PACKAGED_DEFAULT
LOCAL_CONFIG_NAME = "local.yaml"
IGNORE_LOCAL_CONFIG_ENV = "SOLO_IGNORE_LOCAL_CONFIG"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class DataConfig(_Strict):
    data_dir: Path | None = Field(default=None)
    author_priority: list[str] = ["SPOC", "TESS-SPOC", "QLP", "TGLC", "GSFC-ELEANOR-LITE"]
    cadence_s: int = 120
    flux_column: str = "pdcsap_flux"
    max_concurrent_downloads: int = Field(4, ge=1, le=8)
    retry_max: int = Field(6, ge=0)
    retry_base_s: float = Field(2.0, gt=0)
    fetch_missing: bool = True
    max_auto_download_gb: float = Field(2.0, ge=0)
    disk_floor_gb: float = Field(50.0, ge=0)
    evict_after_use: bool = False
    max_cache_gb: float | None = Field(None, gt=0)
    drive_label: str | None = None

    @model_validator(mode="after")
    def _resolve_data_dir(self) -> DataConfig:
        label = os.environ.get("SOLO_DRIVE_LABEL")
        if label:
            self.drive_label = label
        # How much free space SOLO always leaves on the data drive. The environment
        # setting wins over the file, like the data folder: handy on a small disk.
        floor = os.environ.get("SOLO_DISK_FLOOR_GB")
        if floor:
            with contextlib.suppress(ValueError):
                self.disk_floor_gb = max(0.0, float(floor))
        env = os.environ.get("SOLO_DATA_DIR")
        if env:
            self.data_dir = Path(env)
        elif self.data_dir is None:
            self.data_dir = (
                Path("C:/SOLO_data") if os.name == "nt" else Path("~/solo_data").expanduser()
            )
        return self

    @property
    def root(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir


class IngestConfig(_Strict):
    quality_mask: str | int = "hard"
    dump_bits: int = 32
    straylight_bits: int = 2048 | 4096
    gap_min_h: float = Field(12.0, gt=0)
    gap_mark_h: float = Field(2.0, gt=0)
    sigma_upper: float = Field(4.0, gt=0)
    clip_window_h: float = Field(2.0, gt=0)
    bin_fast_cadence: bool = True

    @field_validator("quality_mask")
    @classmethod
    def _check_mask(cls, v: str | int) -> str | int:
        if isinstance(v, str) and v not in QUALITY_MASK_NAMES:
            raise ValueError(
                f"quality_mask must be one of {sorted(QUALITY_MASK_NAMES)} or an int, got {v!r}"
            )
        if isinstance(v, int) and not 0 <= v <= 65535:
            raise ValueError("quality_mask int must be within 0..65535")
        return v

    @property
    def quality_bitmask(self) -> int:
        return (
            QUALITY_MASK_NAMES[self.quality_mask]
            if isinstance(self.quality_mask, str)
            else int(self.quality_mask)
        )


class BiweightConfig(_Strict):
    window_d: float = Field(0.5, gt=0)
    edge_cutoff_d: float = Field(0.0, ge=0)
    break_tolerance_d: float = Field(0.5, gt=0)
    cval: float = Field(5.0, gt=0)


class GPConfig(_Strict):
    max_iter: int = Field(200, ge=1)
    jitter_ppm_init: float = Field(100.0, gt=0)
    optimizer: Literal["L-BFGS-B"] = "L-BFGS-B"
    rotation_period_min_d: float = Field(0.2, gt=0)
    rotation_period_max_frac_baseline: float = Field(0.5, gt=0, le=1)
    timescale_max_frac_baseline: float = Field(1.0, gt=0)
    q0_init: float = Field(1.0, gt=0)
    dq_init: float = Field(1.0, gt=0)
    f_init: float = Field(0.5, gt=0, le=1)
    q_bounds: tuple[float, float] = (0.01, 1.0e4)
    f_bounds: tuple[float, float] = (0.01, 1.0)
    amplitude_bounds_ppm: tuple[float, float] = (0.1, 1.0e6)
    fit_bin_s: float = Field(600.0, ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> GPConfig:
        for name in ("q_bounds", "f_bounds", "amplitude_bounds_ppm"):
            lo, hi = getattr(self, name)
            if not 0 < lo < hi:
                raise ValueError(f"gp.{name} must satisfy 0 < lo < hi, got {(lo, hi)}")
        if self.f_bounds[1] > 1.0:
            raise ValueError("gp.f_bounds upper limit must be <= 1")
        if not self.q_bounds[0] <= self.q0_init <= self.q_bounds[1]:
            raise ValueError("gp.q0_init must lie within gp.q_bounds")
        if not self.q_bounds[0] <= self.dq_init <= self.q_bounds[1]:
            raise ValueError("gp.dq_init must lie within gp.q_bounds")
        if not self.f_bounds[0] <= self.f_init <= self.f_bounds[1]:
            raise ValueError("gp.f_init must lie within gp.f_bounds")
        if not self.amplitude_bounds_ppm[0] <= self.jitter_ppm_init <= self.amplitude_bounds_ppm[1]:
            raise ValueError("gp.jitter_ppm_init must lie within gp.amplitude_bounds_ppm")
        return self


class DetrendConfig(_Strict):
    method: Literal["biweight", "gp"] = "biweight"
    biweight: BiweightConfig = BiweightConfig()
    gp: GPConfig = GPConfig()
    multiscale: bool = False
    scale_bands_h: list[tuple[float, float]] = [(0.5, 4.0), (4.0, 12.0), (12.0, 30.0)]
    scale_windows_d: list[float] = [0.5, 1.5, 4.0]
    iterate_max: int = Field(1, ge=1)
    iterate_snr_mask: float = Field(6.0, gt=0)
    mask_halfwidth_factor: float = Field(1.5, gt=0)
    cdpp_timescales_h: list[float] = [0.5, 1.0, 2.0, 6.0, 12.0, 24.0]

    @model_validator(mode="after")
    def _bands_match_windows(self) -> DetrendConfig:
        if len(self.scale_bands_h) != len(self.scale_windows_d):
            raise ValueError("scale_bands_h and scale_windows_d must have the same length")
        for (lo, hi), w in zip(self.scale_bands_h, self.scale_windows_d, strict=True):
            if not 0 < lo < hi:
                raise ValueError(f"bad duration band {(lo, hi)}")
            if w * 24.0 < 3.0 * hi:
                raise ValueError(
                    f"window {w} d is shorter than 3x the band's longest duration {hi} h (Hippke et al. 2019)"
                )
        return self


class SearchConfig(_Strict):
    duration_min_h: float = Field(0.5, gt=0)
    duration_max_h: float = Field(30.0, gt=0)
    n_durations: int = Field(24, ge=1)
    ingress_fractions: list[float] = [0.0, 0.1, 0.25, 0.5]
    families: list[Literal["box", "trapezoid", "comet"]] = ["box", "trapezoid"]
    noise_window_h: float = Field(6.0, gt=0)
    snr_threshold: float = Field(7.0, gt=0)
    min_coverage: float = Field(0.5, gt=0, le=1)
    partial_coverage: float = Field(0.9, gt=0, le=1)
    partial_penalty: float = Field(1.0, ge=0)
    max_events_per_star: int = Field(5, ge=1)
    peak_exclusion_durations: float = Field(2.0, gt=0)
    comet_tau_fracs: list[float] = [1.0, 2.0, 4.0]
    comet_extent_taus: float = Field(5.0, gt=0)
    calibration_run_id: str | None = None
    prefer_longer: bool = True
    longer_depth_ratio: float = Field(0.5, gt=0, le=2)

    @field_validator("ingress_fractions")
    @classmethod
    def _check_ingress(cls, v: list[float]) -> list[float]:
        for f in v:
            if not 0.0 <= f <= 0.5:
                raise ValueError(
                    "ingress fractions must be within [0, 0.5] (0 = box, 0.5 = V shape)"
                )
        return v


class ShapesConfig(_Strict):
    window_durations: float = Field(3.0, gt=0)
    min_points: int = Field(30, ge=5)
    max_nfev: int = Field(400, ge=10)


class EvidenceConfig(_Strict):
    nlive: int = Field(250, ge=50)
    dlogz: float = Field(0.5, gt=0)
    window_durations: float = Field(4.0, gt=0)
    max_points: int = Field(2000, ge=100)
    ld_prior_sigma: float = Field(0.1, gt=0)
    rho_floor_frac: float = Field(0.25, gt=0)


class PeriodicConfig(_Strict):
    sde_threshold: float = Field(9.0, gt=0)
    period_min_d: float = Field(0.5, gt=0)
    oversampling_factor: int = Field(3, ge=1)
    duration_grid_step: float = Field(1.1, gt=1.0)
    min_transits: int = Field(2, ge=1)
    match_tolerance_durations: float = Field(1.0, gt=0)


class SystematicsVetConfig(_Strict):
    window_h: float = Field(2.0, gt=0)
    band_factor: float = Field(1.0, gt=0)
    ramp_bic_margin: float = 10.0


class ShapeVetConfig(_Strict):
    delta_bic_fail: float = Field(10.0, gt=0)
    delta_bic_uncertain: float = Field(2.0, gt=0)
    depth_fail_frac: float = Field(0.05, gt=0)


class DepthRadiusVetConfig(_Strict):
    fail_rjup: float = Field(2.0, gt=0)
    uncertain_rjup: float = Field(1.0, gt=0)


class FlareVetConfig(_Strict):
    overlap_durations: float = Field(1.0, gt=0)
    retained_depth_frac: float = Field(0.5, gt=0, le=1)


class SecondaryVetConfig(_Strict):
    depth_frac: float = Field(0.5, gt=0)
    duration_ratio_max: float = Field(2.0, gt=1.0)
    min_snr: float = Field(5.0, gt=0)


class CoincidenceVetConfig(_Strict):
    bin_h: float = Field(4.0, gt=0)
    sigma_fail: float = Field(5.0, gt=0)
    min_count: int = Field(5, ge=2)
    strong_factor: float = Field(3.0, ge=0)


class NeighboursVetConfig(_Strict):
    radius_px: float = Field(3.0, gt=0)
    pixel_arcsec: float = Field(21.0, gt=0)
    max_delta_tmag: float = Field(8.0, gt=0)


class AsteroidVetConfig(_Strict):
    provider: Literal["skybot", "local"] = "skybot"
    radius_arcsec: float = Field(200.0, gt=0)
    vmag_limit: float = Field(20.0, gt=0)
    cross_px: float = Field(1.0, gt=0)
    n_epochs: int = Field(5, ge=1)
    # One SkyBoT request per dip instead of one per hour: ask once at mid-dip with a cone
    # widened by how far a fast asteroid moves in half the window, then follow each body
    # along its reported motion. Same answer, 5 to 12 times fewer requests.
    single_query: bool = True
    max_rate_arcsec_h: float = Field(120.0, gt=0)


class CentroidVetConfig(_Strict):
    shift_sigma_fail: float = Field(3.0, gt=0)
    shift_sigma_uncertain: float = Field(2.0, gt=0)
    diff_offset_px_fail: float = Field(1.0, gt=0)
    min_in_cadences: int = Field(3, ge=1)
    min_out_cadences: int = Field(30, ge=3)
    min_diff_peak_snr: float = Field(5.0, gt=0)
    diff_fail_snr: float = Field(10.0, gt=0)
    diff_fail_offset_px: float = Field(2.0, gt=0)
    null_trials: int = Field(20, ge=0)
    null_percentile: float = Field(95.0, gt=0, lt=100)


class MultiSectorVetConfig(_Strict):
    depth_sigma: float = Field(3.0, gt=0)
    duration_frac: float = Field(0.3, gt=0)
    max_period_d: float = Field(2000.0, gt=0)


class DumpJitterVetConfig(_Strict):
    enabled: bool = True
    edge_tolerance_h: float = Field(1.0, gt=0)
    edge_tolerance_frac: float = Field(0.1, ge=0)
    jitter_window_h: float = Field(1.0, gt=0)
    wobble_h: float = Field(6.0, gt=0)
    ratio_uncertain: float = Field(1.5, gt=0)
    ratio_fail: float = Field(2.0, gt=0)
    explained_fail: float = Field(0.5, gt=0)
    explained_uncertain: float = Field(0.3, gt=0)
    recovery_uncertain: float = Field(0.5, gt=0)
    recovery_use_sap: bool = False
    regression_span_d: float = Field(3.0, gt=0)
    min_regression_bins: int = Field(24, ge=4)
    excursion_ratio: float = Field(3.0, gt=0)
    excursion_max_duration_h: float = Field(2.0, gt=0)


class CodipVetConfig(_Strict):
    enabled: bool = True
    z_sigma: float = Field(3.0, gt=0)
    min_stars: int = Field(50, ge=5)
    flank_cap_bins: int = Field(16, ge=6)
    null_percentile: float = Field(99.0, gt=0, lt=100)
    uncertain_fraction: float = Field(0.01, gt=0, lt=1)
    sap_uncertain_fraction: float = Field(0.5, gt=0, lt=1)
    local_stars: int = Field(8, ge=3)
    local_radius_deg: float = Field(1.0, gt=0)
    local_fail_ratio: float = Field(0.5, gt=0)
    local_fail_sigma: float = Field(3.0, gt=0)
    local_uncertain_sigma: float = Field(2.0, gt=0)
    local_fail_at_edge: bool = False


class SapConcordanceVetConfig(_Strict):
    strict: bool = True
    wide_span_d: float = Field(2.0, gt=0)
    wide_span_durations: float = Field(1.5, gt=0)
    wide_baseline_degree: int = Field(2, ge=1, le=3)
    wide_fail_fraction: float = Field(0.5, gt=0, lt=1)
    wide_fail_sigma: float = Field(3.0, gt=0)
    model_fail_fraction: float = Field(0.5, gt=0, lt=1)
    model_fail_sigma: float = Field(4.0, gt=0)
    model_fail_max_fraction: float = Field(1.5, gt=0)
    empirical_floor: bool = True
    local_ratio_guard: float = Field(0.75, gt=0)
    common_mode_ratio: float = Field(1.5, gt=1.0)
    common_mode_sigma: float = Field(3.0, gt=0)


class BlurVetConfig(_Strict):
    enabled: bool = True
    blur_sigma_px: float = Field(0.7, gt=0)
    core_pixels: int = Field(2, ge=1)
    box_half_px: int = Field(2, ge=1)
    dimming_min_sigma: float = Field(3.0, gt=0)
    blur_uncertain_sigma: float = Field(3.0, gt=0)
    blur_fail_sigma: float = Field(5.0, gt=0)
    blur_fail_fraction: float = Field(0.5, gt=0)
    concentration_fail_sigma: float = Field(4.0, gt=0)
    concentration_uncertain_sigma: float = Field(3.0, gt=0)
    ring_gain_fail: float = Field(0.3, gt=0)
    null_windows: int = Field(30, ge=5)
    moved_fail_share: float = Field(0.7, gt=0)
    moved_fail_sigma: float = Field(3.0, gt=0)
    moved_uncertain_share: float = Field(0.5, gt=0)
    moved_uncertain_sigma: float = Field(2.0, gt=0)
    moved_max_share: float = Field(2.0, gt=0)
    stamp_conserved_sigma: float = Field(2.0, gt=0)


class FluxRecoveryVetConfig(_Strict):
    enabled: bool = True
    min_baseline_d: float = Field(0.5, gt=0)
    gap_h: float = Field(1.0, ge=0)
    fill_min: float = Field(0.5, gt=0, le=1)
    fraction: float = Field(0.5, gt=0)
    fail_sigma: float = Field(3.0, gt=0)
    uncertain_sigma: float = Field(2.0, gt=0)
    null_step_d: float = Field(0.25, gt=0)
    null_min_windows: int = Field(8, ge=3)
    quiet_tmag: float = Field(12.5, gt=0)
    quiet_crowdsap: float = Field(0.8, ge=0, le=1)
    min_quiet_stars: int = Field(50, ge=5)


class PeriodicWaveVetConfig(_Strict):
    enabled: bool = True
    min_frequency_per_d: float = Field(0.1, gt=0)
    max_frequency_per_d: float = Field(60.0, gt=0)
    samples_per_peak: int = Field(5, ge=1)
    max_modes: int = Field(6, ge=1)
    min_cadences: int = Field(500, ge=50)
    mask_durations: float = Field(1.5, gt=0)
    event_spacing_tolerance: float = Field(0.05, gt=0)
    amplitude_fraction: float = Field(0.33, gt=0)
    trough_fraction: float = Field(0.5, gt=0)
    trough_uncertain_fraction: float = Field(0.25, gt=0)
    residual_fraction: float = Field(0.5, gt=0)
    fast_frequency_per_d: float = Field(5.0, gt=0)
    min_fail_frequency_per_d: float = Field(0.3, gt=0)
    duration_period_fraction: float = Field(0.25, gt=0)
    red_noise_ratio: float = Field(2.5, gt=0)
    depth_floor_fraction: float = Field(0.4, gt=0, le=1)


class VettingCaps(_Strict):
    max_tier1_events: int = Field(5000, ge=0)
    max_level2_events: int = Field(300, ge=0)
    max_tier2_events: int = Field(150, ge=0)
    max_tier3_events: int = Field(150, ge=0)


class VettingConfig(_Strict):
    systematics: SystematicsVetConfig = SystematicsVetConfig()
    shape: ShapeVetConfig = ShapeVetConfig()
    depth_radius: DepthRadiusVetConfig = DepthRadiusVetConfig()
    flare: FlareVetConfig = FlareVetConfig()
    secondary: SecondaryVetConfig = SecondaryVetConfig()
    coincidence: CoincidenceVetConfig = CoincidenceVetConfig()
    neighbours: NeighboursVetConfig = NeighboursVetConfig()
    asteroid: AsteroidVetConfig = AsteroidVetConfig()
    centroid: CentroidVetConfig = CentroidVetConfig()
    multisector: MultiSectorVetConfig = MultiSectorVetConfig()
    dump_jitter: DumpJitterVetConfig = DumpJitterVetConfig()
    codip: CodipVetConfig = CodipVetConfig()
    sap_concordance: SapConcordanceVetConfig = SapConcordanceVetConfig()
    blur: BlurVetConfig = BlurVetConfig()
    flux_recovery: FluxRecoveryVetConfig = FluxRecoveryVetConfig()
    wave: PeriodicWaveVetConfig = PeriodicWaveVetConfig()
    caps: VettingCaps = VettingCaps()


class CalibrationConfig(_Strict):
    snr_grid: list[float] = [
        5.0,
        5.5,
        6.0,
        6.5,
        7.0,
        7.5,
        8.0,
        8.5,
        9.0,
        10.0,
        12.0,
        14.0,
        16.0,
        18.0,
        20.0,
        25.0,
        30.0,
        40.0,
    ]
    target_fa_per_star: float = Field(0.001, gt=0)


class RecoveryConfig(_Strict):
    match_tolerance_durations: float = Field(1.5, gt=0)
    min_match_tolerance_d: float = Field(0.1, gt=0)
    toi_alert_cutoff_utc: str | None = None


class NotifyConfig(_Strict):
    enabled: bool = True
    desktop: bool = True
    path: Path | None = None
    progress_gb: float = Field(2.0, gt=0)


class ComputeConfig(_Strict):
    numba_threads: int | None = None
    workers: int | None = None
    seed: int = 20260922

    def resolved_threads(self) -> int:
        if self.numba_threads is not None:
            return max(1, self.numba_threads)
        return max(1, (os.cpu_count() or 2) - 2)

    def resolved_workers(self) -> int:
        if self.workers is not None:
            return max(1, self.workers)
        return max(1, (os.cpu_count() or 2) - 2)


class SoloConfig(_Strict):
    schema_version: int = 1
    data: DataConfig = DataConfig()
    ingest: IngestConfig = IngestConfig()
    detrend: DetrendConfig = DetrendConfig()
    search: SearchConfig = SearchConfig()
    shapes: ShapesConfig = ShapesConfig()
    evidence: EvidenceConfig = EvidenceConfig()
    periodic: PeriodicConfig = PeriodicConfig()
    vetting: VettingConfig = VettingConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    recovery: RecoveryConfig = RecoveryConfig()
    notify: NotifyConfig = NotifyConfig()
    compute: ComputeConfig = ComputeConfig()

    def to_dict(self, *, include_machine_paths: bool = True) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        if not include_machine_paths:
            d["data"].pop("data_dir", None)
            d["data"].pop("drive_label", None)
            d["notify"].pop("path", None)
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def hash(self) -> str:
        canonical = json.dumps(
            self.to_dict(include_machine_paths=False), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> SoloConfig:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    local = p.with_name(LOCAL_CONFIG_NAME)
    if path is None and not os.environ.get(IGNORE_LOCAL_CONFIG_ENV) and local.is_file():
        with open(local, encoding="utf-8") as fh:
            raw = _deep_update(raw, yaml.safe_load(fh) or {})
    if overrides:
        raw = _deep_update(raw, overrides)
    return SoloConfig.model_validate(raw)


def config_hash(cfg: SoloConfig) -> str:
    return cfg.hash()
