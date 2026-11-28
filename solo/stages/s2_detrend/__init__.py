from solo.stages.s2_detrend.base import (
    Detrender,
    cdpp_ppm,
    detrend_lightcurve,
    point_scatter_ppm,
    red_noise_beta,
)
from solo.stages.s2_detrend.biweight import BiweightDetrender, get_detrender
from solo.stages.s2_detrend.gp import GPDetrender, get_gp_detrender
from solo.stages.s2_detrend.iterate import IterationResult, search_with_iteration
from solo.stages.s2_detrend.multiscale import band_index_for_duration, detrend_multiscale

__all__ = [
    "BiweightDetrender",
    "Detrender",
    "GPDetrender",
    "IterationResult",
    "band_index_for_duration",
    "cdpp_ppm",
    "detrend_lightcurve",
    "detrend_multiscale",
    "get_detrender",
    "get_gp_detrender",
    "point_scatter_ppm",
    "red_noise_beta",
    "search_with_iteration",
]
