from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from pydantic import BeforeValidator, PlainSerializer


def _as_f64(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=np.float64)


def _as_i32(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=np.int32)


def _as_bool(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=bool)


def _to_list(a: np.ndarray) -> list[Any]:
    return a.tolist()


FloatArray = Annotated[
    np.ndarray, BeforeValidator(_as_f64), PlainSerializer(_to_list, when_used="json")
]
IntArray = Annotated[
    np.ndarray, BeforeValidator(_as_i32), PlainSerializer(_to_list, when_used="json")
]
BoolArray = Annotated[
    np.ndarray, BeforeValidator(_as_bool), PlainSerializer(_to_list, when_used="json")
]
