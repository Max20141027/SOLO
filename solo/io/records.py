from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

import solo
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord

__all__ = [
    "EVENT_COLUMNS",
    "events_table",
    "events_to_frame",
    "load_detrend",
    "load_lightcurve",
    "read_events",
    "save_detrend",
    "save_lightcurve",
    "write_events",
]

log = get_logger(__name__)

_HEADER_KEY = "header"


def _schema_version_of(cls: type[BaseModel]) -> int:
    return int(cls.model_fields["schema_version"].default)


def _array_fields(rec: BaseModel) -> set[str]:
    return {name for name in type(rec).model_fields if isinstance(getattr(rec, name), np.ndarray)}


def _replace_atomically(tmp: Path, path: Path) -> None:
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_array_record(rec: BaseModel, path: Path) -> None:
    path = Path(path)
    arrays = _array_fields(rec)
    header = json.dumps(rec.model_dump(mode="json", exclude=arrays), ensure_ascii=False)
    entries: dict[str, Any] = {_HEADER_KEY: header}
    entries.update({name: getattr(rec, name) for name in sorted(arrays)})

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **entries)
    _replace_atomically(tmp, path)


def _load_array_record[M: BaseModel](cls: type[M], path: Path) -> M:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if _HEADER_KEY not in z.files:
            raise ValueError(f"{path}: no '{_HEADER_KEY}' entry; not a SOLO record file")
        header = json.loads(str(z[_HEADER_KEY].item()))
        data: dict[str, Any] = dict(header)
        for name in z.files:
            if name != _HEADER_KEY:
                data[name] = z[name]
    found = header.get("schema_version")
    expected = _schema_version_of(cls)
    if found != expected:
        raise ValueError(
            f"{path}: {cls.__name__} schema_version {found!r} is not the supported {expected}"
        )
    return cls.model_validate(data)


def save_lightcurve(rec: LightCurveRecord, path: Path) -> None:
    _save_array_record(rec, path)


def load_lightcurve(path: Path) -> LightCurveRecord:
    return _load_array_record(LightCurveRecord, path)


def save_detrend(rec: DetrendRecord, path: Path) -> None:
    _save_array_record(rec, path)


def load_detrend(path: Path) -> DetrendRecord:
    return _load_array_record(DetrendRecord, path)


_BAND_FIELD = "scale_band_h"
_BAND_LO = "scale_band_lo_h"
_BAND_HI = "scale_band_hi_h"
_EVENT_DICT_FIELDS: tuple[str, ...] = ("level1_shape", "level2_evidence", "periodic")
_EVENT_OPTIONAL_FLOATS: tuple[str, ...] = ("t0_err", "nearest_gap_h", "nearest_dump_h")

_EVENT_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int64()),
        ("event_id", pa.string()),
        ("tic_id", pa.int64()),
        ("sector", pa.int64()),
        ("run_id", pa.string()),
        ("t0", pa.float64()),
        ("t0_err", pa.float64()),
        ("duration_h", pa.float64()),
        ("depth_ppm", pa.float64()),
        ("depth_err_ppm", pa.float64()),
        ("snr_white", pa.float64()),
        ("snr_emp", pa.float64()),
        ("dlogl", pa.float64()),
        ("template_family", pa.string()),
        ("ingress_frac", pa.float64()),
        ("coverage_frac", pa.float64()),
        ("partial", pa.bool_()),
        ("gap_adjacent", pa.bool_()),
        ("nearest_gap_h", pa.float64()),
        ("nearest_dump_h", pa.float64()),
        ("rank_in_star", pa.int64()),
        (_BAND_LO, pa.float64()),
        (_BAND_HI, pa.float64()),
        ("detrend_iteration", pa.int64()),
        ("above_threshold", pa.bool_()),
        ("level1_shape", pa.string()),
        ("level2_evidence", pa.string()),
        ("periodic", pa.string()),
    ]
)

EVENT_COLUMNS: tuple[str, ...] = tuple(_EVENT_SCHEMA.names)


def _pandas_dtype(t: pa.DataType) -> str | None:
    if pa.types.is_integer(t):
        return "int64"
    if pa.types.is_floating(t):
        return "float64"
    if pa.types.is_boolean(t):
        return "bool"
    return None


_PANDAS_DTYPES: dict[str, str] = {
    f.name: dt for f in _EVENT_SCHEMA if (dt := _pandas_dtype(f.type)) is not None
}


def _check_event_columns() -> None:
    expected = (set(EventRecord.model_fields) - {_BAND_FIELD}) | {_BAND_LO, _BAND_HI}
    if expected != set(EVENT_COLUMNS):
        raise ValueError(
            "EventRecord fields and the events Parquet schema disagree: "
            f"model-only {sorted(expected - set(EVENT_COLUMNS))}, "
            f"schema-only {sorted(set(EVENT_COLUMNS) - expected)}"
        )


def _event_row(ev: EventRecord) -> dict[str, Any]:
    d = ev.model_dump(mode="json")
    band = d.pop(_BAND_FIELD)
    d[_BAND_LO], d[_BAND_HI] = (None, None) if band is None else (float(band[0]), float(band[1]))
    for name in _EVENT_DICT_FIELDS:
        d[name] = json.dumps(d[name], sort_keys=True, ensure_ascii=False)
    return {name: d[name] for name in EVENT_COLUMNS}


def _none_if_nan(v: Any) -> Any:
    return None if isinstance(v, float) and math.isnan(v) else v


def _row_to_event_dict(row: dict[str, Any], path: Path) -> dict[str, Any]:
    d = dict(row)
    lo, hi = _none_if_nan(d.pop(_BAND_LO)), _none_if_nan(d.pop(_BAND_HI))
    if lo is None and hi is None:
        d[_BAND_FIELD] = None
    elif lo is None or hi is None:
        raise ValueError(f"{path}: event {d.get('event_id')!r} has a half-defined scale band")
    else:
        d[_BAND_FIELD] = (lo, hi)
    for name in _EVENT_OPTIONAL_FLOATS:
        d[name] = _none_if_nan(d[name])
    for name in _EVENT_DICT_FIELDS:
        d[name] = {} if d[name] is None else json.loads(d[name])
    return d


def events_to_frame(events: list[EventRecord]) -> pd.DataFrame:
    _check_event_columns()
    rows = [_event_row(ev) for ev in events]
    frame = pd.DataFrame.from_records(rows, columns=list(EVENT_COLUMNS))
    return frame.astype(_PANDAS_DTYPES)


def events_table(events: list[EventRecord]) -> pa.Table:
    _check_event_columns()
    return pa.Table.from_pylist([_event_row(ev) for ev in events], schema=_EVENT_SCHEMA)


def write_events(events: list[EventRecord], path: Path, *, run_id: str) -> None:
    path = Path(path)
    table = events_table(events)
    table = table.replace_schema_metadata(
        {
            b"schema_version": str(_schema_version_of(EventRecord)).encode("ascii"),
            b"run_id": run_id.encode("utf-8"),
            b"solo_version": solo.__version__.encode("utf-8"),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp))
    _replace_atomically(tmp, path)
    log.debug("events written", path=str(path), n_events=len(events), run_id=run_id)


def read_events(path: Path) -> list[EventRecord]:
    path = Path(path)
    table = pq.read_table(str(path))
    metadata = table.schema.metadata or {}
    expected = _schema_version_of(EventRecord)
    raw_version = metadata.get(b"schema_version")
    if raw_version is None:
        log.warning("events file has no schema_version metadata", path=str(path))
    elif raw_version.decode("ascii") != str(expected):
        raise ValueError(
            f"{path}: events schema_version {raw_version.decode('ascii')!r} "
            f"is not the supported {expected}"
        )
    missing = set(EVENT_COLUMNS) - set(table.column_names)
    if missing:
        raise ValueError(f"{path}: events file lacks columns {sorted(missing)}")
    rows = table.select(list(EVENT_COLUMNS)).to_pylist()
    return [EventRecord.model_validate(_row_to_event_dict(row, path)) for row in rows]
