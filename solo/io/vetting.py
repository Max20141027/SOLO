from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from solo.models import PipelineFlags, Verdict, VettingResult

__all__ = [
    "flags_to_frame",
    "read_flags",
    "read_verdicts",
    "read_vetting",
    "verdicts_table",
    "verdicts_to_frame",
    "vetting_table",
    "vetting_to_frame",
    "write_flags",
    "write_verdicts",
    "write_vetting",
]

_VETTING_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int64()),
        ("event_id", pa.string()),
        ("tic_id", pa.int64()),
        ("sector", pa.int64()),
        ("tier", pa.int64()),
        ("test", pa.string()),
        ("status", pa.string()),
        ("metrics", pa.string()),
        ("thresholds", pa.string()),
        ("note", pa.string()),
        ("test_version", pa.string()),
        ("rules_tag", pa.string()),
    ]
)
_VETTING_JSON = ("metrics", "thresholds")
_OPTIONAL_COLUMNS = {"rules_tag": ""}

_VERDICT_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int64()),
        ("event_id", pa.string()),
        ("tic_id", pa.int64()),
        ("sector", pa.int64()),
        ("verdict", pa.string()),
        ("stopped_at", pa.string()),
        ("n_fail", pa.int64()),
        ("n_uncertain", pa.int64()),
        ("n_known", pa.int64()),
        ("reasons", pa.string()),
        ("rules_tag", pa.string()),
    ]
)
_VERDICT_JSON = ("reasons",)

_FLAGS_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int64()),
        ("event_id", pa.string()),
        ("tic_id", pa.int64()),
        ("sector", pa.int64()),
        ("spoc_tce", pa.bool_()),
        ("spoc_tce_planet", pa.int64()),
        ("spoc_tce_dt_d", pa.float64()),
        ("spoc_tce_period_d", pa.float64()),
        ("qlp_public", pa.bool_()),
        ("qlp_note", pa.string()),
        ("toi_at_time", pa.bool_()),
        ("toi_id", pa.float64()),
        ("toi_disposition", pa.string()),
        ("toi_alerted_utc", pa.string()),
    ]
)


def _rows(models: list[Any], json_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for m in models:
        d = m.model_dump(mode="json")
        for name in json_fields:
            d[name] = json.dumps(d[name], sort_keys=True, ensure_ascii=False)
        rows.append(d)
    return rows


def _write(models: list[Any], path: Path, schema: pa.Schema, json_fields: tuple[str, ...]) -> None:
    path = Path(path)
    table = pa.Table.from_pylist(_rows(models, json_fields), schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp))
    os.replace(tmp, path)


def _read(path: Path, schema: pa.Schema, json_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    table = pq.read_table(str(path))
    missing = set(schema.names) - set(table.column_names)
    if missing - set(_OPTIONAL_COLUMNS):
        raise ValueError(f"{path}: file lacks columns {sorted(missing)}")
    present = [name for name in schema.names if name not in missing]
    rows = table.select(present).to_pylist()
    for row in rows:
        for name in missing:
            row[name] = _OPTIONAL_COLUMNS[name]
        for name in json_fields:
            row[name] = json.loads(row[name]) if row[name] is not None else None
    return rows


def write_vetting(results: list[VettingResult], path: Path) -> None:
    _write(results, path, _VETTING_SCHEMA, _VETTING_JSON)


def read_vetting(path: Path) -> list[VettingResult]:
    return [VettingResult.model_validate(r) for r in _read(path, _VETTING_SCHEMA, _VETTING_JSON)]


def write_verdicts(verdicts: list[Verdict], path: Path) -> None:
    _write(verdicts, path, _VERDICT_SCHEMA, _VERDICT_JSON)


def read_verdicts(path: Path) -> list[Verdict]:
    return [Verdict.model_validate(r) for r in _read(path, _VERDICT_SCHEMA, _VERDICT_JSON)]


def write_flags(flags: list[PipelineFlags], path: Path) -> None:
    _write(flags, path, _FLAGS_SCHEMA, ())


def read_flags(path: Path) -> list[PipelineFlags]:
    return [PipelineFlags.model_validate(r) for r in _read(path, _FLAGS_SCHEMA, ())]


def _frame(schema: pa.Schema, models: list[Any], json_fields: tuple[str, ...]) -> pd.DataFrame:
    return pa.Table.from_pylist(_rows(models, json_fields), schema=schema).to_pandas()


def vetting_table(results: list[VettingResult]) -> pa.Table:
    return pa.Table.from_pylist(_rows(results, _VETTING_JSON), schema=_VETTING_SCHEMA)


def verdicts_table(verdicts: list[Verdict]) -> pa.Table:
    return pa.Table.from_pylist(_rows(verdicts, _VERDICT_JSON), schema=_VERDICT_SCHEMA)


def vetting_to_frame(results: list[VettingResult]) -> pd.DataFrame:
    return _frame(_VETTING_SCHEMA, results, _VETTING_JSON)


def verdicts_to_frame(verdicts: list[Verdict]) -> pd.DataFrame:
    return _frame(_VERDICT_SCHEMA, verdicts, _VERDICT_JSON)


def flags_to_frame(flags: list[PipelineFlags]) -> pd.DataFrame:
    return _frame(_FLAGS_SCHEMA, flags, ())
