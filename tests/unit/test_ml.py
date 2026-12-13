from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from solo.ml import rank as rank_mod
from solo.ml.cnn import ShapeNet
from solo.ml.features import design_matrix
from solo.ml.gbm import load_gbm
from solo.ml.rank import (
    BUNDLED_DIR,
    MlModels,
    decide,
    load_models,
    model_choices,
    models_folder,
    rank_run,
    remember_run_model,
    run_model,
    summary_lines,
    veto_for,
)

META = {
    "model1": {
        "file": "m1.txt",
        "cut_drop": 0.2,
        "cut95": 0.5,
        "min_coverage": 0.8,
        "features": ["a", "b"],
    },
    "model2": {"file": "m2.npz", "cut_drop": 0.1, "cut95": 0.4},
    "veto_mode": "soft",
}

TREE_TEXT = """tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=binary sigmoid:1
feature_names=a b
feature_infos=[0:1] [0:1]
tree_sizes=1 1

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=1 1
threshold=0.5 2.5
decision_type=10 2
left_child=-1 -2
right_child=1 -3
leaf_value=-1 0.5 2
leaf_weight=1 1 1
leaf_count=1 1 1
internal_value=0 1
internal_weight=3 2
internal_count=3 2
is_linear=0
shrinkage=1


Tree=1
num_leaves=2
num_cat=0
split_feature=1
split_gain=1
threshold=1.0000000180025095e-35
decision_type=8
left_child=-1
right_child=-2
leaf_value=0.25 -0.25
leaf_weight=1 1
leaf_count=1 1
internal_value=0
internal_weight=2
internal_count=2
is_linear=0
shrinkage=0.05


end of trees
"""


def _write_model(tmp_path: Path) -> Path:
    path = tmp_path / "m1.txt"
    path.write_text(TREE_TEXT)
    return path


def test_gbm_reader_follows_splits_and_missing_values(tmp_path):
    model = load_gbm(_write_model(tmp_path))
    x = np.array([[0.2, 0.0], [0.9, 1.0], [0.9, 3.0], [np.nan, 3.0], [0.9, np.nan]])
    raw = model.raw_score(x)
    expected = np.array([-1 + 0.25, 0.5 - 0.25, 2 - 0.25, -1 - 0.25, 0.5 - 0.25])
    assert np.allclose(raw, expected)
    assert np.allclose(model.predict(x), 1 / (1 + np.exp(-expected)))
    contrib = model.contributions(x)
    assert np.allclose(contrib.sum(axis=1), raw)


def test_gbm_reader_rejects_unsupported(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(TREE_TEXT.replace("objective=binary sigmoid:1", "objective=regression"))
    with pytest.raises(ValueError):
        load_gbm(path)


def test_design_matrix_reports_missing_columns_and_bad_values():
    frame = pd.DataFrame({"a": [1.0, np.inf], "status__shape": ["pass", "fail"]})
    fm = design_matrix(frame, ["a", "b", "status__shape==fail"])
    assert fm.missing_columns == ("b",)
    assert fm.bad_values.tolist() == [0, 1]
    assert fm.x[:, 2].tolist() == [0.0, 1.0]
    assert np.allclose(fm.coverage(), [0.5, 0.5])


def test_drop_needs_both_models_low_and_valid_features():
    assert decide(0.05, 0.01, 1.0, True, META)[0] == "DROP"
    assert decide(0.05, None, 1.0, True, META)[0] == "KEEP"
    assert decide(None, 0.01, 1.0, True, META)[0] == "KEEP"
    assert decide(0.05, float("nan"), 1.0, True, META)[0] == "KEEP"
    assert decide(0.05, 0.01, 0.5, True, META)[0] == "KEEP"
    assert decide(0.05, 0.01, 1.0, False, META)[0] == "KEEP"
    assert decide(0.05, 0.9, 1.0, True, META)[0] == "KEEP"
    assert decide(0.9, 0.01, 1.0, True, META)[0] == "KEEP"


def test_shape_net_round_trip(tmp_path):
    net = ShapeNet.init(np.random.default_rng(0))
    net.save(tmp_path / "m2.npz")
    again = ShapeNet.load(tmp_path / "m2.npz")
    a = np.random.default_rng(1).normal(size=(3, 2, 201)).astype(np.float32)
    b = np.random.default_rng(2).normal(size=(3, 2, 401)).astype(np.float32)
    assert np.allclose(net.predict(a, b), again.predict(a, b))


def test_load_models_missing_files_report_problems(tmp_path):
    models = load_models(tmp_path)
    assert models.m1 is None and models.m2 is None and models.problems
    (tmp_path / "ml_meta.json").write_text(json.dumps(META))
    models = load_models(tmp_path)
    assert models.m1 is None and models.m2 is None and len(models.problems) == 2


def _second_model(folder: Path, model_id: str = "other_1.0", **extra) -> None:
    (folder / "m1b.txt").write_text(TREE_TEXT.replace("feature_names=a b", "feature_names=b a"))
    entry = {
        "id": model_id,
        "name": "Other 1.0",
        "about": "A second model.",
        "facts": ["Reads two numbers."],
        "model1": {
            "file": "m1b.txt",
            "cut_drop": 0.3,
            "cut95": 0.6,
            "min_coverage": 0.5,
            "features": ["b", "a"],
        },
        **extra,
    }
    (folder / f"ml_model_{model_id}.json").write_text(json.dumps(entry))


def test_base_is_the_only_choice_until_another_model_is_added(tmp_path):
    assert model_choices(tmp_path) == []
    (tmp_path / "ml_meta.json").write_text(json.dumps(META))
    _write_model(tmp_path)
    assert [(c["id"], c["name"]) for c in model_choices(tmp_path)] == [("base", "Base")]
    models = load_models(tmp_path)
    assert models.m1.feature_names == ("a", "b")
    assert models.meta["model1"]["id"] == "base" and models.meta["model1"]["name"] == "Base"


def test_another_model_is_loaded_with_its_own_cutoffs(tmp_path):
    (tmp_path / "ml_meta.json").write_text(json.dumps(META))
    _write_model(tmp_path)
    _second_model(tmp_path)
    found = model_choices(tmp_path)
    assert [c["id"] for c in found] == ["base", "other_1.0"]
    assert found[1]["about"] == "A second model." and found[1]["facts"] == ["Reads two numbers."]
    assert load_models(tmp_path).meta["model1"]["cut_drop"] == 0.2
    models = load_models(tmp_path, "other_1.0")
    assert models.m1.feature_names == ("b", "a")
    assert models.meta["model1"]["cut_drop"] == 0.3 and models.meta["model1"]["name"] == "Other 1.0"
    assert models.meta["model2"] == META["model2"] and models.meta["veto_mode"] == "soft"
    assert load_models(tmp_path, "base").m1.feature_names == ("a", "b")


def test_broken_model_descriptions_are_left_out(tmp_path):
    (tmp_path / "ml_meta.json").write_text(json.dumps(META))
    _write_model(tmp_path)
    (tmp_path / "ml_model_bad.json").write_text("{not json")
    _second_model(tmp_path, "Has Spaces")
    _second_model(tmp_path, "base")
    _second_model(tmp_path, "elsewhere", model1={"file": "../m1b.txt", "features": ["b", "a"]})
    assert [c["id"] for c in model_choices(tmp_path)] == ["base"]
    missing = load_models(tmp_path, "nothing_here")
    assert missing.m1 is None and any("nothing_here" in p for p in missing.problems)


def test_solo_comes_with_its_planet_models(tmp_path):
    assert models_folder(tmp_path) == BUNDLED_DIR
    meta = json.loads((BUNDLED_DIR / "ml_meta.json").read_text(encoding="utf-8"))
    choices = model_choices(BUNDLED_DIR)
    assert [(c["id"], c["name"]) for c in choices] == [
        ("base", "Base"),
        ("astrascout_1.0", "AstraScout 1.0"),
    ]
    assert choices[1]["about"] and choices[1]["facts"]
    for block in (meta["model1"], meta["model2"], choices[1]["model1"]):
        data = (BUNDLED_DIR / block["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == block["sha256"], block["file"]
    for choice, n_inputs in (("base", 142), ("astrascout_1.0", 271)):
        models = load_models(BUNDLED_DIR, choice)
        assert models.problems == [] and models.m1 is not None and models.m2 is not None
        assert len(models.m1.feature_names) == n_inputs
        scores = models.m1.predict(np.full((2, n_inputs), np.nan))
        assert np.all((scores >= 0.0) & (scores <= 1.0))
    shape = models.m2.predict(np.zeros((1, 2, 201), np.float32), np.zeros((1, 2, 401), np.float32))
    assert shape.shape == (1,) and 0.0 <= float(shape[0]) <= 1.0


def test_model_files_in_the_data_folder_are_used_instead(tmp_path):
    own = tmp_path / "models" / "phase4"
    own.mkdir(parents=True)
    assert models_folder(tmp_path) == BUNDLED_DIR
    (own / "ml_meta.json").write_text(json.dumps(META))
    assert models_folder(tmp_path) == own
    assert rank_mod.model_dir(SimpleNamespace(data=SimpleNamespace(root=tmp_path))) == own


def test_a_run_is_scored_with_the_model_it_remembers(tmp_path, monkeypatch):
    folder = tmp_path / "models" / "phase4"
    folder.mkdir(parents=True)
    (folder / "ml_meta.json").write_text(json.dumps(META))
    _write_model(folder)
    _second_model(folder)
    root = _run_folder(tmp_path)
    assert run_model(root) is None
    with pytest.raises(ValueError):
        remember_run_model(root, folder, "nothing_here")
    assert run_model(root) is None
    assert remember_run_model(root, folder, "other_1.0") == "Other 1.0"
    assert run_model(root) == "other_1.0"

    asked = []

    def fake_load(directory, choice=None):
        asked.append((Path(directory), choice))
        models = _models(tmp_path)
        models.m1 = SimpleNamespace(
            feature_names=("a", "b"),
            predict=lambda x: np.array([0.05, 0.05]),
            contributions=lambda x: np.zeros((x.shape[0], 3)),
        )
        return models

    monkeypatch.setattr(rank_mod, "load_models", fake_load)
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.5, 0.5]), {}))
    _with_features(monkeypatch, {"a": [0.2, 0.2], "b": [0.0, 0.0]})
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    rank_run(root, cfg)
    assert asked == [(folder, "other_1.0")]
    assert remember_run_model(root, folder, "base") == "Base" and run_model(root) == "base"
    (folder / "m1b.txt").unlink()
    with pytest.raises(ValueError):
        remember_run_model(root, folder, "other_1.0")
    assert run_model(root) == "base"
    (root / "ml_model.json").write_text("{not json")
    assert run_model(root) is None


def _run_folder(tmp_path: Path, with_b: bool = True) -> Path:
    root = tmp_path / "run"
    root.mkdir()
    events = pd.DataFrame(
        {
            "event_id": ["1-S001-01", "2-S001-01"],
            "tic_id": [1, 2],
            "sector": [1, 1],
            "t0": [100.0, 101.0],
            "duration_h": [3.0, 4.0],
            "depth_ppm": [500.0, 800.0],
            "snr_emp": [9.0, 12.0],
            "scale_band_lo_h": [0.5, 0.5],
            "scale_band_hi_h": [4.0, 4.0],
            "level1_shape": ["{}", "{}"],
        }
    )
    if with_b:
        events["b"] = [1.0, 2.0]
    events["a"] = [0.2, 0.9]
    events.to_parquet(root / "s4_events.parquet")
    pd.DataFrame(
        {
            "event_id": ["1-S001-01"],
            "test": ["shape"],
            "status": ["pass"],
            "metrics": ["{}"],
            "rules_tag": ["r"],
        }
    ).to_parquet(root / "s4_vetting.parquet")
    return root


def _models(tmp_path: Path) -> MlModels:
    return MlModels(
        m1=load_gbm(_write_model(tmp_path)), m2=object(), meta=json.loads(json.dumps(META))
    )


def _with_features(monkeypatch, extra: dict[str, list]):
    real = rank_mod.event_feature_rows

    def rows(root):
        frame = real(root)
        for k, v in extra.items():
            frame[k] = v
        return frame

    monkeypatch.setattr(rank_mod, "event_feature_rows", rows)


def test_rank_run_drops_only_with_full_evidence(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)
    _with_features(monkeypatch, {"a": [0.2, 0.2], "b": [0.0, 0.0]})
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.01, np.nan]), {}))
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.05, 0.05]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    table = result["table"].set_index("event_id")
    assert table.loc["1-S001-01", "ml_verdict"] == "DROP"
    assert table.loc["2-S001-01", "ml_verdict"] == "KEEP"
    assert table.loc["2-S001-01", "ml_why"] == "a model score is missing"
    assert math.isclose(table.loc["1-S001-01", "m1_cut_drop"], 0.2)
    assert result["health"]["n_drop"] == 1
    assert (root / "s4_ml.parquet").is_file() and (root / "ml_health.json").is_file()
    assert any("Short list" in line for line in summary_lines(result))


def test_rank_run_keeps_when_a_feature_column_is_missing(tmp_path, monkeypatch):
    root = _run_folder(tmp_path, with_b=False)
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.01, 0.01]), {}))
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.05, 0.05]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    assert set(result["table"]["ml_verdict"]) == {"KEEP"}
    assert any("missing" in p for p in result["health"]["problems"])


def test_rank_run_survives_model_failures(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("shape model broke")

    _with_features(monkeypatch, {"a": [0.2, 0.2], "b": [0.0, 0.0]})
    monkeypatch.setattr(rank_mod, "_shape_scores", boom)
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(feature_names=("a", "b"), predict=boom, contributions=boom)
    result = rank_run(root, cfg, models=models)
    assert set(result["table"]["ml_verdict"]) == {"KEEP"}
    assert result["health"]["n_m1_null"] == 2 and result["health"]["n_m2_null"] == 2
    assert len(result["health"]["problems"]) == 2


def test_rank_run_without_any_models_keeps_everything(tmp_path):
    root = _run_folder(tmp_path)
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    result = rank_run(root, cfg, models=MlModels(problems=["model settings file unreadable"]))
    assert set(result["table"]["ml_verdict"]) == {"KEEP"}
    assert result["health"]["n_keep"] == 2


# A check against the owner's own training outputs. It runs only when SOLO_TEST_DATA_ROOT
# points at a data folder that holds them; everyone else skips it.
_LIVE = Path(os.environ.get("SOLO_TEST_DATA_ROOT") or "no-such-folder")
PHASE4 = _LIVE / "analysis" / "phase4_2026-10-28"
MODELS = _LIVE / "models" / "phase4"


@pytest.mark.skipif(
    not (PHASE4 / "out_v3").is_dir() or not MODELS.is_dir(), reason="Phase 4 data not present"
)
def test_model1_live_path_matches_offline_locked_scores():
    from solo.ml.features import event_feature_rows

    model = load_models(MODELS).m1
    assert model is not None
    off = pd.read_csv(PHASE4 / "out_v3" / "model1_v3_locked_scores.csv")
    off = off[off["sector"] == 2]
    frame = event_feature_rows(_LIVE / "runs" / "s2_imp1")
    frame = frame[frame["event_id"].isin(set(off["event_id"]))].drop_duplicates("event_id")
    scores = dict(
        zip(
            frame["event_id"],
            model.predict(design_matrix(frame, model.feature_names).x),
            strict=True,
        )
    )
    real = off[off["kind"] != "fake_planet"].drop_duplicates("event_id")
    diffs = [abs(scores[e] - s) for e, s in zip(real["event_id"], real["ml"], strict=True)]
    assert len(diffs) > 100
    assert max(diffs) < 1e-6


def test_failed_veto_check_drops_with_the_check_named():
    v = veto_for({"codip": "fail"}, 0.99, META)
    assert v == "codip"
    verdict, why = decide(0.99, 0.99, 1.0, True, META, v)
    assert verdict == "DROP" and "same dip in nearby stars" in why


def test_veto_check_not_run_or_missing_means_keep():
    for status in ("not_run", "uncertain", "pass", None):
        statuses = {
            t: status for t in ("codip", "known_object", "stellar_companion", "sector_coincidence")
        }
        v = veto_for(statuses, 0.01, {**META, "veto_mode": "all"})
        assert v is None
        assert decide(0.9, 0.9, 1.0, True, META, v)[0] == "KEEP"
    assert veto_for({}, 0.01, META) is None


def test_glitch_veto_modes():
    fail = {"sector_coincidence": "fail"}
    assert veto_for(fail, 0.1, {**META, "veto_mode": "soft"}) == "sector_coincidence"
    assert veto_for(fail, 0.9, {**META, "veto_mode": "soft"}) is None
    assert veto_for(fail, None, {**META, "veto_mode": "soft"}) is None
    assert veto_for(fail, 0.9, {**META, "veto_mode": "all"}) == "sector_coincidence"
    assert veto_for(fail, 0.1, {**META, "veto_mode": "none"}) is None


def test_rank_run_applies_a_failed_veto_check(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)
    _with_features(
        monkeypatch, {"a": [0.9, 0.9], "b": [3.0, 3.0], "status__codip": ["fail", "not_run"]}
    )
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.9, 0.9]), {}))
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.9, 0.9]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    table = result["table"].set_index("event_id")
    assert table.loc["1-S001-01", "ml_verdict"] == "DROP"
    assert table.loc["1-S001-01", "ml_veto"] == "codip"
    assert table.loc["2-S001-01", "ml_verdict"] == "KEEP"
    assert result["health"]["n_drop_by_veto"]["codip"] == 1
    lines = summary_lines(result)
    assert any(line.startswith("Top new dips") for line in lines)


def test_window_cache_round_trip(tmp_path):
    rows = pd.DataFrame(
        {
            "event_id": ["x"],
            "t0": [1.0],
            "duration_h": [2.0],
            "depth_ppm": [3.0],
            "scale_band_lo_h": [0.5],
            "scale_band_hi_h": [4.0],
        }
    )
    lw = np.ones((1, 2, 201), np.float32)
    gw = np.zeros((1, 2, 401), np.float32)
    rank_mod._write_window_cache(tmp_path / "w.npz", rows, lw, gw)
    got = rank_mod._read_window_cache(tmp_path / "w.npz")
    key = rank_mod._window_key(rows.iloc[0].to_dict())
    assert np.array_equal(got[key][0], lw[0]) and np.array_equal(got[key][1], gw[0])


def _pileup_frame():
    n_pile = 6
    rows = []
    for i in range(n_pile):
        rows.append({"event_id": f"{100 + i}-S001-01", "tic_id": 100 + i, "t0": 110.0 + 0.01 * i})
    rows.append({"event_id": "900-S001-01", "tic_id": 900, "t0": 115.0})
    for i in range(14):
        rows.append({"event_id": f"{200 + i}-S001-01", "tic_id": 200 + i, "t0": 101.0 + 1.9 * i})
    frame = pd.DataFrame(rows)
    frame["sector"] = 1
    frame["duration_h"] = 3.0
    frame["depth_ppm"] = 1000.0
    frame["snr_emp"] = 10.0
    frame["a"] = 0.5
    frame["b"] = 2.0
    return frame


def test_cluster_pileup_is_dropped_and_lone_dip_survives(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    frame = _pileup_frame()
    monkeypatch.setattr(rank_mod, "event_feature_rows", lambda r: frame.copy())
    n = len(frame)
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.full(n, 0.9), {}))
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.full(x.shape[0], 0.97),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    table = result["table"].set_index("event_id")
    pile = [f"{100 + i}-S001-01" for i in range(6)]
    assert set(table.loc[pile, "ml_verdict"]) == {"DROP"}
    assert set(table.loc[pile, "ml_veto"]) == {"time_cluster"}
    assert "pile-up" in table.loc[pile[0], "ml_why"]
    assert table.loc["900-S001-01", "ml_verdict"] == "KEEP"
    assert result["health"]["n_drop_by_cluster"] == 6
    models.meta["cluster_veto"] = {"enabled": False}
    off = rank_run(root, cfg, models=models)["table"]
    assert set(off["ml_verdict"]) == {"KEEP"}


def test_cluster_pileups_ignores_one_star_and_low_scores():
    t0 = np.array([10.0, 10.01, 10.02, 10.03, 20.0])
    tic = np.array([1, 1, 1, 1, 2])
    hit, others, _ = rank_mod.cluster_pileups(t0, tic, np.ones(5, bool), 2.0, 0.001)
    assert not hit.any() and others[0] == 0
    hit, _, _ = rank_mod.cluster_pileups(t0, np.arange(5), np.zeros(5, bool), 2.0, 0.001)
    assert not hit.any()


def test_catalogue_tag_marks_known_and_keeps_it_off_the_new_list(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)
    (root / "vet_known").mkdir()
    pd.DataFrame({"tic_id": [2], "toi": [123.01], "tfopwg_disposition": ["PC"]}).to_parquet(
        root / "vet_known/toi.parquet"
    )
    pd.DataFrame({"tic_id": [2], "period_d": [1.0], "morphology": [0.5]}).to_parquet(
        root / "vet_known/eb.parquet"
    )
    _with_features(monkeypatch, {"a": [0.9, 0.9], "b": [3.0, 3.0]})
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.9, 0.9]), {}))
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.5, 0.95]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    table = result["table"].set_index("event_id")
    assert table.loc["2-S001-01", "catalogue"] == "TOI-123.01 PC; TESS eclipsing binary"
    assert bool(table.loc["2-S001-01", "known"]) and not bool(table.loc["1-S001-01", "known"])
    assert table.loc["2-S001-01", "ml_verdict"] == "KEEP"
    lines = summary_lines(result)
    start = next(i for i, line in enumerate(lines) if line.startswith("Top new dips"))
    assert not any("         2 " in line for line in lines[start + 2 :])
    assert any("KNOWN" in line for line in lines[:start])


def test_qlp_crosscheck_drops_only_when_qlp_clearly_misses_the_dip(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)
    _with_features(monkeypatch, {"a": [0.9, 0.9], "b": [3.0, 3.0]})
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.9, 0.9]), {}))
    answers = {
        1: ("does not see it", 10.0, 50.0, 900.0),
        2: ("unavailable", np.nan, np.nan, np.nan),
    }
    monkeypatch.setattr(rank_mod, "_qlp_one", lambda job: answers[job[1]])
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.97, 0.96]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    off = rank_run(root, cfg, models=models)["table"]
    assert set(off["ml_verdict"]) == {"KEEP"} and set(off["qlp_status"]) == {""}
    models.meta["qlp_crosscheck"] = {"enabled": True}
    result = rank_run(root, cfg, models=models)
    table = result["table"].set_index("event_id")
    assert table.loc["1-S001-01", "ml_verdict"] == "DROP"
    assert table.loc["1-S001-01", "ml_veto"] == "qlp_crosscheck"
    assert "MIT" in table.loc["1-S001-01", "ml_why"]
    assert table.loc["2-S001-01", "ml_verdict"] == "KEEP"
    assert result["health"]["n_drop_by_qlp"] == 1


def test_qlp_verdict_rules():
    from solo.ml.crosscheck import QLP_DEFAULTS, qlp_verdict

    assert qlp_verdict(0.001, (0.0001, 0.0001, 5), QLP_DEFAULTS) == "does not see it"
    assert qlp_verdict(0.001, (0.0009, 0.0001, 5), QLP_DEFAULTS) == "confirms"
    assert qlp_verdict(0.001, (0.0004, 0.0001, 5), QLP_DEFAULTS) == "partly sees it"
    assert qlp_verdict(0.001, (0.0, 0.0005, 5), QLP_DEFAULTS) == "too noisy"
    assert qlp_verdict(0.001, (0.0, 0.0001, 2), QLP_DEFAULTS) == "unavailable"
    assert qlp_verdict(float("nan"), (0.0, 0.0001, 5), QLP_DEFAULTS) == "unavailable"


def test_independent_depth_finds_a_box_dip(tmp_path):
    from astropy.io import fits
    from solo.ml.crosscheck import independent_depth

    rng = np.random.default_rng(1)
    t = np.arange(0.0, 20.0, 1 / 48)
    y = 1000.0 * (1 + rng.normal(0, 1e-4, t.size))
    y[np.abs(t - 10.0) < 0.1] *= 1 - 0.002
    cols = [
        fits.Column(name="TIME", format="D", array=t),
        fits.Column(name="SAP_FLUX", format="D", array=y),
        fits.Column(name="QUALITY", format="J", array=np.zeros(t.size, np.int32)),
    ]
    path = tmp_path / "lc.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)
    depth, sigma, n_in = independent_depth(path, 10.0, 4.8)
    assert abs(depth - 0.002) < 3e-4 and sigma < 1e-4 and n_in >= 3


def test_lc_features_see_background_and_pointing():
    from solo.ml.lcfeatures import LC_FEATURES, dip_lc_features

    t = np.arange(0.0, 6.0, 1 / 720)
    inn = np.abs(t - 3.0) < 0.05
    sap = np.full(t.size, 1000.0)
    sap[inn] = 990.0
    bkg = np.full(t.size, 50.0)
    bkg[inn] = 60.0
    pc1 = np.random.default_rng(2).normal(0, 0.001, t.size)
    pc1[inn] += 0.02
    q = np.zeros(t.size, np.int64)
    q[np.abs(t - 3.0) < 0.06] |= 4096
    lc = {
        "t": t,
        "sap": sap,
        "pdc": sap.copy(),
        "bkg": bkg,
        "pc1": pc1,
        "pc2": np.zeros(t.size),
        "q": q,
        "crowd": 1.0,
    }
    f = dip_lc_features(lc, 3.0, 2.4)
    assert set(f) == set(LC_FEATURES)
    assert all(
        math.isnan(v) for k, v in f.items() if k not in ("lc__stray_frac", "lc__flagged_frac")
    )
    assert f["lc__stray_frac"] == 1.0
    q[:] = 0
    f = dip_lc_features(lc, 3.0, 2.4)
    assert math.isclose(f["lc__sap_pdc_ratio"], 1.0)
    assert abs(f["lc__raw_over_sap"]) < 1e-9
    assert math.isclose(f["lc__bkg_rise_frac"], 0.01)
    assert f["lc__pointing_mpx"] > 15 and f["lc__pointing_z"] > 10


def test_measure_dip_finds_the_real_length_of_a_long_dip():
    from solo.ml.diplength import measure_dip, trapezoid

    rng = np.random.default_rng(4)
    t = np.arange(0.0, 16.0, 2 / 1440)
    for hours in (1.5, 4.0, 9.0):
        y = (
            1000.0
            * (1 + rng.normal(0, 8e-4, t.size))
            * (1 - 0.005 * trapezoid(t, 8.0, hours / 24, 0.25))
        )
        lc = {"t": t, "pdc": y, "q": np.zeros(t.size, np.int64)}
        m = measure_dip(lc, 8.0, 0.5)
        assert hours / 1.5 < m["measured_duration_h"] < hours * 1.5
        assert 2500 < m["measured_depth_ppm"] < 8000


def test_measure_dip_survives_bad_input():
    from solo.ml.diplength import measure_dip

    t = np.arange(0.0, 2.0, 2 / 1440)
    lc = {"t": t, "pdc": np.full(t.size, np.nan), "q": np.zeros(t.size, np.int64)}
    assert math.isnan(measure_dip(lc, 1.0, 2.0)["measured_duration_h"])


def test_qlp_check_uses_the_measured_length_when_solo_is_far_off(tmp_path, monkeypatch):
    root = _run_folder(tmp_path)
    _with_features(monkeypatch, {"a": [0.9, 0.9], "b": [3.0, 3.0]})
    monkeypatch.setattr(rank_mod, "_shape_scores", lambda *a, **k: (np.array([0.9, 0.9]), {}))
    monkeypatch.setattr(
        rank_mod,
        "_measured_lengths",
        lambda frame, pick, files, workers, say: (
            np.array([12.0, 4.4]),
            np.array([900.0, 800.0]),
            0,
        ),
    )
    seen = {}

    def qlp_one(job):
        seen[job[1]] = job[4]
        return ("unavailable", np.nan, np.nan, np.nan)

    monkeypatch.setattr(rank_mod, "_qlp_one", qlp_one)
    cfg = SimpleNamespace(data=SimpleNamespace(root=tmp_path))
    models = _models(tmp_path)
    models.meta["qlp_crosscheck"] = {"enabled": True}
    models.m1 = SimpleNamespace(
        feature_names=("a", "b"),
        predict=lambda x: np.array([0.97, 0.96]),
        contributions=lambda x: np.zeros((x.shape[0], 3)),
    )
    result = rank_run(root, cfg, models=models)
    assert seen == {1: 12.0, 2: 4.0}
    assert result["table"]["length_off"].tolist() == [True, False]
    assert result["health"]["n_length_off"] == 1
    assert any("real h" in line for line in summary_lines(result))
