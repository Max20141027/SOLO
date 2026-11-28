from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["GbmModel", "load_gbm"]

DEFAULT_LEFT = 2
MISSING_ZERO = 1
MISSING_NAN = 2
ZERO_EPS = 1.0000000180025095e-35


@dataclass(frozen=True)
class _Tree:
    feature: np.ndarray
    threshold: np.ndarray
    default_left: np.ndarray
    missing: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf_value: np.ndarray
    internal_value: np.ndarray


@dataclass(frozen=True)
class GbmModel:
    feature_names: tuple[str, ...]
    trees: tuple[_Tree, ...]
    sigmoid: float

    def _walk(self, x: np.ndarray, contrib: np.ndarray | None) -> np.ndarray:
        n = x.shape[0]
        raw = np.zeros(n, dtype=np.float64)
        rows = np.arange(n)
        for tree in self.trees:
            if tree.feature.size == 0:
                raw += tree.leaf_value[0]
                continue
            node = np.zeros(n, dtype=np.int64)
            value = np.full(n, tree.internal_value[0])
            if contrib is not None:
                contrib[:, -1] += tree.internal_value[0]
            active = np.ones(n, dtype=bool)
            while active.any():
                idx = rows[active]
                nd = node[idx]
                feat = tree.feature[nd]
                fval = x[idx, feat]
                miss = tree.missing[nd]
                nan = np.isnan(fval)
                fval = np.where(nan & (miss != MISSING_NAN), 0.0, fval)
                use_default = ((miss == MISSING_ZERO) & (np.abs(fval) <= ZERO_EPS)) | (
                    (miss == MISSING_NAN) & np.isnan(fval)
                )
                go_left = np.where(use_default, tree.default_left[nd], fval <= tree.threshold[nd])
                child = np.where(go_left, tree.left[nd], tree.right[nd])
                leaf = child < 0
                new_value = np.where(
                    leaf,
                    tree.leaf_value[np.where(leaf, ~child, 0)],
                    tree.internal_value[np.where(leaf, 0, child)],
                )
                if contrib is not None:
                    np.add.at(contrib, (idx, feat), new_value - value[idx])
                value[idx] = new_value
                node[idx] = np.where(leaf, 0, child)
                done = idx[leaf]
                raw[done] += value[done]
                active[done] = False
        return raw

    def raw_score(self, x: np.ndarray) -> np.ndarray:
        return self._walk(np.asarray(x, dtype=np.float64), None)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.sigmoid * self.raw_score(x)))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        contrib = np.zeros((x.shape[0], len(self.feature_names) + 1), dtype=np.float64)
        self._walk(x, contrib)
        return contrib


def _floats(text: str) -> np.ndarray:
    return (
        np.array([float(v) for v in text.split()], dtype=np.float64)
        if text.strip()
        else np.zeros(0)
    )


def _ints(text: str) -> np.ndarray:
    return (
        np.array([int(v) for v in text.split()], dtype=np.int64)
        if text.strip()
        else np.zeros(0, np.int64)
    )


def load_gbm(path: Path) -> GbmModel:
    lines = Path(path).read_text().splitlines()
    head: dict[str, str] = {}
    blocks: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in lines:
        if line.startswith("end of trees"):
            break
        if line.startswith("Tree="):
            current = {}
            blocks.append(current)
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        (current if current is not None else head)[key] = value
    names = tuple(head["feature_names"].split())
    objective = head.get("objective", "")
    if not objective.startswith("binary"):
        raise ValueError(f"unsupported objective {objective!r}")
    sigmoid = 1.0
    for part in objective.split():
        if part.startswith("sigmoid:"):
            sigmoid = float(part.split(":", 1)[1])
    trees = []
    for block in blocks:
        if int(block.get("num_cat", "0")) != 0:
            raise ValueError("categorical splits are not supported")
        if block.get("is_linear", "0") != "0":
            raise ValueError("linear trees are not supported")
        decision = _ints(block.get("decision_type", ""))
        if decision.size and (decision & 1).any():
            raise ValueError("categorical splits are not supported")
        leaf = _floats(block["leaf_value"])
        internal = _floats(block.get("internal_value", ""))
        if internal.size == 0:
            internal = np.array([leaf.mean() if leaf.size else 0.0])
        trees.append(
            _Tree(
                feature=_ints(block.get("split_feature", "")),
                threshold=_floats(block.get("threshold", "")),
                default_left=(decision & DEFAULT_LEFT) != 0,
                missing=(decision >> 2) & 3,
                left=_ints(block.get("left_child", "")),
                right=_ints(block.get("right_child", "")),
                leaf_value=leaf,
                internal_value=internal,
            )
        )
    if not trees or not math.isfinite(sigmoid):
        raise ValueError("no trees in model file")
    return GbmModel(feature_names=names, trees=tuple(trees), sigmoid=sigmoid)
