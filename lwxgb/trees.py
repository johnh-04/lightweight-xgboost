"""Read an XGBoost JSON model into flat arrays and evaluate it the way XGBoost does.

Only ``binary:logistic`` gbtree models with numerical splits are supported, which is
what an on-board model needs. Evaluation uses float32 inputs and thresholds,
``x < threshold`` goes left, and a missing value (NaN) follows ``default_left``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Forest:
    feature_names: list[str]
    base_margin: float                 # logit(base_score)
    roots: list[int]                   # index of each tree's root in the flat arrays
    feature: np.ndarray                # int16, -1 for a leaf
    threshold: np.ndarray              # float32 split value (leaf: unused)
    left: np.ndarray                   # int32 child indices (absolute)
    right: np.ndarray
    default_left: np.ndarray           # bool
    leaf: np.ndarray                   # float32 leaf value (split: unused)

    @property
    def n_nodes(self) -> int:
        return len(self.feature)

    @property
    def n_trees(self) -> int:
        return len(self.roots)

    def depths(self) -> list[int]:
        out = []
        for r in self.roots:
            stack, deepest = [(r, 0)], 0
            while stack:
                i, d = stack.pop()
                if self.feature[i] < 0:
                    deepest = max(deepest, d)
                else:
                    stack += [(self.left[i], d + 1), (self.right[i], d + 1)]
            out.append(deepest)
        return out

    def margin(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        out = np.full(len(X), np.float32(self.base_margin), dtype=np.float64)
        for n, x in enumerate(X):
            total = 0.0
            for r in self.roots:
                i = r
                while self.feature[i] >= 0:
                    v = x[self.feature[i]]
                    if np.isnan(v):
                        i = self.left[i] if self.default_left[i] else self.right[i]
                    else:
                        i = self.left[i] if v < self.threshold[i] else self.right[i]
                total += float(self.leaf[i])
            out[n] += total
        return out

    def predict_proba(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.margin(X)))


def _parse_base_score(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip("[]"))       # xgboost >= 3 writes e.g. "[5E-1]"


def load(path_or_dict) -> Forest:
    model = path_or_dict
    if not isinstance(model, dict):
        model = json.loads(Path(path_or_dict).read_text())
    learner = model["learner"]
    objective = learner["objective"]["name"]
    if objective != "binary:logistic":
        raise ValueError(f"only binary:logistic is supported, got {objective}")
    booster = learner["gradient_booster"]
    if booster.get("name", "gbtree") != "gbtree":
        raise ValueError("only gbtree boosters are supported")
    base_score = _parse_base_score(learner["learner_model_param"]["base_score"])
    names = learner.get("feature_names") or [
        f"f{i}" for i in range(int(learner["learner_model_param"]["num_feature"]))
    ]

    feature, threshold, left, right, dleft, leaf, roots = [], [], [], [], [], [], []
    for tree in booster["model"]["trees"]:
        if any(tree.get("split_type", [])):
            raise ValueError("categorical splits are not supported")
        offset = len(feature)
        roots.append(offset)
        lc, rc = tree["left_children"], tree["right_children"]
        for k in range(len(lc)):
            is_leaf = lc[k] == -1
            feature.append(-1 if is_leaf else int(tree["split_indices"][k]))
            value = float(tree["split_conditions"][k])   # leaf value on leaves
            threshold.append(0.0 if is_leaf else value)
            leaf.append(value if is_leaf else 0.0)
            left.append(-1 if is_leaf else offset + lc[k])
            right.append(-1 if is_leaf else offset + rc[k])
            dleft.append(bool(tree["default_left"][k]))

    return Forest(
        feature_names=list(names),
        base_margin=math.log(base_score / (1.0 - base_score)),
        roots=roots,
        feature=np.array(feature, dtype=np.int16),
        threshold=np.array(threshold, dtype=np.float32),
        left=np.array(left, dtype=np.int32),
        right=np.array(right, dtype=np.int32),
        default_left=np.array(dleft, dtype=bool),
        leaf=np.array(leaf, dtype=np.float32),
    )
