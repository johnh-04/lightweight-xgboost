"""Train a small on-board XGBoost classifier on a DeepGRB-style events table.

    python -m lwxgb.train data/events_synthetic.csv --train-period 2019 --test-period 2024

What it does, in order:
1. refuses label-derived columns (catalog_*, rule_*, ...) as features;
2. picks the number of trees with early stopping in cross-validation grouped by day,
   because events of the same day are not independent;
3. picks the decision threshold on out-of-fold predictions, never on the test period;
4. refits on the whole training period and evaluates once on the test period;
5. saves model.json (XGBoost format, input of lwxgb.export_c) and metrics.json.

The trees are kept small on purpose (max_depth 3): the model must fit in a few
kilobytes of flash and answer in a bounded number of comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, KFold

from .budget import budget
from .features import FEATURES, LABEL, check_features
from .trees import load

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 3,
    "eta": 0.1,
    "min_child_weight": 1.0,
    "lambda": 1.0,
    "tree_method": "hist",
    "seed": 0,
}
MAX_ROUNDS = 300
EARLY_STOP = 20


def _xgb():
    try:
        import xgboost
    except ImportError as e:  # pragma: no cover
        raise SystemExit("xgboost is required for training: pip install xgboost") from e
    return xgboost


def _folds(df: pd.DataFrame, n_splits: int, grouped: bool, seed: int = 0):
    if grouped:
        return list(GroupKFold(n_splits=n_splits).split(df, groups=df["date"]))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df))


def _matrix(xgb, df):
    return xgb.DMatrix(df[FEATURES].astype(np.float32), label=df[LABEL], feature_names=FEATURES,
                       missing=np.nan)


def best_threshold(y, p) -> float:
    grid = np.unique(np.round(p, 4))
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def cross_validate(df: pd.DataFrame, params: dict, grouped: bool = True, n_splits: int = 5):
    """Return (best number of rounds, out-of-fold probabilities)."""
    xgb = _xgb()
    folds = _folds(df, n_splits, grouped)
    cv = xgb.cv(params, _matrix(xgb, df), num_boost_round=MAX_ROUNDS, folds=folds,
                early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    rounds = len(cv)
    oof = np.zeros(len(df))
    for tr, va in folds:
        booster = xgb.train(params, _matrix(xgb, df.iloc[tr]), num_boost_round=rounds)
        oof[va] = booster.predict(_matrix(xgb, df.iloc[va]))
    return rounds, oof


def scores(y, p, threshold) -> dict:
    yhat = p >= threshold
    return {
        "n": int(len(y)), "positives": int(np.sum(y)),
        "precision": round(float(precision_score(y, yhat, zero_division=0)), 3),
        "recall": round(float(recall_score(y, yhat, zero_division=0)), 3),
        "f1": round(float(f1_score(y, yhat, zero_division=0)), 3),
    }


def run(data: str, train_period: str, test_period: str | None, out: str, compare_random: bool = True) -> dict:
    xgb = _xgb()
    check_features(FEATURES)
    df = pd.read_csv(data, dtype={"period": str})
    train = df[df["period"] == train_period].reset_index(drop=True)
    if train.empty:
        raise SystemExit(f"no events in training period {train_period}")

    params = dict(PARAMS)
    pos = train[LABEL].sum()
    params["scale_pos_weight"] = float((len(train) - pos) / max(pos, 1))

    rounds, oof = cross_validate(train, params, grouped=True)
    threshold = best_threshold(train[LABEL].to_numpy(), oof)
    metrics = {
        "train_period": train_period, "rounds": rounds, "threshold": threshold,
        "margin_threshold": math.log(threshold / (1 - threshold)) if 0 < threshold < 1 else None,
        "cv_grouped_by_day": scores(train[LABEL], oof, threshold),
    }
    if compare_random:
        _, oof_r = cross_validate(train, params, grouped=False)
        metrics["cv_random_split"] = scores(train[LABEL], oof_r, best_threshold(train[LABEL], oof_r))

    booster = xgb.train(params, _matrix(xgb, train), num_boost_round=rounds)
    Path(out).mkdir(parents=True, exist_ok=True)
    model_path = Path(out) / "model.json"
    booster.save_model(model_path)
    metrics["budget"] = budget(load(model_path))

    if test_period:
        test = df[df["period"] == test_period].reset_index(drop=True)
        p = booster.predict(_matrix(xgb, test))
        metrics["test"] = {"period": test_period, **scores(test[LABEL], p, threshold)}

    (Path(out) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", help="events table (CSV) with the FEATURES columns, 'date', 'period' and 'is_grb'")
    ap.add_argument("--train-period", default="2019")
    ap.add_argument("--test-period", default="2024")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    print(json.dumps(run(args.data, args.train_period, args.test_period, args.out), indent=2))


if __name__ == "__main__":
    main()
