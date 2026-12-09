"""End to end with the real library: train, export, and check C == Python == XGBoost."""
import sys
from pathlib import Path

import numpy as np
import pytest

xgb = pytest.importorskip("xgboost")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

from make_synthetic import make  # noqa: E402

from lwxgb.export_c import to_header  # noqa: E402
from lwxgb.features import FEATURES  # noqa: E402
from lwxgb.train import run  # noqa: E402
from lwxgb.trees import load  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    csv = out / "events.csv"
    make(seed=0).to_csv(csv, index=False)
    metrics = run(str(csv), "2019", "2024", str(out))
    return out, csv, metrics


def test_training_reports_everything(trained):
    _, _, m = trained
    assert 1 <= m["rounds"] <= 300
    assert 0 < m["threshold"] < 1
    for key in ("cv_grouped_by_day", "cv_random_split", "test", "budget"):
        assert key in m
    assert m["budget"]["max_depth"] <= 3


def test_python_and_c_match_xgboost(trained, run_c):
    out, csv, _ = trained
    import pandas as pd

    X = pd.read_csv(csv)[FEATURES].to_numpy(dtype=np.float32)
    booster = xgb.Booster(model_file=str(out / "model.json"))
    ref = booster.predict(xgb.DMatrix(X, feature_names=FEATURES, missing=np.nan), output_margin=True)
    forest = load(out / "model.json")
    np.testing.assert_allclose(forest.margin(X), ref, atol=1e-4)
    np.testing.assert_allclose(run_c(to_header(forest), X), ref, atol=1e-4)
