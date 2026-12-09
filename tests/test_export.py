"""The C header must give the same scores as the Python reference evaluator."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lwxgb.budget import budget  # noqa: E402
from lwxgb.export_c import to_header  # noqa: E402
from lwxgb.trees import load  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_model.json"


def test_reference_evaluator_by_hand():
    f = load(FIXTURE)
    base = math.log(0.4 / 0.6)
    # sigma_r1 < 6.5 -> HR10 < 0.449 -> -0.42 ; diff_sun < 63.49 -> -0.25
    assert f.margin([5.0, 0.3, 10.0])[0] == pytest.approx(base - 0.42 - 0.25, abs=1e-6)
    # sigma_r1 >= 6.5 -> 0.31 ; diff_sun >= 63.49 -> 0.08
    assert f.margin([9.0, 0.3, 90.0])[0] == pytest.approx(base + 0.31 + 0.08, abs=1e-6)
    # missing sigma_r1 goes left; missing diff_sun goes right
    assert f.margin([np.nan, 0.5, np.nan])[0] == pytest.approx(base + 0.12 + 0.08, abs=1e-6)


def test_threshold_is_strict():
    f = load(FIXTURE)
    base = math.log(0.4 / 0.6)
    # x == threshold goes right, as in XGBoost
    assert f.margin([6.5, 0.0, 0.0])[0] == pytest.approx(base + 0.31 - 0.25, abs=1e-6)


def test_c_matches_python(run_c):
    f = load(FIXTURE)
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(0, 15, 400), rng.uniform(0, 1, 400), rng.uniform(0, 180, 400)])
    X[rng.random(X.shape) < 0.1] = np.nan
    X[:3] = [[6.5, 0.449, 63.49], [np.nan] * 3, [0.0, 0.0, 0.0]]   # edges: thresholds, all missing
    np.testing.assert_allclose(run_c(to_header(f), X), f.margin(X), atol=1e-5)


def test_budget():
    b = budget(load(FIXTURE))
    assert b == {"trees": 2, "nodes": 8, "max_depth": 2, "flash_bytes": 8 * 10 + 2 * 2 + 4,
                 "max_comparisons": 3}
