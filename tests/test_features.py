import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lwxgb.features import FEATURES, check_features, leaky_columns  # noqa: E402


def test_feature_set_is_clean():
    check_features(FEATURES)


def test_label_derived_columns_are_refused():
    assert leaky_columns(["sigma_r0", "catalog_dt", "catalog_triggers", "rule_GRB", "predicted_class", "T90"]) == [
        "catalog_dt", "catalog_triggers", "rule_GRB", "predicted_class", "T90"]
    with pytest.raises(ValueError, match="catalog_dt"):
        check_features(FEATURES + ["catalog_dt"])
