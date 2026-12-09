"""Feature set and leakage guard.

The names are those computed by DeepGRB's ``EventClassifier.prepare_features``
(models/event_classifier.py), so an events table produced by DeepGRB can be used
as it is. Only quantities that an instrument could compute on board are kept:
significances, hardness ratios, detector counts, duration and geometry.
"""
from __future__ import annotations

import re

FEATURES = [
    "sigma_r0",      # significance, 28-50 keV
    "sigma_r1",      # significance, 50-300 keV
    "sigma_r2",      # significance, 300-500 keV
    "duration",      # s
    "num_det",       # NaI detectors that triggered
    "num_det_rng",   # detector x energy-range pairs that triggered
    "HR10",          # sigma_r1 / sigma_r0, capped at 10
    "HR21",          # sigma_r2 / sigma_r1, capped at 10
    "diff_sun",      # deg, source - Sun
    "diff_earth",    # deg, source - Earth centre
    "earth_vis",     # 1 if the source is not occulted by the Earth
    "b_galactic",    # deg
    "dist_saa_lon",  # deg, distance from the SAA boundary
    "dist_saa_lat",  # deg
    "lat_fermi",     # deg, spacecraft latitude
]

LABEL = "is_grb"

# Columns that are derived from the catalog match, i.e. from the label itself,
# or from a classifier's output. Training on any of them is leakage.
_FORBIDDEN = [
    r"^catalog",          # catalog_triggers, catalog_dt, ...
    r"^rule_",            # outputs of the heuristic classifier
    r"^predicted_class$",
    r"^(t90|T90)$",       # measured by the ground catalog after the fact
    rf"^{LABEL}$",
]


def leaky_columns(columns) -> list[str]:
    """Return the columns that must never be used as features."""
    return [c for c in columns if any(re.search(p, c) for p in _FORBIDDEN)]


def check_features(features) -> None:
    bad = leaky_columns(features)
    if bad:
        raise ValueError(f"refusing to train on label-derived columns: {bad}")
