# Lightweight XGBoost

**A small gradient-boosted tree classifier for gamma-ray burst candidates, exported to dependency-free C for constrained on-board hardware.**

![status](https://img.shields.io/badge/status-in%20progress-B9964B)
![python](https://img.shields.io/badge/python-3.10%2B-0E1C36)
![C99](https://img.shields.io/badge/C-C99%2C%20no%20heap-0E1C36)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

Part of **[CentauriNET](https://www.centaurinet.it)**, listed there as *"Lightweight XGBoost classifier: an XGBoost
classifier optimised to run on constrained on-board hardware"*. The goal is simple to state: take the decision
that a ground pipeline makes on a candidate transient, *is this a GRB?*, and make it small and predictable
enough to run on the spacecraft, so that only what matters needs to be sent down.

> **Status:** the training pipeline, the C export and its tests are in place. **No result on real data yet:**
> everything here runs on a synthetic table. Training on DeepGRB events and timing on the board are the next steps.

## How it fits with the other projects

| Project | Role |
|---|---|
| [DeepGRB](https://github.com/johnh-04/DeepGRB) (thesis) | Finds candidate transients in Fermi-GBM data and builds the events table with physical features. Scientific evaluation happens there. |
| **lightweight-xgboost** (this repo) | Learns the GRB / not-GRB decision from those features and turns it into a few kB of C. |
| [desk-cubesat](https://github.com/johnh-04/desk-cubesat) | The ARM + MCU board the C model will run on, and its telemetry chain. |

The feature names are exactly those computed by DeepGRB's event classifier (`sigma_r0..r2`, `HR10`, `HR21`,
`diff_sun`, `num_det`, …; full list in [`lwxgb/features.py`](lwxgb/features.py)), so a DeepGRB events table can be
used without conversion. The baseline to beat is DeepGRB's heuristic classification (Crupi et al., 2023).

## Pipeline

```
events table ──▶ lwxgb.train ──▶ model.json ──▶ lwxgb.export_c ──▶ lwxgb_model.h ──▶ MCU
                 (grouped CV,                    (flat arrays,
                  early stopping,                 no heap,
                  threshold)                      NaN-aware)
```

**Training** ([`lwxgb/train.py`](lwxgb/train.py))
- Refuses label-derived columns: anything from the catalog match (`catalog_dt`, `catalog_triggers`), classifier
  outputs (`rule_*`, `predicted_class`) and ground-only quantities such as T90.
- Cross-validation **grouped by day**: events of the same day (a solar flare, an active SAA pass) are not
  independent, and a random split overstates performance. Both scores are reported side by side.
- Number of trees by early stopping, decision threshold from out-of-fold predictions; the test period is
  touched once, at the end. Default: train on 2019, test on 2024, to measure drift across the solar cycle.
- Trees kept shallow (max depth 3) because the model has to fit and run on a microcontroller.

**Export** ([`lwxgb/export_c.py`](lwxgb/export_c.py))
- One header with `static const` arrays: no dynamic memory, no recursion, only `<stdint.h>`.
- Same rules as XGBoost: float32 thresholds, `x < threshold` goes left, a missing value (NaN) follows the
  learned default direction. Missing localisation does not need to be filled with zeros.
- The decision needs no `exp()`: compare the margin with the logit of the threshold.

**Budget** ([`lwxgb/budget.py`](lwxgb/budget.py)): 10 bytes of flash per node, and the worst-case number of
comparisons per prediction (sum of the tree depths), printed in the header and in `metrics.json`.

## Quick start

```bash
pip install -r requirements.txt
python data/make_synthetic.py data/events_synthetic.csv
python -m lwxgb.train data/events_synthetic.csv --train-period 2019 --test-period 2024 --out models
python -m lwxgb.export_c models/model.json lwxgb_model.h
pytest -q
```

On the board:

```c
#include "lwxgb_model.h"

float x[LWXGB_N_FEATURES] = { /* features in the order listed in the header, NAN if missing */ };
if (lwxgb_is_positive(x, MARGIN_THRESHOLD)) {   /* MARGIN_THRESHOLD from metrics.json */
    /* keep the event for downlink */
}
```

## Tests

- the C header compiled with `-Wall -Wextra -Werror` gives the same scores as the Python reference evaluator,
  thresholds and missing values included, on a hand-built model;
- end to end with the real XGBoost (runs in CI): train on the synthetic table, export, and check that the C
  output, the Python evaluator and `Booster.predict` agree;
- the leakage guard rejects catalog and classifier columns.

## Roadmap

| Step | Content | Status |
|---|---|---|
| 1 | Training with grouped CV, threshold, leakage guard | ✅ done (synthetic data) |
| 2 | C export, budget, equivalence tests | ✅ done |
| 3 | Train on DeepGRB events (2019), compare with the heuristic baseline | ⚪ to do |
| 4 | Test on 2024 (solar maximum): drift, recalibration | ⚪ to do |
| 5 | Run on the desk-cubesat MCU: flash, RAM, time per prediction | ⚪ to do |

## Repository layout

```
lwxgb/        features and leakage guard, training, JSON tree reader, C export, budget
data/         synthetic data generator (real tables are not versioned)
tests/        pytest + C harness
```

## License

MIT, see [LICENSE](LICENSE).
