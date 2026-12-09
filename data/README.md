# Data

`make_synthetic.py` writes a **synthetic** events table with the columns of DeepGRB's events, for development
and tests. It is not Fermi data and no result obtained on it says anything about real performance.

Real tables come from a DeepGRB run (`<run>/results/events_classified.csv`) after adding three columns:
`date` (UTC day of the event), `period` (e.g. `2019`) and `is_grb` (1 if the event matches a GRB in the
Fermi-GBM trigger catalog). The catalog columns are the source of the label and are never used as features.

CSV files are not versioned.
