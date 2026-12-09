"""Synthetic events table with the columns of DeepGRB's events, for development only.

It is NOT Fermi data. It reproduces the structure that makes the real problem hard:

* events of the same day are correlated (solar-flare days produce many near-identical
  events), so a random split leaks; validation must be grouped by day;
* the 2024 period (solar maximum) has a higher background and more flares than 2019,
  so a model trained on 2019 sees drift;
* localisation fails for some events, so the geometric features can be missing (NaN);
* ``catalog_dt`` (time offset of the catalog match) exists only for catalogued GRBs:
  it is a disguised copy of the label, and lwxgb.train refuses it.

    python data/make_synthetic.py data/events_synthetic.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

PERIODS = {"2019": ("2019-03-01", "2019-06-30", 0.05), "2024": ("2024-05-01", "2024-06-30", 0.30)}
CLASSES = ["GRB", "SF", "PART", "TGF"]


def _event(rng, cls, bkg_boost):
    s = 1.0 / (1.0 + bkg_boost)            # higher background -> lower significance
    if cls == "GRB":
        r1 = rng.gamma(4.0, 2.5) * s + 4
        r0, r2 = r1 / rng.uniform(0.6, 2.5), r1 * rng.uniform(0.0, 0.35)
        dur, ndet = rng.lognormal(3.0, 1.0), rng.integers(2, 7)
        diff_sun, earth_vis, saa, lat = rng.uniform(0, 270), 1.0, rng.uniform(5, 60), rng.uniform(-26, 26)
    elif cls == "SF":
        r0 = rng.gamma(5.0, 2.0) * s + 4
        r1, r2 = r0 * rng.uniform(0.05, 0.55), 0.0
        dur, ndet = rng.lognormal(4.5, 0.8), rng.integers(3, 9)
        diff_sun, earth_vis, saa, lat = rng.uniform(0, 70), 1.0, rng.uniform(5, 60), rng.uniform(-26, 26)
    elif cls == "PART":
        r0 = rng.gamma(3.0, 2.0) * s + 3.5
        r1, r2 = r0 * rng.uniform(0.3, 1.5), r0 * rng.uniform(0.0, 0.6)
        dur, ndet = rng.lognormal(4.0, 0.9), rng.integers(6, 13)
        diff_sun, earth_vis, saa, lat = rng.uniform(0, 270), rng.choice([0.0, 1.0]), rng.uniform(0, 12), rng.choice([-1, 1]) * rng.uniform(18, 26)
    else:  # TGF
        r1 = rng.gamma(3.0, 2.0) * s + 4
        r0, r2 = r1 * rng.uniform(0.3, 1.0), r1 * rng.uniform(0.3, 1.2)
        dur, ndet = 4.096, rng.integers(1, 5)
        diff_sun, earth_vis, saa, lat = rng.uniform(0, 270), 0.0, rng.uniform(5, 60), rng.uniform(-26, 26)
    safe0, safe1 = max(r0, 1e-4), max(r1, 1e-4)
    row = dict(
        sigma_r0=r0, sigma_r1=r1, sigma_r2=r2, duration=max(dur, 4.096),
        num_det=int(ndet), num_det_rng=int(ndet + rng.integers(0, ndet + 1)),
        HR10=min(r1 / safe0, 10.0), HR21=min(r2 / safe1, 10.0),
        diff_sun=diff_sun, diff_earth=rng.uniform(80, 250) if earth_vis else rng.uniform(0, 80),
        earth_vis=earth_vis, b_galactic=rng.uniform(-90, 90),
        dist_saa_lon=saa, dist_saa_lat=saa * rng.uniform(0.2, 0.6), lat_fermi=lat,
    )
    if rng.random() < 0.15:                 # localisation failed
        row.update(diff_sun=np.nan, diff_earth=np.nan, b_galactic=np.nan)
    return row


def make(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for period, (start, end, flare_p) in PERIODS.items():
        bkg = 0.0 if period == "2019" else 0.35
        for day in pd.date_range(start, end, freq="D"):
            n = rng.poisson(1.2)
            kinds = list(rng.choice(CLASSES, size=n, p=[0.55, 0.15, 0.2, 0.1]))
            if rng.random() < flare_p:          # flare day: a burst of similar SF events
                kinds += ["SF"] * int(rng.integers(3, 9))
            template = None
            for k in kinds:
                ev = _event(rng, k, bkg)
                if k == "SF" and template is not None and rng.random() < 0.7:
                    ev = {c: (v * rng.uniform(0.97, 1.03) if isinstance(v, float) and not np.isnan(v) else v)
                          for c, v in template.items()}
                if k == "SF":
                    template = template or ev
                ev.update(date=day.date().isoformat(), period=period, true_class=k, is_grb=int(k == "GRB"))
                ev["catalog_dt"] = rng.uniform(-2, 2) if k == "GRB" else np.nan
                rows.append(ev)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write a synthetic DeepGRB-like events table")
    ap.add_argument("out", nargs="?", default="data/events_synthetic.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = make(args.seed)
    df.to_csv(args.out, index=False)
    print(f"{args.out}: {len(df)} events, {df.is_grb.sum()} GRB, "
          f"{df.date.nunique()} days, periods {sorted(df.period.unique())}")
