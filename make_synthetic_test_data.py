#!/usr/bin/env python3
"""
Builds SYNTHETIC (invented) data in the exact file layout that additional_analyses.py expects,
so that the pipeline can be checked on any computer before real data are used.
No real patient information is used or implied. The numbers mean nothing clinically.

    python make_synthetic_test_data.py --out synth_demo
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TESTS = {"glucose": (8.9, 3.5), "potassium": (4.1, 0.5), "sodium": (138, 4),
         "creatinine": (95, 40), "platelets": (193, 70), "haemoglobin": (111, 20)}
OUTCOME_TEST = {"hypoglycaemia": "glucose", "hypokalaemia": "potassium", "thrombocytopenia": "platelets",
                "anaemia": "haemoglobin", "acute_kidney_injury": "creatinine"}
SIGN = {"hypoglycaemia": -1, "hypokalaemia": -1, "thrombocytopenia": -1, "anaemia": -1, "acute_kidney_injury": +1}
STRENGTH = {"hypoglycaemia": 0.6, "hypokalaemia": 0.7, "thrombocytopenia": 1.6, "anaemia": 1.4, "acute_kidney_injury": 0.8}
BASE_LOGIT = {"hypoglycaemia": -2.3, "hypokalaemia": -1.5, "thrombocytopenia": -2.7,
              "anaemia": -2.0, "acute_kidney_injury": -1.4}


def make_db(n, rng, shift=0.0, strength_mult=1.0, hospitals=None):
    df = pd.DataFrame({"patient_id": np.arange(n)})
    df["age"] = rng.normal(67, 12, n).round()
    df["female"] = rng.integers(0, 2, n)
    z_last = {}
    for t, (mu, sd) in TESTS.items():
        level = rng.normal(0, 1, n)
        first = mu + sd * (0.8 * level + 0.6 * rng.normal(size=n)) + shift * sd
        last = mu + sd * (0.8 * level + 0.6 * rng.normal(size=n)) + shift * sd
        df[f"{t}_first"], df[f"{t}_last"] = first, last
        df[f"{t}_min"] = np.minimum(np.minimum(first, last), mu + sd * (0.8 * level - 0.5 * np.abs(rng.normal(size=n))))
        df[f"{t}_max"] = np.maximum(np.maximum(first, last), mu + sd * (0.8 * level + 0.5 * np.abs(rng.normal(size=n))))
        df[f"{t}_mean"] = (first + last) / 2
        df[f"{t}_n_base"] = rng.poisson(3 if t == "glucose" else 1.5, n) + 1
        df[f"{t}_n_after"] = rng.poisson(6 if t == "glucose" else 2.5, n)
        z_last[t] = (last - mu) / sd
    if hospitals is not None:
        h = rng.integers(0, hospitals, n)
        df["hospital_id"] = h
        h_eff = rng.normal(0, 0.25, hospitals)[h]
    else:
        h_eff = 0.0
    for o, t in OUTCOME_TEST.items():
        lp = BASE_LOGIT[o] + SIGN[o] * STRENGTH[o] * strength_mult * z_last[t] + h_eff
        df[f"{o}_at_risk"] = (rng.random(n) < 0.9).astype(int)
        df[f"{o}_event"] = np.where(df[f"{o}_at_risk"] == 1, (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int), np.nan)
    return df


def add_model_predictions(dev, dbs):
    feats = ["age", "female"] + [f"{t}_{s}" for t in TESTS for s in ["first", "last", "min", "max", "mean"]]
    for o in OUTCOME_TEST:
        d = dev[(dev[f"{o}_at_risk"] == 1)]
        y = d[f"{o}_event"].astype(int).values
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, random_state=1)
        gb.fit(d[feats], y)
        med = d[feats].median()
        sc = StandardScaler().fit(d[feats].fillna(med))
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(d[feats].fillna(med)), y)
        for df in dbs:
            df[f"{o}_p_xgb"] = gb.predict_proba(df[feats])[:, 1]
            df[f"{o}_p_lr"] = lr.predict_proba(sc.transform(df[feats].fillna(med)))[:, 1]


def youden(y, p):
    best, bc = -1, 0.5
    for c in np.quantile(p, np.linspace(0.05, 0.95, 91)):
        sens = ((p >= c) & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = ((p < c) & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best:
            best, bc = sens + spec - 1, c
    return float(bc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth_demo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(7)
    mimic = make_db(6000, rng)
    mimic["split"] = np.where(rng.random(len(mimic)) < 0.8, "dev", "test")
    nwicu = make_db(1500, rng, shift=0.3, strength_mult=0.6)       # weaker true signal -> slope below 1
    eicu = make_db(8000, rng, shift=0.1, hospitals=60)
    add_model_predictions(mimic[mimic["split"] == "dev"], [mimic, nwicu, eicu])
    dev = mimic[mimic["split"] == "dev"]
    cut = {}
    for o in OUTCOME_TEST:
        d = dev[dev[f"{o}_at_risk"] == 1]
        cut[o] = {"xgboost": youden(d[f"{o}_event"].astype(int).values, d[f"{o}_p_xgb"].values)}
    mimic.to_csv(f"{args.out}/mimic.csv", index=False)
    nwicu.to_csv(f"{args.out}/nwicu.csv", index=False)
    eicu.to_csv(f"{args.out}/eicu.csv", index=False)
    json.dump(cut, open(f"{args.out}/cutoffs.json", "w"), indent=2)
    print("Synthetic files written to", args.out)
