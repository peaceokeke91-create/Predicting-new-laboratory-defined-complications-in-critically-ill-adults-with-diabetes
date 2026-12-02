#!/usr/bin/env python3
"""
Additional analyses for the ICU diabetes laboratory-complication manuscript.

What this script produces (all as CSV files in --out):
  1. baseline_discrimination.csv   AUROC of two simple baselines and the two frozen models
  2. paired_auc_differences.csv    paired AUROC differences (frozen model minus baseline)
  3. baseline_calibration.csv      calibration slope, O:E and Brier score for every model
  4. matched_alert_burden.csv      sensitivity / PPV when every model flags the same share as XGBoost
  5. eicu_hospital_cluster.csv     eICU-CRD intervals from resampling HOSPITALS, not patients
  6. eicu_per_hospital_auc.csv     spread of AUROC across eICU-CRD hospitals
  7. cv_recalibration.csv          cross-validated recalibration in NWICU and eICU-CRD
  8. covariate_shift.csv           standardised mean differences and a domain-classifier AUROC
  9. measurement_density.csv       (only if the optional count columns exist)
  10. prediction_spread.csv        spread of predicted risks (percentiles on the logit scale) and the share at the clipping limits

Design rules kept from the manuscript
  * Baselines are fitted ONLY in the MIMIC-IV development patients, then frozen.
  * Nothing is tuned or refitted in NWICU or eICU-CRD, except the cross-validated
    recalibration in step 7, which is labelled as post hoc.
  * Patients are at risk only if the matching test was measured in the baseline window,
    so the matching-test summaries used by the baselines are never missing.

Run  python additional_analyses.py --help  for the options.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit as _scipy_expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------------------
# 1. NAMES. Edit this block if the column names differ. Nothing else needs editing.
# --------------------------------------------------------------------------------------
TESTS = ["glucose", "potassium", "sodium", "creatinine", "platelets", "haemoglobin"]
SUMMARIES = ["first", "last", "min", "max", "mean"]          # column pattern: <test>_<summary>
OUTCOME_TEST = {                                              # outcome -> matching test
    "hypoglycaemia": "glucose",
    "hypokalaemia": "potassium",
    "thrombocytopenia": "platelets",
    "anaemia": "haemoglobin",
    "acute_kidney_injury": "creatinine",
}
ID_COL = "patient_id"
HOSPITAL_COL = "hospital_id"        # needed in the eICU-CRD file only
SPLIT_COL = "split"                 # MIMIC-IV file only: values "dev" and "test"
FEATURES = ["age", "female"] + [f"{t}_{s}" for t in TESTS for s in SUMMARIES]   # the 32 predictors
# Names follow the saved tables (predictor_effects_all.csv). Per outcome <o> the files need: <o>_at_risk (0/1), <o>_event (0/1), <o>_p_xgb, <o>_p_lr
# Optional measurement-count columns: <test>_n_base and <test>_n_after


# --------------------------------------------------------------------------------------
# 2. SMALL STATISTICAL HELPERS
# --------------------------------------------------------------------------------------
def auc(y, p):
    """AUROC from ranks (ties get average ranks)."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return _scipy_expit(x)


NONCONVERGED = [0]      # counts calibration fits that did not converge (reported at the end of the run)


def _neg_loglik(X, y, b):
    eta = X @ b
    return float(np.sum(np.logaddexp(0.0, eta) - y * eta))


def fit_cal(lp, y, iters=100):
    """Logistic fit of y on [1, lp]. Returns (intercept, slope). The slope is the calibration slope.
    Newton steps with step-halving, started from (0, 0). A few extreme linear predictors can make a plain Newton
    step overshoot (a first version of this function returned a slope of about 5e12 for one model), so a step is
    accepted only if it lowers the negative log-likelihood. If the fit still does not converge, NaN is returned
    and the event is counted in NONCONVERGED."""
    lp = np.asarray(lp, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(lp), lp])
    b = np.zeros(2)
    f = _neg_loglik(X, y, b)
    for _ in range(iters):
        mu = expit(X @ b)
        w = mu * (1 - mu)
        g = X.T @ (y - mu)
        H = (X * w[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-10:
            fn = _neg_loglik(X, y, b + t * step)
            if fn <= f + 1e-12:
                break
            t /= 2.0
        if t <= 1e-10:
            break
        b = b + t * step
        f = fn
        if np.max(np.abs(t * step)) < 1e-9:
            return b[0], b[1]
    NONCONVERGED[0] += 1
    return np.nan, np.nan


def intercept_only(lp, y):
    """Shift a so that mean(expit(lp + a)) equals the observed rate (slope fixed at 1)."""
    target = y.mean()
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if expit(lp + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def metrics(y, p):
    lp = logit(p)
    _, slope = fit_cal(lp, y)
    return {
        "auroc": auc(y, p),
        "cal_slope": slope,
        "oe": y.sum() / p.sum(),
        "brier": float(np.mean((p - y) ** 2)),
    }


def pct_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def youden_cutoff(y, p):
    order = np.argsort(-p)
    ys = y[order]
    ps = p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    tpr = tp / max(ys.sum(), 1)
    fpr = fp / max((1 - ys).sum(), 1)
    # use only the last row of every tied block of predicted risks
    last = np.r_[ps[1:] != ps[:-1], True]
    j = tpr - fpr
    j[~last] = -np.inf
    return float(ps[np.argmax(j)])


# --------------------------------------------------------------------------------------
# 3. DATA LOADING AND CHECKS
# --------------------------------------------------------------------------------------
def required_columns(has_split, has_hospital):
    cols = [ID_COL] + FEATURES
    for o in OUTCOME_TEST:
        cols += [f"{o}_at_risk", f"{o}_event", f"{o}_p_xgb", f"{o}_p_lr"]
    if has_split:
        cols.append(SPLIT_COL)
    if has_hospital:
        cols.append(HOSPITAL_COL)
    return cols


def load(path, name, has_split=False, has_hospital=False):
    df = pd.read_csv(path)
    missing = [c for c in required_columns(has_split, has_hospital) if c not in df.columns]
    if missing:
        sys.exit(f"[{name}] missing columns: {missing}\nEdit the NAMES block at the top of the script "
                 f"or rename the columns in the input file.")
    if df[ID_COL].duplicated().any():
        sys.exit(f"[{name}] {ID_COL} is not unique. The analysis needs one row per patient.")
    return df


def at_risk_frame(df, outcome, need_preds=True):
    m = (df[f"{outcome}_at_risk"] == 1) & df[f"{outcome}_event"].notna()
    d = df.loc[m].copy()
    if need_preds:
        for c in (f"{outcome}_p_xgb", f"{outcome}_p_lr"):
            if d[c].isna().any():
                sys.exit(f"{c} has missing predictions for at-risk patients. Score every at-risk patient.")
    return d


# --------------------------------------------------------------------------------------
# 4. BASELINES (fitted in MIMIC-IV development patients only, then frozen)
# --------------------------------------------------------------------------------------
def log_scale(a):
    """Laboratory values on the log1p scale, as in lr_matrix() of the main notebook (Cell 11)."""
    return np.log1p(np.clip(np.asarray(a, dtype=float), 0, None))


def check_complete(d, cols, where):
    bad = d[cols].isna().any(axis=1).sum()
    if bad:
        sys.exit(f"[{where}] {bad} at-risk patients have missing values in {cols}. At-risk patients should have the "
                 f"matching test measured, so all five summaries should exist. Check the export before going on.")


def fit_baselines(dev_df, outcome):
    test = OUTCOME_TEST[outcome]
    d = at_risk_frame(dev_df, outcome, need_preds=False)
    y = d[f"{outcome}_event"].values.astype(int)
    specs = {
        "base_last": [f"{test}_last"],
        "base_5sum": [f"{test}_{s}" for s in SUMMARIES],
    }
    frozen = {}
    for name, cols in specs.items():
        check_complete(d, cols, f"MIMIC-IV development, {outcome}")
        Xd = log_scale(d[cols].values)
        sc = StandardScaler().fit(Xd)
        lr = LogisticRegression(C=1e6, max_iter=5000).fit(sc.transform(Xd), y)
        p_dev = lr.predict_proba(sc.transform(Xd))[:, 1]
        frozen[name] = {"scaler": sc, "lr": lr, "cols": cols, "cutoff": youden_cutoff(y, p_dev)}
    return frozen


def predict_baseline(frozen_one, d):
    check_complete(d, frozen_one["cols"], "baseline prediction")
    X = frozen_one["scaler"].transform(log_scale(d[frozen_one["cols"]].values))
    return frozen_one["lr"].predict_proba(X)[:, 1]


def collect_models(d, outcome, frozen):
    """Return {model name: predicted risk array} for an at-risk frame."""
    preds = {
        "xgboost": d[f"{outcome}_p_xgb"].values.astype(float),
        "logistic": d[f"{outcome}_p_lr"].values.astype(float),
    }
    for name, fz in frozen.items():
        preds[name] = predict_baseline(fz, d)
    return preds


# --------------------------------------------------------------------------------------
# 5. BOOTSTRAP ENGINE (patients, or whole hospitals)
# --------------------------------------------------------------------------------------
def make_groups(hosp):
    codes, uniq = pd.factorize(hosp)
    return [np.where(codes == k)[0] for k in range(len(uniq))]


def draw(n, rng, groups=None):
    if groups is None:
        return rng.integers(0, n, n)
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in pick])


def run_bootstrap(y, preds, n_boot, rng, groups=None):
    out = {m: {"auroc": [], "cal_slope": [], "oe": []} for m in preds}
    for _ in range(n_boot):
        idx = draw(len(y), rng, groups)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for m, p in preds.items():
            pb = p[idx]
            out[m]["auroc"].append(auc(yb, pb))
            out[m]["cal_slope"].append(fit_cal(logit(pb), yb)[1])
            out[m]["oe"].append(yb.sum() / pb.sum())
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}


COMPARISONS = [
    ("xgboost", "base_last"), ("xgboost", "base_5sum"),
    ("logistic", "base_last"), ("logistic", "base_5sum"),
    ("xgboost", "logistic"),
]


def summarise(outcome, db, resampling, y, preds, boot, rows_disc, rows_cal, rows_diff):
    for m, p in preds.items():
        pt = metrics(y, p)
        lo, hi = pct_ci(boot[m]["auroc"])
        rows_disc.append(dict(outcome=outcome, database=db, resampling=resampling, model=m,
                              n=len(y), events=int(y.sum()), auroc=pt["auroc"], ci_lo=lo, ci_hi=hi))
        sl, sh = pct_ci(boot[m]["cal_slope"])
        ol, oh = pct_ci(boot[m]["oe"])
        rows_cal.append(dict(outcome=outcome, database=db, resampling=resampling, model=m,
                             cal_slope=pt["cal_slope"], slope_lo=sl, slope_hi=sh,
                             oe=pt["oe"], oe_lo=ol, oe_hi=oh, brier=pt["brier"]))
    for a, b in COMPARISONS:
        d_pt = auc(y, preds[a]) - auc(y, preds[b])
        d_bs = boot[a]["auroc"] - boot[b]["auroc"]
        lo, hi = pct_ci(d_bs)
        rows_diff.append(dict(outcome=outcome, database=db, resampling=resampling,
                              comparison=f"{a} minus {b}", diff=d_pt, ci_lo=lo, ci_hi=hi,
                              interval_excludes_zero=bool(lo > 0 or hi < 0)))


# --------------------------------------------------------------------------------------
# 6. MATCHED ALERT BURDEN
# --------------------------------------------------------------------------------------
def alert_table(outcome, db, y, preds, xgb_cutoff):
    rows = []
    frac = float((preds["xgboost"] >= xgb_cutoff).mean())          # share flagged by XGBoost
    k = max(int(round(frac * len(y))), 1)
    for m, p in preds.items():
        thr = np.sort(p)[::-1][k - 1]                               # flag the same share, top k
        flag = p >= thr
        tp = int((flag & (y == 1)).sum())
        rows.append(dict(outcome=outcome, database=db, model=m,
                         flagged_per_100=100.0 * flag.mean(),
                         sensitivity=tp / max(y.sum(), 1),
                         specificity=int((~flag & (y == 0)).sum()) / max((y == 0).sum(), 1),
                         ppv=tp / max(flag.sum(), 1),
                         patients_flagged_per_event_found=flag.sum() / max(tp, 1)))
    return rows


# --------------------------------------------------------------------------------------
# 7. CROSS-VALIDATED RECALIBRATION (post hoc, external databases only)
# --------------------------------------------------------------------------------------
def cv_recalibrate(y, p, groups_for_folds, n_boot, rng, n_splits=5, seed=0):
    lp = logit(p)
    oof_int = np.zeros_like(lp)
    oof_both = np.zeros_like(lp)
    if groups_for_folds is not None and len(np.unique(groups_for_folds)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits).split(lp, y, groups_for_folds)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(lp)
    for tr, te in splitter:
        a = intercept_only(lp[tr], y[tr])
        oof_int[te] = expit(lp[te] + a)
        b0, b1 = fit_cal(lp[tr], y[tr])
        oof_both[te] = expit(b0 + b1 * lp[te])
    variants = {"as_frozen": p, "intercept_updated_cv": oof_int, "intercept_and_slope_updated_cv": oof_both}
    rows = []
    boots = {k: {"slope": [], "oe": [], "auroc": []} for k in variants}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for k, v in variants.items():
            boots[k]["slope"].append(fit_cal(logit(v[idx]), yb)[1])
            boots[k]["oe"].append(yb.sum() / v[idx].sum())
            boots[k]["auroc"].append(auc(yb, v[idx]))
    for k, v in variants.items():
        pt = metrics(y, v)
        sl, sh = pct_ci(boots[k]["slope"])
        ol, oh = pct_ci(boots[k]["oe"])
        al, ah = pct_ci(boots[k]["auroc"])
        rows.append(dict(version=k, cal_slope=pt["cal_slope"], slope_lo=sl, slope_hi=sh,
                         oe=pt["oe"], oe_lo=ol, oe_hi=oh, brier=pt["brier"],
                         auroc=pt["auroc"], auroc_lo=al, auroc_hi=ah))
    return rows


# --------------------------------------------------------------------------------------
# 8. COVARIATE SHIFT
# --------------------------------------------------------------------------------------
def smd_table(dev, other, name):
    rows = []
    for f in FEATURES:
        a, b = dev[f].astype(float), other[f].astype(float)
        sd = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)
        rows.append(dict(database=name, feature=f, mean_dev=np.nanmean(a), mean_db=np.nanmean(b),
                         smd=(np.nanmean(b) - np.nanmean(a)) / sd if sd > 0 else np.nan,
                         missing_dev=float(a.isna().mean()), missing_db=float(b.isna().mean())))
    return rows


def domain_auc(dev, other, seed):
    X = pd.concat([dev[FEATURES], other[FEATURES]]).astype(float)
    med = X.iloc[: len(dev)].median()
    X = X.fillna(med)
    X = StandardScaler().fit_transform(X)
    y = np.r_[np.zeros(len(dev)), np.ones(len(other))]
    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return auc(y, oof)


def extremes_rows(outcome, db, preds):
    """Spread of each model's predicted risk on the logit scale (percentiles only, no individual values), and the share of
    predictions at the clipping limits used for the logit (below 1e-6 or above 1 - 1e-6). Explains an unusual calibration slope."""
    rows = []
    for m, p in preds.items():
        p = np.asarray(p, dtype=float)
        lp = logit(p)
        q = np.percentile(lp, [0.1, 1, 25, 50, 75, 99, 99.9])
        rows.append(dict(outcome=outcome, database=db, model=m, n=len(p),
                         logit_p0_1=q[0], logit_p1=q[1], logit_p25=q[2], logit_p50=q[3], logit_p75=q[4], logit_p99=q[5], logit_p99_9=q[6],
                         share_below_1e6=float(np.mean(p < 1e-6)), share_above_1_minus_1e6=float(np.mean(p > 1 - 1e-6)),
                         share_below_0_001=float(np.mean(p < 1e-3)), share_above_0_999=float(np.mean(p > 0.999))))
    return rows


def density_table(dfs):
    rows = []
    for name, df in dfs.items():
        for t in TESTS:
            nb, na = f"{t}_n_base", f"{t}_n_after"
            if nb in df.columns and na in df.columns:
                rows.append(dict(database=name, test=t,
                                 median_n_baseline=df[nb].median(),
                                 q1_n_baseline=df[nb].quantile(0.25), q3_n_baseline=df[nb].quantile(0.75),
                                 median_n_after=df[na].median(),
                                 q1_n_after=df[na].quantile(0.25), q3_n_after=df[na].quantile(0.75),
                                 share_with_any_after=float((df[na] > 0).mean())))
    return rows


# --------------------------------------------------------------------------------------
# 9. MAIN
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic", required=True, help="MIMIC-IV csv with a 'split' column (dev/test)")
    ap.add_argument("--nwicu", required=True)
    ap.add_argument("--eicu", required=True, help="must contain hospital_id")
    ap.add_argument("--cutoffs", required=True,
                    help='json: {"hypoglycaemia": {"xgboost": 0.12}, ...} frozen XGBoost cut-offs from development')
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    mimic = load(args.mimic, "MIMIC-IV", has_split=True)
    nwicu = load(args.nwicu, "NWICU")
    eicu = load(args.eicu, "eICU-CRD", has_hospital=True)
    cutoffs = json.load(open(args.cutoffs))
    dev = mimic[mimic[SPLIT_COL] == "dev"]
    test = mimic[mimic[SPLIT_COL] == "test"]
    if len(dev) == 0 or len(test) == 0:
        sys.exit("The 'split' column must contain both 'dev' and 'test'.")

    rows_disc, rows_cal, rows_diff, rows_alert = [], [], [], []
    rows_hosp, rows_hosp_auc, rows_cv, rows_ext = [], [], [], []

    for outcome in OUTCOME_TEST:
        print(f"== {outcome}", flush=True)
        frozen = fit_baselines(dev, outcome)
        xgb_cut = cutoffs[outcome]["xgboost"]
        sets = {"MIMIC-IV test": test, "NWICU": nwicu, "eICU-CRD": eicu}
        for db, df in sets.items():
            print(f"     {db} ...", flush=True)
            d = at_risk_frame(df, outcome)
            y = d[f"{outcome}_event"].values.astype(int)
            preds = collect_models(d, outcome, frozen)
            rows_ext += extremes_rows(outcome, db, preds)

            boot = run_bootstrap(y, preds, args.n_boot, rng)
            summarise(outcome, db, "patients", y, preds, boot, rows_disc, rows_cal, rows_diff)
            rows_alert += alert_table(outcome, db, y, preds, xgb_cut)

            if db == "eICU-CRD":
                if d[HOSPITAL_COL].isna().any():
                    sys.exit("hospital_id has missing values among at-risk eICU-CRD patients.")
                groups = make_groups(d[HOSPITAL_COL].values)
                bootc = run_bootstrap(y, preds, args.n_boot, rng, groups=groups)
                tmp_d, tmp_c, tmp_f = [], [], []
                summarise(outcome, db, "hospitals", y, preds, bootc, tmp_d, tmp_c, tmp_f)
                rows_hosp += [dict(table="discrimination", **r) for r in tmp_d]
                rows_hosp += [dict(table="calibration", **r) for r in tmp_c]
                rows_hosp += [dict(table="paired_difference", **r) for r in tmp_f]
                rows_disc += tmp_d
                rows_diff += tmp_f
                # per-hospital spread of AUROC (hospitals with >=100 at risk and >=11 events and >=11 non-events,
                # the small-cell rule). Hospitals are given anonymous codes in order of size.
                hosp_ids = list(pd.unique(d[HOSPITAL_COL]))
                order = np.argsort([-len(g) for g in make_groups(d[HOSPITAL_COL].values)], kind="mergesort")
                code = {hosp_ids[k]: f"H{rank + 1:03d}" for rank, k in enumerate(order)}
                for h, idx in zip(hosp_ids, make_groups(d[HOSPITAL_COL].values)):
                    yh = y[idx]
                    if len(idx) >= 100 and yh.sum() >= 11 and (1 - yh).sum() >= 11:
                        r = dict(outcome=outcome, hospital=code[h], n=len(idx), events=int(yh.sum()))
                        for m, p in preds.items():
                            r[f"auroc_{m}"] = auc(yh, p[idx])
                        rows_hosp_auc.append(r)

            if db in ("NWICU", "eICU-CRD"):
                grp = d[HOSPITAL_COL].values if db == "eICU-CRD" else None
                for model in ("xgboost",):
                    for r in cv_recalibrate(y, preds[model], grp, args.n_boot, rng):
                        rows_cv.append(dict(outcome=outcome, database=db, model=model, **r))

    pd.DataFrame(rows_disc).to_csv(f"{args.out}/baseline_discrimination.csv", index=False)
    pd.DataFrame(rows_diff).to_csv(f"{args.out}/paired_auc_differences.csv", index=False)
    pd.DataFrame(rows_cal).to_csv(f"{args.out}/baseline_calibration.csv", index=False)
    pd.DataFrame(rows_alert).to_csv(f"{args.out}/matched_alert_burden.csv", index=False)
    pd.DataFrame(rows_hosp).to_csv(f"{args.out}/eicu_hospital_cluster.csv", index=False)
    pd.DataFrame(rows_hosp_auc).to_csv(f"{args.out}/eicu_per_hospital_auc.csv", index=False)
    pd.DataFrame(rows_cv).to_csv(f"{args.out}/cv_recalibration.csv", index=False)
    pd.DataFrame(rows_ext).to_csv(f"{args.out}/prediction_spread.csv", index=False)

    shift = smd_table(dev, nwicu, "NWICU") + smd_table(dev, eicu, "eICU-CRD")
    pd.DataFrame(shift).to_csv(f"{args.out}/covariate_shift.csv", index=False)
    dom = pd.DataFrame([
        dict(database="NWICU", domain_classifier_auroc=domain_auc(dev, nwicu, args.seed)),
        dict(database="eICU-CRD", domain_classifier_auroc=domain_auc(dev, eicu, args.seed)),
    ])
    dom.to_csv(f"{args.out}/covariate_shift_domain_auc.csv", index=False)

    dens = density_table({"MIMIC-IV": mimic, "NWICU": nwicu, "eICU-CRD": eicu})
    if dens:
        pd.DataFrame(dens).to_csv(f"{args.out}/measurement_density.csv", index=False)
    else:
        print("No <test>_n_base / <test>_n_after columns found: measurement_density.csv skipped.")
    print(f"Calibration fits that did not converge: {NONCONVERGED[0]} (these become missing values and are ignored in the intervals).", flush=True)
    print("All analyses finished. Files written to", args.out, flush=True)


if __name__ == "__main__":
    main()
