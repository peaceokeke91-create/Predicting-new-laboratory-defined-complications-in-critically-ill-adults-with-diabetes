"""Build the formatted rows of Tables 5 and 6 and Online Resource 5 Tables E1a to E8 from aggregate CSV files.
Nothing is typed by hand.

    python make_tables.py <folder with the additional-analysis CSV files> <output.json> [<folder with the main-analysis tables>]

The third argument is optional. It is needed only for Table E1c (AUPRC) and Table E8 (follow-up), which read
external_validation_all.csv, internal_validation_all.csv and icu_time_at_risk.csv from the main analysis.
Example: python make_tables.py ../results/extra_results tables.json
"""
import sys
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else None
R = sys.argv[3] if len(sys.argv) > 3 else None   # optional: folder with the main-analysis tables (external_validation_all.csv etc.)
MINUS = "−"

OUT = ["hypoglycaemia", "hypokalaemia", "thrombocytopenia", "anaemia", "acute_kidney_injury"]
OUTLAB = {"hypoglycaemia": "Hypoglycaemia", "hypokalaemia": "Hypokalaemia", "thrombocytopenia": "Thrombocytopenia",
          "anaemia": "Anaemia", "acute_kidney_injury": "Acute kidney injury"}
DBS = ["MIMIC-IV test", "NWICU", "eICU-CRD"]
EXT = ["NWICU", "eICU-CRD"]
MODEL = {"xgboost": "XGBoost", "logistic": "Logistic", "base_last": "Last value", "base_5sum": "Five summaries"}


def f(x, n=3):
    from decimal import Decimal, ROUND_HALF_UP
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", MINUS)


def ci(lo, hi, n=3):
    return f"({f(lo, n)} to {f(hi, n)})"


def load(name):
    return pd.read_csv(f"{D}/{name}")


def res_for(db):
    return "hospitals" if db == "eICU-CRD" else "patients"


def disc_lookup():
    d = load("baseline_discrimination.csv")
    return {(r.outcome, r.database, r.resampling, r.model): r for r in d.itertuples()}


def paired_lookup():
    p = load("paired_auc_differences.csv")
    return {(r.outcome, r.database, r.resampling, r.comparison): r for r in p.itertuples()}


def table_comparators():
    dl, pl = disc_lookup(), paired_lookup()
    header = ["Complication", "Database", "XGBoost", "Last value", "Five summaries",
              "XGBoost minus last value (95% CI)", "XGBoost minus five summaries (95% CI)"]
    rows = []
    for o in OUT:
        for db in DBS:
            rs = res_for(db)
            a = dl[(o, db, rs, "xgboost")].auroc
            b = dl[(o, db, rs, "base_last")].auroc
            c = dl[(o, db, rs, "base_5sum")].auroc
            p1 = pl[(o, db, rs, "xgboost minus base_last")]
            p2 = pl[(o, db, rs, "xgboost minus base_5sum")]
            rows.append([OUTLAB[o], db, f(a), f(b), f(c), f"{f(p1.diff)} {ci(p1.ci_lo, p1.ci_hi)}",
                         f"{f(p2.diff)} {ci(p2.ci_lo, p2.ci_hi)}"])
    return header, rows


def table_recal():
    c = load("cv_recalibration.csv")
    lk = {(r.outcome, r.database, r.version): r for r in c.itertuples()}
    header = ["Complication", "Database", "As frozen: slope", "As frozen: O:E", "Intercept updated: O:E",
              "Intercept updated: AUROC", "Intercept and slope updated: slope (95% CI)",
              "Intercept and slope updated: AUROC"]
    rows = []
    for o in OUT:
        for db in EXT:
            a = lk[(o, db, "as_frozen")]
            b = lk[(o, db, "intercept_updated_cv")]
            s = lk[(o, db, "intercept_and_slope_updated_cv")]
            rows.append([OUTLAB[o], db, f(a.cal_slope, 2), f(a.oe, 2), f(b.oe, 2), f(b.auroc),
                         f"{f(s.cal_slope, 2)} ({f(s.slope_lo, 2)} to {f(s.slope_hi, 2)})", f(s.auroc)])
    return header, rows


# ---------- Online Resource 5 tables ----------
def e1_discrimination():
    dl = disc_lookup()
    header = ["Complication", "Database", "Resampling unit", "XGBoost", "Logistic (32 predictors)",
              "Last value", "Five summaries"]
    rows = []
    for o in OUT:
        for db in DBS:
            for rs in (["patients", "hospitals"] if db == "eICU-CRD" else ["patients"]):
                cells = []
                for m in ["xgboost", "logistic", "base_last", "base_5sum"]:
                    r = dl[(o, db, rs, m)]
                    cells.append(f"{f(r.auroc)} {ci(r.ci_lo, r.ci_hi)}")
                rows.append([OUTLAB[o], db, rs, *cells])
    return header, rows


def e1b_calibration():
    b = load("baseline_calibration.csv")
    b = b[b.resampling == "patients"]
    lk = {(r.outcome, r.database, r.model): r for r in b.itertuples()}
    header = ["Complication", "Database", "Model", "Slope (95% CI)", "O:E (95% CI)", "Brier"]
    rows = []
    for o in OUT:
        for db in DBS:
            for m in ["xgboost", "logistic", "base_last", "base_5sum"]:
                r = lk[(o, db, m)]
                rows.append([OUTLAB[o], db, MODEL[m], f"{f(r.cal_slope, 2)} ({f(r.slope_lo, 2)} to {f(r.slope_hi, 2)})",
                             f"{f(r.oe, 2)} ({f(r.oe_lo, 2)} to {f(r.oe_hi, 2)})", f(r.brier, 4)])
    return header, rows


def e2_paired():
    pl = paired_lookup()
    comps = ["xgboost minus logistic", "xgboost minus base_last", "xgboost minus base_5sum",
             "logistic minus base_last", "logistic minus base_5sum"]
    lab = {"xgboost minus logistic": "XGBoost minus logistic", "xgboost minus base_last": "XGBoost minus last value",
           "xgboost minus base_5sum": "XGBoost minus five summaries",
           "logistic minus base_last": "Logistic minus last value",
           "logistic minus base_5sum": "Logistic minus five summaries"}
    header = ["Complication", "Database", "Resampling unit"] + [lab[c] for c in comps]
    rows = []
    for o in OUT:
        for db in DBS:
            for rs in (["patients", "hospitals"] if db == "eICU-CRD" else ["patients"]):
                cells = []
                for cmp in comps:
                    r = pl[(o, db, rs, cmp)]
                    cells.append(f"{f(r.diff)} {ci(r.ci_lo, r.ci_hi)}")
                rows.append([OUTLAB[o], db, rs, *cells])
    return header, rows


def e3_alert():
    m = load("matched_alert_burden.csv")
    lk = {(r.outcome, r.database, r.model): r for r in m.itertuples()}
    header = ["Complication", "Database", "Model", "Flagged per 100 at risk", "Sensitivity", "Specificity", "PPV",
              "Patients flagged per event found"]
    rows = []
    for o in OUT:
        for db in DBS:
            for mod in ["xgboost", "logistic", "base_last", "base_5sum"]:
                r = lk[(o, db, mod)]
                rows.append([OUTLAB[o], db, MODEL[mod], f(r.flagged_per_100, 1), f(r.sensitivity, 2),
                             f(r.specificity, 2), f(r.ppv, 2), f(r.patients_flagged_per_event_found, 1)])
    return header, rows


def e4_hospital():
    h = load("eicu_hospital_cluster.csv")
    disc = h[h.table == "discrimination"]
    cal = h[h.table == "calibration"]
    header = ["Complication", "Model", "AUROC (95% CI, hospitals resampled)", "Slope (95% CI)", "O:E (95% CI)"]
    rows = []
    cl = {(r.outcome, r.model): r for r in cal.itertuples()}
    for o in OUT:
        for mod in ["xgboost", "logistic", "base_last", "base_5sum"]:
            r = disc[(disc.outcome == o) & (disc.model == mod)].iloc[0]
            c = cl.get((o, mod))
            rows.append([OUTLAB[o], MODEL[mod], f"{f(r.auroc)} {ci(r.ci_lo, r.ci_hi)}",
                         f"{f(c.cal_slope, 2)} ({f(c.slope_lo, 2)} to {f(c.slope_hi, 2)})" if c is not None else "",
                         f"{f(c.oe, 2)} ({f(c.oe_lo, 2)} to {f(c.oe_hi, 2)})" if c is not None else ""])
    return header, rows


def e4b_per_hospital():
    p = load("eicu_per_hospital_auc.csv")
    header = ["Complication", "Hospitals", "XGBoost median (IQR)", "Logistic median (IQR)", "Last value median (IQR)",
              "Five summaries median (IQR)", "Lowest XGBoost AUROC"]
    rows = []
    for o in OUT:
        x = p[p.outcome == o]
        cells = []
        for col in ["auroc_xgboost", "auroc_logistic", "auroc_base_last", "auroc_base_5sum"]:
            q = x[col].quantile([0.25, 0.5, 0.75])
            cells.append(f"{f(q[0.5])} ({f(q[0.25])} to {f(q[0.75])})")
        rows.append([OUTLAB[o], str(len(x)), *cells, f(x.auroc_xgboost.min())])
    return header, rows


def e5_cv_full():
    c = load("cv_recalibration.csv")
    lab = {"as_frozen": "As frozen", "intercept_updated_cv": "Intercept updated",
           "intercept_and_slope_updated_cv": "Intercept and slope updated"}
    header = ["Complication", "Database", "Version", "Slope (95% CI)", "O:E (95% CI)", "Brier", "AUROC (95% CI)"]
    rows = []
    for o in OUT:
        for db in EXT:
            for v in lab:
                r = c[(c.outcome == o) & (c.database == db) & (c.version == v)].iloc[0]
                rows.append([OUTLAB[o], db, lab[v], f"{f(r.cal_slope, 2)} ({f(r.slope_lo, 2)} to {f(r.slope_hi, 2)})",
                             f"{f(r.oe, 2)} ({f(r.oe_lo, 2)} to {f(r.oe_hi, 2)})", f(r.brier, 4),
                             f"{f(r.auroc)} {ci(r.auroc_lo, r.auroc_hi)}"])
    return header, rows


FEATURE_LAB = {"age": "Age (years)", "female": "Female sex (proportion)"}
TESTS = {"glucose": "Glucose (mg/dL)", "potassium": "Potassium (mmol/L)", "sodium": "Sodium (mmol/L)",
         "creatinine": "Creatinine (mg/dL)", "platelets": "Platelets (10^9/L)", "haemoglobin": "Haemoglobin (g/dL)"}
STAT = {"first": "first", "last": "last", "min": "lowest", "max": "highest", "mean": "mean"}


def feat_label(name):
    if name in FEATURE_LAB:
        return FEATURE_LAB[name]
    for t, lab in TESTS.items():
        for s, sl in STAT.items():
            if name in (f"{t}_{s}", f"{s}_{t}"):
                return f"{sl.capitalize()} {lab}"
    return name


def e6_shift():
    s = load("covariate_shift.csv")
    header = ["Predictor", "Development mean", "NWICU mean", "NWICU SMD", "eICU-CRD mean", "eICU-CRD SMD"]
    rows = []
    n = s[s.database == "NWICU"].set_index("feature")
    e = s[s.database == "eICU-CRD"].set_index("feature")
    for feat in n.index:
        rows.append([feat_label(feat), f(n.loc[feat].mean_dev, 2), f(n.loc[feat].mean_db, 2), f(n.loc[feat].smd, 2),
                     f(e.loc[feat].mean_db, 2), f(e.loc[feat].smd, 2)])
    return header, rows


def e6b_domain():
    d = load("covariate_shift_domain_auc.csv")
    return ["Database", "Domain classifier AUROC (5-fold cross-validation)"], [[r.database, f(r.domain_classifier_auroc, 2)] for r in d.itertuples()]


def e7_density():
    m = load("measurement_density.csv")
    header = ["Database", "Test", "Values in baseline window, median (IQR)", "Values after hour 24, median (IQR)",
              "Patients with at least one value after hour 24 (%)"]
    rows = []
    for r in m.itertuples():
        rows.append([r.database, r.test.capitalize(), f"{r.median_n_baseline:.0f} ({r.q1_n_baseline:.0f} to {r.q3_n_baseline:.0f})",
                     f"{r.median_n_after:.0f} ({r.q1_n_after:.0f} to {r.q3_n_after:.0f})", f"{100 * r.share_with_any_after:.0f}"])
    return header, rows


def e7b_spread():
    p = load("prediction_spread.csv")
    header = ["Complication", "Database", "Model", "n", "Logit p1", "Logit p50", "Logit p99", "Share above 0.999 (%)",
              "Share below 0.001 (%)"]
    rows = []
    for o in OUT:
        for db in DBS:
            for mod in ["xgboost", "logistic", "base_last", "base_5sum"]:
                r = p[(p.outcome == o) & (p.database == db) & (p.model == mod)].iloc[0]
                rows.append([OUTLAB[o], db, MODEL[mod], f"{int(r.n):,}", f(r.logit_p1, 2), f(r.logit_p50, 2),
                             f(r.logit_p99, 2), f(100 * r.share_above_0_999, 2), f(100 * r.share_below_0_001, 2)])
    return header, rows


def e1c_auprc():
    """AUPRC (95% CI) of the frozen XGBoost and logistic models, from the main-analysis tables."""
    a = pd.read_csv(f"{R}/internal_validation_all.csv")
    b = pd.read_csv(f"{R}/external_validation_all.csv")
    a = a[a.variant == "primary"].assign(db="MIMIC-IV test")
    b = b[b.variant == "primary"].assign(db=b.database)
    allr = pd.concat([a, b], ignore_index=True)
    header = ["Complication", "Database", "At risk (n)", "Events (n)", "Event rate (%)", "XGBoost AUPRC (95% CI)", "Logistic AUPRC (95% CI)"]
    rows = []
    for o in OUT:
        for db in DBS:
            g = allr[(allr.complication == o) & (allr.db == db)]
            x = g[g.model == "XGBoost"].iloc[0]
            l = g[g.model == "Logistic regression"].iloc[0]
            assert x.n == l.n and x.events == l.events
            rows.append([OUTLAB[o], db, f"{int(x.n):,}", f"{int(x.events):,}", f(x.event_pct, 1),
                         f"{f(x.ap)} {ci(x.ap_lo, x.ap_hi)}", f"{f(l.ap)} {ci(l.ap_lo, l.ap_hi)}"])
    return header, rows


def e8_followup():
    """Time in ICU after hour 24 and death in the ICU, from the main-analysis table icu_time_at_risk.csv."""
    t = pd.read_csv(f"{R}/icu_time_at_risk.csv")
    header = ["Database", "Patients (n)", "Hours in ICU after hour 24, median (IQR)", "Still in ICU beyond hour 72 (%)",
              "Still in ICU beyond hour 168 (%)", "Died in ICU or within 1 hour after, n (%)"]
    rows = [[r[0], r[1], r[2], f(r[3], 1), f(r[4], 1), f"{r[5]} ({r[6]})"] for r in t.itertuples(index=False)]
    return header, rows


if __name__ == "__main__":
    import json
    out = {}
    for name in ["table_comparators", "table_recal", "e1_discrimination", "e1b_calibration", "e2_paired", "e3_alert", "e4_hospital",
                 "e4b_per_hospital", "e5_cv_full", "e6_shift", "e6b_domain", "e7_density", "e7b_spread"] + (["e1c_auprc", "e8_followup"] if R else []):
        h, r = globals()[name]()
        out[name] = {"header": h, "rows": r}
        print(name, len(r), "rows")
    json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
