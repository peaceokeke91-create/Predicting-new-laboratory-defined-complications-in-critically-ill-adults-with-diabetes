# CELL 22 | Export the patient-level inputs for the extra analyses (baseline comparators, hospital-level intervals, cross-validated recalibration, database shift)
# Run after Cell 13 in the same session (Cells 01 to 04, 07, 09, 10, 11, 12 and 13), or after Cell 13 has been re-run from its saved results.
# Nothing is fitted or tuned here. Each FROZEN model is loaded, its fingerprint (md5) is checked against the one recorded in Cell 12, and it scores the
# at-risk patients exactly as Cell 13 did. The scores are then checked against the AUROC values that Cell 13 already saved: if one differs, this cell stops.
#
# The files written here hold ONE ROW PER PATIENT. They stay in the Colab runtime (/content/private_exports) and are NOT part of the aggregate folder that
# Cells 20 and 21 save. Do not copy them to Drive, do not zip them, and do not send them to anyone. Delete the folder when the analysis is finished.
for _need in ("AN", "RES", "STAYS", "SERIES", "TBL", "IS_DEV", "ACTIVE_DBS", "LABELS", "COMP_NAMES", "STATUS", "lr_matrix", "md5_file",
              "MODEL_DIR", "LANDMARK_H", "WINDOW_BEFORE_H", "OUTPUT_DIR", "FEATURES", "ANALYTES"):
    if _need not in globals():
        raise RuntimeError(f"'{_need}' is missing. Run Cells 01 to 04, 07, 09 to 13 first (same session).")

import pickle
from sklearn.metrics import roc_auc_score

EXPORT_DIR = "/content/private_exports"          # outside OUTPUT_DIR on purpose
os.makedirs(EXPORT_DIR, exist_ok=True)
PRIMARY = [n for n in COMP_NAMES if STATUS[n] == "primary"]
print("Primary complications exported:", ", ".join(PRIMARY))
if sorted(PRIMARY) != sorted(["hypoglycaemia", "hypokalaemia", "thrombocytopenia", "anaemia", "acute_kidney_injury"]):
    print("  WARNING: additional_analyses.py expects exactly these five: hypoglycaemia, hypokalaemia, thrombocytopenia, anaemia, "
          "acute_kidney_injury. Edit OUTCOME_TEST at the top of that script if they differ.")

# 1. frozen models, with the fingerprint check of Cell 13
_hashes = json.load(open(os.path.join(MODEL_DIR, "frozen_model_md5.json")))
_bundles = {}
for _name in PRIMARY:
    _f = f"{_name}__primary.pkl"
    _path = os.path.join(MODEL_DIR, _f)
    if _hashes.get(_f) != md5_file(_path):
        raise RuntimeError(f"The frozen model {_f} does not match its recorded fingerprint. Stop: do not score with a changed model.")
    with open(_path, "rb") as _fh:
        _bundles[_name] = pickle.load(_fh)

# 2. Cell 13's saved AUROC values, for the cross-check
if "PERF_ALL" in globals():
    _perf = PERF_ALL
else:
    _perf = pd.concat([pd.read_csv(os.path.join(OUTPUT_DIR, "tables", "internal_validation_all.csv")),
                       pd.read_csv(os.path.join(OUTPUT_DIR, "tables", "external_validation_all.csv"))], ignore_index=True)


def _saved_auc(db, comp, model_label):
    dbname = LABELS[db] + (" (internal test)" if db == "mimic" else "")
    r = _perf[(_perf["complication"] == comp) & (_perf["variant"] == "primary") & (_perf["model"] == model_label) & (_perf["database"] == dbname)]
    return float(r.iloc[0]["auc"]) if len(r) else np.nan


# 3. one file per database
_name_map = {"mimic": "mimic.csv", "nwicu": "nwicu.csv", "eicu": "eicu.csv"}
for db in ACTIVE_DBS:
    st = STAYS[db]
    out = AN[db].copy()
    out.insert(0, "patient_id", np.asarray(st.index))
    assert out["patient_id"].is_unique, f"{db}: patient ids are not unique"
    for comp in PRIMARY:
        at = np.asarray(RES[(db, comp)]["at_risk"]).astype(bool)
        ev = np.asarray(RES[(db, comp)]["event"]).astype(bool)
        b = _bundles[comp]
        out[f"{comp}_at_risk"] = at.astype(int)
        out[f"{comp}_event"] = np.where(at, ev.astype(float), np.nan)
        X = AN[db][at]
        out[f"{comp}_p_xgb"] = np.nan
        out[f"{comp}_p_lr"] = np.nan
        out.loc[at, f"{comp}_p_xgb"] = b["xgb"].predict_proba(X.values.astype(float))[:, 1]
        out.loc[at, f"{comp}_p_lr"] = b["lr"].predict_proba(lr_matrix(X))[:, 1]
        # cross-check against Cell 13 (MIMIC-IV: the internal test patients only)
        sel = at & (~np.asarray(IS_DEV)) if db == "mimic" else at
        y_ = ev[sel].astype(int)
        for col, lab in (("p_xgb", "XGBoost"), ("p_lr", "Logistic regression")):
            mine = float(roc_auc_score(y_, out.loc[sel, f"{comp}_{col}"].values))
            saved = _saved_auc(db, comp, lab)
            if not np.isfinite(saved) or abs(mine - saved) > 1e-6:
                raise RuntimeError(f"CHECK FAILED: {LABELS[db]} {comp} {lab}: AUROC {mine:.6f} here against {saved} saved by Cell 13. Stop and find the cause before continuing.")
    if db == "mimic":
        out["split"] = np.where(np.asarray(IS_DEV), "dev", "test")
    if db == "eicu":
        hosp = TBL["eicu"]["patient"].drop_duplicates("patientunitstayid").set_index("patientunitstayid")["hospitalid"]
        out["hospital_id"] = hosp.reindex(st["stay_id"].values).values
        assert out["hospital_id"].notna().all(), "some eICU-CRD patients have no hospital id"
    # number of measurements per analyte: baseline window and after hour 24 up to ICU discharge (optional table on testing frequency)
    s = SERIES[db]
    out_h = pd.Series(st["out_h"].values, index=st.index)
    for a in ANALYTES:
        sa = s[s["analyte"] == a]
        base = sa[(sa["h"] >= -WINDOW_BEFORE_H) & (sa["h"] <= LANDMARK_H)].groupby("pid").size()
        late = sa[sa["h"] > LANDMARK_H]
        late = late[late["h"] <= late["pid"].map(out_h)]
        out[f"{a}_n_base"] = base.reindex(st.index).fillna(0).astype(int).values
        out[f"{a}_n_after"] = late.groupby("pid").size().reindex(st.index).fillna(0).astype(int).values
    out.to_csv(os.path.join(EXPORT_DIR, _name_map[db]), index=False)
    print(f"  {LABELS[db]}: {len(out):,} patients written to {_name_map[db]}; scores match Cell 13 for all {len(PRIMARY)} complications and both models.")

# 4. the frozen XGBoost cut-offs
json.dump({n: {"xgboost": float(_bundles[n]["thr_xgb"]), "logistic": float(_bundles[n]["thr_lr"])} for n in PRIMARY},
          open(os.path.join(EXPORT_DIR, "cutoffs.json"), "w"), indent=2)
print("\nWritten to", EXPORT_DIR, ":", ", ".join(sorted(os.listdir(EXPORT_DIR))))
print("These files are patient-level. Keep them in this runtime only, and delete the folder when you have finished (shutil.rmtree(EXPORT_DIR)).")
print("Next: run Cell 23 (cell_23_run_additional_analyses.py).")
