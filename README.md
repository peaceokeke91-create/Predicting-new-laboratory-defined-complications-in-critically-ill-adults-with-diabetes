# Predicting new laboratory-defined complications in critically ill adults with diabetes

Code, settings and aggregate output for the study "Predicting new laboratory-defined complications in critically ill adults with diabetes: explainable machine learning with external validation" (Okeke PC, Nworu C, Ugwu IP, Musa I). Article citation: to be added when available.

The study develops prediction models in MIMIC-IV, freezes them, and applies each frozen model once to NWICU and to eICU-CRD, with no retraining. This repository lets people with credentialed access to the three databases repeat the analysis. It contains no patient-level data and no saved models.

## Contents

```
notebooks/            main analysis, Google Colab cells 01 to 21
additional_analyses/  analyses added after the main results (cells 22 and 23), and a test on invented data
tables/               code that builds the article's Tables 5 and 6 and Online Resource 5 tables from the aggregate files
results/              aggregate output of the additional analyses, the reproducibility record, model fingerprints
```

## Data

None of the data are in this repository. MIMIC-IV v3.1, NWICU v0.1.0 and eICU-CRD v2.0 are available from PhysioNet to credentialed users who have completed the required training and signed the data use agreement. The agreements do not allow sharing the data, or access to them, with others.

## Design in brief

- Population: adults with diabetes, first ICU stay of at least 24 hours, alive in hospital at hour 24.
- Prediction time: hour 24 of the ICU stay. Predictors come from 6 hours before ICU admission to hour 24: age, sex, and the first, last, lowest, highest and mean value of glucose, potassium, sodium, creatinine, platelets and haemoglobin (32 predictors).
- Outcome: the first laboratory value crossing a fixed threshold after hour 24 and before ICU discharge, in patients not already past it at hour 24. Five primary outcomes: hypoglycaemia (glucose below 70 mg/dL), hypokalaemia (potassium below 3.5 mmol/L), thrombocytopenia (platelets below 100 x 10^9/L), anaemia (haemoglobin below 8 g/dL) and acute kidney injury (a creatinine rise of at least 0.3 mg/dL or to 1.5 times the lowest baseline creatinine; creatinine only).
- Models: XGBoost and a logistic regression on the same 32 predictors, developed in MIMIC-IV only (split once by patient), then frozen and saved with md5 fingerprints. Each frozen model is applied once to NWICU and once to eICU-CRD.
- SHAP values come from XGBoost's own TreeSHAP routine (`pred_contribs`), on the log-odds scale.

The article and its Online Resource 5 (model card and datasheet) give the full methods.

## How to repeat the analysis

1. Open a new Google Colab notebook. Copy the cells of `notebooks/main_analysis_cells_01_to_21.ipynb` in order, or upload the notebook. Cell 02 asks for a PhysioNet user name and password when it runs, and nothing is stored in the notebook.
2. Run the cells in order: 01, 02C, 02, 03, 04, 07, 09, 10, 11, 12R, 12, 13R, 13, then 14 to 21. Cells 12R and 13R record two corrections made after a first complete run. On a new run with no earlier model files they set nothing aside.
3. Run `additional_analyses/cell_22_export_scored_inputs.py` and then `additional_analyses/cell_23_run_additional_analyses.py` as two further Colab cells. See `additional_analyses/README.md`.
4. Compare the fingerprints in the reproducibility record written by cell 20 with `results/frozen_model_fingerprints.csv`. Models trained with different software versions may differ.

The settings used are in `results/reproducibility_record.txt`: random seed 2026, landmark 24 hours, development fraction 0.8, five cross-validation folds, 30 random-search iterations for XGBoost, 1,000 bootstrap resamples.

## Main notebook cells

| Cell | Purpose |
| --- | --- |
| 01 | Install packages, import libraries, set the study configuration |
| 02C | Copy the data files to Google Drive (optional) |
| 02 | Get the three databases from PhysioNet or from Drive |
| 03 | Open the tables with DuckDB and check the columns used |
| 04 | Chronic-condition categories (ICD-9-CM and ICD-10-CM) |
| 07 | Analysis cohorts, baseline conditions, eICU free text mapped to the same categories |
| 09 | In-ICU laboratory values, point-of-care glucose and drug orders |
| 10 | Complications that start after hour 24 and before ICU discharge |
| 11 | Analysis table: predictors, outcomes, development and test split |
| 12R | One-time step: set aside models and results made before the final corrections |
| 12 | Develop the models in MIMIC-IV, test once on held-out patients, freeze |
| 13R | One-time step: set aside the saved first-run external results |
| 13 | Apply the frozen models once to NWICU and eICU-CRD |
| 14 to 18 | SHAP and performance figures, participant flow, predictor relations, subgroups, complication burden |
| 19 | Secondary analysis, not pre-specified: local recalibration in NWICU and eICU-CRD |
| 20 | Reproducibility record and zip of aggregate figures and tables |
| 21 | Save results to Google Drive |

## Run history

A first complete run was followed by two corrections: the first and last laboratory values no longer depend on the order of the extracted rows when two values share a time, and kidney injury already present at hour 24 is counted as present before hour 24 and not at risk. The first-run results were set aside, are not used, and are not part of this repository. All models were then developed again from the corrected data, frozen and applied once.

## What is not shared

Patient-level data, the scored patient-level files written by cell 22 (`private_exports`), and the saved model files (`*.pkl`) are not shared, and `.gitignore` excludes them. Only aggregate tables are in `results/`.

## Software

Versions recorded by the analysis are in `requirements.txt`. The additional analyses need only numpy, pandas, scipy and scikit-learn.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). The licence does not cover the databases, which stay under their own data use agreements. To cite this software, see `CITATION.cff`.
