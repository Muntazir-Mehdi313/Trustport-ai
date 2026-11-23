# TRUSTPORT AI — Step 1: Prepare the sepsis dataset

This folder contains **data organization and cleaning code only**. It does not train a model.

## Dataset

Official source: https://physionet.org/content/challenge-2019/1.0.0/

Download and extract both `training_setA` and `training_setB` (each contains thousands of `.psv` patient files). The dataset already has `SepsisLabel` values, but **has many missing measurements** and still needs careful preprocessing. This script deliberately does **not** fill missing values with zeros or impute values before train/test splitting. The original measurements and missingness flags remain available for the later safety analysis.

## Windows PowerShell: run these commands

Navigate to the folder with this script (example):

```powershell
cd "$HOME\Downloads\trustport_starter"
python -m pip install -r requirements.txt
python prepare_data.py --source "C:\Users\YOUR_NAME\Downloads\challenge-2019" --out "data\processed"
```

`--source` must point to the folder **containing** `training_setA` and `training_setB`. Change the path to wherever you extracted your files. If Python is not recognized, try `py` instead of `python`.

## What this does

1. Reads patient `.psv` files from Hospital A and Hospital B.
2. Verifies the **41 expected columns** and unique recorded `ICULOS == 12` landmark.
3. For this **specific V1 experiment**, keeps one record per eligible patient with features available by ICU hour 12 only.
4. Excludes patients whose supplied (six-hour-shifted) sepsis label was **already 1 before hour 12**; counts exclusions in the audit. A label of 1 at hour 12 remains an eligible early warning.
5. Creates latest observed measurements, current measurements, observation/missingness indicators, and 6-hour vital trends **from current/past data only**.
6. Splits **Hospital A** by patient: 55% train, 15% validation, 10% probability calibration, 10% conformal calibration, 10% internal test. Random seed 42 and class stratification.
7. Saves **Hospital B's features separately from its labels**, for later blinded warning vs final evaluation.
8. Outputs an audit and missingness report. **No model is trained yet.**

## Files created under `data/processed/`

- `A_train.csv` — fit the baseline model and training-only preprocessors here.
- `A_validation.csv` — choose parameters/models here; do not fit preprocessing on it.
- `A_probability_calibration.csv` — later calibrate model risk probabilities.
- `A_conformal_calibration.csv` — later calibrate prediction sets.
- `A_source_test.csv` — final untouched Hospital A evaluation.
- `B_features_BLINDED.csv` — hospital B feature fingerprint, no outcomes.
- `B_labels_EVALUATION_ONLY.csv` — hospital B outcomes; keep isolated until evaluation.
- `missingness_report.csv` — missing-value rates for both hospitals.
- `excluded_patients.csv` — patient exclusion reasons.
- `data_audit.json` — counts and labels in each split.

## Important science notes

- The official Challenge task predicts at *every* hour. Our hackathon V1 simplifies this to one **fixed ICU hour 12** prediction per patient, avoiding treating hourly rows as independent patients.
- Because official `SepsisLabel` is shifted six hours early and stays positive once activated, excluding patients already label-positive before hour 12 produces a **landmark first-warning cohort**. This selection changes the study population; document exclusion counts and interpret the results only for eligible patients.
- Don't train if very few patients have positive labels at the chosen landmark. Audit first. The code stops if class counts are too low for the five partitions.
- Real cleaning/imputation is a **training-only pipeline step** in the next script, after these splits are saved. Missing laboratory data are clinically informative and used by TRUSTPORT's Hospital Fingerprint.
- Refrain from modifying the final internal test or Hospital B labels to improve your model. This is not a clinical diagnostic product.
- Patient IDs and patient-level data should not be committed to a public GitHub repository.
