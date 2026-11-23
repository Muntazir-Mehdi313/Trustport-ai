"""TRUSTPORT AI / Phase 1: patient-level preprocessing, NO MODEL TRAINING.
Usage: python prepare_data.py --source "C:/path/to/challenge-2019" --out data/processed
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VITALS = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp','EtCO2']
LABS = ['BaseExcess','HCO3','FiO2','pH','PaCO2','SaO2','AST','BUN','Alkalinephos',
        'Calcium','Chloride','Creatinine','Bilirubin_direct','Glucose','Lactate',
        'Magnesium','Phosphate','Potassium','Bilirubin_total','TroponinI','Hct',
        'Hgb','PTT','WBC','Fibrinogen','Platelets']
CONTEXT = ['Age','Gender','Unit1','Unit2','HospAdmTime','ICULOS']
INPUTS = VITALS + LABS + CONTEXT
EXPECTED = INPUTS + ['SepsisLabel']


def find_dataset_folder(source: Path, folder_name: str) -> Path:
    matches = [p for p in source.rglob(folder_name) if p.is_dir()]
    if source.name == folder_name and source.is_dir():
        matches.append(source)
    matches = sorted(set(matches), key=lambda p: len(p.parts))
    valid = [p for p in matches if list(p.glob('*.psv'))]
    if not valid:
        raise FileNotFoundError(f"Could not find {folder_name} with .psv files under {source}.\n"
                                "Extract both training_setA and training_setB, then point --source at their parent directory.")
    return valid[0]


def patient_record(path: Path, hospital: str, hour: int):
    try:
        df = pd.read_csv(path, sep='|', na_values=['NaN', 'nan', ''], low_memory=False)
    except Exception as e:
        return None, {'reason': 'unreadable_file', 'detail': str(e)}
    if set(df.columns) != set(EXPECTED) or df.empty:
        return None, {'reason': 'bad_schema_or_empty', 'detail': f'{len(df.columns)} columns, {len(df)} rows'}
    df = df[EXPECTED].apply(pd.to_numeric, errors='coerce')
    # IMPORTANT: preserve original order. A row represents consecutive hourly measurements.
    if df['ICULOS'].isna().all():
        return None, {'reason': 'no_iculOS', 'detail': ''}
    # Exactly one recorded row at the chosen ICU hour; don't silently substitute hour 13.
    landmarks = df.index[df['ICULOS'].eq(hour)].tolist()
    if len(landmarks) != 1:
        return None, {'reason': 'no_unique_landmark_hour', 'detail': str(len(landmarks))}
    i = landmarks[0]
    # Guard against unexpected nonmonotonic hourly records.
    if df['ICULOS'].dropna().diff().lt(0).any():
        return None, {'reason': 'nonmonotonic_time', 'detail': ''}
    label = df.loc[i, 'SepsisLabel']
    if pd.isna(label) or label not in (0, 1):
        return None, {'reason': 'invalid_landmark_label', 'detail': str(label)}
    # Challenge labels switch to 1 at sepsis onset - 6 hours and stay 1.
    # Exclude patients already flagged before the chosen landmark; this
    # defines FIRST early warning at the landmark, not prevalence of earlier alerts.
    previous_labels = df.loc[df.index < i, 'SepsisLabel']
    if previous_labels.eq(1).any():
        return None, {'reason': 'early_warning_already_positive', 'detail': ''}
    history = df.loc[df.index <= i]
    current = df.loc[i]
    rec = {
        'patient_id': f'{hospital}_{path.stem}',
        'hospital': hospital,
        'landmark_hour': hour,
        'SepsisLabel': int(label),
        'hours_available': int(len(history)),
    }
    # For each original variable: original current-hour value plus the
    # latest previously observed value (when available), and observation flags.
    for col in INPUTS:
        rec[f'{col}_current'] = current[col]
        series = history[col].dropna()
        rec[f'{col}_last'] = series.iloc[-1] if not series.empty else np.nan
        rec[f'{col}_observed_now'] = int(pd.notna(current[col]))
        rec[f'{col}_ever_observed'] = int(not series.empty)
    # Vital histories are useful for sepsis; rolling 6-hour mean uses ONLY past.
    for col in VITALS:
        recent = history[col].tail(6)
        rec[f'{col}_mean_6h'] = recent.mean()
        rec[f'{col}_delta_6h'] = (recent.dropna().iloc[-1] - recent.dropna().iloc[0]
                                      if recent.notna().sum() >= 2 else np.nan)
    rec['labs_observed_now'] = sum(rec[f'{col}_observed_now'] for col in LABS)
    rec['labs_observed_ever'] = sum(rec[f'{col}_ever_observed'] for col in LABS)
    return rec, None


def make_hospital(folder: Path, name: str, hour: int):
    files = sorted(folder.glob('*.psv'))
    records, excluded = [], []
    for n, file in enumerate(files, 1):
        rec, err = patient_record(file, name, hour)
        if err:
            excluded.append({'hospital': name, 'file': file.name, **err})
        else:
            records.append(rec)
        if n % 5000 == 0:
            print(f'  {name}: examined {n:,}/{len(files):,} patient files')
    return pd.DataFrame(records), pd.DataFrame(excluded), len(files)


def split_a(df: pd.DataFrame, seed: int):
    """Disjoint 55% train / 15% val / 10% probability cal / 10% conformal cal / 10% test."""
    if df['SepsisLabel'].value_counts().min() < 10:
        raise ValueError('Too few positive or negative patients at selected landmark to make reliable '
                         'splits. See audit results and reconsider the landmark protocol; do not train blindly.')
    def spl(data, test_fraction):
        return train_test_split(data, test_size=test_fraction,
                                random_state=seed, stratify=data['SepsisLabel'])
    training, rest = spl(df, .45)
    rest, validation = spl(rest, 1/3)  # 15% overall; 30% remains
    rest, probability_cal = spl(rest, 1/3)  # 10% overall; 20% remains
    conformal_cal, test = spl(rest, .5)    # 10% and 10%
    return {'train': training, 'validation': validation,
            'probability_calibration': probability_cal,
            'conformal_calibration': conformal_cal, 'source_test': test}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True, help='Folder containing training_setA and training_setB')
    parser.add_argument('--out', type=Path, default=Path('data/processed'))
    parser.add_argument('--hour', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.hour < 2:
        parser.error('--hour should be >= 2 for the first-warning protocol')

    all_data, all_excluded, counts = {}, [], {}
    for code in ['A', 'B']:
        folder = find_dataset_folder(args.source, 'training_set' + code)
        print(f'Reading Hospital {code} from: {folder}')
        df, excluded, n = make_hospital(folder, code, args.hour)
        if df.empty:
            raise RuntimeError(f'No eligible patients from {folder}. Check selected ICU hour.')
        all_data[code] = df
        all_excluded.append(excluded)
        counts[code] = {'raw_patient_files': n, 'eligible_patients': len(df),
                        'early_warning_positive': int(df.SepsisLabel.sum()),
                        'negative': int((df.SepsisLabel == 0).sum()),
                        'excluded': n - len(df)}
        print(f'Hospital {code}: {counts[code]}')

    # Raw feature missingness analysis BEFORE any imputation; do not delete important masks.
    features = [c for c in all_data['A'].columns if c not in ['patient_id','hospital','SepsisLabel']]
    missing = pd.DataFrame({'feature': features,
                            'hospital_A_missing_percent': all_data['A'][features].isna().mean().mul(100).round(2).values,
                            'hospital_B_missing_percent': all_data['B'][features].isna().mean().mul(100).round(2).values})
    missing.to_csv(args.out / 'missingness_report.csv', index=False)
    excluded_df = pd.concat(all_excluded, ignore_index=True)
    excluded_df.to_csv(args.out / 'excluded_patients.csv', index=False)

    parts = split_a(all_data['A'], args.seed)
    # No imputation here. Imputation and scaling MUST be fit using ONLY A_train
    # later inside a scikit-learn Pipeline, not on A+B or A_test.
    for name, part in parts.items():
        part.to_csv(args.out / f'A_{name}.csv', index=False)
        counts[name] = {'patients': len(part), 'positives': int(part.SepsisLabel.sum())}
    # B labels are stored separately from its features, to avoid accidental
    # leakage into outcome-blinded hospital fingerprint / warning code.
    b = all_data['B']
    b.drop(columns=['SepsisLabel']).to_csv(args.out / 'B_features_BLINDED.csv', index=False)
    b[['patient_id', 'SepsisLabel']].to_csv(args.out / 'B_labels_EVALUATION_ONLY.csv', index=False)

    summary = {'description': 'Fixed ICU hour first-warning research cohort, one record per patient',
               'hour': args.hour, 'seed': args.seed, 'hospitals_and_splits': counts,
               'important': ['Hospital B not included in model training',
                             'Patients already label-positive before landmark excluded',
                             'No median imputation or scaling has been fit yet',
                             'The original 2019 Challenge is an hourly-prediction task; this is a simpler fixed-landmark experiment']}
    (args.out / 'data_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nDONE! Output files in:', args.out.resolve())
    print('IMPORTANT: open data_audit.json and check number of positive patients before training.')


if __name__ == '__main__':
    main()
