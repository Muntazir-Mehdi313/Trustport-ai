"""TRUSTPORT AI Phase 1 V2 — reproducible patient-disjoint preprocessing.

Research-only. Uses the PhysioNet 2019 *shifted* SepsisLabel.
For each septic record, first positive label is ~6 hours before clinical onset.
Keep observations strictly BEFORE inferred onset. This retrospective filtering
is NOT a deployable real-time sepsis-onset detector.
"""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2']
LABS = ['BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN',
        'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct',
        'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium',
        'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC',
        'Fibrinogen', 'Platelets']
CONTEXT = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS']
INPUTS = VITALS + LABS + CONTEXT
EXPECTED = INPUTS + ['SepsisLabel']
DEFAULT_HOURS = (6, 12, 18, 24, 36, 48)
RATIOS = {'train': .55, 'validation': .15,
          'probability_calibration': .10,
          'conformal_calibration': .10, 'source_test': .10}


def folder_with_psv(root: Path, label: str) -> Path:
    matches = [p for p in root.rglob(label) if p.is_dir() and next(p.glob('*.psv'), None)]
    if root.name == label and next(root.glob('*.psv'), None):
        matches.append(root)
    if not matches:
        raise FileNotFoundError(f'{label} (.psv) not found under {root}')
    return sorted(set(matches), key=lambda p: len(p.parts))[0]


def build_record(df: pd.DataFrame, row_index: int, patient_id: str, hospital: str) -> dict:
    history = df.iloc[:row_index + 1]
    current = df.iloc[row_index]
    record = {'patient_id': patient_id, 'hospital': hospital,
              'landmark_hour': int(current['ICULOS']),
              'SepsisLabel': int(current['SepsisLabel'])}
    for col in INPUTS:
        series = history[col]
        nonmissing = series.dropna()
        record[col + '_current'] = current[col]
        record[col + '_last'] = nonmissing.iloc[-1] if len(nonmissing) else np.nan
        record[col + '_observed_now'] = int(pd.notna(current[col]))
        record[col + '_ever_observed'] = int(len(nonmissing) > 0)
        record[col + '_hours_since_last'] = (
            int(current['ICULOS'] - history.loc[nonmissing.index[-1], 'ICULOS'])
            if len(nonmissing) else np.nan
        )
    for col in VITALS:
        recent = history.tail(6)[col].dropna()
        record[col + '_mean_6h'] = float(recent.mean()) if len(recent) else np.nan
        record[col + '_delta_6h'] = (float(recent.iloc[-1] - recent.iloc[0])
                                     if len(recent) >= 2 else np.nan)
    record['labs_observed_now'] = sum(record[c + '_observed_now'] for c in LABS)
    record['labs_observed_ever'] = sum(record[c + '_ever_observed'] for c in LABS)
    return record


def load_patient(path: Path, hospital: str, primary_hour: int, hours: list[int]):
    """Return (rows, issue, primary_available). Never compute features from future rows."""
    patient_id = f'{hospital}_{path.stem}'
    try:
        df = pd.read_csv(path, sep='|', na_values=['NaN', 'nan', ''])
    except Exception as e:
        return [], f'unreadable: {type(e).__name__}: {e}', False
    if df.empty or set(df.columns) != set(EXPECTED):
        return [], 'bad_schema_or_empty', False
    df = df[EXPECTED].apply(pd.to_numeric, errors='coerce')
    icu = df['ICULOS'].to_numpy()
    labels = df['SepsisLabel'].to_numpy()
    if (not np.isfinite(icu).all() or not np.isin(labels, [0, 1]).all()
            or np.any(np.diff(icu) <= 0) or len(np.unique(icu)) != len(icu)
            or not np.allclose(icu, np.round(icu))):
        return [], 'invalid_time_or_labels', False
    # PhysioNet's shifted labels should transition 0 -> 1 at most once.
    if np.any(np.diff(labels) < 0):
        return [], 'nonmonotone_sepsis_labels', False
    first_positive_index = np.flatnonzero(labels == 1)
    first_positive_hour = (int(icu[first_positive_index[0]])
                           if len(first_positive_index) else None)
    # SepsisLabel was advanced by 6 hours: approx onset = first positive + 6.
    # Exclude at/after that inferred onset from this research cohort.
    onset = first_positive_hour + 6 if first_positive_hour is not None else None
    primary_available = bool(np.any(icu == primary_hour))
    if not primary_available:
        return [], 'missing_primary_hour', False
    rows = []
    for hour in hours:
        idx = np.flatnonzero(icu == hour)
        if len(idx) != 1:
            continue
        if onset is not None and hour >= onset:
            continue
        rows.append(build_record(df, int(idx[0]), patient_id, hospital))
    if not any(r['landmark_hour'] == primary_hour for r in rows):
        return [], 'primary_hour_after_inferred_onset', False
    return rows, None, True


def read_hospital(folder: Path, hospital: str, primary_hour: int, hours: list[int]):
    files = sorted(folder.glob('*.psv'))
    rows, problems = [], []
    for i, path in enumerate(files, 1):
        records, error, _ = load_patient(path, hospital, primary_hour, hours)
        if error:
            problems.append({'patient_id': f'{hospital}_{path.stem}',
                             'reason': error})
        else:
            rows.extend(records)
        if i % 5000 == 0:
            print(f'  Hospital {hospital}: {i:,}/{len(files):,} files')
    if not rows:
        raise RuntimeError(f'No valid records for Hospital {hospital}')
    frame = pd.DataFrame.from_records(rows)
    # Integrity: exactly one row per patient-hour; all keys are unique.
    assert not frame.duplicated(['patient_id', 'landmark_hour']).any()
    return frame, pd.DataFrame(problems), len(files)


def patient_splits(primary: pd.DataFrame, seed: int):
    """Stratify at primary hour; no patient can belong to >1 split."""
    if primary['SepsisLabel'].nunique() != 2:
        raise ValueError('Primary-hour data must include both labels.')
    per_class = primary['SepsisLabel'].value_counts()
    if per_class.min() < 50:
        raise ValueError(f'Too few positive/negative primary examples: {per_class.to_dict()}')
    def split(df, test_fraction):
        return train_test_split(df, test_size=test_fraction,
                                random_state=seed, stratify=df['SepsisLabel'])
    train, rest = split(primary, .45)
    rest, validation = split(rest, 1 / 3)
    rest, probability = split(rest, 1 / 3)
    conformal, source_test = split(rest, .5)
    parts = {'train': train, 'validation': validation,
             'probability_calibration': probability,
             'conformal_calibration': conformal, 'source_test': source_test}
    sets = [set(p['patient_id']) for p in parts.values()]
    assert len(set.union(*sets)) == sum(map(len, sets))
    return parts


def summarize(df: pd.DataFrame) -> dict:
    return {'rows': int(len(df)), 'unique_patients': int(df['patient_id'].nunique()),
            'positive_rows': int(df['SepsisLabel'].sum()),
            'positive_patients': int(df.loc[df.SepsisLabel == 1, 'patient_id'].nunique()),
            'negative_rows': int((df['SepsisLabel'] == 0).sum()),
            'positives_by_hour': {str(int(k)): int(v) for k, v in
                                  df.groupby('landmark_hour')['SepsisLabel'].sum().items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('data/processed_v2'))
    parser.add_argument('--primary-hour', type=int, default=6)
    parser.add_argument('--hours', type=int, nargs='+', default=list(DEFAULT_HOURS))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    hours = sorted(set(args.hours + [args.primary_hour]))
    if min(hours) < 1:
        parser.error('Hours must be >= 1')
    if args.source.resolve() == args.out.resolve():
        parser.error('--source and --out cannot be the same folder')
    args.out.mkdir(parents=True, exist_ok=True)

    data, exclusions, file_counts = {}, [], {}
    for hospital in ('A', 'B'):
        folder = folder_with_psv(args.source, 'training_set' + hospital)
        print(f'Reading Hospital {hospital}: {folder}')
        df, excluded, n = read_hospital(folder, hospital, args.primary_hour, hours)
        data[hospital] = df
        exclusions.append(excluded.assign(hospital=hospital))
        file_counts[hospital] = n
        print(f'  {summarize(df)}')

    a = data['A']
    a_primary = a.loc[a.landmark_hour == args.primary_hour].copy()
    b = data['B']
    b_primary = b.loc[b.landmark_hour == args.primary_hour].copy()
    parts = patient_splits(a_primary, args.seed)
    audit = {'protocol': {
        'source': 'PhysioNet 2019 training_setA; B is external transfer evaluation',
        'outcome': 'Published shifted SepsisLabel at observation hour',
        'shifted_label_note': 'Labels turn positive ~6h BEFORE sepsis onset, then remain positive.',
        'onset_restriction': 'Retrospectively exclude rows at/after first-positive-hour+6; not a real-time filter.',
        'primary_hour': args.primary_hour, 'training_hours': hours,
        'primary_evaluation': 'Exactly one observation at fixed primary hour per patient',
        'data_leakage': 'Features from present/past only; no future values; no imputation fitted.',
        'seed': args.seed, 'split_fractions': RATIOS},
        'input_files': file_counts,
        'cohorts': {'A_all_hours': summarize(a), 'B_all_hours': summarize(b),
                    'A_primary': summarize(a_primary), 'B_primary': summarize(b_primary)},
        'splits': {}, 'warnings': []}
    for name, primary_part in parts.items():
        ids = set(primary_part.patient_id)
        multi_part = a[a.patient_id.isin(ids)].copy()
        primary_part.to_csv(args.out / f'A_{name}_primary.csv', index=False)
        multi_part.to_csv(args.out / f'A_{name}_multi.csv', index=False)
        audit['splits'][name] = {'primary': summarize(primary_part),
                                 'multi': summarize(multi_part)}
        if name in ('train', 'validation', 'source_test', 'conformal_calibration'):
            print(f'  A_{name}: {len(ids):,} patients; '
                  f'{int(primary_part.SepsisLabel.sum())} primary positives; '
                  f'{int(multi_part.SepsisLabel.sum())} multi-hour positive rows')

    for mode, df in [('primary', b_primary), ('multi', b)]:
        df.drop(columns='SepsisLabel').to_csv(args.out / f'B_{mode}_BLINDED.csv', index=False)
        df[['patient_id', 'landmark_hour', 'SepsisLabel']].to_csv(
            args.out / f'B_{mode}_LABELS_EVALUATION_ONLY.csv', index=False)

    pd.concat(exclusions, ignore_index=True).to_csv(args.out / 'excluded_patients.csv', index=False)
    feature_cols = [c for c in a.columns if c not in ('patient_id', 'hospital', 'landmark_hour', 'SepsisLabel')]
    missing = pd.DataFrame({'feature': feature_cols,
        'hospital_A_missing_percent': a[feature_cols].isna().mean().mul(100).round(2).to_numpy(),
        'hospital_B_missing_percent': b[feature_cols].isna().mean().mul(100).round(2).to_numpy()})
    missing.to_csv(args.out / 'missingness_report.csv', index=False)
    min_test_positives = min(int(parts[name].SepsisLabel.sum()) for name in
                             ('validation', 'conformal_calibration', 'source_test'))
    if min_test_positives < 50:
        audit['warnings'].append(
            'Fewer than 50 primary-hour positive cases in one or more validation/calibration/test sets. '
            'Subgroup and class-specific coverage will be highly uncertain; do not claim clinical reliability.')
    audit['warnings'].append(
        'Multi-hour rows from the same patient are correlated. Split, bootstrap, and evaluate by patient; '
        'primary-hour evaluation files support one-patient-one-prediction analysis.')
    audit['warnings'].append(
        'This is a retrospective pre-onset cohort; filtering by inferred onset uses outcome information. '
        'Real-time deployment needs a prospective eligibility strategy and external validation.')
    (args.out / 'data_audit_v2.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('\nDONE:', args.out.resolve())
    print('Read data_audit_v2.json BEFORE any model training.')
    for warning in audit['warnings']:
        print('WARNING:', warning)

if __name__ == '__main__':
    main()
