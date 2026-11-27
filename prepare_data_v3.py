"""TRUSTPORT AI: V3 data preparation for PhysioNet 2019 (research only).

V3 changes from V2:
  * Keep the official six-hour-shifted SepsisLabel as-is.
  * NO filtering based on inferred FUTURE sepsis onset (V2 selection bias).
  * Use preselected ICU landmark hours for modeling and a single primary hour
    for patient-level validation, calibration, and source/target comparisons.
  * Split Hospital A patients, NEVER hourly rows, into disjoint partitions.
  * Preserve missingness indicators and historical feature values. No imputation.
  * Keep Hospital B entirely separate and write its labels separately.
  * Stream output patient-by-patient to avoid keeping a large feature table in RAM.

Scientific limitation: a positive shifted label in later ICU hours may occur
AFTER clinical onset. Therefore multi-hour training does not represent a pure
'new sepsis in six hours' cohort. Primary-hour evaluation is also a fixed-time
cohort, not a clinical prospective validation. Do not deploy clinically.

Example (PowerShell, project root):
  python prepare_data_v3.py --source .\\data --out .\\data\\processed_v3

Requirements: Python 3.10+, numpy, pandas, scikit-learn.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
SPLITS = ['train', 'validation', 'probability_calibration',
          'conformal_calibration', 'source_test']
RATIOS = {'train': 0.55, 'validation': 0.15,
          'probability_calibration': 0.10, 'conformal_calibration': 0.10,
          'source_test': 0.10}


def feature_columns() -> list[str]:
    cols = ['patient_id', 'hospital', 'landmark_hour', 'SepsisLabel']
    for name in INPUTS:
        cols.extend([f'{name}_current', f'{name}_last',
                     f'{name}_observed_now', f'{name}_ever_observed',
                     f'{name}_hours_since_last'])
    for name in VITALS:
        cols.extend([f'{name}_mean_6h', f'{name}_min_6h', f'{name}_max_6h',
                     f'{name}_delta_6h'])
    cols.extend(['labs_observed_now', 'labs_observed_ever',
                 'labs_missing_now', 'hours_available'])
    return cols


def locate(root: Path, name: str) -> Path:
    candidates = ([root] if root.name == name else [])
    candidates.extend(p for p in root.rglob(name) if p.is_dir())
    candidates = sorted(set(candidates), key=lambda p: len(p.parts))
    for p in candidates:
        if next(p.glob('*.psv'), None):
            return p
    raise FileNotFoundError(f'Cannot find {name} with .psv files inside {root}')


def read_patient(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep='|', usecols=columns,
                     na_values=['NaN', 'nan', ''], low_memory=False)
    if df.empty:
        raise ValueError('empty_patient_file')
    if columns is None:
        if set(df.columns) != set(EXPECTED):
            raise ValueError('wrong_columns')
        df = df[EXPECTED]
    elif set(df.columns) != set(columns):
        raise ValueError('wrong_columns')
    df = df.apply(pd.to_numeric, errors='coerce')
    times = df['ICULOS'].to_numpy(dtype=float)
    y = df['SepsisLabel'].to_numpy(dtype=float)
    if (not np.isfinite(times).all() or
        not np.allclose(times, np.round(times)) or
        np.any(np.diff(times) <= 0) or
        not np.isin(y, (0, 1)).all()):
        raise ValueError('invalid_hours_or_labels')
    if np.any(np.diff(y) < 0):
        raise ValueError('label_changed_from_1_to_0')
    return df


def patient_index(folder: Path, hospital: str, primary_hour: int):
    """Read only timing and labels; DO NOT use later labels as model features."""
    meta, errors = [], []
    files = sorted(folder.glob('*.psv'))
    for n, path in enumerate(files, 1):
        pid = f'{hospital}_{path.stem}'
        try:
            df = read_patient(path, ['ICULOS', 'SepsisLabel'])
            p = df.loc[df['ICULOS'].eq(primary_hour), 'SepsisLabel']
            if len(p) != 1:
                raise ValueError('no_unique_primary_hour')
            meta.append({'patient_id': pid, 'file': str(path),
                         'primary_label': int(p.iloc[0]),
                         'ever_positive': int(df['SepsisLabel'].max()),
                         'first_positive_hour': (float(df.loc[df.SepsisLabel.eq(1), 'ICULOS'].iloc[0])
                                                 if df.SepsisLabel.eq(1).any() else None)})
        except Exception as exc:
            errors.append({'patient_id': pid, 'reason': str(exc)[:180]})
        if n % 5000 == 0:
            print(f'  Hospital {hospital} indexed {n:,}/{len(files):,}', flush=True)
    if not meta:
        raise RuntimeError(f'No eligible Hospital {hospital} patients found')
    ids = [m['patient_id'] for m in meta]
    if len(ids) != len(set(ids)):
        raise RuntimeError('Duplicate patient IDs')
    return meta, errors, len(files)


def split_primary_patients(a_meta: list[dict], seed: int) -> dict[str, str]:
    labels = [r['primary_label'] for r in a_meta]
    if min(Counter(labels).values()) < 50:
        raise ValueError('Too few primary-hour positive patients for 5-way splits')
    # Stratification uses PRIMARY label solely to balance splits, never as a feature.
    def spl(rows, frac):
        y = [r['primary_label'] for r in rows]
        return train_test_split(rows, test_size=frac, stratify=y,
                                random_state=seed)
    tr, rest = spl(a_meta, .45)
    rest, val = spl(rest, 1 / 3)
    rest, prob = spl(rest, 1 / 3)
    conf, test = spl(rest, .5)
    parts = dict(train=tr, validation=val, probability_calibration=prob,
                 conformal_calibration=conf, source_test=test)
    assignment = {}
    for name, rows in parts.items():
        for m in rows:
            if m['patient_id'] in assignment:
                raise RuntimeError('PATIENT OVERLAP ACROSS SPLITS')
            assignment[m['patient_id']] = name
    if len(assignment) != len(a_meta):
        raise RuntimeError('Missing split assignments')
    return assignment


def record_at(df: pd.DataFrame, index: int, patient_id: str, hospital: str) -> dict:
    """Only the current row and PREVIOUS rows are used for features."""
    t = float(df['ICULOS'].iloc[index])
    history = df.iloc[:index + 1]
    current = df.iloc[index]
    out = {'patient_id': patient_id, 'hospital': hospital,
           'landmark_hour': int(t), 'SepsisLabel': int(current['SepsisLabel'])}
    for col in INPUTS:
        s = history[col]
        valid = s.last_valid_index()
        present = pd.notna(current[col])
        out[f'{col}_current'] = current[col]
        out[f'{col}_last'] = s.loc[valid] if valid is not None else np.nan
        out[f'{col}_observed_now'] = int(present)
        out[f'{col}_ever_observed'] = int(valid is not None)
        out[f'{col}_hours_since_last'] = (t - float(history.loc[valid, 'ICULOS'])
                                          if valid is not None else np.nan)
    # True six-ICU-hour history, not six arbitrary observed rows.
    recent = history.loc[history.ICULOS.ge(t - 5)]
    for col in VITALS:
        arr = recent[col].dropna().to_numpy(dtype=float)
        out[f'{col}_mean_6h'] = float(arr.mean()) if arr.size else np.nan
        out[f'{col}_min_6h'] = float(arr.min()) if arr.size else np.nan
        out[f'{col}_max_6h'] = float(arr.max()) if arr.size else np.nan
        out[f'{col}_delta_6h'] = float(arr[-1] - arr[0]) if arr.size >= 2 else np.nan
    count_now = sum(out[f'{name}_observed_now'] for name in LABS)
    out['labs_observed_now'] = count_now
    out['labs_observed_ever'] = sum(out[f'{name}_ever_observed'] for name in LABS)
    out['labs_missing_now'] = len(LABS) - count_now
    out['hours_available'] = len(history)
    return out


class Writers:
    def __init__(self, out: Path):
        self.handles = []
        self.writers = {}
        columns = feature_columns()
        for split in SPLITS:
            for kind in (['multi', 'primary'] if split in ('train', 'validation')
                         else ['primary']):
                self._open(out / f'A_{split}_{kind}.csv', columns)
        # Blinded hospital B features; B labels stored as separate evaluation-only files.
        bcols = [c for c in columns if c != 'SepsisLabel']
        self._open(out / 'B_multi_BLINDED.csv', bcols)
        self._open(out / 'B_primary_BLINDED.csv', bcols)
        for kind in ['multi', 'primary']:
            self._open(out / f'B_{kind}_LABELS_EVALUATION_ONLY.csv',
                       ['patient_id', 'landmark_hour', 'SepsisLabel'])
        self._open(out / 'A_split_manifest.csv',
                   ['patient_id', 'split', 'primary_label'])
        self._open(out / 'excluded_patients.csv', ['patient_id', 'reason'])

    def _open(self, path: Path, columns: list[str]):
        f = path.open('w', newline='', encoding='utf-8')
        self.handles.append(f)
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        self.writers[path.name] = w

    def write(self, name: str, row: dict):
        # Convert NaNs to blank cells. Imputation belongs to training pipeline.
        cleaned = {key: ('' if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                         else v) for key, v in row.items()}
        self.writers[name].writerow(cleaned)

    def close(self):
        for f in self.handles:
            f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('data'))
    ap.add_argument('--out', type=Path, default=Path('data/processed_v3'))
    ap.add_argument('--primary-hour', type=int, default=6)
    ap.add_argument('--hours', type=int, nargs='+',
                    default=[6, 12, 18, 24, 30, 36, 42, 48])
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    if args.primary_hour < 1 or not args.hours or min(args.hours) < 1:
        ap.error('ICU hours must be positive integers')
    hours = sorted(set(args.hours + [args.primary_hour]))
    if args.out.resolve() == args.source.resolve():
        ap.error('--out cannot equal --source')
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f'Output folder is not empty: {args.out}. Use a NEW --out folder.')
    root_a = locate(args.source, 'training_setA')
    root_b = locate(args.source, 'training_setB')
    print('TRUSTPORT V3: original shifted labels; no future-onset eligibility filter.', flush=True)
    print(f'Modeling hours: {hours}; primary evaluation hour: {args.primary_hour}', flush=True)
    print('Index Hospital A...', flush=True)
    a, ea, count_a = patient_index(root_a, 'A', args.primary_hour)
    print('Index Hospital B...', flush=True)
    b, eb, count_b = patient_index(root_b, 'B', args.primary_hour)
    assignments = split_primary_patients(a, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    writers = Writers(args.out)
    counts = defaultdict(Counter)
    missing = Counter()
    # Track missing original feature values at PRIMARY hour, by hospital.
    missing_n = Counter()
    primary_n = Counter()
    post_onset = Counter()
    failures = list(ea) + list(eb)
    try:
        for m in a:
            writers.write('A_split_manifest.csv', {'patient_id': m['patient_id'],
                                                      'split': assignments[m['patient_id']],
                                                      'primary_label': m['primary_label']})
        for j, (hospital, metas) in enumerate([('A', a), ('B', b)]):
            print(f'Building Hospital {hospital} features...', flush=True)
            for n, m in enumerate(metas, 1):
                pid = m['patient_id']
                try:
                    df = read_patient(Path(m['file']))
                    split = assignments.get(pid) if hospital == 'A' else None
                    has_primary = False
                    for row_index, hour in enumerate(df['ICULOS'].to_numpy()):
                        if int(hour) not in hours:
                            continue
                        record = record_at(df, row_index, pid, hospital)
                        if int(hour) == args.primary_hour:
                            has_primary = True
                            for col in INPUTS:
                                missing_n[(hospital, col)] += int(pd.isna(record[col + '_current']))
                            primary_n[hospital] += 1
                        if m['first_positive_hour'] is not None and hour >= m['first_positive_hour'] + 6:
                            post_onset[hospital] += 1  # Audit only; NOT a model feature/filter.
                        if hospital == 'A':
                            if split in ('train', 'validation'):
                                writers.write(f'A_{split}_multi.csv', record)
                                counts[f'A_{split}_multi']['rows'] += 1
                                counts[f'A_{split}_multi']['positive_rows'] += record['SepsisLabel']
                            if int(hour) == args.primary_hour:
                                writers.write(f'A_{split}_primary.csv', record)
                                counts[f'A_{split}_primary']['rows'] += 1
                                counts[f'A_{split}_primary']['positive_rows'] += record['SepsisLabel']
                        else:
                            writers.write('B_multi_BLINDED.csv', record)
                            writers.write('B_multi_LABELS_EVALUATION_ONLY.csv', record)
                            counts['B_multi']['rows'] += 1
                            counts['B_multi']['positive_rows'] += record['SepsisLabel']
                            if int(hour) == args.primary_hour:
                                writers.write('B_primary_BLINDED.csv', record)
                                writers.write('B_primary_LABELS_EVALUATION_ONLY.csv', record)
                                counts['B_primary']['rows'] += 1
                                counts['B_primary']['positive_rows'] += record['SepsisLabel']
                    if not has_primary:
                        raise ValueError('primary_hour_disappeared_during_feature_pass')
                except Exception as exc:
                    # Fail closed: partial outputs must never be mistaken for valid datasets.
                    raise RuntimeError(f'V3 failed on {pid}: {exc}') from exc
                if n % 5000 == 0:
                    print(f'  Hospital {hospital}: features for {n:,}/{len(metas):,}', flush=True)
        for item in failures:
            writers.write('excluded_patients.csv', item)
    finally:
        writers.close()

    # Audit primary patient counts, split membership, and label counts.
    split_stats = {}
    for s in SPLITS:
        subset = [m for m in a if assignments[m['patient_id']] == s]
        split_stats[s] = {'patients': len(subset),
                          'primary_positives': sum(m['primary_label'] for m in subset),
                          'primary_negatives': sum(1 - m['primary_label'] for m in subset)}
    miss_rows = []
    for col in INPUTS:
        miss_rows.append({'feature': col,
                          'A_primary_missing_percent': round(100 * missing_n[('A', col)] / max(1, primary_n['A']), 2),
                          'B_primary_missing_percent': round(100 * missing_n[('B', col)] / max(1, primary_n['B']), 2)})
    pd.DataFrame(miss_rows).to_csv(args.out / 'missingness_report.csv', index=False)
    summary = {
        'status': 'complete', 'protocol_version': 3,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'PhysioNet/Computing in Cardiology Challenge 2019 A and B',
        'primary_hour': args.primary_hour, 'modeling_hours': hours,
        'seed': args.seed, 'split_fractions': RATIOS,
        'hospital_a': {'raw_files': count_a, 'eligible_primary_patients': len(a),
                       'ever_positive_patients': sum(m['ever_positive'] for m in a),
                       'primary_positive_patients': sum(m['primary_label'] for m in a)},
        'hospital_b': {'raw_files': count_b, 'eligible_primary_patients': len(b),
                       'ever_positive_patients': sum(m['ever_positive'] for m in b),
                       'primary_positive_patients': sum(m['primary_label'] for m in b)},
        'splits': split_stats, 'written_row_counts': dict(counts),
        'excluded_patient_files': {'A': len(ea), 'B': len(eb)},
        'estimated_post_onset_modeling_rows_AUDIT_ONLY': dict(post_onset),
        'warnings': [
            'Only research use; not clinically validated.',
            'V3 does not exclude rows using future sepsis onset, avoiding V2 retrospective selection filter.',
            'Official shifted positive label persists after onset: later positive training rows can be post-onset. This is NOT exclusively a first-warning cohort.',
            'One fixed-hour prediction per patient is used for primary source and target evaluation.',
            'Hospital B labels never enter model training or model selection.',
            'No imputation, calibration, scaling, thresholding, or model training here.',
            'V1 source-test findings have already been inspected. These new splits are NOT an independent untouched external test.',
            'Check positive cases per calibration/test split before claiming class-specific coverage.',
            'Do not publish patient-level CSV data or their Git history.'
        ]
    }
    tmp = args.out / 'data_audit_v3.json.tmp'
    tmp.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    os.replace(tmp, args.out / 'data_audit_v3.json')
    print('\nDONE. Outputs:', args.out.resolve())
    print('Read data_audit_v3.json and confirm counts BEFORE training.')
    print('TRAINER NOTE: V1 train_sepsis_model.py is not yet a V3 trainer; do not reuse old checkpoints.')
    print('WARNING: This is not a clinically validated early-warning model.')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. V3 output is incomplete; use a fresh --out folder to rerun.', file=sys.stderr)
        sys.exit(130)
