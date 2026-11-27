"""TRUSTPORT AI V3 -- read-only verification of processed datasets.

Run from the project root:
  python verify_data_v3.py --out ".\\data\\processed_v3"

Reads only already-created CSV/JSON files. Does not train, delete or rewrite data.
Exit code 0 = verification checks passed; nonzero = check failed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SPLITS = ('train', 'validation', 'probability_calibration', 'conformal_calibration', 'source_test')
MULTI_SPLITS = ('train', 'validation')
KEY = ['patient_id', 'landmark_hour']
META = {'patient_id', 'hospital', 'landmark_hour', 'SepsisLabel'}
BANNED = ('future_', 'time_to_sepsis', 'onset_hour', 'first_positive', 'label_', 'outcome_', 'target_')


def ensure(condition: bool, msg: str):
    if not condition:
        raise ValueError(msg)


def inspect_csv(path: Path, *, labeled: bool, hospital: str, primary_hour: int,
                allowed_hours: set[int], primary: bool, expected_features=None):
    ensure(path.is_file(), f'Missing file: {path}')
    header = pd.read_csv(path, nrows=0).columns.tolist()
    ensure(len(header) == len(set(header)), f'{path.name}: duplicate column names')
    required = set(KEY) | {'hospital'} | ({'SepsisLabel'} if labeled else set())
    ensure(required <= set(header), f'{path.name}: missing columns {sorted(required-set(header))}')
    ensure(('SepsisLabel' in header) == labeled, f'{path.name}: incorrect label visibility')
    features = [c for c in header if c not in META]
    ensure(bool(features), f'{path.name}: no model features')
    ensure(not any(any(t in c.lower() for t in BANNED) for c in features),
           f'{path.name}: suspicious future/outcome-derived feature names')
    if expected_features is not None:
        ensure(features == expected_features, f'{path.name}: inconsistent feature column order/schema')
    seen_keys, id_to_label, id_to_primary_row = set(), {}, {}
    ids = set()
    rows = positives = missing = values = 0
    numeric_errors = []
    for chunk in pd.read_csv(path, chunksize=4000, low_memory=False):
        ensure(chunk[KEY + ['hospital']].notna().all().all(), f'{path.name}: null row key/hospital')
        ensure(chunk['hospital'].astype(str).eq(hospital).all(), f'{path.name}: wrong hospital ID')
        hours_numeric = pd.to_numeric(chunk['landmark_hour'], errors='coerce')
        ensure(hours_numeric.notna().all() and (hours_numeric == hours_numeric.round()).all(),
               f'{path.name}: invalid landmark hour')
        hrs = hours_numeric.astype(int)
        ensure(hrs.isin(allowed_hours).all(), f'{path.name}: unexpected prediction hour(s)')
        if primary:
            ensure(hrs.eq(primary_hour).all(), f'{path.name}: non-primary hour in primary file')
        if labeled:
            y = pd.to_numeric(chunk['SepsisLabel'], errors='coerce')
            ensure(y.isin([0, 1]).all(), f'{path.name}: missing/nonbinary SepsisLabel')
            positives += int(y.sum())
        else:
            y = None
        for col in features:
            numeric = pd.to_numeric(chunk[col], errors='coerce')
            # Non-numeric strings must not be silently converted to missing values.
            bad = chunk[col].notna() & numeric.isna()
            if bad.any():
                numeric_errors.append(col)
            if numeric.notna().any():
                ensure(bool(numeric[numeric.notna()].map(math.isfinite).all()),
                       f'{path.name}: infinite numeric value in {col}')
            missing += int(numeric.isna().sum())
            values += len(numeric)
        ensure(not numeric_errors, f'{path.name}: non-numeric model feature(s): {sorted(set(numeric_errors))[:8]}')
        idvals = chunk['patient_id'].astype(str).tolist()
        keyvals = zip(idvals, hrs.tolist())
        for i, (pid, hr) in enumerate(keyvals):
            ensure((pid, hr) not in seen_keys, f'{path.name}: repeated patient/hour {pid}:{hr}')
            seen_keys.add((pid, hr))
            ids.add(pid)
            if primary and labeled:
                id_to_label[pid] = int(y.iloc[i])
            if hr == primary_hour and labeled:
                id_to_primary_row[pid] = int(y.iloc[i])
        rows += len(chunk)
    ensure(rows > 0, f'{path.name}: empty dataset')
    if primary:
        ensure(rows == len(ids), f'{path.name}: primary should contain one row per patient')
    return dict(name=path.name, rows=rows, ids=ids, keys=seen_keys,
                positives=positives, features=features,
                primary_labels=id_to_label, embedded_primary=id_to_primary_row,
                missing_pct=round(100*missing/values, 2) if values else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/processed_v3'))
    args = parser.parse_args()
    out = args.out
    audit_path = out / 'data_audit_v3.json'
    ensure(audit_path.exists(), f'Missing V3 audit: {audit_path}')
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    ensure(audit.get('status') == 'complete' and audit.get('protocol_version') == 3,
           'V3 audit does not say complete/protocol_version 3')
    primary_hour = int(audit['primary_hour'])
    allowed_hours = set(map(int, audit['modeling_hours']))
    ensure(primary_hour in allowed_hours, 'Primary hour missing from modeling hours')
    print(f'Checking {out.resolve()} | primary hour={primary_hour} | hours={sorted(allowed_hours)}', flush=True)

    manifest_path = out / 'A_split_manifest.csv'
    ensure(manifest_path.is_file(), f'Missing {manifest_path}')
    manifest = pd.read_csv(manifest_path)
    ensure({'patient_id','split','primary_label'} <= set(manifest.columns), 'Malformed split manifest')
    ensure(not manifest.patient_id.isna().any(), 'Null patient IDs in split manifest')
    ensure(not manifest.patient_id.duplicated().any(), 'Duplicate patient IDs in split manifest')
    ensure(manifest['split'].isin(SPLITS).all(), 'Unknown split in manifest')
    ensure(manifest['primary_label'].isin([0,1]).all(), 'Invalid primary labels in manifest')
    manifest_ids = {s:set(manifest.loc[manifest['split']==s,'patient_id'].astype(str)) for s in SPLITS}
    manifest_labels = dict(zip(manifest.patient_id.astype(str), manifest.primary_label.astype(int)))
    ensure(sum(map(len,manifest_ids.values())) == len(manifest), 'Manifest partitions overlap')

    feature_schema = None
    primary_info = {}
    for split in SPLITS:
        info = inspect_csv(out / f'A_{split}_primary.csv', labeled=True, hospital='A',
                           primary_hour=primary_hour, allowed_hours=allowed_hours, primary=True,
                           expected_features=feature_schema)
        feature_schema = info['features']
        ensure(info['ids'] == manifest_ids[split], f'{split}: primary IDs differ from manifest')
        for pid, label in info['primary_labels'].items():
            ensure(label == manifest_labels[pid], f'{split}: label disagrees with manifest for {pid}')
        audited = audit.get('splits', {}).get(split, {})
        ensure(info['rows'] == audited.get('patients'), f'{split}: patient count differs from audit')
        ensure(info['positives'] == audited.get('primary_positives'), f'{split}: positive count differs from audit')
        ensure(info['positives'] > 0, f'{split}: no positive primary-hour outcomes')
        primary_info[split] = info
        print(f'  {split:24s}: {info["rows"]:>6,d} patients; {info["positives"]:>4,d} positives; missing cells {info["missing_pct"]}%')

    for split in MULTI_SPLITS:
        info = inspect_csv(out / f'A_{split}_multi.csv', labeled=True, hospital='A',
                           primary_hour=primary_hour, allowed_hours=allowed_hours, primary=False,
                           expected_features=feature_schema)
        ensure(info['ids'] == primary_info[split]['ids'], f'{split}: multi patients differ from primary patients')
        for pid, label in info['embedded_primary'].items():
            ensure(label == manifest_labels[pid], f'{split}: multi primary label differs from manifest')
        ensure(len(info['embedded_primary']) == len(info['ids']), f'{split}: missing primary-hour rows in multi data')
        audited = audit.get('written_row_counts', {}).get(f'A_{split}_multi', {})
        ensure(info['rows'] == audited.get('rows'), f'{split}: multi row count differs from audit')
        ensure(info['positives'] == audited.get('positive_rows'), f'{split}: multi positive count differs from audit')
        print(f'  {split:24s}: {info["rows"]:>6,d} multi-hour rows; {info["positives"]:>4,d} positive rows')

    ensure(len(set().union(*(p['ids'] for p in primary_info.values()))) == len(manifest),
           'Patient overlap among source splits')
    b_ids_modes = {}
    for mode in ('primary', 'multi'):
        feats = inspect_csv(out / f'B_{mode}_BLINDED.csv', labeled=False, hospital='B',
                            primary_hour=primary_hour, allowed_hours=allowed_hours,
                            primary=mode=='primary', expected_features=feature_schema)
        labels_path = out / f'B_{mode}_LABELS_EVALUATION_ONLY.csv'
        ensure(labels_path.is_file(), f'Missing {labels_path}')
        keys, positive, label_rows = set(), 0, 0
        header = pd.read_csv(labels_path, nrows=0).columns.tolist()
        ensure(set(header) == {'patient_id','landmark_hour','SepsisLabel'},
               f'{labels_path.name}: label file has unexpected columns')
        for chunk in pd.read_csv(labels_path, chunksize=10000):
            ensure(chunk[KEY + ['SepsisLabel']].notna().all().all(), 'Missing Hospital B evaluation labels/keys')
            ensure(chunk['SepsisLabel'].isin([0,1]).all(), 'Invalid Hospital B labels')
            hrs = pd.to_numeric(chunk.landmark_hour, errors='coerce')
            ensure(hrs.notna().all() and hrs.isin(allowed_hours).all(), 'Invalid B label hours')
            newkeys = set(zip(chunk.patient_id.astype(str), hrs.astype(int)))
            ensure(len(newkeys) == len(chunk) and not(keys & newkeys), 'Repeated B label keys')
            keys.update(newkeys)
            positive += int(chunk.SepsisLabel.sum())
            label_rows += len(chunk)
        ensure(keys == feats['keys'], f'B {mode}: blinded features and evaluation labels do not have identical keys')
        ensure(label_rows == feats['rows'], f'B {mode}: unequal feature/label row counts')
        ensure(not (feats['ids'] & set(manifest_labels)), f'B {mode}: ID overlaps Hospital A')
        audited = audit['written_row_counts'].get(f'B_{mode}', {})
        ensure(feats['rows'] == audited.get('rows'), f'B {mode}: row count differs from audit')
        ensure(positive == audited.get('positive_rows'), f'B {mode}: positive count differs from audit')
        b_ids_modes[mode] = feats['ids']
        print(f'  Hospital B {mode:17s}: {feats["rows"]:>6,d} blinded rows; {positive:>4,d} evaluation positives')
    ensure(b_ids_modes['primary'] == b_ids_modes['multi'], 'Hospital B primary/multi patient IDs differ')
    ensure(len(manifest) == audit['hospital_a']['eligible_primary_patients'], 'A eligible count differs from audit')
    ensure(len(b_ids_modes['primary']) == audit['hospital_b']['eligible_primary_patients'], 'B eligible count differs from audit')
    print('\nPASS: V3 dataset checks passed (patient separation, schemas, labels and Hospital B blinding).')
    print('LIMITATIONS: This does not prove clinical correctness, absence of all leakage, or independent V3 test validity.')
    print('V3 retains post-onset positive hourly rows; V1 source test was already inspected.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, KeyError, OSError) as exc:
        print(f'\nFAIL: {exc}', file=sys.stderr)
        sys.exit(1)
