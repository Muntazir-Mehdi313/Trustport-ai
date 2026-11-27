"""TRUSTPORT V5: six-hour incident-sepsis risk-set construction (research only).

Runs from the existing TRUSTPORT project root. Reuses already verified V3
historical features and V3's Hospital A TRAIN patient partition. Reads ONLY
those patients' raw Hospital A ICULOS/SepsisLabel histories to define labels.
NEVER reads Hospital B, V3 test, or calibration datasets.

Important target definition:
  The challenge SepsisLabel is advanced about six hours relative to the
  challenge's sepsis onset. For the first positive label at hour s, define
  *estimated* onset = s+6 (not a verified clinical timestamp).
  At a prediction hour t, outcome=1 exactly if t < onset <= t+6.
  Discard t>=onset (post-onset) and require >=6h observed follow-up (last
  recorded ICU hour >= t+6) to avoid treating censored negatives as negative.
  Observations are at the 8 landmark hours ALREADY stored by V3, so this is
  a six-hour-snapshot experiment, NOT an hourly alarm system.

No future-derived information goes into the predictor features, but future
labels/follow-up are necessarily used to define retrospective training targets.
Exclude post-onset rows for the TARGET risk set is appropriate; do not claim
these retrospective cohorts represent prospectively ascertained sepsis onset.

Usage:
  python prepare_data_v5.py --source .\\data --v3 .\\data\\processed_v3 --out .\\data\\processed_v5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 6
EXPECTED_HOURS = [6, 12, 18, 24, 30, 36, 42, 48]


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_metadata(source: Path, ids: set[str]):
    root = source / 'training_setA'
    if not root.is_dir():
        raise FileNotFoundError(f'Missing Hospital A raw directory: {root}')
    metadata, exceptions = {}, []
    for i, pid in enumerate(sorted(ids), 1):
        if not pid.startswith('A_') or '/' in pid or '\\' in pid or '..' in pid:
            raise ValueError(f'Unsafe/non-Hospital-A patient_id: {pid!r}')
        path = root / f'{pid[2:]}.psv'
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, sep='|', usecols=['ICULOS', 'SepsisLabel'])
        hours = pd.to_numeric(df.ICULOS, errors='coerce').to_numpy(dtype=float)
        labels = pd.to_numeric(df.SepsisLabel, errors='coerce').to_numpy(dtype=float)
        if not len(hours) or not np.isfinite(hours).all() or not np.allclose(hours, np.round(hours)):
            raise ValueError(f'{pid}: non-integer or non-finite ICU hours')
        if not np.all(np.diff(hours) > 0) or not np.isin(labels, [0, 1]).all():
            raise ValueError(f'{pid}: invalid ICU hour order or binary labels')
        if np.any(np.diff(labels) < 0):
            raise ValueError(f'{pid}: positive label reverts to zero')
        pos_indices = np.flatnonzero(labels == 1)
        first_shifted = int(hours[pos_indices[0]]) if len(pos_indices) else None
        metadata[pid] = {'last_hour': int(hours[-1]),
                         'first_shifted': first_shifted,
                         'onset_est': first_shifted + HORIZON if first_shifted is not None else None,
                         'hours': set(hours.astype(int).tolist()),
                         'labels': dict(zip(hours.astype(int).tolist(), labels.astype(int).tolist()))}
        if i % 2500 == 0:
            print(f'  Indexed {i:,}/{len(ids):,} Hospital A training histories', flush=True)
    return metadata


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--source', type=Path, default=Path('data'))
    pa.add_argument('--v3', type=Path, default=Path('data/processed_v3'))
    pa.add_argument('--out', type=Path, default=Path('data/processed_v5'))
    args = pa.parse_args()
    if args.out.resolve() in (args.v3.resolve(), args.source.resolve()):
        pa.error('Choose an output directory separate from raw source and V3 data')
    if args.out.exists() and any(args.out.iterdir()):
        pa.error(f'Output directory not empty: {args.out}. Preserve old outputs; use a new empty --out.')

    audit_v3 = args.v3 / 'data_audit_v3.json'
    if not audit_v3.exists() or json.loads(audit_v3.read_text()).get('status') != 'complete':
        raise ValueError('V3 audit not complete. Verify V3 data before this step.')
    split_file = args.v3 / 'A_split_manifest.csv'
    raw_file = args.v3 / 'A_train_multi.csv'
    if not split_file.is_file() or not raw_file.is_file():
        raise FileNotFoundError('Missing V3 train multi or patient split manifest')

    split_df = pd.read_csv(split_file)
    if not {'patient_id', 'split'}.issubset(split_df.columns) or split_df.patient_id.duplicated().any():
        raise ValueError('Invalid or duplicate entries in V3 patient split manifest')
    train_ids = set(split_df.loc[split_df['split'] == 'train', 'patient_id'].astype(str))
    if not train_ids:
        raise ValueError('No training patients in V3 manifest')
    print('TRUSTPORT V5 — six-hour event horizon, V3 TRAIN patients only.', flush=True)
    print('Indexing raw Hospital A TRAIN patient timing/labels (never as features)...', flush=True)
    meta = load_metadata(args.source, train_ids)

    args.out.mkdir(parents=True, exist_ok=True)
    outfile = args.out / 'A_train_event6h.csv'
    temp = args.out / 'A_train_event6h.csv.tmp'
    counters = Counter()
    seen = set()
    patients_with_positive = set()
    feature_names = None
    discarded = Counter()
    original_positive_disagree = 0
    try:
        with temp.open('w', encoding='utf8', newline='') as fh:
            writer = None
            for chunk in pd.read_csv(raw_file, chunksize=5000, low_memory=False):
                needed = {'patient_id', 'hospital', 'landmark_hour', 'SepsisLabel'}
                if not needed.issubset(chunk.columns):
                    raise ValueError('V3 training data missing required columns')
                if feature_names is None:
                    feature_names = [c for c in chunk.columns if c not in needed]
                    if not feature_names:
                        raise ValueError('No V3 model features')
                    suspicious = ('future_', 'first_positive', 'onset_', 'label_', 'target_',
                                  'time_to_sepsis', 'sepsislabel')
                    bad = [c for c in feature_names if any(x in c.lower() for x in suspicious)]
                    if bad:
                        raise ValueError('Leakage-suspicious feature names: ' + repr(bad))
                    writer = csv.DictWriter(fh, fieldnames=['patient_id', 'landmark_hour', 'SepsisLabel'] + feature_names)
                    writer.writeheader()
                for row in chunk.to_dict('records'):
                    pid = str(row['patient_id'])
                    if pid not in train_ids or pid not in meta or row['hospital'] != 'A':
                        raise ValueError('V3 training CSV contains nontraining/Hospital-B patient')
                    t = int(row['landmark_hour'])
                    if float(row['landmark_hour']) != t or t not in EXPECTED_HOURS:
                        raise ValueError('Unexpected modeling hour: ' + str(row['landmark_hour']))
                    if (pid, t) in seen:
                        raise ValueError(f'Duplicate V3 patient-hour {pid} {t}')
                    seen.add((pid, t))
                    m = meta[pid]
                    if t not in m['hours'] or m['labels'][t] != int(row['SepsisLabel']):
                        raise ValueError(f'Source/V3 label mismatch for {pid} at {t}')
                    counters['input_rows'] += 1
                    if m['last_hour'] < t + HORIZON:
                        discarded['insufficient_6h_observed_followup'] += 1
                        continue
                    if m['onset_est'] is not None and t >= m['onset_est']:
                        discarded['at_or_after_inferred_onset'] += 1
                        continue
                    target = int(m['onset_est'] is not None and t < m['onset_est'] <= t + HORIZON)
                    if int(row['SepsisLabel']) != target:
                        original_positive_disagree += 1
                    record = {'patient_id': pid, 'landmark_hour': t, 'SepsisLabel': target}
                    record.update({f: row[f] for f in feature_names})
                    writer.writerow({k: ('' if pd.isna(v) else v) for k, v in record.items()})
                    counters['retained_rows'] += 1
                    counters['positive_rows'] += target
                    if target:
                        patients_with_positive.add(pid)
        if not seen or not counters['retained_rows']:
            raise RuntimeError('No V5 training rows generated')
        if counters['positive_rows'] < 30:
            raise RuntimeError(f'Only {counters["positive_rows"]} event rows; verify horizon and follow-up policy')
        os.replace(temp, outfile)
    except Exception:
        temp.unlink(missing_ok=True)
        raise

    manifest = {
        'status': 'complete', 'protocol': 'TRUSTPORT incident event-in-next-6h at sparse V3 landmarks',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'PhysioNet 2019 official shifted SepsisLabel, estimated onset = first positive hour + 6',
        'followup_rule': 'Require ICU last observed hour >= prediction hour + 6 (both classes)',
        'post_onset_rule': 'Exclude prediction hour >= estimated onset',
        'feature_rule': 'Reuse V3 past/current-only features. No imputation or future-derived feature fields.',
        'data_scope': 'Hospital A training patients only. No Hospital B, source test, or calibration datasets loaded.',
        'training_patients': len(train_ids),
        'raw_v3_rows': int(counters['input_rows']),
        'retained_rows': int(counters['retained_rows']),
        'positive_rows': int(counters['positive_rows']),
        'positive_patients': len(patients_with_positive),
        'eligible_patients': len(set(pid for pid, t in seen if meta[pid]['last_hour'] >= t+HORIZON
                                      and (meta[pid]['onset_est'] is None or t < meta[pid]['onset_est']))),
        'discarded_rows': dict(discarded),
        'mismatches_between_original_shifted_label_and_v5_target': original_positive_disagree,
        'feature_count': len(feature_names),
        'input_v3_train_sha256': checksum(raw_file),
        'input_v3_split_sha256': checksum(split_file),
        'output_sha256': checksum(outfile),
        'limitations': [
            'Estimated onset is constructed from Challenge shifted labels; NOT independently verified clinical onset.',
            'Censoring patients without full observed six-hour follow-up changes cohort composition.',
            'Six-hour-spaced landmarks may miss otherwise valid early-warning opportunities.',
            'All development-only. V1/V3 source test was previously inspected; no new independent final holdout.',
            'Do not infer clinical safety or make medical decisions from this research prototype.',
            'Do not upload patient-level files to a public repository.'
        ]
    }
    tmp = args.out / 'data_audit_v5.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf8')
    os.replace(tmp, args.out / 'data_audit_v5.json')
    print(f'DONE: {counters["retained_rows"]:,} risk-set rows, '
          f'{counters["positive_rows"]:,} event rows, {len(patients_with_positive):,} event patients', flush=True)
    print('Excluded:', dict(discarded), flush=True)
    print('Saved:', outfile.resolve(), flush=True)
    print('Review data_audit_v5.json BEFORE training. No Hospital B/test data used.', flush=True)


if __name__ == '__main__':
    main()
