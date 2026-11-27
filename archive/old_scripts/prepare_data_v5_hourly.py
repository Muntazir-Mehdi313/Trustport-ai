"""TRUSTPORT V5 hourly extension (research only; NOT clinically validated).

Uses ONLY Hospital A patients in the verified V3 TRAIN split; NEVER reads B,
source test, or calibration data. At each observed ICU hour 6..48, creates
causal clinical history features matching prepare_data_v3.py, and a binary
label for estimated onset in (current_hour, current_hour+6].

PhysioNet 2019 shifted-label first positive hour s gives estimated onset s+6.
This onset is inferred from challenge labels, not clinically adjudicated.
The dataset REQUIRES >=6 hours of observed future follow-up for both classes,
which is retrospective cohort selection and may bias prospective claims.

Patient-batch CSV shards are saved atomically and safely resumed. On completion,
shards are merged to A_train_event6h.csv; the data remain development-only.

Example:
  python prepare_data_v5_hourly.py --source .\\data --v3 .\\data\\processed_v3 --out .\\data\\processed_v5_hourly --max-batches 2
  python prepare_data_v5_hourly.py --source .\\data --v3 .\\data\\processed_v3 --out .\\data\\processed_v5_hourly
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_data_v3 import INPUTS, VITALS, LABS, feature_columns, read_patient

HORIZON = 6
EXCLUDE = {'patient_id', 'hospital', 'landmark_hour', 'SepsisLabel'}
FEATURES = [c for c in feature_columns() if c not in EXCLUDE]
FIELDS = ['patient_id', 'landmark_hour', 'SepsisLabel'] + FEATURES


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: dict):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(tmp, path)


def patient_rows(path: Path, pid: str, first_hour: int, last_hour: int):
    df = read_patient(path)
    t_all = df['ICULOS'].to_numpy(dtype=np.int32)
    y_all = df['SepsisLabel'].to_numpy(dtype=np.int32)
    positive = np.flatnonzero(y_all == 1)
    first_shifted = int(t_all[positive[0]]) if len(positive) else None
    onset = first_shifted + HORIZON if first_shifted is not None else None
    observed_last = int(t_all[-1])
    raw = {c: df[c].to_numpy(dtype=float) for c in INPUTS}
    last_values = {c: np.nan for c in INPUTS}
    last_times = {c: None for c in INPUTS}
    seen_n = 0
    counts = Counter()
    written = []
    for idx, t in enumerate(t_all):
        t = int(t)
        seen_n += 1
        # Advance feature history at every preceding hour, including hours
        # outside the selected prediction window.
        for c in INPUTS:
            value = raw[c][idx]
            if np.isfinite(value):
                last_values[c] = value
                last_times[c] = t
        if t < first_hour or t > last_hour:
            continue
        counts['candidate_hour_rows'] += 1
        if observed_last < t + HORIZON:
            counts['excluded_insufficient_followup'] += 1
            continue
        if onset is not None and t >= onset:
            counts['excluded_at_or_after_onset'] += 1
            continue
        target = int(onset is not None and t < onset <= t + HORIZON)
        r = {'patient_id': pid, 'landmark_hour': t, 'SepsisLabel': target}
        for c in INPUTS:
            val = raw[c][idx]
            last = last_values[c]
            lt = last_times[c]
            r[f'{c}_current'] = val
            r[f'{c}_last'] = last
            r[f'{c}_observed_now'] = int(np.isfinite(val))
            r[f'{c}_ever_observed'] = int(lt is not None)
            r[f'{c}_hours_since_last'] = float(t-lt) if lt is not None else np.nan
        hist_ix = np.flatnonzero((t_all[:idx + 1] >= t - 5) & (t_all[:idx + 1] <= t))
        for c in VITALS:
            vals = raw[c][hist_ix]
            vals = vals[np.isfinite(vals)]
            r[f'{c}_mean_6h'] = float(np.mean(vals)) if len(vals) else np.nan
            r[f'{c}_min_6h'] = float(np.min(vals)) if len(vals) else np.nan
            r[f'{c}_max_6h'] = float(np.max(vals)) if len(vals) else np.nan
            r[f'{c}_delta_6h'] = float(vals[-1] - vals[0]) if len(vals) > 1 else np.nan
        r['labs_observed_now'] = sum(r[f'{c}_observed_now'] for c in LABS)
        r['labs_observed_ever'] = sum(r[f'{c}_ever_observed'] for c in LABS)
        r['labs_missing_now'] = len(LABS)-r['labs_observed_now']
        r['hours_available'] = seen_n
        if set(r) != set(FIELDS):
            raise RuntimeError(f'Feature mismatch: {set(FIELDS)^set(r)}')
        written.append(r)
        counts['retained_rows'] += 1
        counts['positive_rows'] += target
    if counts['positive_rows'] > 0:
        counts['positive_patients'] += 1
    if counts['retained_rows'] > 0:
        counts['eligible_patients'] += 1
    return written, counts


def batch_path(out: Path, number: int):
    return out/'shards'/f'batch_{number:05d}.csv'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('data'))
    ap.add_argument('--v3', type=Path, default=Path('data/processed_v3'))
    ap.add_argument('--out', type=Path, default=Path('data/processed_v5_hourly'))
    ap.add_argument('--first-hour', type=int, default=6)
    ap.add_argument('--last-hour', type=int, default=48)
    ap.add_argument('--batch-size', type=int, default=250)
    ap.add_argument('--max-batches', type=int, default=0,
                    help='Limit newly processed batches this session; 0 = all')
    args = ap.parse_args()
    if not (1 <= args.first_hour <= args.last_hour) or args.batch_size < 1 or args.max_batches < 0:
        ap.error('Invalid hours/batch-size/max-batches')
    if args.out.resolve() in (args.v3.resolve(), args.source.resolve()) or args.out.resolve() == Path.cwd().resolve():
        ap.error('Output must be a separate directory')
    manifest_file = args.v3/'A_split_manifest.csv'
    audit_file = args.v3/'data_audit_v3.json'
    if not manifest_file.is_file() or not audit_file.is_file():
        raise FileNotFoundError('Missing verified V3 patient split manifest or audit')
    audit = json.loads(audit_file.read_text(encoding='utf-8'))
    if audit.get('status') != 'complete':
        raise RuntimeError('V3 audit incomplete')
    split = pd.read_csv(manifest_file, dtype={'patient_id': str})
    if split.patient_id.duplicated().any():
        raise ValueError('Duplicate split-manifest patient IDs')
    ids = sorted(split.loc[split['split'].eq('train'),'patient_id'].tolist())
    if not ids:
        raise RuntimeError('No train patients')
    if not all(re.fullmatch(r'A_[A-Za-z0-9_-]+', x) for x in ids):
        raise ValueError('Unsafe/non-A training IDs in split manifest')
    root = args.source/'training_setA'
    if not root.is_dir():
        raise FileNotFoundError(root)
    expected = {'code_version': 1, 'v3_split_sha256': sha256(manifest_file),
                'first_hour': args.first_hour, 'last_hour': args.last_hour,
                'batch_size': args.batch_size, 'patient_count':len(ids),
                'columns':FIELDS, 'horizon_hours':HORIZON}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'shards').mkdir(exist_ok=True)
    state_file = args.out/'hourly_config.json'
    if state_file.exists():
        if json.loads(state_file.read_text(encoding='utf-8')) != expected:
            raise RuntimeError('V5 HOURLY CONFIG CHANGED: use a NEW --out directory.')
    else:
        if list((args.out/'shards').iterdir()) or (args.out/'A_train_event6h.csv').exists():
            raise RuntimeError('Preexisting untracked results: choose new --out')
        write_json_atomic(state_file, expected)
    done_file = args.out/'data_audit_v5_hourly.json'
    if done_file.exists() and (args.out/'A_train_event6h.csv').exists():
        print('COMPLETE already. No work repeated:', args.out.resolve())
        return
    n_batches = (len(ids)+args.batch_size-1)//args.batch_size
    new = 0
    for bi in range(n_batches):
        dest = batch_path(args.out, bi)
        stats_file = dest.with_suffix('.json')
        if dest.exists() and stats_file.exists():
            continue
        if dest.exists() != stats_file.exists():
            raise RuntimeError(f'Incomplete batch pair: {dest}. Inspect before retrying.')
        tmp = dest.with_suffix('.csv.tmp')
        tally = Counter()
        try:
            with tmp.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                these = ids[bi*args.batch_size:(bi+1)*args.batch_size]
                for pid in these:
                    path = root/(pid[2:]+'.psv')
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    rows, counts = patient_rows(path, pid, args.first_hour, args.last_hour)
                    tally.update(counts)
                    tally['processed_patients'] += 1
                    for r in rows:
                        w.writerow({k: ('' if pd.isna(v) else v) for k,v in r.items()})
            os.replace(tmp, dest)
            write_json_atomic(stats_file, dict(tally))
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        new += 1
        print(f'  Batch {bi+1}/{n_batches}: {len(these)} patients; '
              f'{tally["retained_rows"]:,} rows; {tally["positive_rows"]} positive. Checkpoint saved.', flush=True)
        if args.max_batches and new >= args.max_batches:
            print(f'SESSION LIMIT: {new} new batches. Repeat command to resume.',flush=True)
            return
    print('Merging checkpointed patient batches...',flush=True)
    result = args.out/'A_train_event6h.csv'
    tmp = args.out/'A_train_event6h.csv.tmp'
    grand = Counter()
    try:
        with tmp.open('w', newline='', encoding='utf-8') as out_f:
            header = ','.join(FIELDS)+'\n'
            out_f.write(header)
            for bi in range(n_batches):
                path = batch_path(args.out,bi)
                stats_file=path.with_suffix('.json')
                if not path.is_file() or not stats_file.is_file():
                    raise RuntimeError('Cannot merge incomplete batch '+str(bi))
                with path.open('r', encoding='utf-8') as fh:
                    if fh.readline().strip() != header.strip():
                        raise ValueError('Inconsistent shard header: '+str(path))
                    for line in fh:
                        out_f.write(line)
                grand.update(json.loads(stats_file.read_text(encoding='utf-8')))
        if grand['processed_patients'] != len(ids):
            raise RuntimeError('Patient count mismatch')
        if grand['retained_rows'] < 1000 or grand['positive_rows'] < 50:
            raise RuntimeError('Insufficient generated observations: inspect config and sources')
        os.replace(tmp,result)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    report = {'status':'complete','protocol':'V5 incident sepsis next-6h; hourly observed snapshots',
              'data_scope':'V3 Hospital A TRAIN patients only',
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'first_hour':args.first_hour,'last_hour':args.last_hour,
              'horizon_hours':HORIZON, 'source_first_positive_shifted_plus_6':'estimated onset',
              'retained_rows':grand['retained_rows'],
              'positive_rows':grand['positive_rows'],
              'positive_patients':grand['positive_patients'],
              'eligible_patients':grand['eligible_patients'],
              'training_patients':len(ids),
              'excluded_insufficient_followup':grand['excluded_insufficient_followup'],
              'excluded_at_or_after_onset':grand['excluded_at_or_after_onset'],
              'feature_count':len(FEATURES),
              'output_sha256':sha256(result),
              'warnings':['Research only. Future follow-up requirement induces retrospective selection bias.',
                          'Estimated onset derives from shifted Challenge labels, not clinician-adjudicated onset.',
                          'V5 sparse-landmark and hourly AUPRC scores are not directly comparable.',
                          'No Hospital B, previous source-test, or calibration rows used.',
                          'Never upload patient-level data or output shards to public GitHub.']}
    write_json_atomic(done_file,report)
    print(f'DONE: {grand["retained_rows"]:,} hourly risk rows; {grand["positive_rows"]:,} positive rows; '
          f'{grand["positive_patients"]:,} positive patients.',flush=True)
    print('AUDIT:',done_file.resolve(),flush=True)
    print('No GPU used. Do NOT train until feature-equivalence and patient-label checks are completed.',flush=True)


if __name__=='__main__':
    main()
