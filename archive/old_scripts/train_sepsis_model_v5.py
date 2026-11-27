"""TRUSTPORT V5: grouped-CV model comparison on six-hour event risk set.

Research prototype ONLY. No Hospital B, source-test, V3 validation, conformal,
or probability-calibration data are loaded. Fits XGBoost in GPU/CPU mode.
Patient-disjoint 3-fold CV, saved per completed fold; resume with same command.

Commands:
  python train_sepsis_model_v5.py --phase cv --device cuda --max-new-folds 2
  python train_sepsis_model_v5.py --phase cv --device cuda --max-minutes 40
  python train_sepsis_model_v5.py --phase status
  python train_sepsis_model_v5.py --phase fit --device cuda

This is a deliberate controlled V5 protocol experiment, NOT a clinical model.
V5 AUPRC is for incident-six-hour risk-set rows; DO NOT compare numerically
with the V3/V4 fixed-Hour-6 shifted-label metrics as though the targets match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

SEED = 2026
FOLDS = 3
NROUNDS = 450
EXCLUDE = {'patient_id', 'SepsisLabel'}
FORBIDDEN = ('future_', 'first_positive', 'onset_', 'label_', 'outcome_',
             'target_', 'time_to_sepsis', 'sepsislabel')
CONTEXT = ('landmark_hour', 'hours_available', 'Age_', 'Gender_', 'Unit1_',
           'Unit2_', 'HospAdmTime_', 'ICULOS_')
# Four controlled hypotheses, instead of an unbounded search.
SPECS = [
    {'id': 'full_w1', 'group': 'full', 'weight': 1},
    {'id': 'full_w3', 'group': 'full', 'weight': 3},
    {'id': 'without_care_context_w1', 'group': 'no_context', 'weight': 1},
    {'id': 'without_care_context_w3', 'group': 'no_context', 'weight': 3},
]


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def load_dataset(data_dir):
    audit_path = data_dir / 'data_audit_v5.json'
    file = data_dir / 'A_train_event6h.csv'
    if not file.exists() or not audit_path.exists():
        raise FileNotFoundError('Run prepare_data_v5.py and inspect its audit first')
    audit = json.loads(audit_path.read_text())
    if audit.get('status') != 'complete' or sha(file) != audit.get('output_sha256'):
        raise RuntimeError('V5 data incomplete or changed; do not train')
    df = pd.read_csv(file, low_memory=False)
    required = {'patient_id','landmark_hour','SepsisLabel'}
    if not required.issubset(df.columns):
        raise ValueError('Missing V5 required columns')
    if df.empty or df.duplicated(['patient_id','landmark_hour']).any():
        raise ValueError('Empty or duplicated patient-hour rows')
    if not df.SepsisLabel.isin([0,1]).all():
        raise ValueError('Invalid V5 binary target')
    features = [c for c in df.columns if c not in EXCLUDE]
    if any(any(t in c.lower() for t in FORBIDDEN) for c in features):
        raise ValueError('Suspicious future/label feature column found')
    for c in features:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f'Non-numeric feature: {c}')
    if len(df.loc[df.SepsisLabel == 1, 'patient_id'].unique()) < 30:
        raise RuntimeError('Too few distinct positive patients for 3-fold CV')
    x = df[features].to_numpy(dtype=np.float32)
    if np.isinf(x).any():
        raise ValueError('Infinite feature values')
    groups = {'full': features,
              'no_context': [c for c in features if c not in CONTEXT
                             and not c.startswith(('Age_', 'Gender_', 'Unit1_', 'Unit2_',
                                                   'HospAdmTime_', 'ICULOS_'))]}
    if len(groups['no_context']) < 20 or len(groups['no_context']) == len(features):
        raise RuntimeError('Feature group selection failed; inspect V5 columns')
    return df, groups, file


def folds_for_patients(df):
    patient_label = df.groupby('patient_id', sort=True)['SepsisLabel'].max()
    ids = patient_label.index.to_numpy()
    y = patient_label.to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = []
    for it, iv in skf.split(ids, y):
        training_ids, validation_ids = set(ids[it]), set(ids[iv])
        if training_ids & validation_ids:
            raise RuntimeError('Patient leakage inside fold')
        ti = np.flatnonzero(df.patient_id.isin(training_ids).to_numpy())
        vi = np.flatnonzero(df.patient_id.isin(validation_ids).to_numpy())
        splits.append((ti, vi))
    return splits


def weights(frame, multiplier):
    n = frame.groupby('patient_id')['patient_id'].transform('size').to_numpy(dtype=np.float32)
    y = frame.SepsisLabel.to_numpy(dtype=int)
    return (np.where(y == 1, multiplier, 1).astype(np.float32) / n)


def build_model(train, hold, cols, multiplier, device):
    import xgboost as xgb
    tr = xgb.DMatrix(train[cols].to_numpy(dtype=np.float32),
                     label=train.SepsisLabel.to_numpy(dtype=int),
                     weight=weights(train, multiplier), feature_names=cols, missing=np.nan)
    ho = xgb.DMatrix(hold[cols].to_numpy(dtype=np.float32),
                     feature_names=cols, missing=np.nan)
    params = dict(objective='binary:logistic', eval_metric='logloss',
                  tree_method='hist', device=device, max_depth=3, eta=0.04,
                  min_child_weight=8, subsample=0.85, colsample_bytree=0.85,
                  reg_lambda=5.0, reg_alpha=0.1, max_bin=256,
                  seed=SEED, nthread=4)
    model = xgb.train(params, tr, num_boost_round=NROUNDS, verbose_eval=False)
    return model, model.predict(ho)


def scores(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0 or not np.isfinite(p).all():
        raise ValueError('Invalid predictions')
    return {'rows': int(len(y)), 'positive_rows': int(y.sum()),
            'prevalence': float(y.mean()),
            'auprc': float(average_precision_score(y, p)),
            'auroc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'brier_raw': float(brier_score_loss(y, p))}


def run_manifest(file, df, groups, device):
    import xgboost
    import sklearn
    return {'dataset_sha256': sha(file), 'patients': int(df.patient_id.nunique()),
            'rows': int(len(df)), 'labels': int(df.SepsisLabel.sum()),
            'features_by_group': groups, 'specs': SPECS,
            'seed': SEED, 'folds': FOLDS, 'rounds': NROUNDS,
            'device': device, 'xgboost_version': xgboost.__version__,
            'sklearn_version': sklearn.__version__}


def summarize(out, specs=SPECS):
    records = []
    for spec in specs:
        files = [out / 'folds' / f'{spec["id"]}__fold{f}.csv'
                 for f in range(1, FOLDS+1)]
        if not all(path.exists() for path in files):
            continue
        all_oof = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if all_oof.duplicated(['patient_id','landmark_hour']).any():
            raise RuntimeError('Repeated patient-hour in out-of-fold predictions')
        observed = scores(all_oof.SepsisLabel, all_oof.predicted_raw)
        by_patient = all_oof.groupby('patient_id', sort=True).agg(
            actual=('SepsisLabel', 'max'), risk=('predicted_raw', 'max'))
        patient = scores(by_patient.actual, by_patient.risk)
        records.append({'experiment': spec['id'], 'rows': observed['rows'],
                        'positives': observed['positive_rows'],
                        'row_auprc': observed['auprc'], 'row_auroc': observed['auroc'],
                        'patient_any_event_auprc': patient['auprc'],
                        'patient_any_event_auroc': patient['auroc']})
    if records:
        leaderboard = pd.DataFrame(records).sort_values('row_auprc', ascending=False)
        tmp = out / 'cv_leaderboard_v5.csv.tmp'
        leaderboard.to_csv(tmp, index=False)
        os.replace(tmp, out / 'cv_leaderboard_v5.csv')
    return records


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--data', type=Path, default=Path('data/processed_v5'))
    pa.add_argument('--out', type=Path, default=Path('data/model_runs/v5_gpu'))
    pa.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    pa.add_argument('--phase', choices=['cv','status','fit'], default='cv')
    pa.add_argument('--max-new-folds', type=int, default=0)
    pa.add_argument('--max-minutes', type=float, default=0)
    args = pa.parse_args()
    if args.max_new_folds < 0 or args.max_minutes < 0:
        pa.error('Limits must be non-negative')
    if args.out.resolve() == args.data.resolve():
        pa.error('--out must be separate from --data')
    df, feature_groups, file = load_dataset(args.data)
    manifest = run_manifest(file, df, feature_groups, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = args.out / 'run_manifest.json'
    if saved.exists():
        if json.loads(saved.read_text()) != manifest:
            raise RuntimeError('Data/config/library changed. Do not mix checkpoints. Use NEW --out.')
    else:
        if list(args.out.iterdir()):
            raise RuntimeError('Output directory not empty but missing manifest')
        atomic_json(saved, manifest)
    if args.phase == 'status':
        print('Completed CV folds:', sum((args.out / 'folds' / f'{s["id"]}__fold{f}.csv').exists()
                                       for s in SPECS for f in range(1, FOLDS+1)), '/',
              len(SPECS)*FOLDS)
        records = summarize(args.out)
        if records:
            print(pd.DataFrame(records).sort_values('row_auprc', ascending=False).to_string(index=False))
        return
    if args.phase == 'fit':
        records = summarize(args.out)
        if len(records) != len(SPECS):
            raise RuntimeError('Complete CV first; no fitting until all folds have finished')
        winner = max(records, key=lambda d: d['row_auprc'])['experiment']
        spec = next(s for s in SPECS if s['id'] == winner)
        cols = feature_groups[spec['group']]
        dest = args.out / 'selected' / 'selected_model_v5.json'
        if dest.exists():
            print('Selected model already exists; not retraining:', dest)
            return
        print('Fit the CV-chosen V5 model on all V5 development train patients:', winner, flush=True)
        model, _ = build_model(df, df.iloc[:1], cols, spec['weight'], args.device)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / 'selected_model_v5.tmp.json'
        model.save_model(str(tmp))
        os.replace(tmp, dest)
        atomic_json(dest.parent / 'selected_features_v5.json',
                    {'experiment': winner, 'features': cols,
                     'target': 'first shifted positive hour + 6, onset within next 6h',
                     'warning': 'Development CV selection only; no independent external validation'})
        print('Saved:', dest, flush=True)
        return
    folds = folds_for_patients(df)
    (args.out / 'folds').mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 60*args.max_minutes if args.max_minutes else None
    completed_new = 0
    for spec in SPECS:
        for f, (ti, vi) in enumerate(folds, 1):
            path = args.out / 'folds' / f'{spec["id"]}__fold{f}.csv'
            if path.exists():
                print('SKIP:', path.name, flush=True)
                continue
            if deadline is not None and time.monotonic() >= deadline:
                print('Session budget reached; resume same command.', flush=True)
                summarize(args.out)
                return
            train = df.iloc[ti]
            hold = df.iloc[vi]
            features = feature_groups[spec['group']]
            print(f'{spec["id"]} fold {f}/{FOLDS}: {len(train):,} train rows, '
                  f'{len(hold):,} held-out rows, {hold.SepsisLabel.sum():,} positives, '
                  f'{len(features)} features', flush=True)
            model, preds = build_model(train, hold, features, spec['weight'], args.device)
            met = scores(hold.SepsisLabel, preds)
            print(f'  DONE: AUPRC={met["auprc"]:.5f}, AUROC={met["auroc"]:.4f}', flush=True)
            # Checkpoint only after a complete fold: atomic predictions + optional booster.
            tmp = path.with_suffix('.tmp')
            pd.DataFrame({'patient_id': hold.patient_id.to_numpy(),
                          'landmark_hour': hold.landmark_hour.to_numpy(),
                          'SepsisLabel': hold.SepsisLabel.to_numpy(),
                          'predicted_raw': preds}).to_csv(tmp, index=False)
            os.replace(tmp, path)
            atomic_json(path.with_suffix('.json'), met)
            completed_new += 1
            if args.max_new_folds and completed_new >= args.max_new_folds:
                print('Fold budget reached; resume same command.', flush=True)
                summarize(args.out)
                return
    records = summarize(args.out)
    print(f'CV COMPLETE: {len(records)}/{len(SPECS)} alternatives; '
          f'{len(SPECS)*FOLDS} patient-disjoint folds', flush=True)
    if records:
        best = max(records, key=lambda x: x['row_auprc'])
        print('CV winner:', best['experiment'], 'OOF row AUPRC=', round(best['row_auprc'],5), flush=True)
    print('V5 target differs from V3; no direct AUPRC comparison. No B/test/calibration used.', flush=True)


if __name__ == '__main__':
    main()
