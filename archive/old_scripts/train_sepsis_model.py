"""TRUSTPORT AI — restartable Layer 1 sepsis baseline training.

Run from the project root, where data/processed_v2 exists:
  python train_sepsis_model.py --phase search --max-new-trials 2
  python train_sepsis_model.py --phase search
  python train_sepsis_model.py --phase finalize

No Hospital B or source-test data is read during hyperparameter search. Patient-level
primary-hour validation is used for selection; training may use multiple observations
per patient with patient-normalized weights. Research prototype ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, log_loss, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TRAIN_FILE = 'A_train_multi.csv'
VALID_FILE = 'A_validation_primary.csv'
PROB_FILE = 'A_probability_calibration_primary.csv'
TEST_FILE = 'A_source_test_primary.csv'
EXCLUDE = {'patient_id', 'hospital', 'SepsisLabel'}
# landmark_hour is a useful real-time predictor in a multi-hour model.
# Never add future-derived or label-based columns to the feature matrix.
BANNED_TOKENS = ('future_', 'time_to_sepsis', 'onset_hour', 'first_positive',
                 'sepsislabel', 'label_', 'outcome_', 'target_')


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temp, path)


def checked_read(path: Path, features: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run prepare_data_v2.py first.')
    df = pd.read_csv(path, low_memory=False)
    required = {'patient_id', 'SepsisLabel', 'landmark_hour'}
    if not required.issubset(df.columns):
        raise ValueError(f'{path.name}: missing {required - set(df.columns)}')
    if df.empty or df['SepsisLabel'].isna().any() or not df['SepsisLabel'].isin([0, 1]).all():
        raise ValueError(f'{path.name}: empty or invalid binary labels')
    if features is not None and not set(features).issubset(df.columns):
        raise ValueError(f'{path.name}: missing model features')
    return df


def feature_schema(train: pd.DataFrame) -> list[str]:
    cols = [c for c in train.columns if c not in EXCLUDE]
    bad = [c for c in cols if any(token in c.lower() for token in BANNED_TOKENS)]
    if bad:
        raise ValueError(f'Potential future/label leakage features: {bad}')
    if not cols:
        raise ValueError('No feature columns available')
    for col in cols:
        if not pd.api.types.is_numeric_dtype(train[col]):
            raise ValueError(f'Non-numeric feature {col}; inspect preprocessing')
    return cols


def matrices(train, val, features):
    Xtr = train[features].to_numpy(dtype=np.float32)
    Xva = val[features].to_numpy(dtype=np.float32)
    if np.isinf(Xtr).any() or np.isinf(Xva).any():
        raise ValueError('Infinite values found: fix preprocessing first')
    return Xtr, Xva


def patient_weights(train: pd.DataFrame, positive_multiplier: float) -> np.ndarray:
    """Total weight per patient equals 1 (or multiplier if that row is positive).

    This avoids long-stay patients automatically dominating just due to more rows.
    Positive weighting is per-row, not per-patient: explicit hyperparameter.
    """
    counts = train.groupby('patient_id')['patient_id'].transform('size').to_numpy()
    labels = train['SepsisLabel'].to_numpy(dtype=int)
    weights = 1.0 / counts
    weights *= np.where(labels == 1, positive_multiplier, 1.0)
    return weights.astype('float32')


def scores(y, p) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    results = {
        'n_patients': int(len(y)), 'n_positive': int(y.sum()),
        'prevalence': float(y.mean()),
        'auprc': float(average_precision_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'log_loss': float(log_loss(y, p, labels=[0, 1])),
        'probability_min': float(p.min()),
        'probability_max': float(p.max()),
        'probability_mean': float(p.mean()),
    }
    results['auroc'] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    results.update({'threshold': 0.5, 'tp': int(tp), 'fp': int(fp),
                    'fn': int(fn), 'tn': int(tn),
                    'sensitivity': float(tp / (tp + fn)) if tp + fn else None,
                    'specificity': float(tn / (tn + fp)) if tn + fp else None,
                    'precision': float(tp / (tp + fp)) if tp + fp else None,
                    'false_alerts_per_100_patients': float(fp / len(y) * 100)})
    return results


def search_space():
    # Small, thoughtful search that can be extended later with a new run directory.
    specs = [
        {'id': 'lr_c01_w1', 'kind': 'logistic', 'C': 0.1, 'weight': 1},
        {'id': 'lr_c1_w1', 'kind': 'logistic', 'C': 1.0, 'weight': 1},
        {'id': 'lr_c1_w3', 'kind': 'logistic', 'C': 1.0, 'weight': 3},
        {'id': 'xgb_d3_lr005_w1', 'kind': 'xgb', 'depth': 3, 'lr': .05, 'weight': 1,
         'subsample': .85, 'colsample': .85, 'max_rounds': 400},
        {'id': 'xgb_d3_lr005_w3', 'kind': 'xgb', 'depth': 3, 'lr': .05, 'weight': 3,
         'subsample': .85, 'colsample': .85, 'max_rounds': 400},
        {'id': 'xgb_d4_lr003_w1', 'kind': 'xgb', 'depth': 4, 'lr': .03, 'weight': 1,
         'subsample': .8, 'colsample': .8, 'max_rounds': 500},
        {'id': 'xgb_d4_lr003_w3', 'kind': 'xgb', 'depth': 4, 'lr': .03, 'weight': 3,
         'subsample': .8, 'colsample': .8, 'max_rounds': 500},
    ]
    return specs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def manifest(data_dir, features, train, valid, device, chunk):
    info = {'training_code_version': 2,
            'data_files': {}, 'features': features,
            'device': device, 'chunk_rounds': chunk,
            'seed': SEED, 'search_space': search_space()}
    for filename in (TRAIN_FILE, VALID_FILE, PROB_FILE, TEST_FILE):
        p = data_dir / filename
        if not p.is_file():
            raise FileNotFoundError(p)
        info['data_files'][filename] = {'size_bytes': p.stat().st_size,
                                        'sha256': sha256_file(p) if filename in (TRAIN_FILE, VALID_FILE) else None}
    info['source_train_patients'] = int(train.patient_id.nunique())
    info['source_validation_patients'] = int(valid.patient_id.nunique())
    return info


def initialize_run(out: Path, info: dict):
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'run_manifest.json'
    if target.exists():
        previous = json.loads(target.read_text(encoding='utf-8'))
        if previous != info:
            raise RuntimeError('RUN CONFIG/DATA CHANGED. Use a NEW --out directory. '
                               'Do not resume checkpoints with different data or settings.')
    else:
        existing = [p for p in out.iterdir() if p.name != 'run_manifest.json']
        if existing:
            raise RuntimeError('Nonempty output directory without manifest. Choose a new --out.')
        atomic_json(target, info)


def logistic_trial(spec, train, val, features, out):
    filename = out / 'trials' / f'{spec["id"]}.joblib'
    done = out / 'trials' / f'{spec["id"]}.json'
    if done.exists():
        if not filename.exists():
            raise RuntimeError(f'{done} exists but model is missing')
        print(f'  SKIP completed: {spec["id"]}', flush=True)
        return False
    w = patient_weights(train, spec['weight'])
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=spec['C'], max_iter=700,
                                          random_state=SEED, solver='lbfgs'))])
    Xtr, Xva = matrices(train, val, features)
    model.fit(Xtr, train.SepsisLabel.to_numpy(), classifier__sample_weight=w)
    pred = model.predict_proba(Xva)[:, 1]
    result = {'id': spec['id'], 'params': spec,
              'validation': scores(val.SepsisLabel.to_numpy(), pred),
              'saved_model': str(filename.name)}
    filename.parent.mkdir(parents=True, exist_ok=True)
    tmp = filename.with_name(filename.name + '.tmp')
    joblib.dump(model, tmp)
    os.replace(tmp, filename)
    atomic_json(done, result)
    print(f'  DONE {spec["id"]}: validation AUPRC={result["validation"]["auprc"]:.4f}', flush=True)
    return True


def xgb_trial(spec, train, val, features, out, device, chunk, deadline=None):
    import xgboost as xgb
    trial_dir = out / 'trials' / spec['id']
    trial_dir.mkdir(parents=True, exist_ok=True)
    done = trial_dir / 'result.json'
    if done.exists():
        if not (trial_dir / 'best.json').exists():
            raise RuntimeError(f'Incomplete saved trial: {trial_dir}')
        print(f'  SKIP completed: {spec["id"]}', flush=True)
        return False
    progress_file = trial_dir / 'progress.json'
    state = json.loads(progress_file.read_text()) if progress_file.exists() else {
        'rounds': 0, 'best_rounds': 0, 'best_auprc': -1.0, 'stale_checks': 0,
        'history': []}
    latest_path = trial_dir / f'checkpoint_{state["rounds"]}.json'
    if state['rounds'] and not latest_path.exists():
        raise RuntimeError(f'Checkpoint metadata exists but model missing: {trial_dir}')
    # XGBoost can handle NaNs natively; no source/target imputation is fitted.
    Xtr, Xva = matrices(train, val, features)
    ytr = train.SepsisLabel.to_numpy(dtype=int)
    yva = val.SepsisLabel.to_numpy(dtype=int)
    dtr = xgb.DMatrix(Xtr, label=ytr,
                      weight=patient_weights(train, spec['weight']),
                      feature_names=features, missing=np.nan)
    dva = xgb.DMatrix(Xva, label=yva, feature_names=features, missing=np.nan)
    params = {'objective': 'binary:logistic', 'eval_metric': 'logloss',
              'tree_method': 'hist', 'device': device, 'max_depth': spec['depth'],
              'eta': spec['lr'], 'subsample': spec['subsample'],
              'colsample_bytree': spec['colsample'], 'min_child_weight': 5,
              'lambda': 3.0, 'alpha': 0.1, 'max_bin': 256,
              'seed': SEED, 'nthread': 4}
    booster = xgb.Booster(model_file=str(latest_path)) if state['rounds'] else None
    while state['rounds'] < spec['max_rounds']:
        n = min(chunk, spec['max_rounds'] - state['rounds'])
        print(f'  {spec["id"]}: rounds {state["rounds"] + 1}..{state["rounds"] + n}', flush=True)
        booster = xgb.train(params, dtr, num_boost_round=n,
                            xgb_model=booster, verbose_eval=False)
        p = booster.predict(dva)
        metric = scores(yva, p)
        newround = state['rounds'] + n
        # Save latest FIRST, then metadata. If interrupted during a round block,
        # the last completed checkpoint still exists and is reused next time.
        next_path = trial_dir / f'checkpoint_{newround}.json'
        booster.save_model(str(next_path))
        state['rounds'] = newround
        state['history'].append({'rounds': newround, 'auprc': metric['auprc'],
                                 'brier': metric['brier']})
        if metric['auprc'] > state['best_auprc'] + 1e-5:
            state['best_auprc'] = metric['auprc']
            state['best_rounds'] = newround
            state['stale_checks'] = 0
            best_tmp = trial_dir / 'best.new.json'
            booster.save_model(str(best_tmp))
            os.replace(best_tmp, trial_dir / 'best.json')
            atomic_json(trial_dir / 'best_metrics.json', metric)
        else:
            state['stale_checks'] += 1
        atomic_json(progress_file, state)
        # Only metadata-referenced checkpoints matter; stale files from a crash
        # are harmless and are never used as the resume source.
        print(f'    checkpoint saved: AUPRC={metric["auprc"]:.4f}; '
              f'best={state["best_auprc"]:.4f} at {state["best_rounds"]} rounds', flush=True)
        if state['stale_checks'] >= 4:
            print('    Stop: four checkpoint evaluations without improvement', flush=True)
            break
        if deadline is not None and time.monotonic() >= deadline:
            print('    Session time limit reached. Checkpoint saved; next run resumes this trial.', flush=True)
            return None
    if state['best_rounds'] == 0:
        raise RuntimeError('No viable XGBoost checkpoint found')
    result = {'id': spec['id'], 'params': spec, 'best_rounds': state['best_rounds'],
              'validation': json.loads((trial_dir / 'best_metrics.json').read_text()),
              'saved_model': f'{spec["id"]}/best.json'}
    atomic_json(done, result)
    print(f'  DONE {spec["id"]}: validation AUPRC={result["validation"]["auprc"]:.4f}', flush=True)
    return True


def results(out):
    records = []
    for spec in search_space():
        if spec['kind'] == 'logistic':
            file = out / 'trials' / f'{spec["id"]}.json'
        else:
            file = out / 'trials' / spec['id'] / 'result.json'
        if file.exists():
            records.append(json.loads(file.read_text(encoding='utf-8')))
    return records


def selection_key(rec):
    # Selection uses only the patient-level validation file, never source test.
    return (rec['validation']['auprc'], -rec['validation']['brier'])


def load_model(rec, out):
    if rec['params']['kind'] == 'logistic':
        model = joblib.load(out / 'trials' / f'{rec["id"]}.joblib')
        return model, 'logistic'
    import xgboost as xgb
    booster = xgb.Booster(model_file=str(out / 'trials' / rec['id'] / 'best.json'))
    booster.set_param({'device': 'cpu'})
    return booster, 'xgb'


def predict(model, kind, df, features):
    X = df[features].to_numpy(dtype=np.float32)
    if kind == 'logistic':
        return model.predict_proba(X)[:, 1]
    import xgboost as xgb
    return model.predict(xgb.DMatrix(X, feature_names=features, missing=np.nan))


def finalize(out, data_dir, features, val):
    all_results = results(out)
    if len(all_results) != len(search_space()):
        raise RuntimeError(f'Search is incomplete: {len(all_results)}/{len(search_space())} trials. '
                           'Run --phase search again.')
    choice = max(all_results, key=selection_key)
    print(f'Best model chosen using validation only: {choice["id"]}', flush=True)
    model, kind = load_model(choice, out)
    calibration = checked_read(data_dir / PROB_FILE, features)
    if calibration.patient_id.duplicated().any() or val.patient_id.duplicated().any():
        raise ValueError('Expected one record per patient for calibration and validation')
    if set(calibration.patient_id) & set(val.patient_id):
        raise ValueError('Validation and calibration patient overlap')
    if calibration['SepsisLabel'].sum() < 15:
        raise ValueError('Too few calibration positives for a credible sigmoid fit')
    raw_p = np.clip(predict(model, kind, calibration, features), 1e-6, 1 - 1e-6)
    # Separate-data Platt scaling on logits. Fit on NATURAL class distribution,
    # not artificially balanced labels. Calibration is not used for selection.
    logits = np.log(raw_p / (1 - raw_p)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000)
    calibrator.fit(logits, calibration.SepsisLabel.to_numpy())
    if calibrator.coef_[0, 0] <= 0:
        warnings.warn('Calibrator slope <= 0: predictions may be unstable. Investigate.')
    out_final = out / 'final'
    out_final.mkdir(parents=True, exist_ok=True)
    # Separate source test remains completely untouched until here.
    test = checked_read(data_dir / TEST_FILE, features)
    if test.patient_id.duplicated().any():
        raise ValueError('Source test must have one prediction per patient')
    if set(test.patient_id) & (set(calibration.patient_id) | set(val.patient_id)):
        raise ValueError('Patient overlap in evaluation sets')
    p_test_raw = np.clip(predict(model, kind, test, features), 1e-6, 1 - 1e-6)
    logits_test = np.log(p_test_raw / (1 - p_test_raw)).reshape(-1, 1)
    p_test_calibrated = calibrator.predict_proba(logits_test)[:, 1]
    report = {'selected_model': choice['id'], 'model_type': kind,
              'selection_metric': 'AUPRC on A_validation_primary only',
              'validation_selected_metrics': choice['validation'],
              'probability_calibration_n': len(calibration),
              'probability_calibration_positives': int(calibration.SepsisLabel.sum()),
              'source_test_raw': scores(test.SepsisLabel, p_test_raw),
              'source_test_calibrated': scores(test.SepsisLabel, p_test_calibrated),
              'warnings': ['Research-only; no clinical deployment',
                           'V2 retrospectively excludes post-inferred-onset rows; may cause selection bias',
                           'Only 38 source-test positives expected; intervals/class-specific analysis uncertain',
                           'Hyperparameters selected on 1 patient-level validation split; no source-test tuning',
                           'Conformal calibration NOT used; Hospital B NOT used']}
    # Emit test predictions once with patient IDs; keep OUTSIDE public git.
    predictions = pd.DataFrame({'patient_id': test.patient_id,
                                'landmark_hour': test.landmark_hour,
                                'true_label': test.SepsisLabel.astype(int),
                                'raw_risk': p_test_raw,
                                'calibrated_risk': p_test_calibrated})
    predictions.to_csv(out_final / 'A_source_test_predictions_EVALUATION_ONLY.csv', index=False)
    joblib.dump(calibrator, out_final / 'probability_calibrator.joblib')
    if kind == 'logistic':
        joblib.dump(model, out_final / 'selected_model.joblib')
    else:
        model.save_model(str(out_final / 'selected_model.json'))
    atomic_json(out_final / 'feature_columns.json', {'features': features, 'model_type': kind})
    atomic_json(out_final / 'source_test_report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    print(f'Final outputs: {out_final.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/processed_v2'))
    parser.add_argument('--out', type=Path, default=Path('data/model_runs/v1'))
    parser.add_argument('--phase', choices=['search', 'finalize', 'all'], default='search')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--chunk-rounds', type=int, default=50)
    parser.add_argument('--max-minutes', type=float, default=0,
                        help='Stop safely after a completed trial/checkpoint at the lab time limit')
    parser.add_argument('--max-new-trials', type=int, default=0,
                        help='0 means run all; 1 or 2 makes a short lab session')
    args = parser.parse_args()
    if args.chunk_rounds < 10:
        parser.error('chunk-rounds must be >= 10')
    if args.max_new_trials < 0 or args.max_minutes < 0:
        parser.error('max-new-trials and max-minutes cannot be negative')
    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    # Ensure the output folder cannot overlap source CSV storage or repo root.
    if args.out.resolve() == args.data.resolve():
        parser.error('--out must be different from --data')
    print('TRUSTPORT AI / Research-only training. No data augmentation.', flush=True)
    train = checked_read(args.data / TRAIN_FILE)
    val = checked_read(args.data / VALID_FILE)
    features = feature_schema(train)
    if val.patient_id.duplicated().any():
        raise ValueError('Validation must have one row per patient')
    overlap = set(train.patient_id) & set(val.patient_id)
    if overlap:
        raise ValueError(f'PATIENT LEAKAGE: {len(overlap)} IDs in training and validation')
    if len(np.unique(train.SepsisLabel)) < 2 or len(np.unique(val.SepsisLabel)) < 2:
        raise ValueError('Both classes required in train and validation')
    info = manifest(args.data, features, train, val, args.device, args.chunk_rounds)
    initialize_run(args.out, info)
    if args.phase in ('search', 'all'):
        print('Train: %d rows, %d patients; Validation: %d patients, %d positive' %
              (len(train), train.patient_id.nunique(), len(val), val.SepsisLabel.sum()), flush=True)
        count = 0
        for spec in search_space():
            if deadline is not None and time.monotonic() >= deadline:
                print('SESSION TIME LIMIT: stopping before the next experiment.', flush=True)
                break
            if spec['kind'] == 'logistic':
                new = logistic_trial(spec, train, val, features, args.out)
            else:
                new = xgb_trial(spec, train, val, features, args.out,
                                args.device, args.chunk_rounds, deadline)
            if new is None:
                break
            count += int(new)
            if args.max_new_trials and count >= args.max_new_trials:
                print(f'SESSION LIMIT: {count} newly completed trials. You can shut down safely.', flush=True)
                break
        found = results(args.out)
        atomic_json(args.out / 'leaderboard.json', {'completed': len(found),
                   'total': len(search_space()),
                   'ranking': sorted(found, key=selection_key, reverse=True)})
        print(f'Completed experiments: {len(found)}/{len(search_space())}.', flush=True)
    if args.phase == 'finalize' or (args.phase == 'all' and len(results(args.out)) == len(search_space())):
        marker = args.out / 'final' / 'source_test_report.json'
        if marker.exists():
            print('Final evaluation already exists; skipping to avoid repeated test inspection.', flush=True)
        else:
            finalize(args.out, args.data, features, val)
    elif args.phase == 'all':
        print('Search incomplete; finalize only after every experiment is completed.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Saved completed trials/XGBoost checkpoints remain. '
              'Rerun the same command to resume.', flush=True)
        sys.exit(130)
