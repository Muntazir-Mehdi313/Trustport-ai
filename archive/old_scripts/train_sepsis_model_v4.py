"""TRUSTPORT AI V4 — pre-specified feature ablation and patient-grouped CV.

Research only, NOT clinical prediction. Uses verified V3 files AS-IS.
NO Hospital B, source-test, calibration, or conformal data are loaded.
Does not claim V3's official shifted SepsisLabel is exclusively pre-onset.

Experiment: 3 feature families x 2 training cohorts x 3 patient-stratified folds.
Each held-out patient contributes ONE Hour-6 prediction to cross-validation.
Training is on either Hour-6 rows only or multi-hour rows from training patients.
Multi-hour observations are patient-normalized in weighting to prevent long-stay
patients from dominating. Training rows may include post-onset positive labels.

CV compares a FIXED set of 6 predeclared alternatives; its selected winner is
optimistic, so even the untouched-from-this-script V3 validation is development
only and cannot be called independent, given earlier V1/V3 inspection.

PowerShell examples (project root):
  python train_sepsis_model_v4.py --phase cv --device cuda --max-new-folds 2
  python train_sepsis_model_v4.py --phase cv --device cuda --max-minutes 40
  python train_sepsis_model_v4.py --phase status
  python train_sepsis_model_v4.py --phase fit --device cuda

Notes: per-fold completion is checkpointed. Ctrl+C during a fold means JUST
that fold is repeated on resume. Output never overwrites V1/V3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

SEED = 2026
FOLDS = 3
ROUNDS = 450
EXCLUDE = {'patient_id', 'hospital', 'SepsisLabel'}
FORBIDDEN = ('future_', 'first_positive', 'onset_', 'time_to_sepsis',
             'sepsislabel', 'label_', 'outcome_', 'target_')
PATTERNS = ('_observed_now', '_ever_observed', '_hours_since_last')
CONTEXT_NAMES = {'Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS'}
CONTEXT_MISC = {'landmark_hour', 'hours_available'}
LAB_COUNT = {'labs_observed_now', 'labs_observed_ever', 'labs_missing_now'}
SPEC_NAMES = [
    ('clinical', 'hour6'), ('clinical', 'multi'),
    ('clinical_missing', 'hour6'), ('clinical_missing', 'multi'),
    ('all_features', 'hour6'), ('all_features', 'multi')]


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf8') as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temp, path)


def atomic_csv(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; prepare/verify V3 first.')
    df = pd.read_csv(path, low_memory=False)
    required = {'patient_id', 'landmark_hour', 'SepsisLabel'}
    if not required.issubset(df.columns):
        raise ValueError(f'{path.name}: missing {required-set(df.columns)}')
    if df.empty or df.SepsisLabel.isna().any() or not df.SepsisLabel.isin([0, 1]).all():
        raise ValueError(f'{path.name}: invalid binary labels')
    if df.patient_id.isna().any() or df.landmark_hour.isna().any():
        raise ValueError(f'{path.name}: null patient ID or landmark')
    if df.duplicated(['patient_id', 'landmark_hour']).any():
        raise ValueError(f'{path.name}: duplicated patient-hour')
    return df


def select_features(columns: list[str]):
    all_features = [x for x in columns if x not in EXCLUDE]
    suspicious = [x for x in all_features if any(tok in x.lower() for tok in FORBIDDEN)]
    if suspicious:
        raise ValueError('Potential leakage in columns: ' + str(suspicious[:10]))
    context = [x for x in all_features if x in CONTEXT_MISC or
               any(x.startswith(c + '_') for c in CONTEXT_NAMES)]
    missingness = [x for x in all_features if x.endswith(PATTERNS) or x in LAB_COUNT]
    # Keep native clinical measurements and 6h trends; no recency, context or masks.
    clinical = [x for x in all_features if x not in context and x not in missingness]
    clinical_missing = [x for x in all_features if x not in context]
    if len(clinical) < 10 or len(clinical_missing) <= len(clinical):
        raise RuntimeError('Unexpected V3 feature schema; inspect columns before training.')
    for x in clinical:
        if x in missingness or x in context:
            raise RuntimeError('Feature group overlap: ' + x)
    return {'clinical': clinical, 'clinical_missing': clinical_missing,
            'all_features': all_features}, {'context': context, 'missingness': missingness}


def patient_weights(df: pd.DataFrame):
    counts = df.groupby('patient_id')['patient_id'].transform('size').to_numpy(dtype=np.float32)
    # Fixed positive weight=1 for clean feature/cohort ablation; avoid double tuning.
    return (1.0 / counts).astype(np.float32)


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.min() != 0 or y.max() != 1 or not np.isfinite(p).all():
        raise ValueError('Invalid metrics data')
    return {'n': int(len(y)), 'positive': int(y.sum()),
            'auprc': float(average_precision_score(y, p)),
            'auroc': float(roc_auc_score(y, p)),
            'brier_raw_uncalibrated': float(brier_score_loss(y, p))}


def as_matrix(df, names):
    x = df[names].to_numpy(dtype=np.float32)
    if np.isinf(x).any():
        raise ValueError('Infinite features; fix original data.')
    return x


def train_and_score(train: pd.DataFrame, holdout: pd.DataFrame, features,
                    device: str, nrounds: int = ROUNDS):
    import xgboost as xgb
    tr = xgb.DMatrix(as_matrix(train, features),
                     label=train.SepsisLabel.to_numpy(dtype=int),
                     weight=patient_weights(train), feature_names=features, missing=np.nan)
    va = xgb.DMatrix(as_matrix(holdout, features),
                     feature_names=features, missing=np.nan)
    params = {'objective':'binary:logistic','eval_metric':'logloss',
              'device':device,'tree_method':'hist','max_depth':3,
              'eta':0.04,'min_child_weight':8,'subsample':0.85,
              'colsample_bytree':0.85,'lambda':5.0,'alpha':0.1,
              'seed':SEED,'nthread':4,'max_bin':256}
    booster = xgb.train(params, tr, num_boost_round=nrounds, verbose_eval=False)
    pred = np.asarray(booster.predict(va), dtype=float)
    if not np.isfinite(pred).all():
        raise RuntimeError('Nonfinite model probabilities.')
    return booster, pred


def load_data(data: Path):
    m = read_file(data / 'A_train_multi.csv')
    p = read_file(data / 'A_train_primary.csv')
    if len(p) != p.patient_id.nunique() or not p.landmark_hour.eq(6).all():
        raise ValueError('Expected one Hour-6 primary row per patient')
    if set(m.patient_id) != set(p.patient_id):
        raise ValueError('Multi and primary patient ID sets differ')
    if list(m.columns) != list(p.columns):
        raise ValueError('Multi and primary feature columns differ')
    match = m.loc[m.landmark_hour.eq(6), ['patient_id','SepsisLabel']].set_index('patient_id')
    expected = p.set_index('patient_id')['SepsisLabel']
    if len(match) != len(expected) or not match['SepsisLabel'].reindex(expected.index).equals(expected):
        raise ValueError('Primary label inconsistent with multi-hour rows')
    feature_groups, breakdown = select_features(list(m.columns))
    for col in feature_groups['all_features']:
        if not pd.api.types.is_numeric_dtype(m[col]):
            raise ValueError(f'Non-numeric feature {col}')
    if p.SepsisLabel.sum() < 3 * 10:
        raise ValueError('Too few Hour-6 positives for CV')
    return m, p, feature_groups, breakdown


def make_folds(primary):
    folds = list(StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(
        np.arange(len(primary)), primary.SepsisLabel.to_numpy(dtype=int)))
    # Each patient appears once as an out-of-fold validation patient.
    seen = np.concatenate([v for _, v in folds]);
    if len(seen) != len(primary) or len(np.unique(seen)) != len(primary):
        raise RuntimeError('CV patient overlap detected')
    return folds


def experiment_list():
    return [{'id':f'{group}__{cohort}', 'group':group,'cohort':cohort}
            for group,cohort in SPEC_NAMES]


def manifest(data, groups, device):
    import xgboost as xgb
    return {'protocol':'TRUSTPORT_V4_ablation_hour6_CV_v1','seed':SEED,
            'n_folds':FOLDS,'rounds':ROUNDS,'device':device,
            'experiments':experiment_list(),'features':groups,
            'data_sha256':{name:hash_file(data / name) for name in
                           ('A_train_multi.csv','A_train_primary.csv')},
            'versions':{'python':platform.python_version(),
                        'numpy':np.__version__, 'pandas':pd.__version__,
                        'sklearn':sklearn.__version__, 'xgboost':xgb.__version__}}


def initialize(out:Path, mf:dict, create:bool):
    mp=out/'manifest_v4.json'
    if mp.exists():
        if json.loads(mp.read_text('utf8')) != mf:
            raise RuntimeError('INPUTS / LIBRARY VERSIONS / DEVICE CHANGED. Use a NEW --out directory.')
    elif create:
        out.mkdir(parents=True, exist_ok=True)
        if list(out.iterdir()):
            raise RuntimeError('Output directory nonempty without manifest; choose new --out')
        atomic_json(mp,mf)
    else:
        raise RuntimeError(f'Missing {mp}: run --phase cv first')


def fold_path(out, spec, k):
    return out/'folds'/spec['id']/f'fold_{k}.json'


def fold_csv_path(out, spec, k):
    return out/'folds'/spec['id']/f'fold_{k}_oof.csv'


def summarize(out, primary, experiments):
    rows=[]
    for spec in experiments:
        data=[]
        for k in range(FOLDS):
            fj=fold_path(out,spec,k); fc=fold_csv_path(out,spec,k)
            if not fj.exists() or not fc.exists():
                break
            data.append(pd.read_csv(fc))
        if len(data) != FOLDS:
            continue
        oof=pd.concat(data, ignore_index=True)
        if len(oof)!=len(primary) or oof.patient_id.duplicated().any():
            raise RuntimeError(f'Bad fold OOF partition in {spec["id"]}')
        original=primary.set_index('patient_id')['SepsisLabel']
        lookup=oof.set_index('patient_id')['true_label'].reindex(original.index)
        if lookup.isna().any() or not np.array_equal(lookup.to_numpy(dtype=int),original.to_numpy(dtype=int)):
            raise RuntimeError('Out-of-fold predictions mismatch patient labels')
        met=metrics(oof.true_label,oof.raw_risk)
        rows.append({'experiment':spec['id'],'feature_group':spec['group'],
                     'training_cohort':spec['cohort'],
                     'feature_count':int(json.loads(fold_path(out,spec,0).read_text())['features']),
                     **met})
    if rows:
        table=pd.DataFrame(rows).sort_values(['auprc','auroc'], ascending=False)
        atomic_csv(table,out/'cv_leaderboard_v4.csv')
        report={'completed_experiments':len(rows),'total_experiments':len(experiments),
                'ranking':rows,'selected_by':'grouped OOF AUPRC among six predefined alternatives',
                'warnings':['Development-only; selecting top CV score introduces optimism',
                            'No source-test, Hospital B, calibration or conformal labels used',
                            'V3 labels after sepsis onset are retained in multi-hour training']}
        atomic_json(out/'cv_summary_v4.json',report)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',type=Path,default=Path('data/processed_v3'))
    ap.add_argument('--out',type=Path,default=Path('data/model_runs/v4_gpu'))
    ap.add_argument('--phase',choices=('cv','status','fit'),default='cv')
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    ap.add_argument('--max-new-folds',type=int,default=0,
                    help='Stop after N NEW fold fits; 0 = unlimited')
    ap.add_argument('--max-minutes',type=float,default=0,
                    help='Check wall-time limit between fold fits; current fold finishes')
    args=ap.parse_args()
    if args.max_new_folds < 0 or args.max_minutes < 0:
        ap.error('--max-new-folds and --max-minutes must be nonnegative')
    if args.out.resolve() == args.data.resolve():
        ap.error('--out and --data must differ')
    if args.phase == 'status':
        if not (args.out/'manifest_v4.json').exists():
            print('No V4 run found. Start --phase cv.'); return
        done = sum(fold_path(args.out, s, k).exists() and
                   fold_csv_path(args.out, s, k).exists()
                   for s in experiment_list() for k in range(FOLDS))
        print(f'V4 completed folds: {done}/{len(experiment_list())*FOLDS}')
        p = args.out/'cv_leaderboard_v4.csv'
        if p.exists():
            print(pd.read_csv(p).to_string(index=False))
        return
    multi, primary, groups, breakdown = load_data(args.data)
    mf = manifest(args.data, groups, args.device)
    initialize(args.out, mf, create=(args.phase=='cv'))
    folds = make_folds(primary)
    experiments=experiment_list()
    if args.phase == 'cv':
        deadline=time.monotonic()+args.max_minutes*60 if args.max_minutes else None
        new=0
        for spec in experiments:
            for k,(tr_idx,va_idx) in enumerate(folds):
                fp=fold_path(args.out,spec,k)
                cp=fold_csv_path(args.out,spec,k)
                if fp.exists() and cp.exists():
                    print('SKIP',spec['id'],f'fold {k+1}/{FOLDS}', flush=True)
                    continue
                if fp.exists() != cp.exists():
                    # Atomic file writes are per-file; a crash after predictions but
                    # before report can leave just one. Recompute that fold safely.
                    print('REPAIR incomplete fold:',spec['id'],k+1,flush=True)
                if deadline and time.monotonic()>=deadline:
                    print('Time limit reached between folds; safe to resume.')
                    summarize(args.out,primary,experiments)
                    return
                ids=set(primary.iloc[tr_idx].patient_id)
                val=primary.iloc[va_idx].copy()
                train=(primary.iloc[tr_idx] if spec['cohort']=='hour6' else
                       multi.loc[multi.patient_id.isin(ids)])
                if set(train.patient_id)&set(val.patient_id):
                    raise RuntimeError('PATIENT LEAKAGE IN CV')
                f=groups[spec['group']]
                print(f'V4 {spec["id"]} fold {k+1}/{FOLDS}: '
                      f'{len(train):,} train rows, {len(val):,} held-out patients '
                      f'({int(val.SepsisLabel.sum())} positive), {len(f)} features',flush=True)
                _, pp=train_and_score(train,val,f,args.device)
                scored=metrics(val.SepsisLabel,pp)
                rec=pd.DataFrame({'patient_id':val.patient_id.values,
                                  'true_label':val.SepsisLabel.to_numpy(dtype=int),
                                  'raw_risk':pp.astype(float)})
                atomic_csv(rec,cp)
                atomic_json(fp,{'id':spec['id'],'fold':k+1,'features':len(f),
                                'train_rows':int(len(train)),
                                'heldout_patients':int(len(val)),
                                'fold_metrics':scored})
                print(f'  DONE fold: AUPRC={scored["auprc"]:.5f} '
                      f'AUROC={scored["auroc"]:.4f}',flush=True)
                new+=1
                if args.max_new_folds and new>=args.max_new_folds:
                    summarize(args.out,primary,experiments)
                    print(f'Fold budget reached; {new} new fold(s). Re-run to resume.')
                    return
        rows=summarize(args.out,primary,experiments)
        print(f'CV COMPLETE: {len(rows)}/{len(experiments)} alternatives')
        if rows:
            winner=max(rows,key=lambda r:(r['auprc'],r['auroc']))
            print(f'CV winner: {winner["experiment"]} '
                  f'OOF AUPRC={winner["auprc"]:.5f} '
                  f'AUROC={winner["auroc"]:.4f}')
            print('CV selection is optimistic. No source-test, Hospital B or calibration used.')
        return
    # Fit once on ALL training patients only after all 6 CV variants complete.
    # Validation here is a previously viewed development set, NOT untouched test.
    rows=summarize(args.out,primary,experiments)
    if len(rows)!=len(experiments):
        raise RuntimeError('Complete all 18 CV folds before --phase fit')
    winner=max(rows,key=lambda r:(r['auprc'],r['auroc']))
    spec=next(s for s in experiments if s['id']==winner['experiment'])
    folder=args.out/'selected'
    report=folder/'fit_report_v4.json'
    if report.exists():
        print('V4 fit already completed. Not repeating development validation.');return
    val=read_file(args.data/'A_validation_primary.csv')
    if val.patient_id.duplicated().any() or not val.landmark_hour.eq(6).all():
        raise ValueError('V3 validation must have one Hour-6 row per patient')
    if set(val.patient_id)&set(primary.patient_id):
        raise ValueError('TRAIN/VALIDATION PATIENT LEAKAGE')
    if list(val.columns)!=list(primary.columns):
        raise ValueError('Train/validation schema mismatch')
    train=primary if spec['cohort']=='hour6' else multi
    ff=groups[spec['group']]
    print('Fit CV-selected configuration on complete Hospital A TRAIN patients:',
          spec['id'],flush=True)
    model, pred=train_and_score(train,val,ff,args.device)
    score=metrics(val.SepsisLabel,pred)
    folder.mkdir(parents=True,exist_ok=True)
    model.save_model(str(folder/'selected_model_v4.json'))
    atomic_json(folder/'feature_schema_v4.json',{'features':ff,'experiment':spec,
                                                  'rounds':ROUNDS})
    # Private development predictions; do not publish raw patient IDs to GitHub.
    atomic_csv(pd.DataFrame({'patient_id':val.patient_id,
                             'SepsisLabel':val.SepsisLabel,
                             'risk_raw_NOT_CALIBRATED':pred}),
               folder/'validation_predictions_PRIVATE.csv')
    atomic_json(report,{'selected_by':'OOF AUPRC within A_train patients',
                        'chosen_experiment':winner,'validation_development_only':score,
                        'warnings':['No source test or Hospital B was used',
                                    'Validation had been viewed in prior V1/V3 cycles',
                                    'This is NOT a fresh independent evaluation',
                                    'V4 scores are uncalibrated; do not deploy clinically',
                                    'CV search winner is subject to model-selection optimism',
                                    'Multi-hour mode includes some post-onset rows']})
    print('V4 development validation:',json.dumps(score,indent=2),flush=True)
    print('Saved model:',folder/'selected_model_v4.json',flush=True)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed fold outputs persist; rerun same command to resume.')
        sys.exit(130)
