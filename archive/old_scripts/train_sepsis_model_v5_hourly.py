"""TRUSTPORT AI — hourly V5 CUDA training and patient-held-out alert evaluation.

Research only. Fits only Hospital A training-patient hourly V5 rows.
No Hospital B, source-test, probability or conformal calibration labels used.

  python train_sepsis_model_v5_hourly.py --phase cv --device cuda
  python train_sepsis_model_v5_hourly.py --phase status --device cuda
  python train_sepsis_model_v5_hourly.py --phase fit --device cuda

CV: 3 patient-stratified outer folds; within each training fold, a separate
patient-stratified 20% policy set is used for early stopping and alert cutoff
selection. Outer held-out patients ONLY evaluate fixed cutoffs. Thresholds
and results are research estimates, NOT clinical operating policies.

Important: the dataset's six-hour observed-future-followup rule introduces
retrospective selection bias. Official shifted Challenge labels are not
independently adjudicated clinical onset times. Only 6..48 observed ICU hours
are included. Cross-validation estimates may still be optimistic after
choosing configurations based on the same folds.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 2026
FOLDS = 3
BUDGETS = (5, 10, 20)
BANNED = ('future_', 'onset_', 'first_positive', 'label_', 'outcome_',
          'target_', 'time_to_sepsis', 'sepsislabel')
EXCLUDE = {'patient_id', 'SepsisLabel'}
CONTEXT = ('landmark_hour', 'hours_available')
# Small, prespecified comparisons rather than another broad search.
EXPERIMENTS = [
    dict(id='all_w3', feature_group='all', multiplier=3, depth=4, eta=0.045,
         leaf=8, rounds=850),
    dict(id='all_w8', feature_group='all', multiplier=8, depth=3, eta=0.04,
         leaf=10, rounds=850),
    dict(id='no_care_w3', feature_group='no_care', multiplier=3, depth=4,
         eta=0.045, leaf=8, rounds=850),
]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def auc(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError('Non-finite predictions')
    return (float(average_precision_score(y, p)),
            float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None)

def load_data(root):
    fn = root/'A_train_event6h.csv'
    ap = root/'data_audit_v5_hourly.json'
    if not fn.is_file() or not ap.is_file():
        raise FileNotFoundError(f'Missing {fn} or {ap}; run and verify prepare_data_v5_hourly.py')
    audit = json.loads(ap.read_text(encoding='utf-8'))
    if audit.get('status') != 'complete' or digest(fn) != audit.get('output_sha256'):
        raise RuntimeError('V5 hourly audit incomplete or dataset checksum changed')
    print('Reading hourly V5 development data...', flush=True)
    df = pd.read_csv(fn, low_memory=False, dtype={'patient_id':'string'})
    if not {'patient_id','landmark_hour','SepsisLabel'}.issubset(df.columns):
        raise ValueError('Missing required columns')
    if df.duplicated(['patient_id','landmark_hour']).any():
        raise ValueError('Duplicate patient/hour rows')
    if df['SepsisLabel'].isna().any() or not df.SepsisLabel.isin([0,1]).all():
        raise ValueError('Invalid binary target')
    if df['landmark_hour'].isna().any() or not df['landmark_hour'].between(6,48).all():
        raise ValueError('Invalid prediction landmark')
    features = [c for c in df.columns if c not in EXCLUDE]
    if len(features) != audit['feature_count']+1:
        raise ValueError(f'Unexpected columns: {len(features)} model features; expected {audit["feature_count"]+1}')
    if any(any(token in c.lower() for token in BANNED) for c in features):
        raise ValueError('Future/outcome field appears among predictors')
    for c in features:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise TypeError(f'Non-numeric feature: {c}')
    X = np.asarray(df[features].to_numpy(dtype=np.float32), order='C')
    if np.isinf(X).any():
        raise ValueError('Infinite feature values')
    if len(df) != int(audit['retained_rows']) or df.patient_id.nunique() != int(audit['eligible_patients']):
        raise ValueError('Rows/patients disagree with audit')
    if int(df.SepsisLabel.sum()) != int(audit['positive_rows']):
        raise ValueError('Positive count differs from audit')
    missing_cols = [c for c in features if c != 'landmark_hour' and (
        c.endswith(('_hours_since_last','_observed_now','_ever_observed')) or
        c.startswith('labs_') or c in CONTEXT or
        c.startswith(('Unit1_','Unit2_','HospAdmTime_','ICULOS_')))]
    no_care = [c for c in features if c not in missing_cols]
    if not (40 < len(no_care) < len(features)):
        raise RuntimeError('Unexpected feature ablation grouping')
    cols = {'all':list(range(len(features))),
            'no_care':[features.index(c) for c in no_care]}
    patient_labels = df.groupby('patient_id', sort=True)['SepsisLabel'].max()
    if int(patient_labels.sum()) != int(audit['positive_patients']):
        raise ValueError('Positive patient count differs from audit')
    return df, X, features, cols, patient_labels, fn

def make_splits(patient_labels, ids_array):
    pts = patient_labels.index.to_numpy(dtype=str)
    lab = patient_labels.to_numpy(dtype=int)
    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = []
    for fold, (trp, tep) in enumerate(outer.split(pts,lab),1):
        train_p, policy_p = train_test_split(trp, test_size=0.20, random_state=SEED+fold,
                                           stratify=lab[trp])
        trset = set(pts[train_p]); poset = set(pts[policy_p]); teset = set(pts[tep])
        if trset & poset or trset & teset or poset & teset:
            raise RuntimeError('Patient split overlap')
        tridx = np.flatnonzero(np.isin(ids_array, list(trset)))
        poidx = np.flatnonzero(np.isin(ids_array, list(poset)))
        teidx = np.flatnonzero(np.isin(ids_array, list(teset)))
        assert len(tridx)+len(poidx)+len(teidx)==len(ids_array)
        splits.append((fold, tridx, poidx, teidx))
    return splits

def sample_weights(patient_ids, y, multiplier):
    _, inv, count = np.unique(patient_ids, return_inverse=True,return_counts=True)
    w = (1.0/count[inv]).astype('float32')
    w *= np.where(y==1, multiplier, 1).astype('float32')
    return w

def patient_top(scores, y, patients):
    d = pd.DataFrame({'patient_id':patients, 'risk':scores, 'y':y})
    grouped = d.groupby('patient_id',sort=True,observed=True)
    return grouped.agg(any_event=('y','max'), top_risk=('risk','max'))

def choose_cutoffs(scores, y, patient_ids):
    pat = patient_top(scores, y, patient_ids)
    negatives = pat.loc[pat.any_event==0, 'top_risk'].to_numpy(dtype=float)
    # Per 100 ALL policy patients, not per 100 non-event patients.
    result = {}
    for budget in BUDGETS:
        max_fp = int(np.floor(budget / 100 * len(pat)))
        if max_fp >= len(negatives):
            threshold = float(np.nextafter(np.min(negatives), -np.inf))
        elif max_fp == 0:
            threshold = float(np.nextafter(np.max(negatives), np.inf))
        else:
            # Avoid ties exceeding the budget by crossing strictly above the
            # (max_fp+1)th-largest negative patient risk.
            boundary = np.sort(negatives)[-(max_fp+1)]
            threshold = float(np.nextafter(boundary, np.inf))
        result[budget] = threshold
    return result

def eval_alert(scores, labels, patient_ids, cutoff):
    p = np.asarray(scores)
    y = np.asarray(labels, dtype=int)
    alarms = p >= cutoff
    d = pd.DataFrame({'patient_id':patient_ids, 'positive':y, 'alarm':alarms})
    g = d.groupby('patient_id', observed=True,sort=True)
    pt = g.agg(has_event=('positive','max'), ever_alert=('alarm','max'))
    # Alert in the correct 6h event window, not any alert during an event patient's stay.
    true_alert_pat = d.loc[d.positive.eq(1) & d.alarm,'patient_id'].unique()
    positive_n = int(pt.has_event.sum())
    non_event_flagged = int(((pt.has_event==0)&(pt.ever_alert==1)).sum())
    positive_flagged = int(len(true_alert_pat))
    alerts = int(alarms.sum())
    event_alert_rows = int(np.sum(alarms & (y==1)))
    non_event_alert_rows = int(np.sum(alarms & (y==0)))
    return {'threshold_raw': float(cutoff),
            'patients':int(len(pt)), 'event_patients':positive_n,
            'event_patients_alerted_in_window':positive_flagged,
            'event_patient_recall':float(positive_flagged/positive_n) if positive_n else None,
            'non_event_patients_alerted':non_event_flagged,
            'false_alert_patients_per_100_all':float(100*non_event_flagged/len(pt)),
            'alert_rows':alerts, 'positive_alert_rows':event_alert_rows,
            'negative_alert_rows':non_event_alert_rows,
            'precision_per_alert_row':float(event_alert_rows/alerts) if alerts else None}

def fit_booster(xb, y, weights, xv, yv, params, device):
    import xgboost as xgb
    tr = xgb.DMatrix(xb, label=y, weight=weights, missing=np.nan)
    va = xgb.DMatrix(xv, label=yv, missing=np.nan)
    config = {'objective':'binary:logistic','tree_method':'hist','device':device,
              'eval_metric':'aucpr','max_depth':params['depth'], 'eta':params['eta'],
              'min_child_weight':params['leaf'],'subsample':0.85,
              'colsample_bytree':0.85,'lambda':5.0,'alpha':0.1,
              'max_bin':256,'seed':SEED, 'nthread':6}
    booster=xgb.train(config,tr,num_boost_round=params['rounds'],
                      evals=[(va,'policy')],early_stopping_rounds=65,
                      verbose_eval=False)
    actual_device=json.loads(booster.save_config())['learner']['generic_param']['device']
    if device=='cuda' and not actual_device.startswith('cuda'):
        raise RuntimeError(f'GPU requested but XGBoost fell back to {actual_device}. Check NVIDIA driver / CUDA-enabled XGBoost.')
    rounds = booster.best_iteration+1
    return booster, rounds

def predict_booster(booster, x, rounds):
    import xgboost as xgb
    return np.asarray(booster.predict(xgb.DMatrix(x,missing=np.nan),iteration_range=(0,rounds)),dtype=np.float64)

def summarize(out):
    rows=[]
    for spec in EXPERIMENTS:
        pathlist=[out/'folds'/f'{spec["id"]}__fold{f}.json' for f in range(1,FOLDS+1)]
        if not all(p.is_file() for p in pathlist):
            continue
        records=[json.loads(p.read_text()) for p in pathlist]
        data=[]
        for f in range(1,FOLDS+1):
            predfile=out/'folds'/f'{spec["id"]}__fold{f}.csv'
            data.append(pd.read_csv(predfile,dtype={'patient_id':'string'}))
        oof=pd.concat(data,ignore_index=True)
        if oof.duplicated(['patient_id','landmark_hour']).any():
            raise RuntimeError('Duplicate OOF predictions')
        ap,au=auc(oof.SepsisLabel,oof.predicted_raw)
        d={'experiment':spec['id'],'n_rows':int(len(oof)),
           'positive_rows':int(oof.SepsisLabel.sum()),'row_auprc':ap,'row_auroc':au}
        for budget in BUDGETS:
            values=[r['outer_evaluation'][str(budget)] for r in records]
            npos=sum(v['event_patients'] for v in values)
            d[f'recall_at_{budget}fp_budget']=sum(v['event_patients_alerted_in_window'] for v in values)/npos
            total=sum(v['patients'] for v in values)
            d[f'fp_patients_per100_at_{budget}']=100*sum(v['non_event_patients_alerted'] for v in values)/total
        rows.append(d)
    if rows:
        leaderboard=pd.DataFrame(rows).sort_values(['recall_at_10fp_budget','row_auprc'],ascending=False)
        tmp=out/'cv_hourly_leaderboard.csv.tmp'; leaderboard.to_csv(tmp,index=False)
        os.replace(tmp,out/'cv_hourly_leaderboard.csv')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/processed_v5_hourly'))
    p.add_argument('--out',type=Path,default=Path('data/model_runs/v5_hourly_gpu'))
    p.add_argument('--phase',choices=['cv','status','fit'],default='cv')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--max-new-folds',type=int,default=0,help='0=run all; optional quick testing')
    args=p.parse_args()
    if args.max_new_folds<0:p.error('--max-new-folds must be nonnegative')
    if args.out.resolve()==args.data.resolve():p.error('--out must differ from --data')
    import xgboost,sklearn
    df,X,features,groups,pat,fn=load_data(args.data)
    manifest={'protocol':'v5-hourly-nested-policy-1', 'data_sha256':digest(fn),
              'patients':int(len(pat)),'event_patients':int(pat.sum()),
              'rows':int(len(df)),'features':features,'feature_groups':groups,
              'specs':EXPERIMENTS,'seed':SEED,'folds':FOLDS,'budgets':list(BUDGETS),
              'device':args.device,'xgboost':xgboost.__version__, 'sklearn':sklearn.__version__}
    args.out.mkdir(parents=True,exist_ok=True)
    mf=args.out/'run_manifest.json'
    if mf.exists():
        if json.loads(mf.read_text(encoding='utf-8'))!=manifest:
            raise RuntimeError('Run manifest incompatible. Use same config and environment or NEW --out.')
    else:
        if list(args.out.iterdir()):
            raise RuntimeError('Output folder nonempty without manifest; choose new --out')
        atomic_json(mf,manifest)
    splits=make_splits(pat,df.patient_id.to_numpy(dtype=str))
    if args.phase=='status':
        print('Completed folds:',sum((args.out/'folds'/f'{s["id"]}__fold{f}.json').exists() for s in EXPERIMENTS for f in range(1,4)),'/9')
        records=summarize(args.out)
        if records:print(pd.DataFrame(records).sort_values('recall_at_10fp_budget',ascending=False).to_string(index=False))
        return
    if args.phase=='fit':
        records=summarize(args.out)
        if len(records)!=len(EXPERIMENTS):raise RuntimeError('All nine folds must finish before fit')
        winner=max(records,key=lambda r:(r['recall_at_10fp_budget'],r['row_auprc']))
        spec=next(s for s in EXPERIMENTS if s['id']==winner['experiment'])
        cols=groups[spec['feature_group']]
        model_file=args.out/'selected'/'selected_model_v5_hourly.json'
        if model_file.exists():
            print('Already saved:',model_file);return
        # Fixed round count = median of the 3 fold early-stopping rounds.
        best_rounds=[]
        for fold in range(1,FOLDS+1):
            r=json.loads((args.out/'folds'/f'{spec["id"]}__fold{fold}.json').read_text())
            best_rounds.append(r['best_rounds'])
        rounds=int(np.median(best_rounds))
        import xgboost as xgb
        y=df.SepsisLabel.to_numpy(dtype=np.int8)
        weights=sample_weights(df.patient_id.to_numpy(dtype=str),y,spec['multiplier'])
        dtr=xgb.DMatrix(X[:,cols],label=y,weight=weights,missing=np.nan)
        pars={'objective':'binary:logistic','eval_metric':'aucpr','tree_method':'hist','device':args.device,
              'max_depth':spec['depth'],'eta':spec['eta'],'min_child_weight':spec['leaf'],
              'subsample':0.85,'colsample_bytree':0.85,'lambda':5.0,'alpha':0.1,
              'max_bin':256,'seed':SEED,'nthread':6}
        print(f'Final development fit: {spec["id"]} {rounds} rounds on {len(df):,} rows ({args.device})',flush=True)
        booster=xgb.train(pars,dtr,num_boost_round=rounds,verbose_eval=False)
        model_file.parent.mkdir(parents=True,exist_ok=True)
        tmp=model_file.with_name('model.temp.json');booster.save_model(str(tmp));os.replace(tmp,model_file)
        atomic_json(model_file.parent/'selected_features_v5_hourly.json',
                    {'experiment':spec['id'],'feature_names':[features[k] for k in cols],
                     'rounds':rounds,'selection':'3-fold development patient recall under inner-policy 10/100 false-patient budget',
                     'warning':'No globally validated operating threshold; research only; no clinical safety claims'})
        print('Saved final development model:',model_file)
        return
    (args.out/'folds').mkdir(exist_ok=True)
    ids=df.patient_id.to_numpy(dtype=str)
    y=df.SepsisLabel.to_numpy(dtype=np.int8)
    new=0
    for spec in EXPERIMENTS:
        col=groups[spec['feature_group']]
        for fold,tr,po,te in splits:
            prefix=args.out/'folds'/f'{spec["id"]}__fold{fold}'
            report=Path(str(prefix)+'.json');csv=Path(str(prefix)+'.csv');model_path=Path(str(prefix)+'.model.json')
            if report.exists() and csv.exists() and model_path.exists():
                print('SKIP',prefix.name,flush=True);continue
            print(f'{spec["id"]} fold {fold}/3 | GPU={args.device} | fit={len(tr):,} policy={len(po):,} heldout={len(te):,} | {len(col)} features',flush=True)
            t0=time.monotonic()
            w=sample_weights(ids[tr],y[tr],spec['multiplier'])
            booster,rounds=fit_booster(X[tr][:,col],y[tr],w,X[po][:,col],y[po],spec,args.device)
            p_policy=predict_booster(booster,X[po][:,col],rounds)
            p_test=predict_booster(booster,X[te][:,col],rounds)
            cutoffs=choose_cutoffs(p_policy,y[po],ids[po]);ap,au=auc(y[te],p_test)
            metrics={str(b):eval_alert(p_test,y[te],ids[te],cutoffs[b]) for b in BUDGETS}
            pred=pd.DataFrame({'patient_id':ids[te],'landmark_hour':df.landmark_hour.to_numpy()[te],
                               'SepsisLabel':y[te],'predicted_raw':p_test})
            tempcsv=csv.with_name(csv.name+'.tmp');pred.to_csv(tempcsv,index=False);os.replace(tempcsv,csv)
            tempmodel=model_path.with_name(model_path.name+'.tmp.json');booster.save_model(str(tempmodel));os.replace(tempmodel,model_path)
            atomic_json(report,{'experiment':spec['id'],'fold':fold,'best_rounds':rounds,
                                'heldout_row_auprc':ap,'heldout_row_auroc':au,
                                'policy_derived_thresholds':{str(k):v for k,v in cutoffs.items()},
                                'outer_evaluation':metrics,'elapsed_seconds':round(time.monotonic()-t0,1)})
            print(f'  DONE: row AUPRC={ap:.5f}, AUROC={au:.4f}, best rounds={rounds}, '
                  f'recall@10fp={metrics["10"]["event_patient_recall"]:.3f}, '
                  f'FP patients/100={metrics["10"]["false_alert_patients_per_100_all"]:.2f}',flush=True)
            new+=1
            if args.max_new_folds and new>=args.max_new_folds:
                print('Fold budget hit; rerun to resume.',flush=True)
                summarize(args.out)
                return
    results=summarize(args.out)
    print(f'CV COMPLETE: {len(results)}/3 experiments, 9 folds. Run --phase status then --phase fit.',flush=True)
    print('No Hospital B, source test, or calibration data read. Research only.',flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\nInterrupted: completed fold outputs remain saved. Rerun same command.',flush=True)
        sys.exit(130)
