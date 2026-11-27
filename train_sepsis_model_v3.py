"""TRUSTPORT AI: restartable V3 research-model search (NOT for clinical use).

V3 source: data/processed_v3 (created by prepare_data_v3.py).
* Hospital A multi-hour rows ONLY for training.
* Hospital A one-patient-one-row primary-hour validation for model selection.
* No Hospital B or test/calibration labels in hyperparameter search.
* Save each logistic run; save XGBoost progress after each boosting block.
* To resume, rerun exactly the same command with the same --out and --device.

Examples (PowerShell from the project root):
  python train_sepsis_model_v3.py --phase search --device cuda --max-new-trials 2
  python train_sepsis_model_v3.py --phase search --device cuda --max-minutes 40
  python train_sepsis_model_v3.py --phase status --device cuda
  python train_sepsis_model_v3.py --phase finalize --device cuda --confirm-final-test

Avoid publishing processed patient data, checkpoints, and predictions to GitHub.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import sklearn

SEED = 2026
EXCLUDE = {'patient_id', 'hospital', 'SepsisLabel'}
BANNED = ('future_', 'first_positive', 'onset_', 'time_to_sepsis',
          'sepsislabel', 'label_', 'outcome_', 'target_')
FILES = {'train': 'A_train_multi.csv',
         'validation': 'A_validation_primary.csv',
         'probability_calibration': 'A_probability_calibration_primary.csv',
         'source_test': 'A_source_test_primary.csv'}


def specs():
    # Search balanced by architecture and positive weights; small enough to resume in a lab.
    result = [
        {'id':'lr_c01_w1','kind':'lr','C':0.1,'weight':1},
        {'id':'lr_c1_w3','kind':'lr','C':1.0,'weight':3},
        {'id':'lr_c01_w10','kind':'lr','C':0.1,'weight':10},
    ]
    for depth, eta, weight, rounds, leaf, subsample in [
        (2,.05,1,450,5,.9), (2,.05,5,450,5,.9),
        (3,.03,1,600,5,.85), (3,.03,5,600,5,.85),
        (3,.05,10,500,10,.85), (4,.03,1,650,10,.8),
        (4,.03,5,650,10,.8), (4,.05,10,500,10,.8),
    ]:
        result.append({'id':f'xgb_d{depth}_eta{str(eta).replace(".", "")}_w{weight}_leaf{leaf}',
                       'kind':'xgb','depth':depth,'eta':eta,'weight':weight,
                       'rounds':rounds,'min_child_weight':leaf,
                       'subsample':subsample,'colsample_bytree':.85})
    return result


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    with open(temp,'w',encoding='utf-8') as fp:
        json.dump(obj,fp,indent=2,sort_keys=True,allow_nan=False)
    os.replace(temp,path)


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}; complete V3 preparation first.')
    df=pd.read_csv(path,low_memory=False)
    must={'patient_id','SepsisLabel','landmark_hour'}
    if not must.issubset(df):
        raise ValueError(f'{path.name}: missing {must-set(df.columns)}')
    if df.empty or df.SepsisLabel.isna().any() or not df.SepsisLabel.isin([0,1]).all():
        raise ValueError(f'{path.name}: invalid labels or empty file')
    return df


def schema(train):
    cols=[c for c in train.columns if c not in EXCLUDE]
    if any(any(k in c.lower() for k in BANNED) for c in cols):
        raise ValueError('Potential outcome-derived column in features')
    bad=[c for c in cols if not pd.api.types.is_numeric_dtype(train[c])]
    if bad:
        raise ValueError(f'Non-numeric model columns: {bad[:8]}')
    return cols


def patient_disjoint(dfs):
    ids={key:set(x.patient_id) for key,x in dfs.items()}
    keys=list(ids)
    for i,k in enumerate(keys):
        for k2 in keys[i+1:]:
            if ids[k]&ids[k2]:
                raise ValueError(f'PATIENT LEAKAGE across {k} and {k2}')


def metrics(y, p):
    y=np.asarray(y,dtype=int)
    p=np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)
    if len(np.unique(y))!=2:
        raise ValueError('Validation must contain both labels')
    return {'n':int(len(y)),'positives':int(y.sum()),'prevalence':float(y.mean()),
            'auprc':float(average_precision_score(y,p)),
            'auroc':float(roc_auc_score(y,p)),
            'brier':float(brier_score_loss(y,p)),
            'logloss':float(log_loss(y,p,labels=[0,1]))}


def patient_weights(train, multiplier):
    n=train.groupby('patient_id')['patient_id'].transform('size').to_numpy(dtype=float)
    y=train.SepsisLabel.to_numpy(dtype=int)
    return (np.where(y==1,float(multiplier),1.0)/n).astype('float32')


def operating_points(y,p,budgets=(5,10,20)):
    """Validation-only diagnostic: maximize sensitivity under allowed FPs/100 patients.
    Includes a threshold above max(p) to represent no alerts; not clinical approval.
    """
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    thresholds=np.r_[np.nextafter(float(p.max()),float('inf')), np.unique(p)[::-1]]
    order=np.argsort(-p,kind='stable'); ys=y[order]
    # Scan all prefix boundaries with ties correctly grouped; stable deterministic.
    positives=int(y.sum()); size=len(y)
    total_tp=0; total_fp=0
    points=[{'threshold':float(thresholds[0]),'tp':0,'fp':0,'fn':positives,
             'recall':0.0,'precision':None,'false_alarms_per_100':0.0}]
    pp=p[order]
    idx=0
    while idx<size:
        j=idx+1
        while j<size and pp[j]==pp[idx]:j+=1
        tp=int(ys[idx:j].sum()); total_tp+=tp; total_fp+=(j-idx-tp)
        points.append({'threshold':float(pp[idx]),'tp':int(total_tp),'fp':int(total_fp),
                       'fn':int(positives-total_tp),
                       'recall':float(total_tp/positives) if positives else None,
                       'precision':float(total_tp/(total_tp+total_fp)),
                       'false_alarms_per_100':float(100*total_fp/size)})
        idx=j
    found={}
    for budget in budgets:
        eligible=[q for q in points if q['false_alarms_per_100']<=budget+1e-12]
        # Prefer highest recall, then fewer false alarms at tied recall.
        found[str(budget)]=max(eligible,key=lambda q:(q['tp'],-q['fp'],q['threshold']))
    return found


def search_summary(out):
    records=[]
    for spec in specs():
        sid=spec['id']
        path=out/'trials'/sid/'result.json'
        if path.exists():records.append(json.loads(path.read_text('utf-8')))
    ranking=sorted(records,key=lambda r:(r['validation']['auprc'],-r['validation']['brier']),reverse=True)
    summary={'complete':len(ranking),'total':len(specs()),'ranking':ranking}
    atomic_json(out/'leaderboard_v3.json',summary)
    return summary


def predict_model(kind, model, df, features):
    x=df[features].to_numpy(dtype=np.float32)
    if kind=='lr':return model.predict_proba(x)[:,1]
    import xgboost as xgb
    return model.predict(xgb.DMatrix(x,feature_names=features,missing=np.nan))


def trial_lr(spec,train,val,features,out):
    folder=out/'trials'/spec['id']; folder.mkdir(parents=True,exist_ok=True)
    done=folder/'result.json'; modelfile=folder/'model.joblib'
    if done.exists():
        if not modelfile.exists():raise RuntimeError(f'Missing saved model: {modelfile}')
        print('SKIP',spec['id'],flush=True);return False
    model=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
                    ('scaler',StandardScaler()),
                    ('classifier',LogisticRegression(C=spec['C'],solver='lbfgs',max_iter=1200,random_state=SEED))])
    model.fit(train[features].to_numpy(np.float32),train.SepsisLabel.to_numpy(),
              classifier__sample_weight=patient_weights(train,spec['weight']))
    p=predict_model('lr',model,val,features)
    metric=metrics(val.SepsisLabel,p)
    temp=folder/'model.tmp';joblib.dump(model,temp);os.replace(temp,modelfile)
    atomic_json(done,{'id':spec['id'],'kind':'lr','params':spec,'validation':metric,
                      'model_file':str(modelfile.relative_to(out))})
    print(f'DONE {spec["id"]}: AUPRC={metric["auprc"]:.5f} AUROC={metric["auroc"]:.4f}',flush=True)
    return True


def trial_xgb(spec,train,val,features,out,device,chunk,deadline):
    import xgboost as xgb
    folder=out/'trials'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    resultfile=folder/'result.json';best=folder/'best.json';progress=folder/'progress.json'
    if resultfile.exists():
        if not best.exists():raise RuntimeError(f'Missing saved best model in {folder}')
        print('SKIP',spec['id'],flush=True);return False
    state=json.loads(progress.read_text('utf-8')) if progress.exists() else {
        'rounds':0,'best_rounds':0,'best_auprc':-1.0,'best_brier':1e9,
        'stale_blocks':0,'history':[]}
    last=folder/f'checkpoint_{state["rounds"]}.json'
    if state['rounds'] and not last.exists():
        raise RuntimeError(f'Checkpoint missing: {last}')
    xt=train[features].to_numpy(dtype=np.float32)
    xv=val[features].to_numpy(dtype=np.float32)
    dtrain=xgb.DMatrix(xt,label=train.SepsisLabel.to_numpy(dtype=int),
                       weight=patient_weights(train,spec['weight']),
                       feature_names=features,missing=np.nan)
    dval=xgb.DMatrix(xv,label=val.SepsisLabel.to_numpy(dtype=int),
                     feature_names=features,missing=np.nan)
    params={'objective':'binary:logistic','eval_metric':'logloss','device':device,
            'tree_method':'hist','max_depth':spec['depth'],'eta':spec['eta'],
            'subsample':spec['subsample'],'colsample_bytree':spec['colsample_bytree'],
            'min_child_weight':spec['min_child_weight'],'lambda':5.0,'alpha':0.3,
            'seed':SEED,'nthread':4,'max_bin':256}
    booster=xgb.Booster(model_file=str(last)) if state['rounds'] else None
    while state['rounds']<spec['rounds']:
        if deadline is not None and time.monotonic()>=deadline:
            print(f'SESSION STOP: {spec["id"]} remains resumable at {state["rounds"]} rounds',flush=True)
            return None
        n=min(chunk,spec['rounds']-state['rounds'])
        print(f'{spec["id"]} rounds {state["rounds"]+1}-{state["rounds"]+n}',flush=True)
        booster=xgb.train(params,dtrain,num_boost_round=n,xgb_model=booster,verbose_eval=False)
        p=booster.predict(dval)
        m=metrics(val.SepsisLabel,p)
        count=state['rounds']+n
        # Write a checkpoint before publishing its pointer in progress.json.
        cp=folder/f'checkpoint_{count}.json'
        tmp=folder/f'checkpoint_{count}.tmp.json'
        booster.save_model(str(tmp));os.replace(tmp,cp)
        better=(m['auprc']>state['best_auprc']+1e-5 or
                (abs(m['auprc']-state['best_auprc'])<=1e-5 and m['brier']<state['best_brier']))
        if better:
            bm=folder/'best.tmp.json';booster.save_model(str(bm));os.replace(bm,best)
            atomic_json(folder/'best_metrics.json',m)
            state['best_auprc']=m['auprc'];state['best_brier']=m['brier']
            state['best_rounds']=count;state['stale_blocks']=0
        else:
            state['stale_blocks']+=1
        state['rounds']=count
        state['history'].append({'rounds':count,'auprc':m['auprc'],'auroc':m['auroc']})
        atomic_json(progress,state)
        print(f'  checkpoint saved; AUPRC={m["auprc"]:.5f}; best={state["best_auprc"]:.5f}',flush=True)
        if state['stale_blocks']>=5:
            print('  Early stop: 5 blocks without validation improvement',flush=True)
            break
    if not best.exists():raise RuntimeError('No best XGBoost checkpoint saved')
    metric=json.loads((folder/'best_metrics.json').read_text('utf-8'))
    atomic_json(resultfile,{'id':spec['id'],'kind':'xgb','params':spec,
                            'best_rounds':state['best_rounds'],'validation':metric,
                            'model_file':str(best.relative_to(out))})
    print(f'DONE {spec["id"]}: best rounds={state["best_rounds"]} AUPRC={metric["auprc"]:.5f}',flush=True)
    return True


def load_best(out,rec):
    if rec['kind']=='lr':
        return joblib.load(out/rec['model_file'])
    import xgboost as xgb
    model=xgb.Booster(model_file=str(out/rec['model_file']))
    model.set_param({'device':'cpu'})
    return model


def finalize(args,summary,features,train,val):
    if summary['complete']!=summary['total']:
        raise RuntimeError('Search incomplete. Resume search before finalization.')
    if not args.confirm_final_test:
        raise RuntimeError('Final source test has already been examined in V1 and must NOT be used to tune V3. '
                           'Run finalize only once with --confirm-final-test after reviewing validation results.')
    folder=args.out/'final';reportfile=folder/'source_test_report_v3.json'
    if reportfile.exists():
        print('FINAL ALREADY EXISTS. Not repeating source-test evaluation.');return
    selected=summary['ranking'][0]
    print('Selected using validation AUPRC:',selected['id'],flush=True)
    cal=load_csv(args.data/FILES['probability_calibration'])
    test=load_csv(args.data/FILES['source_test'])
    for name,df in [('calibration',cal),('source_test',test)]:
        if df.patient_id.duplicated().any():raise ValueError(f'{name}: duplicate patients')
        if not set(features).issubset(df.columns):raise ValueError(f'{name}: missing features')
    patient_disjoint({'train':train,'validation':val,'calibration':cal,'test':test})
    model=load_best(args.out,selected)
    pcal=np.clip(predict_model(selected['kind'],model,cal,features),1e-6,1-1e-6)
    if cal.SepsisLabel.sum()<20:
        raise RuntimeError('Too few calibration positives for this protocol')
    logits=np.log(pcal/(1-pcal)).reshape(-1,1)
    calibrator=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000)
    calibrator.fit(logits,cal.SepsisLabel.to_numpy())
    raw=np.clip(predict_model(selected['kind'],model,test,features),1e-6,1-1e-6)
    p=calibrator.predict_proba(np.log(raw/(1-raw)).reshape(-1,1))[:,1]
    folder.mkdir(parents=True,exist_ok=True)
    # Validation thresholds are chosen exclusively on validation outcomes;
    # calibration itself never touches source-test labels.
    vraw=np.clip(predict_model(selected['kind'],model,val,features),1e-6,1-1e-6)
    vcal=calibrator.predict_proba(np.log(vraw/(1-vraw)).reshape(-1,1))[:,1]
    vops=operating_points(val.SepsisLabel.to_numpy(),vcal)
    report={'selected_model':selected['id'],'selection':'validation primary-hour AUPRC',
            'n_calibration':len(cal),'n_calibration_positive':int(cal.SepsisLabel.sum()),
            'source_test_raw':metrics(test.SepsisLabel.to_numpy(),raw),
            'source_test_calibrated':metrics(test.SepsisLabel.to_numpy(),p),
            'validation_operating_points_NOT_CLINICAL_THRESHOLDS':vops,
            'warnings':['Research only; never use clinically',
                        'V3 multi-hour training may include post-onset positive rows',
                        'V1 source test was previously examined: NOT a fresh untouched test',
                        'Small number of positive patients in calibration and primary test',
                        'Hospital B excluded from fitting and selection; conformal calibration not consumed']}
    # Save all artifacts before last writing report marker.
    joblib.dump(calibrator,folder/'probability_calibrator_v3.joblib')
    if selected['kind']=='lr':
        joblib.dump(model,folder/'selected_model_v3.joblib')
    else:
        model.save_model(str(folder/'selected_model_v3.json'))
    atomic_json(folder/'feature_columns_v3.json',{'features':features,'kind':selected['kind']})
    pd.DataFrame({'patient_id':test.patient_id,'true_label':test.SepsisLabel,
                  'risk_raw':raw,'risk_calibrated':p}).to_csv(folder/'test_predictions_PRIVATE.csv',index=False)
    atomic_json(reportfile,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('data/processed_v3'))
    ap.add_argument('--out',type=Path,default=Path('data/model_runs/v3_gpu'))
    ap.add_argument('--phase',choices=['search','status','finalize'],default='search')
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--max-minutes',type=float,default=0)
    ap.add_argument('--max-new-trials',type=int,default=0)
    ap.add_argument('--chunk-rounds',type=int,default=50)
    ap.add_argument('--confirm-final-test',action='store_true')
    args=ap.parse_args()
    if args.max_minutes<0 or args.max_new_trials<0 or args.chunk_rounds<10:
        ap.error('Invalid limits: max-minutes>=0, max-new-trials>=0, chunk-rounds>=10')
    if args.out.resolve()==args.data.resolve():
        ap.error('--out must differ from --data')
    if args.phase=='status':
        if (args.out/'leaderboard_v3.json').exists():
            d=json.loads((args.out/'leaderboard_v3.json').read_text('utf-8'))
            print('Completed:',d['complete'],'/',d['total'])
            for r in d['ranking']:
                print(f'  {r["id"]:36s} AUPRC={r["validation"]["auprc"]:.5f}  AUROC={r["validation"]["auroc"]:.4f}')
        else:print('No V3 leaderboard saved yet.')
        return
    train=load_csv(args.data/FILES['train'])
    val=load_csv(args.data/FILES['validation'])
    if val.patient_id.duplicated().any():raise ValueError('Validation must be patient-level')
    patient_disjoint({'train':train,'validation':val})
    features=schema(train)
    if list(val.columns)!=list(train.columns):
        # V3 should share exact schema; these input files intentionally do.
        raise ValueError('Training and validation feature columns differ')
    for df in [train,val]:
        X=df[features].to_numpy(dtype=np.float32)
        if np.isinf(X).any():raise ValueError('Infinite features found')
        if df.SepsisLabel.nunique()!=2:raise ValueError('Both classes required')
    import xgboost
    manifest={'protocol':'TRUSTPORT_V3_GPU_v1','seed':SEED,'device':args.device,
              'chunk_rounds':args.chunk_rounds,'search_space':specs(),'features':features,
              'input_sha256':{f:sha256_file(args.data/f) for f in [FILES['train'],FILES['validation']]},
              'versions':{'python':platform.python_version(),'numpy':np.__version__,
                          'pandas':pd.__version__,'sklearn':sklearn.__version__,
                          'xgboost':xgboost.__version__}}
    args.out.mkdir(parents=True,exist_ok=True)
    manifestpath=args.out/'run_manifest_v3.json'
    if manifestpath.exists():
        old=json.loads(manifestpath.read_text('utf-8'))
        if old!=manifest:raise RuntimeError('Run config, library versions or input data CHANGED. Use a NEW --out folder. '
                                            'Do not mix checkpoint configurations.')
    else:
        if list(args.out.iterdir()):raise RuntimeError('Nonempty run directory without manifest')
        atomic_json(manifestpath,manifest)
    print(f'TRUSTPORT V3 — research training | {len(train):,} hourly rows, '
          f'{train.patient_id.nunique():,} train patients | '
          f'{len(val):,} validation patients, {val.SepsisLabel.sum()} positive',flush=True)
    if args.phase=='finalize':
        finalize(args,search_summary(args.out),features,train,val);return
    deadline=time.monotonic()+args.max_minutes*60 if args.max_minutes else None
    newly_done=0
    for spec in specs():
        if deadline and time.monotonic()>=deadline:
            print('Time budget reached before next experiment.');break
        if spec['kind']=='lr':
            new=trial_lr(spec,train,val,features,args.out)
        else:
            new=trial_xgb(spec,train,val,features,args.out,args.device,args.chunk_rounds,deadline)
        search_summary(args.out)
        if new is None:break
        newly_done+=int(new)
        if args.max_new_trials and newly_done>=args.max_new_trials:
            print('Trial budget reached. Re-run same command to resume.');break
    summary=search_summary(args.out)
    print(f'Completed experiments: {summary["complete"]}/{summary["total"]}',flush=True)
    if summary['ranking']:
        print('Current best validation model:',summary['ranking'][0]['id'],
              'AUPRC=',round(summary['ranking'][0]['validation']['auprc'],5),flush=True)
    print('Do not tune against source-test or Hospital B. Do not deploy clinically.',flush=True)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed runs and saved XGBoost checkpoints can be resumed.',flush=True)
        sys.exit(130)
