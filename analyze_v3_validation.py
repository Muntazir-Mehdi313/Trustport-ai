r"""TRUSTPORT V3 validation-only operating-point audit.

Uses the saved winning checkpoint and Hospital A validation ONLY.
Does NOT read Hospital B, source test, or calibration labels; does not retrain.

PowerShell:
 python analyze_v3_validation.py --data .\data\processed_v3 --out .\data\model_runs\v3_gpu
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('data/processed_v3'))
    ap.add_argument('--out',type=Path,default=Path('data/model_runs/v3_gpu'))
    args=ap.parse_args()
    board=json.loads((args.out/'leaderboard_v3.json').read_text(encoding='utf8'))
    if board['complete']!=board['total']:
        raise RuntimeError('Search incomplete; finish all trials first.')
    winning=board['ranking'][0]
    manifest=json.loads((args.out/'run_manifest_v3.json').read_text(encoding='utf8'))
    features=manifest['features']
    val=pd.read_csv(args.data/'A_validation_primary.csv',low_memory=False)
    if not {'patient_id','SepsisLabel','landmark_hour'}.issubset(val.columns):
        raise RuntimeError('Validation file has wrong schema')
    if val.patient_id.duplicated().any():
        raise RuntimeError('Duplicate validation patients')
    if not set(features).issubset(val.columns):
        raise RuntimeError('Feature mismatch')
    if not val.SepsisLabel.isin([0,1]).all() or val.SepsisLabel.nunique()!=2:
        raise RuntimeError('Validation labels invalid')
    # V3 training file is imported without running main(). Its saved-model
    # loader and inference path are reused to avoid inconsistent predictions.
    from train_sepsis_model_v3 import load_best,predict_model
    model=load_best(args.out,winning)
    risk=np.asarray(predict_model(winning['kind'],model,val,features),dtype=float)
    y=val.SepsisLabel.to_numpy(dtype=int)
    if risk.shape!=(len(y),) or not np.isfinite(risk).all():
        raise RuntimeError('Invalid predictions')
    ap_score=float(average_precision_score(y,risk))
    roc_score=float(roc_auc_score(y,risk))
    expected=float(winning['validation']['auprc'])
    if abs(ap_score-expected)>1e-5:
        raise RuntimeError(f'Model or feature mismatch! AUPRC {ap_score:.6f} != saved {expected:.6f}')
    print(f'Best model: {winning["id"]} | {len(y):,} validation patients | {sum(y)} positive')
    print(f'Raw validation probabilities (NOT calibrated): AUPRC={ap_score:.5f} AUROC={roc_score:.4f}')
    print('\nAlert trade-offs at fixed *raw* model probability cutoffs:')
    thresholds=[.001,.002,.005,.01,.02,.03,.05,.075,.10,.15,.20,.30,.40,.50,.60,.70,.80,.90]
    rows=[]
    for th in thresholds:
        flagged=risk>=th
        tp=int((flagged & (y==1)).sum()); fp=int((flagged & (y==0)).sum())
        fn=int(((~flagged) & (y==1)).sum()); tn=int(((~flagged) & (y==0)).sum())
        rows.append({'threshold_raw':th,'tp':tp,'fn':fn,'fp':fp,'tn':tn,
                     'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else np.nan,
                     'false_alarms_per_100_patients':100*fp/len(y)})
    df=pd.DataFrame(rows)
    print(df[['threshold_raw','tp','fn','fp','recall','precision','false_alarms_per_100_patients']].round(4).to_string(index=False))
    output=args.out/'v3_validation_thresholds_RAW.csv'
    df.to_csv(output,index=False)
    # Use every distinct score threshold, rather than fixed grid, to find
    # feasible sensitivity at selected alarm budgets. Diagnostic only.
    order=np.argsort(-risk,kind='stable')
    sorted_y=y[order]; sorted_p=risk[order]
    total_pos=int(y.sum()); run_tp=run_fp=0
    candidates=[(np.nextafter(float(risk.max()),np.inf),0,0)]
    i=0
    while i<len(y):
        j=i+1
        while j<len(y) and sorted_p[j]==sorted_p[i]: j+=1
        tp_added=int(sorted_y[i:j].sum())
        run_tp+=tp_added; run_fp+=(j-i)-tp_added
        candidates.append((float(sorted_p[i]),run_tp,run_fp))
        i=j
    budget_rows=[]
    for budget in (1,2,5,10,20):
        eligible=[c for c in candidates if (100*c[2]/len(y))<=budget+1e-12]
        th,tp,fp=max(eligible,key=lambda r:(r[1],-r[2],r[0]))
        budget_rows.append({'max_false_alarms_per_100':budget,'chosen_threshold_raw':th,
                            'tp':tp,'fn':total_pos-tp,'fp':fp,'recall':tp/total_pos,
                            'precision':tp/(tp+fp) if tp+fp else None,
                            'actual_false_alarms_per_100':100*fp/len(y)})
    budgets=pd.DataFrame(budget_rows)
    print('\nBest observed validation recall under false-alert budgets (optimistic, model-selected data):')
    print(budgets.round(4).to_string(index=False))
    budgets_path=args.out/'v3_validation_alert_budgets_RAW.csv'
    budgets.to_csv(budgets_path,index=False)
    print(f'\nSaved: {output}\nSaved: {budgets_path}')
    print('CAUTION: Thresholds are RAW, NOT calibrated probabilities. Selection on the same validation patients is optimistic.')
    print('No source-test, calibration or Hospital B labels were read. Research use only.')


if __name__=='__main__':
    main()
