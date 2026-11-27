"""TRUSTPORT AI: inspect alert threshold tradeoffs on Hospital A validation ONLY.

Never uses A_source_test, Hospital B, or conformal-calibration labels.
Run from the project root with:
    python analyze_validation_thresholds.py --out ".\\data\\model_runs\\v1_gpu"

Diagnostic only; do not treat a chosen threshold as clinically validated.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/processed_v2'))
    ap.add_argument('--out', type=Path, default=Path('data/model_runs/v1_gpu'))
    args = ap.parse_args()
    feature_meta = json.loads((args.out / 'final' / 'feature_columns.json').read_text(encoding='utf-8'))
    features = feature_meta['features']
    kind = feature_meta['model_type']
    validation = pd.read_csv(args.data / 'A_validation_primary.csv')
    if validation['patient_id'].duplicated().any():
        raise ValueError('Validation must have one row per patient')
    if validation['SepsisLabel'].isna().any():
        raise ValueError('Missing labels')
    y = validation['SepsisLabel'].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError('Validation needs both classes')
    X = validation[features].to_numpy(dtype=np.float32)
    if kind == 'xgb':
        import xgboost as xgb
        model = xgb.Booster(model_file=str(args.out / 'final' / 'selected_model.json'))
        model.set_param({'device': 'cpu'})
        raw = model.predict(xgb.DMatrix(X, feature_names=features, missing=np.nan))
    elif kind == 'logistic':
        model = joblib.load(args.out / 'final' / 'selected_model.joblib')
        raw = model.predict_proba(X)[:, 1]
    else:
        raise ValueError(f'Unexpected model type: {kind}')
    raw = np.clip(raw, 1e-6, 1-1e-6)
    cal = joblib.load(args.out / 'final' / 'probability_calibrator.joblib')
    logit = np.log(raw / (1 - raw)).reshape(-1, 1)
    p = cal.predict_proba(logit)[:, 1]

    # Thresholds chosen for diagnostic coverage of low-risk probabilities.
    thresholds = [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05,
                  0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.5]
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({
            'threshold': t, 'tp': int(tp), 'fn': int(fn), 'fp': int(fp), 'tn': int(tn),
            'recall': float(tp / (tp + fn)) if tp+fn else None,
            'precision': float(tp / (tp + fp)) if tp+fp else None,
            'false_alerts_per_100_patients': float(100*fp/len(y)),
            'alerted_per_100_patients': float(100*(tp+fp)/len(y)),
        })
    result = pd.DataFrame(rows)
    target = args.out / 'validation_threshold_analysis.csv'
    result.to_csv(target, index=False)
    print(f'Validation patients: {len(y):,}; positives: {int(y.sum())}; prevalence: {y.mean():.3%}')
    print(f'Calibrated validation AUROC: {roc_auc_score(y,p):.4f}; AUPRC: {average_precision_score(y,p):.4f}')
    print('\nThreshold tradeoff (diagnostic, validation only):')
    print(result[['threshold','tp','fn','fp','recall','precision','false_alerts_per_100_patients']].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print(f'\nSaved: {target.resolve()}')
    print('Do not use source-test results to choose a threshold or re-tune this model.')

if __name__ == '__main__':
    main()
