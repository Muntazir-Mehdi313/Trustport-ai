"""TRUSTPORT AI V3: READ-ONLY error audit of the frozen research model.

Uses Hospital A primary-hour validation and already-viewed source test only.
No training, hyperparameter search, Hospital B, or threshold optimization.

Run in existing project root:
  python analyze_v3_errors.py --data ".\\data\\processed_v3" --out ".\\data\\model_runs\\v3_gpu"

Emits only aggregate CSV/JSON to <out>/error_audit_v3. Does not export
patient-level examples or re-save model. All thresholds MUST come from the
saved validation operating points in final/source_test_report_v3.json.
Research-only; not for clinical use.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, roc_auc_score,
)


def require(condition: bool, message: str):
    if not condition:
        raise RuntimeError(message)


def risk_calibration(raw: np.ndarray, calibrator) -> np.ndarray:
    raw = np.clip(np.asarray(raw, dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(raw / (1 - raw)).reshape(-1, 1)
    p = np.asarray(calibrator.predict_proba(logit)[:, 1], dtype=np.float64)
    require(np.isfinite(p).all(), 'Calibration returned non-finite values')
    return np.clip(p, 1e-9, 1 - 1e-9)


def select_quantile_bands(df: pd.DataFrame, col: str, n: int = 4) -> pd.Series:
    # Rank resolves ties deterministically and yields groups of similar sample size.
    ranks = df[col].rank(method='first', na_option='keep')
    return pd.qcut(ranks, q=n, labels=[f'Q{i+1}' for i in range(n)], duplicates='drop').astype(str)


def metric_row(y, p, split):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    require(len(y) > 0, f'Empty split: {split}')
    return {
        'split': split, 'n_patients': int(len(y)), 'n_positive': int(y.sum()),
        'prevalence': float(y.mean()),
        'auprc': float(average_precision_score(y, p)) if y.sum() else None,
        'auroc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        'brier': float(brier_score_loss(y, p)),
        'logloss': float(log_loss(y, p, labels=[0, 1])),
        'mean_predicted_risk': float(p.mean()),
    }


def threshold_rows(df, split, budgets):
    rows = []
    y = df.SepsisLabel.to_numpy(dtype=int)
    risk = df.calibrated_risk.to_numpy(dtype=float)
    for budget, data in budgets.items():
        threshold = float(data['threshold'])
        require(np.isfinite(threshold) and 0 < threshold < 1, f'Bad saved threshold for {budget}')
        flagged = risk >= threshold
        tn, fp, fn, tp = confusion_matrix(y, flagged.astype(int), labels=[0, 1]).ravel()
        rows.append({
            'split': split, 'validation_budget_fp_per_100': float(budget),
            'fixed_calibrated_threshold': threshold,
            'n': int(len(y)), 'positives': int(y.sum()),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            'recall': float(tp / (tp + fn)) if tp + fn else None,
            'precision': float(tp / (tp + fp)) if tp + fp else None,
            'false_alarms_per_100': float(100 * fp / len(y)),
            'alerts_per_100': float(100 * (tp + fp) / len(y)),
        })
    return rows


def group_analysis(df, split, threshold, group_col):
    rows = []
    groups = df.groupby(group_col, dropna=False, observed=True)
    for name, g in groups:
        y = g.SepsisLabel.to_numpy(dtype=int)
        p = g.calibrated_risk.to_numpy(dtype=float)
        f = p >= threshold
        tp = int(((y == 1) & f).sum())
        fp = int(((y == 0) & f).sum())
        fn = int(((y == 1) & ~f).sum())
        rows.append({
            'split': split, 'feature_group': group_col, 'group': str(name),
            'n': len(g), 'positives': int(y.sum()), 'prevalence': float(y.mean()),
            'mean_calibrated_risk': float(p.mean()),
            'auprc': float(average_precision_score(y, p)) if y.sum() else None,
            'auroc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'tp': tp, 'fn': fn, 'fp': fp,
            'recall': float(tp / (tp + fn)) if tp + fn else None,
            'precision': float(tp / (tp + fp)) if tp + fp else None,
            'false_alarms_per_100': float(100 * fp / len(g)),
            'interpretation_warning': 'Small subgroup / observational association; NOT causal',
        })
    return rows


def reliability_bins(df, split, edges):
    rows = []
    group = pd.cut(df.calibrated_risk, bins=edges, include_lowest=True)
    for interval, g in df.groupby(group, observed=True):
        if len(g) == 0:
            continue
        rows.append({
            'split': split, 'risk_bin': str(interval),
            'n': len(g), 'positive': int(g.SepsisLabel.sum()),
            'mean_predicted': float(g.calibrated_risk.mean()),
            'observed_positive_rate': float(g.SepsisLabel.mean()),
            'note': 'Descriptive reliability only; few positives per bin',
        })
    return rows


def summarize_feature_importance(model, kind, features):
    if kind != 'xgb':
        return []
    scores = model.get_score(importance_type='total_gain')
    # Keys normally equal the feature names; some versions use f0/f1 indices.
    mapped = {f: float(scores.get(f, scores.get('f' + str(i), 0.0))) for i, f in enumerate(features)}
    return [{'feature': f, 'total_gain': v} for f, v in
            sorted(mapped.items(), key=lambda x: x[1], reverse=True)[:30]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('data/processed_v3'))
    ap.add_argument('--out', type=Path, default=Path('data/model_runs/v3_gpu'))
    args = ap.parse_args()

    report_path = args.out / 'final' / 'source_test_report_v3.json'
    require(report_path.is_file(), 'Missing final report. This script requires an ALREADY finalized V3 model.')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    budgets = report.get('validation_operating_points_NOT_CLINICAL_THRESHOLDS', {})
    require({'5', '10', '20'}.issubset(budgets), 'Missing fixed validation thresholds in final report')
    board = json.loads((args.out / 'leaderboard_v3.json').read_text(encoding='utf-8'))
    require(board['complete'] == board['total'], 'V3 search must be complete')
    winner = board['ranking'][0]
    require(winner['id'] == report['selected_model'], 'Final model differs from leaderboard winner')
    manifest = json.loads((args.out / 'run_manifest_v3.json').read_text(encoding='utf-8'))
    features = manifest['features']
    schema_file = args.out / 'final' / 'feature_columns_v3.json'
    if schema_file.exists():
        saved = json.loads(schema_file.read_text(encoding='utf-8'))
        require(saved['features'] == features and saved['kind'] == winner['kind'], 'Final model feature schema mismatch')

    from train_sepsis_model_v3 import load_best, predict_model
    model = load_best(args.out, winner)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        calibrator = joblib.load(args.out / 'final' / 'probability_calibrator_v3.joblib')
    for w in caught:
        print('WARNING while loading calibrator:', str(w.message))

    frames = {}
    missing_cols = {}
    for split, filename in [('validation', 'A_validation_primary.csv'),
                            ('source_test_VIEWED', 'A_source_test_primary.csv')]:
        df = pd.read_csv(args.data / filename, low_memory=False)
        required = {'patient_id', 'landmark_hour', 'SepsisLabel'} | set(features)
        require(required.issubset(df.columns), f'{split} file missing required columns')
        require(df.patient_id.is_unique, f'Duplicate {split} patient IDs')
        require(df.SepsisLabel.notna().all() and df.SepsisLabel.isin([0, 1]).all(), f'Invalid {split} labels')
        require(df.SepsisLabel.nunique() == 2, f'Only one class in {split}')
        x = df[features].to_numpy(dtype=np.float32)
        require(not np.isinf(x).any(), f'Infinite values in {split}')
        df['raw_risk'] = np.asarray(predict_model(winner['kind'], model, df, features), dtype=float)
        require(df.raw_risk.between(0, 1).all() and df.raw_risk.notna().all(), f'Invalid raw risks for {split}')
        df['calibrated_risk'] = risk_calibration(df.raw_risk.to_numpy(), calibrator)
        df['missing_fraction'] = df[features].isna().mean(axis=1)
        df['missing_count'] = df[features].isna().sum(axis=1)
        df['missing_quartile'] = select_quantile_bands(df, 'missing_fraction')
        # Baseline temporal / data-completeness columns if available.
        for col in ['Age', 'ICULOS', 'HospAdmTime', 'Gender']:
            if col in df.columns and col not in ['missing_fraction']:
                numeric = pd.to_numeric(df[col], errors='coerce')
                if col in ('Age', 'ICULOS') and numeric.notna().sum() >= 10:
                    df[col + '_quartile'] = select_quantile_bands(pd.DataFrame({col: numeric}), col)
                elif col == 'Gender':
                    df['Gender_group'] = numeric.fillna(-1).astype(int).astype(str)
        missing_cols[split] = df[features].isna().mean().sort_values(ascending=False)
        frames[split] = df

    val = frames['validation']
    # Cross-check the frozen model's predictions reproduce training leaderboard.
    observed_ap = average_precision_score(val.SepsisLabel, val.raw_risk)
    require(abs(observed_ap - float(winner['validation']['auprc'])) <= 1e-5,
            f'Validation reproduction mismatch: {observed_ap:.7f} vs {winner["validation"]["auprc"]:.7f}')

    source = frames['source_test_VIEWED']
    source_ap = average_precision_score(source.SepsisLabel, source.raw_risk)
    require(abs(source_ap - float(report['source_test_raw']['auprc'])) <= 1e-5,
            f'Source test reproduction mismatch: {source_ap:.7f} vs {report["source_test_raw"]["auprc"]:.7f}')
    require(set(val.patient_id).isdisjoint(set(source.patient_id)), 'Validation/source-test patient overlap')

    chosen_threshold = float(budgets['10']['threshold'])
    metric_rows, alert_rows, group_rows, bin_rows = [], [], [], []
    for split, df in frames.items():
        metric_rows.append(metric_row(df.SepsisLabel, df.calibrated_risk, split))
        alert_rows.extend(threshold_rows(df, split, budgets))
        group_columns = ['missing_quartile']
        for col in ['Age_quartile', 'ICULOS_quartile', 'Gender_group']:
            if col in df.columns:
                group_columns.append(col)
        for col in group_columns:
            group_rows.extend(group_analysis(df, split, chosen_threshold, col))
        bin_rows.extend(reliability_bins(df, split, edges=[0, .005, .01, .02, .04, .08, .15, .3, .5, 1.0]))

    missing = []
    for name in features:
        a = float(missing_cols['validation'][name])
        b = float(missing_cols['source_test_VIEWED'][name])
        missing.append({'feature': name, 'validation_missing_fraction': a,
                        'source_test_missing_fraction': b,
                        'absolute_difference': abs(a - b)})

    dest = args.out / 'error_audit_v3'
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(dest / 'metrics_by_split.csv', index=False)
    alerts_df = pd.DataFrame(alert_rows)
    alerts_df.to_csv(dest / 'fixed_validation_thresholds.csv', index=False)
    pd.DataFrame(group_rows).to_csv(dest / 'subgroup_error_audit.csv', index=False)
    pd.DataFrame(bin_rows).to_csv(dest / 'calibration_reliability_bins.csv', index=False)
    pd.DataFrame(missing).sort_values('absolute_difference', ascending=False).to_csv(dest / 'feature_missingness.csv', index=False)
    imp = summarize_feature_importance(model, winner['kind'], features)
    if imp:
        pd.DataFrame(imp).to_csv(dest / 'xgb_top_30_total_gain.csv', index=False)
    summary = {
        'status': 'complete', 'model': winner['id'],
        'population': 'Hospital A primary hour 6; validation and previously VIEWED source test',
        'validation_auprc_reproduced': float(observed_ap),
        'source_test_auprc_reproduced': float(source_ap),
        'comparison_note': 'Test was previously viewed; diagnostic ONLY; cannot retune model on this audit',
        'chosen_diagnostic_threshold': 'Fixed validation-derived calibrated threshold for 10 FP/100; not clinical',
        'fixed_calibrated_threshold': chosen_threshold,
        'warnings': [
            'RESEARCH ONLY: not for clinical decisions or deployment',
            'This is retrospective analysis on an already-viewed source-test cohort',
            'Subgroup correlations and feature importance do not prove causality',
            '57 and 38 positive primary patients limit inference and subgroup estimates',
            'Observed later positives in training may include post-onset data',
            'No patient-level records exported; keep processed patient data private',
            'No Hospital B or conformal data read; model unchanged',
        ],
    }
    (dest / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'Frozen model: {winner["id"]}')
    print(f'Validation AUPRC={observed_ap:.5f}; previously viewed source-test AUPRC={source_ap:.5f}')
    print('\nFixed validation-derived calibrated-threshold audit (NOT clinical):')
    print(alerts_df[['split', 'validation_budget_fp_per_100', 'tp', 'fn', 'fp',
                     'recall', 'precision', 'false_alarms_per_100']].round(4).to_string(index=False))
    print(f'\nReports saved: {dest.resolve()}')
    print('Next: inspect subgroup_error_audit.csv and feature_missingness.csv as diagnostics only.')
    print('Do not tune on the source test. Hospital B was not read. Research-only.')


if __name__ == '__main__':
    main()
