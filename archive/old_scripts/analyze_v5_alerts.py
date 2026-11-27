"""TRUSTPORT V5 out-of-fold alert audit (RESEARCH ONLY).

Reads ONLY existing V5 TRAIN-patient grouped-CV predictions and V5 audit.
No model fitting, no GPU, no Hospital B, no calibration or source-test access.

Examples:
  python analyze_v5_alerts.py --data .\\data\\processed_v5 --out .\\data\\model_runs\\v5_gpu
  python analyze_v5_alerts.py --out .\\data\\model_runs\\v5_gpu --experiment full_w3

This is retrospective, exploratory and NOT unbiased threshold validation.
Patient-level OOF risk is maximum risk over observed eligible landmarks; it
reflects unequal observation opportunities and six-hour future-follow-up
selection. Reported false-alarm rates are per 100 observed patients, not per
100 patient-days or clinically adjudicated alarms. Exact onset/lead time is
not available in the saved OOF predictions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SPECS = ('full_w1', 'full_w3', 'without_care_context_w1', 'without_care_context_w3')
NEEDED = {'patient_id', 'landmark_hour', 'SepsisLabel', 'predicted_raw'}
EPS = 1e-12


def checked_oof(folder: Path, experiment: str, audit: dict) -> pd.DataFrame:
    frames = []
    for fold in (1, 2, 3):
        file = folder / 'folds' / f'{experiment}__fold{fold}.csv'
        if not file.is_file():
            raise FileNotFoundError(f'Missing fold prediction: {file}')
        df = pd.read_csv(file, low_memory=False)
        missing = NEEDED - set(df.columns)
        if missing:
            raise ValueError(f'{file.name}: missing {sorted(missing)}')
        df = df[list(NEEDED)].copy()
        df['fold'] = fold
        if df.isna().any().any() or not df.SepsisLabel.isin((0, 1)).all():
            raise ValueError(f'{file.name}: missing/invalid values or labels')
        if not pd.api.types.is_numeric_dtype(df['landmark_hour']):
            raise ValueError(f'{file.name}: nonnumeric landmark_hour')
        df['predicted_raw'] = pd.to_numeric(df['predicted_raw'], errors='coerce')
        if not np.isfinite(df['predicted_raw']).all() or not df.predicted_raw.between(0, 1).all():
            raise ValueError(f'{file.name}: invalid raw probability values')
        if df.duplicated(['patient_id', 'landmark_hour']).any():
            raise ValueError(f'{file.name}: duplicate patient-hour predictions')
        frames.append(df)
    oof = pd.concat(frames, ignore_index=True)
    if oof.duplicated(['patient_id', 'landmark_hour']).any():
        raise RuntimeError(f'{experiment}: duplicate patient-hour across folds')
    if oof.groupby('patient_id').fold.nunique().max() != 1:
        raise RuntimeError(f'{experiment}: same patient predicted by multiple folds')
    if int(audit.get('retained_rows', -1)) != len(oof) or int(audit.get('positive_rows', -1)) != int(oof.SepsisLabel.sum()):
        raise RuntimeError(f'{experiment}: OOF counts disagree with V5 audit')
    n_patients = oof.patient_id.nunique()
    if int(audit.get('eligible_patients', -1)) != n_patients:
        raise RuntimeError(f'{experiment}: patient count disagrees with audit')
    return oof


def patients(oof: pd.DataFrame) -> pd.DataFrame:
    grouped = oof.groupby('patient_id', sort=True, observed=True).agg(
        actual=('SepsisLabel', 'max'),
        risk=('predicted_raw', 'max'),
        observations=('landmark_hour', 'size'),
        first_hour=('landmark_hour', 'min'),
        last_hour=('landmark_hour', 'max'),
        fold=('fold', 'first'))
    # Positive-event risk is the max risk at an event-labeled row, not
    # the max risk at an earlier negative snapshot.
    positive = (oof.loc[oof.SepsisLabel.eq(1)]
                  .groupby('patient_id')['predicted_raw'].max())
    grouped['event_window_risk'] = positive.reindex(grouped.index)
    return grouped.reset_index()


def patient_alerts(oof: pd.DataFrame, p: pd.DataFrame, cutoff: float) -> dict:
    # Distinguish ANY warning in an event patient from a warning that
    # actually coincides with the constructed next-6h event label.
    alert = oof.predicted_raw.to_numpy() >= cutoff
    row_y = oof.SepsisLabel.to_numpy(dtype=int)
    true_window_row_alerts = int((alert & (row_y == 1)).sum())
    non_event_row_alerts = int((alert & (row_y == 0)).sum())
    patient_negative = p.actual.to_numpy(dtype=int) == 0
    patient_any = p.risk.to_numpy() >= cutoff
    patient_true_window = p.event_window_risk.fillna(-1).to_numpy() >= cutoff
    num_positive = int((~patient_negative).sum())
    num_negative = int(patient_negative.sum())
    tp = int((~patient_negative & patient_true_window).sum())
    fn = num_positive - tp
    fp_patients = int((patient_negative & patient_any).sum())
    alerted_event_patients_early_or_late = int((~patient_negative & patient_any).sum())
    return {
        'threshold_raw': float(cutoff),
        'event_patients': num_positive,
        'non_event_patients': num_negative,
        'event_patients_alerted_in_correct_6h_window': tp,
        'event_patients_not_alerted_in_correct_6h_window': fn,
        'event_patient_window_recall': float(tp / num_positive) if num_positive else None,
        'event_patients_alerted_at_any_landmark': alerted_event_patients_early_or_late,
        'non_event_patients_alerted': fp_patients,
        'false_alert_patients_per_100_all_patients': float(100 * fp_patients / len(p)),
        'false_alert_patients_per_100_non_event_patients': float(100 * fp_patients / num_negative) if num_negative else None,
        'total_alert_rows': int(alert.sum()),
        'true_event_window_alert_rows': true_window_row_alerts,
        'non_event_window_alert_rows': non_event_row_alerts,
        'non_event_window_alerts_per_100_observed_landmarks': float(100 * non_event_row_alerts / len(oof)),
        'precision_per_alert_row': float(true_window_row_alerts / alert.sum()) if alert.sum() else None,
    }


def threshold_for_patient_budget(p: pd.DataFrame, max_false_per_100: float) -> float:
    # Descriptive budget selection on the SAME OOF negative patients;
    # not an unbiased prospective or nested-CV threshold policy.
    negative_risk = np.sort(p.loc[p.actual.eq(0), 'risk'].to_numpy(dtype=float))
    max_fp = int(np.floor(max_false_per_100 * len(p) / 100))
    if max_fp >= len(negative_risk):
        return 0.0
    if max_fp == 0:
        return float(np.nextafter(negative_risk[-1], np.inf))
    # require strictly above risk at rank max_fp+1; ties conservatively excluded
    boundary = negative_risk[-max_fp-1]
    return float(np.nextafter(boundary, np.inf))


def hourly_summary(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in oof.groupby('landmark_hour', sort=True):
        y = g.SepsisLabel.to_numpy(dtype=int)
        prob = g.predicted_raw.to_numpy(dtype=float)
        rows.append({'landmark_hour': h, 'rows': len(g), 'positive_event_rows': int(y.sum()),
                     'event_prevalence': float(y.mean()),
                     'row_auprc': float(average_precision_score(y, prob)) if y.sum() else None,
                     'row_auroc': float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else None,
                     'mean_raw_score': float(prob.mean())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/processed_v5'))
    parser.add_argument('--out', type=Path, default=Path('data/model_runs/v5_gpu'))
    parser.add_argument('--experiment', choices=SPECS, default='full_w3')
    args = parser.parse_args()
    audit_file = args.data / 'data_audit_v5.json'
    if not audit_file.is_file():
        raise FileNotFoundError(audit_file)
    audit = json.loads(audit_file.read_text(encoding='utf-8'))
    if audit.get('status') != 'complete':
        raise ValueError('V5 data audit not complete')
    if not (args.out / 'run_manifest.json').is_file():
        raise FileNotFoundError('V5 run manifest missing')
    manifest = json.loads((args.out / 'run_manifest.json').read_text(encoding='utf-8'))
    if int(manifest.get('rows', -1)) != int(audit['retained_rows']):
        raise RuntimeError('CV run manifest and data audit disagree')
    oof = checked_oof(args.out, args.experiment, audit)
    patient_table = patients(oof)
    actual_positive = int(patient_table.actual.sum())
    if actual_positive != int(audit['positive_patients']):
        raise RuntimeError('Patient event count disagrees with audit')
    # Verify event labeling is at most once per patient, per the sparse landmark audit.
    if oof.loc[oof.SepsisLabel.eq(1)].groupby('patient_id').size().max() != 1:
        raise RuntimeError('Multiple positive landmarks per event patient; lead-time interpretation requires redesign')
    output = args.out / 'alert_audit_v5'
    output.mkdir(parents=True, exist_ok=True)
    fixed = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    fixed_report = pd.DataFrame([patient_alerts(oof, patient_table, t) for t in fixed])
    fixed_report.to_csv(output / f'{args.experiment}_fixed_raw_thresholds.csv', index=False)
    budget_report = []
    for b in (1, 2, 5, 10, 20):
        threshold = threshold_for_patient_budget(patient_table, b)
        res = patient_alerts(oof, patient_table, threshold)
        res['nominal_budget_false_alert_patients_per_100_all'] = b
        budget_report.append(res)
    budgets = pd.DataFrame(budget_report)
    budgets.to_csv(output / f'{args.experiment}_DESCRIPTIVE_patient_budgets.csv', index=False)
    hourly_summary(oof).to_csv(output / f'{args.experiment}_hourly_performance.csv', index=False)
    summary = {
        'experiment': args.experiment,
        'observed_landmarks': len(oof),
        'eligible_patients': len(patient_table),
        'event_patients': actual_positive,
        'event_rows': int(oof.SepsisLabel.sum()),
        'row_prevalence': float(oof.SepsisLabel.mean()),
        'patient_event_prevalence': float(patient_table.actual.mean()),
        'row_auprc': float(average_precision_score(oof.SepsisLabel, oof.predicted_raw)),
        'patient_any_event_auprc': float(average_precision_score(patient_table.actual, patient_table.risk)),
        'limitations': [
            'All scores are OOF on the V5 train-patient cohort. The experiment full_w3 was chosen using these same OOF results.',
            'DESCRIPTIVE budget thresholds are selected on the same OOF non-event patients; results are optimistic and not independently validated.',
            'Repeated six-hour landmarks and observation opportunities differ by patient; cannot call these alert rates per patient-day.',
            'A warning on a negative landmark is not necessarily a clinically false warning; negative means no constructed event in the next 6h.',
            'Correct-window alert means model flags an event-positive V5 landmark; precise clinical onset and warning lead-time are NOT available here.',
            'Risk set requires future six-hour follow-up; retrospective selection bias remains.',
            'No source-test or Hospital B data used. Not for clinical decisions.'
        ]
    }
    (output / f'{args.experiment}_audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'V5 OOF audit | model={args.experiment} | {len(patient_table):,} patients ({actual_positive} event) '
          f'| {len(oof):,} landmark rows')
    print(f'Row AUPRC={summary["row_auprc"]:.5f}; patient-any-event AUPRC={summary["patient_any_event_auprc"]:.5f}')
    cols = ['nominal_budget_false_alert_patients_per_100_all', 'threshold_raw',
            'event_patients_alerted_in_correct_6h_window', 'event_patient_window_recall',
            'non_event_patients_alerted', 'false_alert_patients_per_100_all_patients',
            'precision_per_alert_row']
    print('\nDESCRIPTIVE patient alert budgets (same OOF cohort; optimistic):')
    print(budgets[cols].round(4).to_string(index=False))
    print('\nBy prediction hour:')
    print(hourly_summary(oof).round(5).to_string(index=False))
    print('\nReports:', output.resolve())
    print('NOTE: Exact clinical warning lead times cannot be calculated from these OOF records.')
    print('NOTE: Do not tune or claim prospective patient alert performance from these OOF-selected thresholds.')


if __name__ == '__main__':
    main()
