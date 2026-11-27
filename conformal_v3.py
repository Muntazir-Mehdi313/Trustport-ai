"""TRUSTPORT AI: split conformal prediction sets for V3 (research only, NOT for clinical use).

Procedure (documented for the Passport):
  * Calibration cohort: Hospital A conformal-calibration split, ICU hour 6, one row per patient.
    Never used for training, model selection or probability calibration.
  * Score: s_y(x) = 1 - p_y(x), with p_1 = V3 calibrated sepsis probability, p_0 = 1 - p_1.
  * Standard (marginal) split conformal: q = k-th smallest calibration score s_{y_i}(x_i),
    k = ceil((n + 1)(1 - alpha)). Set = {y : s_y(x) <= q}.
    Guarantee: P(Y in set) >= 1 - alpha, averaged over patients, IF A-calibration and the new
    patient are exchangeable. Not a per-patient promise, and not 90% accuracy.
  * Class-conditional split conformal: same, with a separate q_y from calibration patients whose
    label is y. Guarantee holds separately within each true class (still marginal within class).
  * If k > n the quantile is +inf: that label is always included.
  Validity is claimed only at ICU hour 6 (the calibration landmark) and only for Hospital A-like
  data. Hospital B coverage must be measured separately (Phase 5).

Run:  python conformal_v3.py   -> writes results/conformal_v3.json (aggregate numbers only)
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'conformal_v3.json'
ALPHA = 0.10
LABELS = {0: 'No Sepsis', 1: 'Sepsis'}
STATES = ('{No Sepsis}', '{Sepsis}', '{Both}', '{}')


def scores(p1: np.ndarray) -> np.ndarray:
    """Column y holds s_y(x) = 1 - p_y(x)."""
    p1 = np.asarray(p1, dtype=np.float64)
    return np.column_stack([p1, 1.0 - p1])  # s_0 = 1 - (1 - p1) = p1 ; s_1 = 1 - p1


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    n = len(cal_scores)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(np.sort(cal_scores)[k - 1])


def fit(p1_cal: np.ndarray, y_cal: np.ndarray, alpha: float = ALPHA) -> dict:
    y_cal = np.asarray(y_cal).astype(int)
    if not np.isin(y_cal, (0, 1)).all():
        raise ValueError('labels must be 0/1')
    s = scores(p1_cal)
    true_s = s[np.arange(len(y_cal)), y_cal]
    q_std = conformal_quantile(true_s, alpha)
    return {'alpha': alpha,
            'standard': {'q': [q_std, q_std]},
            'class_conditional': {'q': [conformal_quantile(true_s[y_cal == c], alpha) for c in (0, 1)],
                                  'n_per_class': [int((y_cal == c).sum()) for c in (0, 1)]},
            'n': int(len(y_cal))}


def predict_sets(p1: np.ndarray, q: list[float]) -> np.ndarray:
    """Boolean matrix [n, 2]: column y is True if label y is in the set."""
    s = scores(p1)
    return np.column_stack([s[:, 0] <= q[0], s[:, 1] <= q[1]])


def set_state(row) -> str:
    return STATES[{(True, False): 0, (False, True): 1, (True, True): 2, (False, False): 3}[tuple(bool(v) for v in row)]]


def set_labels(row) -> list[str]:
    return [LABELS[y] for y in (0, 1) if row[y]]


def _ci(k: int, n: int, level: float = 0.95) -> list[float | None]:
    """Clopper-Pearson exact binomial interval."""
    if n == 0:
        return [None, None]
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def evaluate(sets: np.ndarray, y: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    states = [set_state(r) for r in sets]

    def cov(mask):
        k, n = int(covered[mask].sum()), int(mask.sum())
        return {'coverage': k / n if n else None, 'covered': k, 'n': n, 'ci95': _ci(k, n)}

    return {'overall': cov(np.ones(len(y), bool)),
            'by_true_class': {LABELS[c]: cov(y == c) for c in (0, 1)},
            'avg_set_size': float(sets.sum(1).mean()),
            'state_rates': {s: states.count(s) / len(states) for s in STATES},
            'state_counts': {s: states.count(s) for s in STATES}}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    import sys
    log = OUT.parent / 'reveal_log.json'
    if OUT.exists() and log.exists() and json.loads(log.read_text()) and '--force' not in sys.argv:
        raise SystemExit('Thresholds are frozen: a Hospital B reveal already recorded the hash of results/conformal_v3.json. '
                         'Re-running would rewrite it and break that record. Pass --force only if you mean to start a new record.')
    from v3_adapter import load_v3
    m = load_v3()
    files = {'calibration': ROOT / 'data/processed_v3/A_conformal_calibration_primary.csv',
             'evaluation': ROOT / 'data/processed_v3/A_source_test_primary.csv'}
    cal = pd.read_csv(files['calibration'], low_memory=False)
    test = pd.read_csv(files['evaluation'], low_memory=False)
    if set(cal.patient_id) & set(test.patient_id):
        raise RuntimeError('PATIENT LEAKAGE between conformal calibration and source test')
    if set(cal.landmark_hour) != {6} or set(test.landmark_hour) != {6}:
        raise RuntimeError('Expected hour-6 primary rows only')
    p_cal = m.predict_features(cal.drop(columns=['patient_id', 'hospital', 'SepsisLabel'])).risk_calibrated
    p_test = m.predict_features(test.drop(columns=['patient_id', 'hospital', 'SepsisLabel'])).risk_calibrated
    fitted = fit(p_cal.to_numpy(), cal.SepsisLabel.to_numpy())
    result = {
        'model_version': m.metadata['model_version'],
        'procedure': __doc__.split('Run:')[0].strip(),
        'score': 's_y(x) = 1 - p_y(x) on V3 calibrated probability',
        'alpha': ALPHA, 'target_coverage': 1 - ALPHA, 'landmark_hour': 6,
        'calibration': {'cohort': 'Hospital A conformal-calibration split, ICU hour 6',
                        'file': files['calibration'].name, 'sha256_16': _sha(files['calibration']),
                        'n': fitted['n'], 'positives': fitted['class_conditional']['n_per_class'][1]},
        'methods': {},
        'evaluation_cohort': {'cohort': 'Hospital A source test, ICU hour 6 (held out; previously '
                                        'examined in V1/V3, so not a fresh test)',
                              'file': files['evaluation'].name, 'sha256_16': _sha(files['evaluation']),
                              'n': len(test), 'positives': int(test.SepsisLabel.sum())},
        'created_at': datetime.now(timezone.utc).isoformat(),
        'warnings': ['Coverage is marginal (average over patients), not a per-patient certainty',
                     'Only 38 Sepsis patients in calibration: class-conditional Sepsis threshold is coarse',
                     'Valid only at ICU hour 6 and under A-exchangeability; Hospital B coverage not yet measured'],
    }
    for name in ('standard', 'class_conditional'):
        q = fitted[name]['q']
        result['methods'][name] = {
            'q': [None if math.isinf(v) else v for v in q],
            # equivalent probability rules, for display: No Sepsis in set iff p <= q0; Sepsis iff p >= 1 - q1
            'rule': {'include_no_sepsis_if_p_at_most': None if math.isinf(q[0]) else q[0],
                     'include_sepsis_if_p_at_least': None if math.isinf(q[1]) else 1 - q[1]},
            'source_test': evaluate(predict_sets(p_test.to_numpy(), q), test.SepsisLabel.to_numpy()),
        }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    for name, r in result['methods'].items():
        e = r['source_test']
        print(f"{name:18s} rule={r['rule']}\n   coverage {e['overall']['coverage']:.3f} {e['overall']['ci95']} | "
              f"No Sepsis {e['by_true_class']['No Sepsis']['coverage']:.3f} | "
              f"Sepsis {e['by_true_class']['Sepsis']['coverage']:.3f} "
              f"({e['by_true_class']['Sepsis']['covered']}/{e['by_true_class']['Sepsis']['n']}) | "
              f"avg size {e['avg_set_size']:.2f} | {e['state_counts']}")
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
