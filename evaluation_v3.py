"""TRUSTPORT AI: logged outcome reveal and Hospital B evaluation (research only, NOT for clinical use).

This is the ONLY module that reads Hospital B outcome labels. Rules it enforces:
  * It refuses to run unless the outcome-blinded warning ledger already holds a sealed entry
    (warnings are recorded before anyone sees an outcome).
  * It refuses without the exact confirmation phrase and a named requester.
  * It uses the frozen V3 model and the frozen conformal thresholds in results/conformal_v3.json.
    Nothing is refit, recalibrated or tuned on Hospital B.
  * Every reveal, including repeats, is appended to reveal_log.json: who, when, which ledger entry
    it follows, and hashes of the label file, the thresholds and the results.
The blind modules (fingerprint_v3) never import this one.

Run:  python evaluation_v3.py --requested-by "<name or role>" --confirm "reveal hospital b outcomes"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from conformal_v3 import _ci, evaluate, predict_sets
from fingerprint_v3 import LEVEL_ORDER, MIN_CELL, subgroups

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('TRUSTPORT_RESULTS', ROOT / 'results'))
B_FEATURES = ROOT / 'data/processed_v3/B_primary_BLINDED.csv'
B_LABELS = Path(os.environ.get('TRUSTPORT_B_LABELS', ROOT / 'data/processed_v3/B_primary_LABELS_EVALUATION_ONLY.csv'))  # override only for a synthetic sandbox
CONFORMAL = ROOT / 'results/conformal_v3.json'
CONFIRM = 'reveal hospital b outcomes'


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def reveal(requested_by: str, confirm: str, results_dir: Path = RESULTS,
           labels_path: Path = B_LABELS, features_path: Path = B_FEATURES) -> tuple[dict, dict]:
    if (confirm or '').strip().lower() != CONFIRM:
        raise PermissionError(f'Reveal needs the exact confirmation phrase: "{CONFIRM}"')
    who = (requested_by or '').strip()
    if not 2 <= len(who) <= 80:
        raise ValueError('Name who is revealing (2 to 80 characters); it is written to the permanent log')
    ledger = _load_json(results_dir / 'warning_ledger.json', [])
    if not ledger:
        raise RuntimeError('No sealed warning ledger entry. Run the blind fingerprint first; warnings come before outcomes.')
    sealed = ledger[-1]

    from v3_adapter import load_v3
    model = load_v3()
    if model.conformal is None:
        raise RuntimeError('Conformal thresholds missing; run conformal_v3.py first')
    conformal_bytes = CONFORMAL.read_bytes()

    b = pd.read_csv(features_path, low_memory=False)
    labels = pd.read_csv(labels_path, usecols=['patient_id', 'landmark_hour', 'SepsisLabel'])
    if len(labels) != len(b) or labels.patient_id.duplicated().any():
        raise RuntimeError('Label file does not match the blinded Hospital B cohort one-to-one')
    df = b.merge(labels, on=['patient_id', 'landmark_hour'], how='inner', validate='one_to_one')
    if len(df) != len(b) or not df.SepsisLabel.isin([0, 1]).all():
        raise RuntimeError('Label file does not cover every Hospital B patient with a 0/1 label')
    y = df.SepsisLabel.to_numpy().astype(int)
    p = model.predict_features(df[model.features]).risk_calibrated.to_numpy()

    a_ref = model.conformal
    methods = {}
    for name, m in a_ref['methods'].items():
        q = [math.inf if v is None else v for v in m['q']]  # frozen: exactly the A thresholds
        sets = predict_sets(p, q)
        ev = evaluate(sets, y)
        a = m['source_test']
        methods[name] = {'q': m['q'], 'b': ev, 'a_source_test': a,
                         'coverage_change': ev['overall']['coverage'] - a['overall']['coverage'],
                         'sepsis_coverage_change': (ev['by_true_class']['Sepsis']['coverage'] or 0)
                                                   - (a['by_true_class']['Sepsis']['coverage'] or 0)}
        if name == 'class_conditional':
            covered = sets[np.arange(len(y)), y]

    groups = []
    for dim, levels in subgroups(df).items():
        levels = np.asarray(levels)
        for level in LEVEL_ORDER[dim]:
            mask = levels == level
            n, npos = int(mask.sum()), int((mask & (y == 1)).sum())
            if n < MIN_CELL:
                groups.append({'dimension': dim, 'level': level, 'n': None, 'suppressed': True})
                continue
            k = int(covered[mask].sum())
            kpos = int(covered[mask & (y == 1)].sum())
            groups.append({'dimension': dim, 'level': level, 'n': n, 'coverage': k / n, 'ci95': _ci(k, n),
                           'sepsis_n': npos if npos >= MIN_CELL else None,
                           'sepsis_coverage': kpos / npos if npos >= MIN_CELL else None,
                           'sepsis_ci95': _ci(kpos, npos) if npos >= MIN_CELL else None})

    report = _load_json(ROOT / 'data/model_runs/v3_gpu/final/source_test_report_v3.json', {})
    a_cal = report.get('source_test_calibrated', {})
    result = {
        'state': 'REVEALED', 'mode': 'evaluation',
        'model_version': model.metadata['model_version'],
        'cohort': {'name': 'Hospital B, ICU hour 6, all eligible patients', 'n': len(y), 'positives': int(y.sum()),
                   'prevalence': float(y.mean())},
        'methods': methods, 'alpha': a_ref['alpha'], 'target_coverage': a_ref['target_coverage'],
        'discrimination': {'b': {'auroc': float(roc_auc_score(y, p)), 'auprc': float(average_precision_score(y, p)),
                                 'mean_predicted': float(p.mean()), 'observed_rate': float(y.mean())},
                           'a_source_test': {k: a_cal.get(k) for k in ('auroc', 'auprc', 'prevalence', 'n')}},
        'subgroups': groups,
        'frozen': {'thresholds_from': 'results/conformal_v3.json', 'conformal_sha256_16': _sha(conformal_bytes)[:16],
                   'refit_on_b': False},
        'follows_ledger_entry': {'entry_id': sealed['entry_id'], 'recorded_at': sealed['recorded_at'],
                                 'content_sha256': sealed['content_sha256'], 'warnings': len(sealed['warnings'])},
        'label_source': {'file': Path(labels_path).name, 'sha256_16': _sha(Path(labels_path).read_bytes())[:16]},
        'notes': ['Coverage uses the A thresholds unchanged; a drop is the transfer failure being measured, not something to tune away',
                  'Hospital B was previously unseen by model training, selection and calibration',
                  f'Subgroup cells under {MIN_CELL} patients (or sepsis patients) are suppressed'],
    }
    revealed_at = datetime.now(timezone.utc).isoformat()
    result['revealed_at'] = revealed_at
    body = json.dumps(result, indent=2)
    log = _load_json(results_dir / 'reveal_log.json', [])
    entry = {'reveal_id': len(log) + 1, 'revealed_at': revealed_at, 'requested_by': who, 'confirmation': CONFIRM,
             'follows_ledger_entry': result['follows_ledger_entry'], 'label_source': result['label_source'],
             'conformal_sha256_16': result['frozen']['conformal_sha256_16'], 'results_sha256': _sha(body.encode()),
             'b_coverage_class_conditional': methods['class_conditional']['b']['overall']['coverage']}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / 'reveal_log.json').write_text(json.dumps(log + [entry], indent=2))  # log first: no unlogged result
    (results_dir / 'evaluation_b_v3.json').write_text(body)
    return result, entry


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--requested-by', required=True)
    ap.add_argument('--confirm', required=True)
    args = ap.parse_args()
    r, e = reveal(args.requested_by, args.confirm)
    print(f"reveal {e['reveal_id']} by {e['requested_by']} at {e['revealed_at']} "
          f"(follows ledger entry {e['follows_ledger_entry']['entry_id']})")
    for name, m in r['methods'].items():
        print(f"{name:18s} B coverage {m['b']['overall']['coverage']:.3f}  A {m['a_source_test']['overall']['coverage']:.3f}  "
              f"B sepsis {m['b']['by_true_class']['Sepsis']['covered']}/{m['b']['by_true_class']['Sepsis']['n']}")


if __name__ == '__main__':
    main()
