"""TRUSTPORT AI: Hospital B fingerprint and outcome-blinded warnings (research only).

OUTCOMES HIDDEN. This module reads exactly two inputs and nothing else:
  * A reference: A conformal-calibration cohort, ICU hour 6 (the cohort the prediction sets assume
    new patients resemble). Its SepsisLabel column is dropped at read time and never enters memory.
  * B target:   B_primary_BLINDED.csv, ICU hour 6. It has no label column.
It never opens *_LABELS_*, *_EVALUATION_ONLY*, *_PRIVATE* or raw training_setB files
(test_fingerprint_v3.py enforces this with an audit hook and a copy holding only these two files).

What it computes (features and model outputs only):
  case mix (standardized mean differences), lab/vital observation rates by hour 6,
  V3 score and prediction-set distributions, an A-vs-B domain classifier (overlap, ESS of the
  weights that would make A look like B), and subgroup shares. Pre-registered rules turn these
  into warnings, which are appended to results/warning_ledger.json BEFORE any outcome reveal.

Lab observation is a proxy for testing patterns; it is not evidence of why a clinician ordered a test.

Run:  python fingerprint_v3.py
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from conformal_v3 import STATES, predict_sets, set_state
from prepare_data_v3 import LABS, VITALS

ROOT = Path(__file__).resolve().parent
A_PATH = ROOT / 'data/processed_v3/A_conformal_calibration_primary.csv'
B_PATH = ROOT / 'data/processed_v3/B_primary_BLINDED.csv'
OUT = ROOT / 'results' / 'fingerprint_v3.json'
LEDGER = ROOT / 'results' / 'warning_ledger.json'
LABEL_COLUMNS = {'SepsisLabel', 'label', 'y_true', 'true_label'}
MIN_CELL = 10  # small-cell suppression for subgroup counts
SEED = 2026

# Pre-registered warning rules. Changing these after the reveal would defeat the point; the ledger
# stores them with every entry.
RULES = {
    'domain_auc_caution': 0.70, 'domain_auc_warning': 0.80,
    'ess_fraction_warning': 0.25,
    'observation_rate_diff': 0.15,
    'smd_flag': 0.20,
    'set_state_shift': 0.10,
    'subgroup_share_ratio': 1.5, 'subgroup_min_b': 50, 'subgroup_low_overlap_propensity': 0.80,
}
CASE_MIX = {  # feature -> display name; continuous values compared where observed
    'Age_current': 'Age', 'Gender_current': 'Male share', 'HospAdmTime_current': 'Hours from hospital to ICU admission',
    'hours_available': 'Hours of record by hour 6', 'labs_observed_ever': 'Lab types measured by hour 6',
    'labs_observed_now': 'Lab types measured at hour 6', 'HR_last': 'Heart rate (last)', 'MAP_last': 'Mean arterial pressure (last)',
    'Resp_last': 'Respiratory rate (last)', 'Temp_last': 'Temperature (last)', 'O2Sat_last': 'SpO2 (last)', 'SBP_last': 'Systolic BP (last)',
}


# ---------------------------------------------------------------- loading (the label boundary)
def load_inputs(a_path: Path = A_PATH, b_path: Path = B_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.read_csv(a_path, low_memory=False, usecols=lambda c: c not in LABEL_COLUMNS)
    b = pd.read_csv(b_path, low_memory=False)
    leaked = LABEL_COLUMNS & set(b.columns)
    if leaked:
        raise RuntimeError(f'Hospital B input carries label columns {leaked}; refusing to run blind analysis')
    if set(a.landmark_hour) != {6} or set(b.landmark_hour) != {6}:
        raise RuntimeError('Expected ICU hour 6 rows only')
    return a, b


# ---------------------------------------------------------------- statistics
def smd(a: pd.Series, b: pd.Series) -> float | None:
    """Standardized mean difference (B - A) on observed values; pooled SD."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    sd = math.sqrt((a.var() + b.var()) / 2)
    if sd == 0:
        return 0.0 if a.mean() == b.mean() else math.copysign(math.inf, b.mean() - a.mean())
    return float((b.mean() - a.mean()) / sd)


def ess(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def hist(x: np.ndarray, edges: np.ndarray) -> list[int]:
    return np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0].astype(int).tolist()


def suppress(n: int):
    return n if n >= MIN_CELL else None  # None = "<10", shown as suppressed


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- fingerprint
def subgroups(df: pd.DataFrame) -> dict[str, pd.Series]:
    unit = np.where(df.Unit1_current.eq(1), 'Medical ICU', np.where(df.Unit2_current.eq(1), 'Surgical ICU', 'Unit not recorded'))
    return {
        'Age': pd.cut(df.Age_current, [0, 45, 65, 80, 200], right=False, labels=['under 45', '45 to 64', '65 to 79', '80 and over']).astype(str),
        'Sex': np.where(df.Gender_current.eq(1), 'male', 'female'),
        'ICU unit': unit,
        'Lab testing by hour 6': pd.cut(df.labs_observed_ever, [-1, 4, 9, 100], labels=['0 to 4 lab types', '5 to 9 lab types', '10 or more']).astype(str),
    }


CASE_MIX_DOMAIN = ['Age_current', 'Gender_current', 'HospAdmTime_current', 'HR_last', 'O2Sat_last',
                   'Temp_last', 'SBP_last', 'MAP_last', 'Resp_last']


def domain(xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Cross-fitted P(B | x) with balanced classes; returns A propensities, B propensities, AUROC."""
    X, y = np.vstack([xa, xb]), np.r_[np.zeros(len(xa)), np.ones(len(xb))]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                         class_weight='balanced', random_state=SEED)
    e = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
    e = np.clip(e, 1e-3, 1 - 1e-3)
    return e[:len(xa)], e[len(xa):], float(roc_auc_score(y, e))


LEVEL_ORDER = {'Age': ['under 45', '45 to 64', '65 to 79', '80 and over'], 'Sex': ['female', 'male'],
               'ICU unit': ['Medical ICU', 'Surgical ICU', 'Unit not recorded'],
               'Lab testing by hour 6': ['0 to 4 lab types', '5 to 9 lab types', '10 or more']}


def compute(a: pd.DataFrame, b: pd.DataFrame, model) -> dict:
    nA, nB = len(a), len(b)
    feats = model.features

    signals = []
    for s in VITALS + LABS:
        ra, rb = float(a[f'{s}_ever_observed'].mean()), float(b[f'{s}_ever_observed'].mean())
        signals.append({'signal': s, 'kind': 'vital' if s in VITALS else 'lab',
                        'a_rate_by_hour6': ra, 'b_rate_by_hour6': rb, 'diff': rb - ra,
                        'a_rate_at_hour6': float(a[f'{s}_observed_now'].mean()),
                        'b_rate_at_hour6': float(b[f'{s}_observed_now'].mean())})
    signals.sort(key=lambda r: -abs(r['diff']))

    casemix = [{'feature': f, 'name': name, 'smd': smd(a[f], b[f]),
                'a_mean': float(a[f].mean()), 'b_mean': float(b[f].mean()),
                'a_n': int(a[f].notna().sum()), 'b_n': int(b[f].notna().sum())} for f, name in CASE_MIX.items()]
    unit_a, unit_b = a.Unit1_current.notna(), b.Unit1_current.notna()
    casemix.append({'feature': 'unit_recorded', 'name': 'ICU unit recorded', 'smd': smd(unit_a.astype(float), unit_b.astype(float)),
                    'a_mean': float(unit_a.mean()), 'b_mean': float(unit_b.mean()), 'a_n': nA, 'b_n': nB})

    # Model outputs: no labels needed.
    pa = model.predict_features(a[feats]).risk_calibrated.to_numpy()
    pb = model.predict_features(b[feats]).risk_calibrated.to_numpy()
    edges = np.array([0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 1.0])
    outputs = {'score_bins': edges.tolist(), 'a_hist': hist(pa, edges), 'b_hist': hist(pb, edges),
               'a_median': float(np.median(pa)), 'b_median': float(np.median(pb)),
               'a_p90': float(np.quantile(pa, 0.9)), 'b_p90': float(np.quantile(pb, 0.9)), 'sets': {}}
    states_b = {}
    for method, m in (model.conformal or {}).get('methods', {}).items():
        q = [math.inf if v is None else v for v in m['q']]
        sa = [set_state(r) for r in predict_sets(pa, q)]
        sb = [set_state(r) for r in predict_sets(pb, q)]
        states_b[method] = np.array(sb)
        outputs['sets'][method] = {'a': {s: sa.count(s) / nA for s in STATES}, 'b': {s: sb.count(s) / nB for s in STATES},
                                   'a_n': nA, 'b_n': nB}

    # Domain classifier: can features alone tell A from B? Balanced classes, so propensity 0.5 = no signal.
    ea, eb, auc = domain(a[feats].to_numpy(np.float32), b[feats].to_numpy(np.float32))
    w = ea / (1 - ea)  # density ratio p_B(x)/p_A(x) up to a constant (balanced classes)
    pedges = np.linspace(0, 1, 21)
    overlap = {'domain_auc': auc, 'folds': 5,
               'propensity_bins': pedges.tolist(), 'a_hist': hist(ea, pedges), 'b_hist': hist(eb, pedges),
               'ess': ess(w), 'ess_fraction': ess(w) / nA, 'n_a': nA,
               'max_weight_share': float(w.max() / w.sum()),
               'b_share_outside_a_support': float((eb > 0.95).mean()),
               'a_share_unlike_b': float((ea < 0.05).mean()),
               'meaning': 'Weights that would make the A reference look like B; ESS = (sum w)^2 / sum w^2',
               'by_group': {}}
    # Same question asked of two disjoint feature groups: who the patients are vs what was measured.
    # Case-mix values are median-imputed (pooled) so missingness cannot leak the observation pattern.
    cm = CASE_MIX_DOMAIN
    pooled = pd.concat([a[cm], b[cm]])
    va, vb = (d[cm].fillna(pooled.median()).to_numpy(np.float32) for d in (a, b))
    obs = [f for f in feats if f.endswith(('_observed_now', '_ever_observed'))] + ['labs_observed_ever', 'labs_observed_now', 'hours_available']
    for name, (xa, xb, cols) in {'case_mix': (va, vb, cm),
                                 'observation_pattern': (a[obs].to_numpy(np.float32), b[obs].to_numpy(np.float32), obs)}.items():
        ga_, gb_, gauc = domain(xa, xb)
        gw = ga_ / (1 - ga_)
        overlap['by_group'][name] = {'domain_auc': gauc, 'ess': ess(gw), 'ess_fraction': ess(gw) / nA,
                                     'n_features': len(cols), 'features': cols if len(cols) <= 12 else f'{len(cols)} mask features'}

    groups = []
    ga, gb = subgroups(a), subgroups(b)
    for dim in ga:
        for level in [l for l in LEVEL_ORDER[dim] if l in set(ga[dim]) | set(gb[dim])]:
            ma, mb = np.asarray(ga[dim]) == level, np.asarray(gb[dim]) == level
            row = {'dimension': dim, 'level': level, 'a_n': suppress(int(ma.sum())), 'b_n': suppress(int(mb.sum())),
                   'a_share': float(ma.mean()), 'b_share': float(mb.mean()),
                   'share_ratio': float(mb.mean() / ma.mean()) if ma.any() else None,
                   'b_mean_propensity': float(eb[mb].mean()) if mb.sum() >= MIN_CELL else None}
            if 'class_conditional' in states_b and mb.sum() >= MIN_CELL:
                row['b_both_rate'] = float((states_b['class_conditional'][mb] == '{Both}').mean())
            groups.append(row)

    result = {
        'mode': 'blind', 'outcomes': 'HIDDEN', 'labels_read': False,
        'model_version': model.metadata['model_version'],
        'feature_set_sha256_16': hashlib.sha256(json.dumps(feats).encode()).hexdigest()[:16],
        'cohorts': {'a': {'name': 'Hospital A conformal-calibration cohort, ICU hour 6', 'n': nA},
                    'b': {'name': 'Hospital B, ICU hour 6, all eligible patients', 'n': nB}},
        'signals': signals, 'casemix': casemix, 'outputs': outputs, 'overlap': overlap, 'subgroups': groups,
        'rules': RULES,
        'notes': ['Observation rates are a proxy for testing patterns, not clinician intent',
                  'Differences are associations; none of this says why coverage would change',
                  f'Subgroup counts under {MIN_CELL} are suppressed'],
    }
    result['warnings'] = warnings(result)
    return result


def warnings(r: dict) -> list[dict]:
    out = []
    W = lambda id_, severity, subject, observed, threshold, message: out.append(
        {'id': id_, 'severity': severity, 'subject': subject, 'observed': observed, 'threshold': threshold, 'message': message})
    ov = r['overlap']
    if ov['domain_auc'] >= RULES['domain_auc_caution']:
        sev = 'warning' if ov['domain_auc'] >= RULES['domain_auc_warning'] else 'caution'
        W('domain_separable', sev, 'Hospital mix', ov['domain_auc'], RULES[f'domain_auc_{sev}'],
          f"Features alone tell Hospital A from B with AUROC {ov['domain_auc']:.3f}. The prediction sets assume B patients resemble A.")
    if ov['ess_fraction'] < RULES['ess_fraction_warning']:
        W('weak_overlap', 'warning', 'Reweighting', ov['ess_fraction'], RULES['ess_fraction_warning'],
          f"Reweighting A to look like B keeps an effective {ov['ess']:.0f} of {ov['n_a']:,} patients. Weighted corrections would rest on few people.")
    for s in r['signals']:
        if abs(s['diff']) >= RULES['observation_rate_diff']:
            W(f"obs_{s['signal']}", 'caution', s['signal'], s['diff'], RULES['observation_rate_diff'],
              f"{s['signal']} measured by hour 6 in {s['a_rate_by_hour6']:.0%} of A and {s['b_rate_by_hour6']:.0%} of B patients.")
    for c in r['casemix']:
        if c['smd'] is not None and abs(c['smd']) >= RULES['smd_flag']:
            W(f"casemix_{c['feature']}", 'caution', c['name'], c['smd'], RULES['smd_flag'],
              f"{c['name']} differs between hospitals (standardized difference {c['smd']:+.2f}).")
    for method, s in r['outputs']['sets'].items():
        for st in STATES:
            d = s['b'][st] - s['a'][st]
            if abs(d) >= RULES['set_state_shift']:
                W(f'sets_{method}_{st}', 'warning', f'Prediction sets ({method.replace("_", "-")})', d, RULES['set_state_shift'],
                  f"{st} sets: {s['a'][st]:.0%} of A, {s['b'][st]:.0%} of B. Set behaviour shifts before any outcome is known.")
    for g in r['subgroups']:
        if (g['share_ratio'] and g['share_ratio'] >= RULES['subgroup_share_ratio'] and (g['b_n'] or 0) >= RULES['subgroup_min_b']
                and (g['b_mean_propensity'] or 0) >= RULES['subgroup_low_overlap_propensity']):
            W(f"group_{g['dimension']}_{g['level']}", 'caution', f"{g['dimension']}: {g['level']}", g['share_ratio'],
              RULES['subgroup_share_ratio'],
              f"Candidate vulnerable group: {g['b_share']:.0%} of B against {g['a_share']:.0%} of A, and poorly matched by A patients.")
    return out


def append_ledger(result: dict, inputs: dict, ledger: Path = LEDGER) -> dict:
    """Append-only record of what was warned, sealed by a content hash, before any reveal."""
    body = {'stage': 'blind', 'model_version': result['model_version'],
            'feature_set_sha256_16': result['feature_set_sha256_16'], 'inputs': inputs, 'labels_read': False,
            'rules': result['rules'], 'warnings': result['warnings']}
    content = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    entries = json.loads(ledger.read_text()) if ledger.exists() else []
    if entries and entries[-1]['content_sha256'] == content:
        return entries[-1]  # identical evidence already recorded
    entry = {'entry_id': len(entries) + 1, 'recorded_at': datetime.now(timezone.utc).isoformat(),
             'content_sha256': content, **body}
    ledger.parent.mkdir(exist_ok=True)
    ledger.write_text(json.dumps(entries + [entry], indent=2))
    return entry


def run(a_path: Path = A_PATH, b_path: Path = B_PATH) -> tuple[dict, dict]:
    from v3_adapter import load_v3
    a, b = load_inputs(a_path, b_path)
    result = compute(a, b, load_v3())
    inputs = {'a': {'file': Path(a_path).name, 'sha256_16': _sha(Path(a_path)), 'n': len(a),
                    'columns_read': 'all except label columns'},
              'b': {'file': Path(b_path).name, 'sha256_16': _sha(Path(b_path)), 'n': len(b)}}
    result['inputs'] = inputs
    result['created_at'] = datetime.now(timezone.utc).isoformat()
    return result, inputs


def main():
    result, inputs = run()
    entry = append_ledger(result, inputs)
    result['ledger_entry'] = {'entry_id': entry['entry_id'], 'recorded_at': entry['recorded_at'],
                              'content_sha256': entry['content_sha256']}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    ov = result['overlap']
    print(f"A n={inputs['a']['n']}  B n={inputs['b']['n']}  domain AUROC {ov['domain_auc']:.3f}  "
          f"ESS {ov['ess']:.0f} ({ov['ess_fraction']:.1%})  B outside A support {ov['b_share_outside_a_support']:.1%}")
    for k, s in result['outputs']['sets'].items():
        print(f"  sets {k:17s} A {({x: round(v, 3) for x, v in s['a'].items()})}\n  {'':23s}B {({x: round(v, 3) for x, v in s['b'].items()})}")
    for g, v in ov["by_group"].items():
        print(f"  {g:20s} domain AUROC {v['domain_auc']:.3f}  ESS {v['ess']:.0f} ({v['ess_fraction']:.1%})")
    print(f"top observation shifts: {[(s['signal'], round(s['diff'], 3)) for s in result['signals'][:6]]}")
    print(f"{len(result['warnings'])} warnings, ledger entry {entry['entry_id']} {entry['content_sha256'][:12]}")
    for w in result['warnings']:
        print(f"  [{w['severity']}] {w['message']}")


if __name__ == '__main__':
    main()
