"""TRUSTPORT AI: coverage autopsy (research only). Attribution under assumptions, not causal proof.

Question: how much of the coverage change from Hospital A to Hospital B is associated with
  (1) case mix (who the patients are), (2) lab-observation pattern (what was measured), and
  (3) a residual nothing measured here explains?

Method (importance reweighting of Hospital A's held-out source-test patients, frozen sets):
  Cov_A            measured coverage at A
  Cov_A[c]         A reweighted to B's case mix          w_c = p_B(case mix)/p_A(case mix)
  Cov_A[m]         A reweighted to B's observation pattern
  Cov_A[c+m]       A reweighted on both
  Cov_B            measured coverage at B
  Order "case mix first":  case mix = Cov_A[c] - Cov_A,   pattern = Cov_A[c+m] - Cov_A[c]
  Order "pattern first":   pattern  = Cov_A[m] - Cov_A,   case mix = Cov_A[c+m] - Cov_A[m]
  Residual = Cov_B - Cov_A[c+m] (same in both orders); reported components = average of the orders.
  Density ratios come from cross-fitted logistic domain classifiers (balanced classes).
  Intervals: patient bootstrap (A and B resampled separately; weight models refit in each draw).

Pre-registered gates (fixed before any autopsy number existed; see GATES):
  a reweighting is usable only if ESS >= 10% of the A patients it weights, ESS >= 50 (20 when only
  sepsis patients are weighted), and at most 10% of B lies outside A's support (propensity > 0.95).
  A component that needs an unusable reweighting is NOT ESTIMABLE and gets no number on screen.

Requires the logged reveal (results/reveal_log.json); reads Hospital B labels only after it.
Run: python autopsy_v3.py
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from conformal_v3 import predict_sets
from fingerprint_v3 import CASE_MIX_DOMAIN

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('TRUSTPORT_RESULTS', ROOT / 'results'))
A_TEST = ROOT / 'data/processed_v3/A_source_test_primary.csv'
B_FEATURES = ROOT / 'data/processed_v3/B_primary_BLINDED.csv'
B_LABELS = Path(os.environ.get('TRUSTPORT_B_LABELS', ROOT / 'data/processed_v3/B_primary_LABELS_EVALUATION_ONLY.csv'))
SEED = 2026
N_BOOT = 200
GATES = {'min_ess_fraction': 0.10, 'min_ess': 50, 'min_ess_sepsis': 20, 'max_b_outside_support': 0.10,
         'support_propensity': 0.95}


def observation_columns(cols) -> list[str]:
    return [c for c in cols if c.endswith(('_observed_now', '_ever_observed'))] + \
           ['labs_observed_ever', 'labs_observed_now', 'hours_available']


# ---------------------------------------------------------------- estimator (generic: reused by the twin)
def propensity(xa: np.ndarray, xb: np.ndarray, cross_fit: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """P(B | x) with balanced classes, so e/(1-e) estimates p_B(x)/p_A(x) up to a constant."""
    X = StandardScaler().fit_transform(np.vstack([xa, xb]))
    y = np.r_[np.zeros(len(xa)), np.ones(len(xb))]
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000)
    if cross_fit:
        e = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
    else:
        e = clf.fit(X, y).predict_proba(X)[:, 1]
    e = np.clip(e, 1e-3, 1 - 1e-3)
    return e[:len(xa)], e[len(xa):]


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and w.sum() > 0 else 0.0


def weighted_cov(cov: np.ndarray, w: np.ndarray) -> float:
    return float((cov * w).sum() / w.sum())


def decompose(groups_a: dict, groups_b: dict, cov_a: np.ndarray, cov_b: np.ndarray, subset_a: np.ndarray | None = None,
              cross_fit: bool = True) -> dict:
    """groups_*: {'case_mix': X, 'pattern': X}. subset_a restricts the coverage average to some A patients
    (e.g. true sepsis); weights are still estimated on all patients (covariate-shift assumption)."""
    sub = np.ones(len(cov_a), bool) if subset_a is None else subset_a
    covA, covB = float(cov_a[sub].mean()), float(cov_b.mean())
    fits = {}
    for key, cols in {'case_mix': ['case_mix'], 'pattern': ['pattern'], 'both': ['case_mix', 'pattern']}.items():
        xa = np.hstack([groups_a[c] for c in cols]); xb = np.hstack([groups_b[c] for c in cols])
        ea, eb = propensity(xa, xb, cross_fit)
        w = (ea / (1 - ea))[sub]
        fits[key] = {'cov': weighted_cov(cov_a[sub], w), 'ess': ess(w), 'n': int(sub.sum()),
                     'ess_fraction': ess(w) / int(sub.sum()), 'b_outside_support': float((eb > GATES['support_propensity']).mean())}
    c, m, cm = fits['case_mix']['cov'], fits['pattern']['cov'], fits['both']['cov']
    orders = {'case_mix_first': {'case_mix': c - covA, 'pattern': cm - c},
              'pattern_first': {'pattern': m - covA, 'case_mix': cm - m}}
    avg = {k: (orders['case_mix_first'][k] + orders['pattern_first'][k]) / 2 for k in ('case_mix', 'pattern')}
    return {'cov_a': covA, 'cov_b': covB, 'change': covB - covA, 'reweighted': fits, 'orders': orders,
            'average': {**avg, 'residual': covB - cm},
            'case_mix_alone': c - covA}  # first step of the case-mix-first order; needs only case-mix weights


def gate(fit: dict, sepsis_only: bool) -> tuple[bool, list[str]]:
    why = []
    if fit['ess_fraction'] < GATES['min_ess_fraction']:
        why.append(f"effective sample {fit['ess']:.0f} is {fit['ess_fraction']:.1%} of {fit['n']} (needs {GATES['min_ess_fraction']:.0%})")
    floor = GATES['min_ess_sepsis'] if sepsis_only else GATES['min_ess']
    if fit['ess'] < floor:
        why.append(f"effective sample {fit['ess']:.1f} under {floor}")
    if fit['b_outside_support'] > GATES['max_b_outside_support']:
        why.append(f"{fit['b_outside_support']:.0%} of Hospital B lies outside Hospital A's range (allowed {GATES['max_b_outside_support']:.0%})")
    return not why, why


def judge(point: dict, sepsis_only: bool) -> dict:
    """Which components are estimable. Case mix needs the case-mix weights (and, for the second order, the
    pattern weights). Pattern and residual need the combined weights, so they fall together."""
    ok = {k: gate(f, sepsis_only) for k, f in point['reweighted'].items()}
    est = {'case_mix': ok['case_mix'][0] and ok['both'][0] and ok['pattern'][0],
           'pattern': ok['both'][0] and ok['pattern'][0],
           'residual': ok['both'][0]}
    est['case_mix_alone'] = ok['case_mix'][0]
    return {'estimable': est, 'gate_failures': {k: v[1] for k, v in ok.items() if v[1]}}


# ---------------------------------------------------------------- real run
def load(model):
    a = pd.read_csv(A_TEST, low_memory=False)
    b = pd.read_csv(B_FEATURES, low_memory=False).merge(
        pd.read_csv(B_LABELS, usecols=['patient_id', 'landmark_hour', 'SepsisLabel']),
        on=['patient_id', 'landmark_hour'], validate='one_to_one')
    q = [math.inf if v is None else v for v in model.conformal['methods']['class_conditional']['q']]
    out = {}
    for name, df in (('a', a), ('b', b)):
        p = model.predict_features(df[model.features]).risk_calibrated.to_numpy()
        y = df.SepsisLabel.to_numpy().astype(int)
        cov = predict_sets(p, q)[np.arange(len(y)), y].astype(float)
        out[name] = (df, y, cov)
    pooled_median = pd.concat([a[CASE_MIX_DOMAIN], b[CASE_MIX_DOMAIN]]).median()
    obs = observation_columns(model.features)
    groups = {n: {'case_mix': df[CASE_MIX_DOMAIN].fillna(pooled_median).to_numpy(float),
                  'pattern': df[obs].to_numpy(float)} for n, (df, _, _) in out.items()}
    return out, groups


def run(n_boot: int = N_BOOT) -> dict:
    log = json.loads((RESULTS / 'reveal_log.json').read_text()) if (RESULTS / 'reveal_log.json').exists() else []
    if not log:
        raise RuntimeError('No logged reveal. The autopsy reads Hospital B outcomes, so the reveal must come first.')
    from v3_adapter import load_v3
    model = load_v3()
    data, groups = load(model)
    (_, ya, cova), (_, yb, covb) = data['a'], data['b']
    rng = np.random.default_rng(SEED)
    metrics = {}
    for metric, sub_a, sub_b in (('overall', None, np.ones(len(yb), bool)), ('sepsis', ya == 1, yb == 1)):
        point = decompose(groups['a'], groups['b'], cova, covb[sub_b], sub_a)
        verdict = judge(point, metric == 'sepsis')
        draws = []
        for _ in range(n_boot):  # patient bootstrap; weight models refit in-sample per draw for speed
            ia, ib = rng.integers(0, len(ya), len(ya)), rng.integers(0, len(yb), len(yb))
            ga = {k: v[ia] for k, v in groups['a'].items()}; gb = {k: v[ib] for k, v in groups['b'].items()}
            sa = None if sub_a is None else sub_a[ia]
            if sa is not None and sa.sum() == 0:
                continue
            d = decompose(ga, gb, cova[ia], covb[ib][sub_b[ib]], sa, cross_fit=False)
            draws.append([d['change'], d['average']['case_mix'], d['average']['pattern'], d['average']['residual'], d['case_mix_alone']])
        draws = np.array(draws)
        ci = {k: [float(np.quantile(draws[:, i], 0.025)), float(np.quantile(draws[:, i], 0.975))]
              for i, k in enumerate(('change', 'case_mix', 'pattern', 'residual', 'case_mix_alone'))}
        metrics[metric] = {**point, **verdict, 'ci95': ci, 'bootstrap_draws': len(draws),
                           'a_n': int(len(ya) if sub_a is None else sub_a.sum()), 'b_n': int(sub_b.sum())}
    return {
        'state': 'MEASURED', 'model_version': model.metadata['model_version'],
        'method': __doc__.split('Pre-registered')[0].strip(), 'gates': GATES, 'n_boot': n_boot,
        'reference': {'a': 'Hospital A source test, ICU hour 6 (held out, labelled)', 'b': 'Hospital B, ICU hour 6'},
        'sets': 'class-conditional, frozen Hospital A thresholds',
        'feature_groups': {'case_mix': CASE_MIX_DOMAIN, 'pattern': f'{len(observation_columns(model.features))} observation features'},
        'follows_reveal': {k: log[-1][k] for k in ('reveal_id', 'revealed_at', 'requested_by')},
        'metrics': metrics,
        'warnings': ['Attribution under assumptions (covariate shift, correct density ratios), not causal proof',
                     'Lab observation is a proxy for testing patterns, not clinician intent',
                     'Hospital A has only 38 sepsis patients in its held-out test set',
                     'Sensitivity: case-mix weights here (logistic, A source test) keep far fewer effective patients than the '
                     'blind fingerprint (gradient boosting, A calibration cohort); the weight model matters. Not tuned after the fact.'],
        'post_hoc': ['The "case mix alone" line was added after the first run showed the full decomposition was not '
                     'estimable. It is the first step of the pre-registered case-mix-first order and uses the same gates.'],
        'created_at': datetime.now(timezone.utc).isoformat(),
    }


def main():
    r = run()
    (RESULTS / 'autopsy_v3.json').write_text(json.dumps(r, indent=2))
    for metric, m in r['metrics'].items():
        print(f"\n{metric}: A {m['cov_a']:.3f} -> B {m['cov_b']:.3f}  change {m['change']:+.3f} {np.round(m['ci95']['change'], 3)}")
        for k, f in m['reweighted'].items():
            print(f"  weights {k:9s} ESS {f['ess']:7.1f} ({f['ess_fraction']:.1%})  B outside support {f['b_outside_support']:.1%}  cov {f['cov']:.3f}")
        for k in ('case_mix', 'pattern', 'residual', 'case_mix_alone'):
            v = m['case_mix_alone'] if k == 'case_mix_alone' else m['average'][k]
            print(f"  {k:14s} {v:+.3f} {np.round(m['ci95'][k], 3)}  estimable={m['estimable'][k]}")
        print('  orders', {o: {k: round(v, 3) for k, v in d.items()} for o, d in m['orders'].items()})
        for k, why in m['gate_failures'].items():
            print(f"  gate {k}: {why}")


if __name__ == '__main__':
    main()
