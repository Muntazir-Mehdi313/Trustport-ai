"""TRUSTPORT AI: oracle digital twin (SYNTHETIC ONLY, research only).

A made-up pair of hospitals where the cause of any coverage change is known by construction, so the
coverage-autopsy estimator (autopsy_v3.decompose, the same code run on real data) can be graded
against the right answer. This module never reads, writes or changes a real patient record; it
imports no data loader and opens no file (test_twin_v3.py enforces this).

The synthetic world, per patient:
  severity s ~ N(mu, 1); age a ~ N(0, 1); a vital-sign summary v = s + noise    (case mix: v, a)
  three labs, each tested with P = sigmoid(logit(rate) + follows * s)           (observation pattern)
  lactate excess = max(s + noise, 0) when tested (only raised lactate counts)
  hidden factor h ~ N(hidden, 1), never recorded; it raises true risk only     (unmeasured cause)
  outcome y ~ Bernoulli(sigmoid(-2.4 + 1.4 s + 0.3 a + 1.3 h))
  frozen synthetic model: risk = sigmoid(-2.8 + 0.6 v + 0.3 a + 1.3 lactate_if_tested + 0.5 tested)
Hospital S (source) is fixed at the default knobs. Hospital T (target) takes the slider values.
Prediction sets: class-conditional split conformal, alpha 0.10, calibrated once on a large S sample.

Oracle truth: the same random draws (common random numbers, 200,000 patients) pushed through
  S, S with T's case mix, S with T's testing policy, S with both, and T. Components are defined in the
  same two orders as the estimator and averaged. Estimate: autopsy_v3.decompose on 6,000 + 6,000 sampled
  patients, with the same pre-registered overlap gates.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from autopsy_v3 import decompose, judge
from conformal_v3 import conformal_quantile, predict_sets

DEFAULTS = {'severity_shift': 0.0, 'testing_rate': 0.5, 'testing_follows_severity': 0.0, 'hidden_shift': 0.0}
BOUNDS = {'severity_shift': (-1.0, 1.5), 'testing_rate': (0.05, 0.95),
          'testing_follows_severity': (0.0, 2.0), 'hidden_shift': (0.0, 1.5)}
PRESETS = {
    'reset': {'label': 'Reset: identical hospitals', 'knobs': DEFAULTS},
    'reduced_testing': {'label': 'Reduced lactate testing', 'knobs': {**DEFAULTS, 'testing_rate': 0.15}},
    'sicker_mix': {'label': 'Higher severity mix', 'knobs': {**DEFAULTS, 'severity_shift': 0.8}},
    'combined': {'label': 'Combined shift', 'knobs': {**DEFAULTS, 'severity_shift': 0.8, 'testing_rate': 0.15,
                                                     'testing_follows_severity': 1.0}},
    'hidden_cause': {'label': 'Hidden cause', 'knobs': {**DEFAULTS, 'hidden_shift': 1.0}},
    'no_overlap': {'label': 'Little overlap', 'knobs': {**DEFAULTS, 'severity_shift': 1.5, 'testing_rate': 0.05,
                                                      'testing_follows_severity': 2.0}},
}
N_SAMPLE, N_ORACLE, N_CAL, ALPHA = 6000, 200_000, 50_000, 0.10
LAB_OFFSETS = np.array([0.0, 0.3, -0.3])  # three labs, slightly different base testing rates
sig = lambda z: 1 / (1 + np.exp(-z))
logit = lambda p: math.log(p / (1 - p))


def validate(knobs: dict) -> dict:
    out = {}
    for k, (lo, hi) in BOUNDS.items():
        v = float(knobs.get(k, DEFAULTS[k]))
        if not (lo <= v <= hi) or math.isnan(v):
            raise ValueError(f'{k} must be between {lo} and {hi}')
        out[k] = v
    unknown = set(knobs) - set(BOUNDS)
    if unknown:
        raise ValueError(f'unknown knobs: {sorted(unknown)}')
    return out


def noise(n: int, seed: int) -> dict:
    r = np.random.default_rng(seed)
    return {'s': r.normal(size=n), 'a': r.normal(size=n), 'v': r.normal(0, 0.5, n), 'h': r.normal(size=n),
            'test': r.random((n, 3)), 'lac': r.normal(0, 0.6, n), 'y': r.random(n)}


def world(z: dict, severity_shift, testing_rate, testing_follows_severity, hidden_shift) -> dict:
    s = z['s'] + severity_shift
    v = s + z['v']
    tested = z['test'] < sig(logit(testing_rate) + LAB_OFFSETS + testing_follows_severity * s[:, None])
    lactate = np.where(tested[:, 0], np.maximum(s + z['lac'], 0.0), 0.0)  # only raised lactate adds risk
    y = (z['y'] < sig(-2.4 + 1.4 * s + 0.3 * z['a'] + 1.3 * (z['h'] + hidden_shift))).astype(int)
    p = sig(-2.8 + 0.6 * v + 0.3 * z['a'] + 1.3 * lactate + 0.5 * tested[:, 0])
    return {'case_mix': np.column_stack([v, z['a']]), 'pattern': tested.astype(float), 'y': y, 'p': p}


@lru_cache(maxsize=1)
def thresholds() -> tuple[float, float]:
    """Class-conditional conformal thresholds, calibrated once on a large Hospital S sample (frozen)."""
    w = world(noise(N_CAL, 99), **DEFAULTS)
    s = np.column_stack([w['p'], 1 - w['p']])  # s_y = 1 - p_y
    true_s = s[np.arange(len(w['y'])), w['y']]
    return tuple(conformal_quantile(true_s[w['y'] == c], ALPHA) for c in (0, 1))


def covered(w: dict) -> np.ndarray:
    return predict_sets(w['p'], list(thresholds()))[np.arange(len(w['y'])), w['y']].astype(float)


def sepsis_cov(w: dict) -> float:
    return float(covered(w)[w['y'] == 1].mean())


@lru_cache(maxsize=1)
def _oracle_noise():
    return noise(N_ORACLE, 7)


def oracle(t: dict) -> dict:
    z, S = _oracle_noise(), DEFAULTS
    cs = {'S': S, 'C': {**S, 'severity_shift': t['severity_shift']},
          'M': {**S, 'testing_rate': t['testing_rate'], 'testing_follows_severity': t['testing_follows_severity']},
          'CM': {**t, 'hidden_shift': S['hidden_shift']}, 'T': t}
    cov = {k: sepsis_cov(world(z, **v)) for k, v in cs.items()}
    orders = {'case_mix_first': {'case_mix': cov['C'] - cov['S'], 'pattern': cov['CM'] - cov['C']},
              'pattern_first': {'pattern': cov['M'] - cov['S'], 'case_mix': cov['CM'] - cov['M']}}
    avg = {k: (orders['case_mix_first'][k] + orders['pattern_first'][k]) / 2 for k in ('case_mix', 'pattern')}
    return {'cov_s': cov['S'], 'cov_t': cov['T'], 'change': cov['T'] - cov['S'], 'orders': orders,
            'average': {**avg, 'residual': cov['T'] - cov['CM']}, 'case_mix_alone': cov['C'] - cov['S'],
            'n': N_ORACLE}


def scenario(knobs: dict, seed: int = 1) -> dict:
    t = validate(knobs)
    ws, wt = world(noise(N_SAMPLE, 1000 + seed), **DEFAULTS), world(noise(N_SAMPLE, 2000 + seed), **t)
    cs, ct = covered(ws), covered(wt)
    est = decompose({k: ws[k] for k in ('case_mix', 'pattern')}, {k: wt[k] for k in ('case_mix', 'pattern')},
                    cs, ct[wt['y'] == 1], ws['y'] == 1)
    verdict = judge(est, sepsis_only=True)
    truth = oracle(t)
    keys = ('case_mix', 'pattern', 'residual')
    error = {k: est['average'][k] - truth['average'][k] for k in keys}
    error['case_mix_alone'] = est['case_mix_alone'] - truth['case_mix_alone']
    return {
        'state': 'SYNTHETIC', 'synthetic': True, 'knobs': t, 'source_knobs': DEFAULTS, 'seed': int(seed),
        'metric': 'Coverage of sepsis patients, class-conditional sets (alpha 0.10)',
        'thresholds': list(thresholds()),
        'sample': {'n_s': N_SAMPLE, 'n_t': N_SAMPLE, 'sepsis_s': int(ws['y'].sum()), 'sepsis_t': int(wt['y'].sum()),
                   'testing_rate_s': float(ws['pattern'][:, 0].mean()), 'testing_rate_t': float(wt['pattern'][:, 0].mean())},
        'oracle': truth,
        'estimate': {'cov_s': est['cov_a'], 'cov_t': est['cov_b'], 'change': est['change'], 'average': est['average'],
                     'orders': est['orders'], 'case_mix_alone': est['case_mix_alone'],
                     'reweighted': est['reweighted'], **verdict},
        'error': error,
        # two-sample binomial SE of the sample change: differences inside about +/-2 SE are sampling noise
        'noise_2se': 2 * math.sqrt(sum(c * (1 - c) / n for c, n in ((est['cov_a'], int(ws['y'].sum())), (est['cov_b'], int(wt['y'].sum()))))),
        'notes': ['Synthetic patients only; no real record is read, written or changed',
                  'Oracle uses 200,000 synthetic patients per world with shared random draws',
                  'No bootstrap here, so the screen stays interactive; change the sample seed to see sampling noise'],
    }
