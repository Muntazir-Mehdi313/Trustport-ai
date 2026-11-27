"""TRUSTPORT AI: repair comparison on a held-out Hospital B half (research only).

Pre-registered before any repair result existed:
  * Hospital B is split in half by patient with a fixed seed (SPLIT_SEED). The ADAPTATION half may be used
    to build a repair; the EVALUATION half is used only to grade, never to fit or choose anything.
  * Methods (all at alpha 0.10):
      standard            split conformal, Hospital A thresholds (baseline)
      class_conditional   per-class thresholds, Hospital A (the current method)
      mondrian_labs       per-class thresholds within lab-testing groups (0-4, 5-9, 10+ lab types), Hospital A
      weighted            covariate-shift weighted conformal (A calibration weighted toward B adaptation
                          features); run ONLY if its weights pass the autopsy overlap gates
      local_recalibration per-class thresholds recalibrated on the labelled B adaptation half
  * A repair is called an improvement only if its gain in sepsis-patient coverage over class_conditional
    on the evaluation half has a 95% paired-bootstrap interval entirely above zero. Its cost (set size,
    share of {Both} sets) is always shown beside it.
Requires the logged reveal. Run: python repair_v3.py
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from autopsy_v3 import GATES, observation_columns, propensity, ess
from conformal_v3 import _ci, conformal_quantile, evaluate, predict_sets, scores
from fingerprint_v3 import CASE_MIX_DOMAIN

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('TRUSTPORT_RESULTS', ROOT / 'results'))
A_CAL = ROOT / 'data/processed_v3/A_conformal_calibration_primary.csv'
B_FEATURES = ROOT / 'data/processed_v3/B_primary_BLINDED.csv'
B_LABELS = Path(os.environ.get('TRUSTPORT_B_LABELS', ROOT / 'data/processed_v3/B_primary_LABELS_EVALUATION_ONLY.csv'))
ALPHA, SPLIT_SEED, N_BOOT, SEED = 0.10, 20261127, 2000, 2026
LAB_GROUPS = [(0, 4, '0 to 4 lab types'), (5, 9, '5 to 9 lab types'), (10, 99, '10 or more')]
METHODS = {
    'standard': 'Standard split conformal, Hospital A',
    'class_conditional': 'Class-conditional, Hospital A (current)',
    'mondrian_labs': 'Class-conditional within lab-testing groups, Hospital A',
    'weighted': 'Weighted toward Hospital B (covariate shift)',
    'local_recalibration': 'Recalibrated on labelled Hospital B adaptation half',
}


def lab_group(labs: np.ndarray) -> np.ndarray:
    out = np.empty(len(labs), dtype=object)
    for lo, hi, name in LAB_GROUPS:
        out[(labs >= lo) & (labs <= hi)] = name
    return out


def class_q(p: np.ndarray, y: np.ndarray, alpha=ALPHA, w: np.ndarray | None = None) -> list[float]:
    s = scores(p)[np.arange(len(y)), y]
    if w is None:
        return [conformal_quantile(s[y == c], alpha) for c in (0, 1)]
    return [weighted_quantile(s[y == c], w[y == c], alpha) for c in (0, 1)]


def weighted_quantile(s: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Tibshirani et al. (2019): quantile of the weighted calibration scores plus a point mass at +inf
    carrying the test point's weight (approximated by the mean weight)."""
    if len(s) == 0:
        return math.inf
    order = np.argsort(s)
    s, w = s[order], w[order]
    total = w.sum() + w.mean()
    cum = np.cumsum(w) / total
    idx = np.searchsorted(cum, 1 - alpha)
    return math.inf if idx >= len(s) else float(s[idx])


def standard_q(p, y, alpha=ALPHA) -> list[float]:
    q = conformal_quantile(scores(p)[np.arange(len(y)), y], alpha)
    return [q, q]


def mondrian_sets(p_cal, y_cal, g_cal, p, g):
    sets = np.zeros((len(p), 2), bool)
    cells = {}
    for _, _, name in LAB_GROUPS:
        q = class_q(p_cal[g_cal == name], y_cal[g_cal == name])
        cells[name] = {'q': [None if math.isinf(v) else v for v in q],
                       'n_cal': [int(((g_cal == name) & (y_cal == c)).sum()) for c in (0, 1)]}
        m = g == name
        sets[m] = predict_sets(p[m], q)
    return sets, cells


def summarize(sets, y, groups: dict) -> dict:
    ev = evaluate(sets, y)
    covered = sets[np.arange(len(y)), y]
    sub = []
    for dim, g in groups.items():
        for level in pd.unique(g):
            m = (g == level) & (y == 1)
            n, k = int(m.sum()), int(covered[m].sum())
            sub.append({'dimension': dim, 'level': str(level), 'sepsis_n': n if n >= 10 else None,
                        'sepsis_coverage': k / n if n >= 10 else None, 'ci95': _ci(k, n) if n >= 10 else None})
    return {**ev, 'subgroups': sub}


def paired_gain(base: np.ndarray, new: np.ndarray, y: np.ndarray, rng) -> dict:
    """Sepsis-coverage gain of `new` over `base` on the same evaluation patients; patient bootstrap."""
    pos = np.flatnonzero(y == 1)
    d = new[pos].astype(float) - base[pos].astype(float)
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {'gain': float(d.mean()), 'ci95': [float(lo), float(hi)], 'improves': bool(lo > 0)}


def run() -> dict:
    log = json.loads((RESULTS / 'reveal_log.json').read_text()) if (RESULTS / 'reveal_log.json').exists() else []
    if not log:
        raise RuntimeError('No logged reveal; repairs are graded on Hospital B outcomes, so the reveal comes first.')
    from v3_adapter import load_v3
    model = load_v3()
    a = pd.read_csv(A_CAL, low_memory=False)
    b = pd.read_csv(B_FEATURES, low_memory=False).merge(
        pd.read_csv(B_LABELS, usecols=['patient_id', 'landmark_hour', 'SepsisLabel']),
        on=['patient_id', 'landmark_hour'], validate='one_to_one')
    adapt = np.random.default_rng(SPLIT_SEED).permutation(len(b)) < len(b) // 2  # pre-registered patient split
    pa = model.predict_features(a[model.features]).risk_calibrated.to_numpy(); ya = a.SepsisLabel.to_numpy().astype(int)
    pb = model.predict_features(b[model.features]).risk_calibrated.to_numpy(); yb = b.SepsisLabel.to_numpy().astype(int)
    ga, gb = lab_group(a.labs_observed_ever.to_numpy()), lab_group(b.labs_observed_ever.to_numpy())
    ev = ~adapt
    pe, ye, ge = pb[ev], yb[ev], gb[ev]
    unit = np.where(b.Unit1_current.eq(1), 'Medical ICU', np.where(b.Unit2_current.eq(1), 'Surgical ICU', 'Unit not recorded'))[ev]
    groups = {'Lab testing by hour 6': ge, 'ICU unit': unit}

    sets, details = {}, {}
    q = standard_q(pa, ya); sets['standard'] = predict_sets(pe, q); details['standard'] = {'q': q}
    q = class_q(pa, ya); sets['class_conditional'] = predict_sets(pe, q); details['class_conditional'] = {'q': q}
    sets['mondrian_labs'], cells = mondrian_sets(pa, ya, ga, pe, ge); details['mondrian_labs'] = {'cells': cells}

    # Weighted conformal: density ratio from A calibration to B adaptation features; gate before use.
    med = pd.concat([a[CASE_MIX_DOMAIN], b[CASE_MIX_DOMAIN]]).median()
    obs = observation_columns(model.features)
    xa = np.hstack([a[CASE_MIX_DOMAIN].fillna(med).to_numpy(float), a[obs].to_numpy(float)])
    xb = np.hstack([b[CASE_MIX_DOMAIN].fillna(med).to_numpy(float), b[obs].to_numpy(float)])[adapt]
    ea, eb = propensity(xa, xb)
    w = ea / (1 - ea)
    wess = {'ess': ess(w), 'ess_fraction': ess(w) / len(w), 'n': len(w),
            'ess_sepsis': ess(w[ya == 1]), 'b_outside_support': float((eb > GATES['support_propensity']).mean())}
    gate_ok = (wess['ess_fraction'] >= GATES['min_ess_fraction'] and wess['ess'] >= GATES['min_ess']
               and wess['ess_sepsis'] >= GATES['min_ess_sepsis'] and wess['b_outside_support'] <= GATES['max_b_outside_support'])
    details['weighted'] = {'gate': wess, 'run': gate_ok}
    if gate_ok:
        q = class_q(pa, ya, w=w); sets['weighted'] = predict_sets(pe, q); details['weighted']['q'] = q

    # Where does a Mondrian gain come from? Cells that fall back to "always include Sepsis" win trivially.
    fb = [name for name, c in cells.items() if c['q'][1] is None]
    in_fb = np.isin(ge, fb) & (ye == 1)
    cal = ~np.isin(ge, fb) & (ye == 1)
    cc_cov = predict_sets(pe, class_q(pa, ya))[np.arange(len(ye)), ye]
    mo_cov = sets['mondrian_labs'][np.arange(len(ye)), ye]
    details['mondrian_labs']['fallback'] = {
        'groups': fb, 'eval_sepsis_share_in_fallback': float(in_fb.sum() / max(1, (ye == 1).sum())),
        'calibrated_groups_sepsis_n': int(cal.sum()),
        'calibrated_groups_coverage': {'mondrian': float(mo_cov[cal].mean()) if cal.any() else None,
                                       'class_conditional': float(cc_cov[cal].mean()) if cal.any() else None}}

    q = class_q(pb[adapt], yb[adapt]); sets['local_recalibration'] = predict_sets(pe, q)
    details['local_recalibration'] = {'q': q, 'n_adapt': int(adapt.sum()), 'sepsis_adapt': int(yb[adapt].sum())}

    rng = np.random.default_rng(SEED)
    base = sets['class_conditional'][np.arange(len(ye)), ye]
    methods = {}
    for k, label in METHODS.items():
        m = {'label': label, 'run': k in sets, **{kk: vv for kk, vv in details[k].items() if kk != 'q'}}
        if k in details and 'q' in details[k]:
            m['q'] = [None if math.isinf(v) else v for v in details[k]['q']]
        if k in sets:
            m['eval'] = summarize(sets[k], ye, groups)
            if k != 'class_conditional':
                m['vs_current'] = paired_gain(base, sets[k][np.arange(len(ye)), ye], ye, rng)
        methods[k] = m
    return {
        'state': 'MEASURED', 'model_version': model.metadata['model_version'], 'alpha': ALPHA,
        'protocol': __doc__.split('Requires')[0].strip(),
        'split': {'seed': SPLIT_SEED, 'adaptation_n': int(adapt.sum()), 'evaluation_n': int(ev.sum()),
                  'adaptation_sepsis': int(yb[adapt].sum()), 'evaluation_sepsis': int(ye.sum())},
        'a_calibration': {'n': len(ya), 'sepsis': int(ya.sum())},
        'methods': methods, 'gates': GATES, 'n_boot': N_BOOT,
        'follows_reveal': {k: log[-1][k] for k in ('reveal_id', 'revealed_at', 'requested_by')},
        'warnings': ['Local recalibration needs labelled patients from the new hospital; it is a process change, not a model fix',
                     'Mondrian cells with fewer than 9 calibration patients of a class always include that class; a gain there is trivial, see mondrian_labs.fallback',
                     'The evaluation half was used once, to grade; nothing was chosen on it'],
        'created_at': datetime.now(timezone.utc).isoformat(),
    }


def main():
    r = run()
    (RESULTS / 'repairs_v3.json').write_text(json.dumps(r, indent=2))
    print(f"split: adapt {r['split']['adaptation_n']} ({r['split']['adaptation_sepsis']} sepsis), "
          f"eval {r['split']['evaluation_n']} ({r['split']['evaluation_sepsis']} sepsis)")
    for k, m in r['methods'].items():
        if not m['run']:
            g = m['gate']
            print(f"{k:20s} NOT RUN: ESS {g['ess']:.1f} ({g['ess_fraction']:.1%}), sepsis ESS {g['ess_sepsis']:.1f}, B outside {g['b_outside_support']:.0%}")
            continue
        e = m['eval']; s = e['by_true_class']['Sepsis']
        v = m.get('vs_current')
        print(f"{k:20s} sepsis {s['coverage']:.3f} [{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}] overall {e['overall']['coverage']:.3f} "
              f"size {e['avg_set_size']:.2f} both {e['state_rates']['{Both}']:.2f} empty {e['state_rates']['{}']:.3f}"
              + (f"  gain {v['gain']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] improves={v['improves']}" if v else ''))


if __name__ == '__main__':
    main()
