"""Phase 3 unit checks for conformal_v3 (synthetic data only). Run: python test_conformal_v3.py"""
import math

import numpy as np

from conformal_v3 import conformal_quantile, evaluate, fit, predict_sets, set_labels, set_state

# 1. Finite-sample quantile index k = ceil((n+1)(1-alpha)).
s = np.arange(1, 10) / 10  # n = 9 -> k = 9 -> largest score
assert conformal_quantile(s, 0.1) == 0.9
assert conformal_quantile(s[:8], 0.1) == math.inf  # n = 8 -> k = 9 > n -> always include
assert conformal_quantile(np.array([]), 0.1) == math.inf
assert conformal_quantile(np.arange(1, 20) / 20, 0.1) == 0.9  # n = 19 -> k = 18
print('1. quantile index and +inf edge cases')

# 2. Every set state is reachable and labelled correctly.
cases = [([0.3, 0.3], 0.1, '{No Sepsis}', ['No Sepsis']),
         ([0.3, 0.3], 0.9, '{Sepsis}', ['Sepsis']),
         ([0.6, 0.6], 0.5, '{Both}', ['No Sepsis', 'Sepsis']),
         ([0.2, 0.2], 0.5, '{}', []),
         ([math.inf, math.inf], 0.5, '{Both}', ['No Sepsis', 'Sepsis'])]
for q, p, state, labels in cases:
    row = predict_sets(np.array([p]), q)[0]
    assert set_state(row) == state and set_labels(row) == labels, (q, p, set_state(row))
print('2. all four set states ({No Sepsis}, {Sepsis}, {Both}, {}) produced correctly')

# 3. Coverage guarantee on exchangeable synthetic data (rare positives, weak model, like V3).
rng = np.random.default_rng(0)


def world(n):
    y = (rng.random(n) < 0.03).astype(int)
    logit = -3.5 + 1.2 * y + rng.normal(0, 1, n)
    return 1 / (1 + np.exp(-logit)), y


std_cov, cc_cov = [], []
for _ in range(400):
    pc, yc = world(2000)
    pt, yt = world(2000)
    f = fit(pc, yc, 0.1)
    e_std = evaluate(predict_sets(pt, f['standard']['q']), yt)
    e_cc = evaluate(predict_sets(pt, f['class_conditional']['q']), yt)
    std_cov.append(e_std['overall']['coverage'])
    cc_cov.append([e_cc['by_true_class'][c]['coverage'] for c in ('No Sepsis', 'Sepsis')])
cc_cov = np.array(cc_cov, dtype=float)
assert 0.895 <= np.mean(std_cov) <= 0.91, np.mean(std_cov)
assert (cc_cov.mean(0) >= 0.895).all(), cc_cov.mean(0)
print(f'3. guarantee holds in simulation: standard {np.mean(std_cov):.3f}, '
      f'class-conditional per class {cc_cov.mean(0).round(3).tolist()} (target 0.90)')

# 4. evaluate() counts on a hand example.
sets = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], bool)
e = evaluate(sets, np.array([0, 0, 1, 1]))
assert e['overall']['covered'] == 2 and e['avg_set_size'] == 1.0
assert e['by_true_class']['Sepsis']['covered'] == 1 and e['state_counts']['{}'] == 1
lo, hi = e['overall']['ci95']
assert lo < 0.5 < hi
print('4. evaluate() coverage, set size, state counts and CI on a hand example')

# 5. Bad labels rejected.
try:
    fit(np.array([0.1, 0.2]), np.array([0, 2]))
    raise AssertionError('accepted label 2')
except ValueError:
    pass
print('5. non-binary labels rejected')
print('ALL PASSED')
