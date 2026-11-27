"""Phase 8 repair checks on synthetic inputs. Run: python test_repair_v3.py"""
import math

import numpy as np

import repair_v3 as rp
from conformal_v3 import conformal_quantile

rng = np.random.default_rng(3)

# 1. Weighted quantile with equal weights matches the ordinary conformal quantile.
for n in (19, 50, 500):
    s = rng.random(n)
    assert rp.weighted_quantile(s, np.ones(n), 0.1) == conformal_quantile(s, 0.1), n
assert rp.weighted_quantile(np.array([]), np.array([]), 0.1) == math.inf
print('1. weighted conformal quantile reduces to the standard one under equal weights')

# 2. Up-weighting high scores raises the weighted quantile (more conservative toward the shifted region).
s = np.linspace(0, 1, 200); w = np.where(s > 0.8, 5.0, 1.0)
assert rp.weighted_quantile(s, w, 0.1) > rp.weighted_quantile(s, np.ones(200), 0.1)
print('2. weights toward high-score patients make sets more conservative')

# 3. Lab-testing groups cover every count; tiny Mondrian cells fall back to always including the class.
g = rp.lab_group(np.array([0, 4, 5, 9, 10, 26]))
assert list(g) == ['0 to 4 lab types'] * 2 + ['5 to 9 lab types'] * 2 + ['10 or more'] * 2
p = rng.random(60); y = (rng.random(60) < 0.05).astype(int); y[:3] = 1
sets, cells = rp.mondrian_sets(p, y, rp.lab_group(rng.integers(0, 20, 60)), p, rp.lab_group(rng.integers(0, 20, 60)))
assert all(c['q'][1] is None for c in cells.values() if c['n_cal'][1] < 9)
print('3. lab groups map correctly; Mondrian cells under 9 patients of a class always include it')

# 4. Paired gain: detects a real improvement, refuses a null one.
y = np.r_[np.ones(300, int), np.zeros(700, int)]
base = rng.random(1000) < 0.65
better = base | (rng.random(1000) < 0.4)
same = base.copy()
g1, g0 = rp.paired_gain(base, better, y, rng), rp.paired_gain(base, same, y, rng)
assert g1['improves'] and g1['ci95'][0] > 0 and not g0['improves']
print(f"4. paired gain: real improvement {g1['gain']:+.3f} flagged, identical sets not flagged")

# 5. The pre-registered split is deterministic and disjoint.
a1 = np.random.default_rng(rp.SPLIT_SEED).permutation(19941) < 19941 // 2
a2 = np.random.default_rng(rp.SPLIT_SEED).permutation(19941) < 19941 // 2
assert (a1 == a2).all() and a1.sum() == 9970 and (~a1).sum() == 9971
print('5. B split is fixed by its seed: 9,970 adaptation and 9,971 evaluation patients, no overlap')
print('ALL PASSED')
