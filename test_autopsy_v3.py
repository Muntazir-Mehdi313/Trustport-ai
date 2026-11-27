"""Phase 6 estimator checks on synthetic worlds with a known answer. Run: python test_autopsy_v3.py"""
import numpy as np

import autopsy_v3 as au

rng = np.random.default_rng(1)
sig = lambda z: 1 / (1 + np.exp(-z))


def world(n, shift_c=0.0, shift_m=0.0, residual=0.0):
    xc = rng.normal(shift_c, 1, (n, 2))
    pm = sig(-0.2 + shift_m)
    xm = (rng.random((n, 3)) < pm).astype(float)
    cov_p = sig(1.0 + 1.2 * xc[:, 0] - 0.8 * xm[:, 0])
    cov = (rng.random(n) < cov_p).astype(float)
    if residual:
        cov = np.where(rng.random(n) < residual, 0.0, cov)  # coverage lost for reasons no feature carries
    return {'case_mix': xc, 'pattern': xm}, cov


def run(**b_kwargs):
    ga, ca = world(6000)
    gb, cb = world(6000, **b_kwargs)
    d = au.decompose(ga, gb, ca, cb)
    return d, au.judge(d, sepsis_only=False)


# 1. Pure case-mix shift: case mix explains the change; pattern and residual near zero.
d, j = run(shift_c=0.6)
assert abs(d['change']) > 0.05, d['change']
assert abs(d['average']['case_mix'] - d['change']) < 0.03, d['average']
assert abs(d['average']['pattern']) < 0.02 and abs(d['average']['residual']) < 0.03, d['average']
assert all(j['estimable'].values()), j
print(f"1. case-mix world: change {d['change']:+.3f}, case mix {d['average']['case_mix']:+.3f}, "
      f"pattern {d['average']['pattern']:+.3f}, residual {d['average']['residual']:+.3f}")

# 2. Pure observation-pattern shift: pattern explains it.
d, j = run(shift_m=1.2)
assert abs(d['average']['pattern'] - d['change']) < 0.03 and abs(d['average']['case_mix']) < 0.02, d['average']
print(f"2. pattern world: change {d['change']:+.3f}, pattern {d['average']['pattern']:+.3f}, case mix {d['average']['case_mix']:+.3f}")

# 3. Unexplained loss: residual carries it.
d, j = run(residual=0.15)
assert d['change'] < -0.08 and abs(d['average']['residual'] - d['change']) < 0.03, d['average']
print(f"3. residual world: change {d['change']:+.3f}, residual {d['average']['residual']:+.3f}")

# 4. Both orders and their average are consistent: components plus residual add up to the change.
for o in d['orders'].values():
    assert abs(o['case_mix'] + o['pattern'] + d['average']['residual'] - d['change']) < 1e-12
print('4. each order sums exactly to the measured change')

# 5. No overlap: the gate refuses to attribute.
d, j = run(shift_c=6.0)
assert not j['estimable']['case_mix'] and not j['estimable']['residual'], j
assert j['gate_failures'], j
print(f"5. no-overlap world is NOT ESTIMABLE: {list(j['gate_failures'].values())[0][0]}")

# 6. ESS helper.
assert au.ess(np.ones(40)) == 40 and au.ess(np.r_[1.0, np.zeros(9)]) == 1
print('6. effective sample size')
print('ALL PASSED')
