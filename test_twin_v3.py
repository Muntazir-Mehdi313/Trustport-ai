"""Phase 7 checks: the twin is synthetic-only, its oracle is exact by construction, and the estimator is graded.
Run: python test_twin_v3.py
"""
import sys

import twin_v3 as tw

opened = []
sys.addaudithook(lambda ev, a: opened.append(str(a[0])) if ev == 'open' and isinstance(a[0], str) and '/data/' in a[0] else None)

results = {k: tw.scenario(p['knobs']) for k, p in tw.PRESETS.items()}

# 1. No real data touched while running every preset.
assert not opened, opened
assert all(r['synthetic'] and r['state'] == 'SYNTHETIC' for r in results.values())
print('1. all presets ran without opening any real data file')

# 2. Oracle is exact where the construction says so.
o = results['reset']['oracle']
assert o['change'] == 0 and all(v == 0 for v in o['average'].values())
assert results['sicker_mix']['oracle']['average']['residual'] == 0      # nothing hidden changed
assert results['reduced_testing']['oracle']['average']['case_mix'] == 0  # case mix untouched
h = results['hidden_cause']['oracle']
assert h['average']['case_mix'] == 0 and h['average']['pattern'] == 0 and h['average']['residual'] == h['change'] < -0.02
print('2. oracle: identical worlds give zero; untouched knobs give exactly zero; hidden cause lands in the residual')

# 3. Components add up in both orders, for oracle and estimate.
for r in results.values():
    for side in ('oracle', 'estimate'):
        d = r[side]
        for order in d['orders'].values():
            assert abs(order['case_mix'] + order['pattern'] + d['average']['residual'] - d['change']) < 1e-12
print('3. oracle and estimate both sum to their change in each order')

# 4. The estimator is graded: where overlap is good it lands near the truth for the dominant cause.
s = results['sicker_mix']
assert abs(s['error']['case_mix']) < 0.02, s['error']
assert all(s['estimate']['estimable'].values())
print(f"4. higher severity mix: oracle case mix {s['oracle']['average']['case_mix']:+.3f}, "
      f"estimate {s['estimate']['average']['case_mix']:+.3f}, error {s['error']['case_mix']:+.3f}")

# 5. Little overlap: the same pre-registered gates refuse, even though the truth exists.
n = results['no_overlap']['estimate']
assert not n['estimable']['residual'] and n['gate_failures'], n['estimable']
print(f"5. little-overlap world: not estimable ({next(iter(n['gate_failures'].values()))[0]})")

# 6. Deterministic per seed; a new seed gives a new sample but the same oracle.
a, b, c = tw.scenario(tw.PRESETS['combined']['knobs'], 1), tw.scenario(tw.PRESETS['combined']['knobs'], 1), tw.scenario(tw.PRESETS['combined']['knobs'], 2)
assert a['estimate']['average'] == b['estimate']['average'] and a['oracle'] == c['oracle']
assert a['estimate']['average'] != c['estimate']['average']
print('6. same seed reproduces; new seed changes the sample, not the oracle')

# 7. Knob validation.
for bad in ({'testing_rate': 1.5}, {'severity_shift': float('nan')}, {'magic': 1}):
    try:
        tw.validate(bad); raise AssertionError(f'accepted {bad}')
    except ValueError:
        pass
print('7. out-of-range, NaN and unknown knobs rejected')
print('ALL PASSED')
