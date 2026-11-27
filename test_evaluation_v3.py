"""Phase 5 acceptance checks, run with SYNTHETIC labels in a throwaway folder.

No real Hospital B outcome is read here: the real label file is never opened (audit hook), so running
this test does not count as a reveal and leaves results/reveal_log.json untouched.
Run: python test_evaluation_v3.py
"""
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_v3 as ev

guard = {'on': False}


def audit(event, args):
    if guard['on'] and event == 'open' and 'LABELS_EVALUATION_ONLY' in str(args[0]):
        raise PermissionError(f'test must not read real Hospital B labels: {args[0]}')


sys.addaudithook(audit)
real = ev.ROOT / 'results'
conformal_before = hashlib.sha256((real / 'conformal_v3.json').read_bytes()).hexdigest()
log_before = (real / 'reveal_log.json').read_bytes() if (real / 'reveal_log.json').exists() else None

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    guard['on'] = True
    ids = pd.read_csv(ev.B_FEATURES, usecols=['patient_id', 'landmark_hour'])
    rng = np.random.default_rng(7)
    synth = ids.assign(SepsisLabel=(rng.random(len(ids)) < 0.02).astype(int))
    synth.to_csv(tmp / 'SYNTHETIC_labels.csv', index=False)
    run = lambda who='test', confirm=ev.CONFIRM, d=tmp: ev.reveal(who, confirm, d, tmp / 'SYNTHETIC_labels.csv')

    # 1. Gates: phrase, requester, sealed ledger.
    for kwargs, exc in [({'confirm': 'yes'}, PermissionError), ({'who': ' '}, ValueError)]:
        try:
            run(**kwargs); raise AssertionError(f'accepted {kwargs}')
        except exc:
            pass
    try:
        run(); raise AssertionError('revealed without a sealed ledger')
    except RuntimeError as e:
        assert 'ledger' in str(e)
    assert not (tmp / 'reveal_log.json').exists()
    print('1. refuses without the phrase, without a named requester, and before warnings are sealed')

    # 2. With the ledger present: runs, logs, references the sealed entry.
    shutil.copy(real / 'warning_ledger.json', tmp / 'warning_ledger.json')
    sealed = json.loads((tmp / 'warning_ledger.json').read_text())[-1]
    r, e = run(who='Synthetic test')
    assert e['reveal_id'] == 1 and e['requested_by'] == 'Synthetic test'
    assert e['follows_ledger_entry']['content_sha256'] == sealed['content_sha256']
    assert e['revealed_at'] > sealed['recorded_at']
    assert r['label_source']['file'] == 'SYNTHETIC_labels.csv'
    stored = (tmp / 'evaluation_b_v3.json').read_text()
    assert hashlib.sha256(stored.encode()).hexdigest() == e['results_sha256']
    print('2. reveal logged with requester, time, sealed ledger entry and a hash of the stored results')

    # 3. Every access is logged, including repeats.
    run(who='Second look')
    log = json.loads((tmp / 'reveal_log.json').read_text())
    assert [x['reveal_id'] for x in log] == [1, 2] and log[1]['requested_by'] == 'Second look'
    print('3. a repeat reveal adds a second log entry; nothing is overwritten')

    # 4. Frozen thresholds; coverage matches an independent recomputation.
    from v3_adapter import load_v3
    m = load_v3()
    b = pd.read_csv(ev.B_FEATURES, low_memory=False).merge(synth, on=['patient_id', 'landmark_hour'])
    p = m.predict_features(b[m.features]).risk_calibrated.to_numpy()
    y = b.SepsisLabel.to_numpy()
    for name, meth in m.conformal['methods'].items():
        q0, q1 = [math.inf if v is None else v for v in meth['q']]
        assert r['methods'][name]['q'] == meth['q']
        cov = np.where(y == 1, 1 - p <= q1, p <= q0).mean()
        assert abs(r['methods'][name]['b']['overall']['coverage'] - cov) < 1e-12, (name, cov)
    assert r['frozen']['refit_on_b'] is False
    print('4. A thresholds used unchanged; coverage equals an independent recomputation')

    # 5. Mismatched label file refused.
    synth.iloc[:-5].to_csv(tmp / 'short.csv', index=False)
    try:
        ev.reveal('Mismatch test', ev.CONFIRM, tmp, tmp / 'short.csv'); raise AssertionError('accepted mismatched labels')
    except RuntimeError:
        pass
    print('5. a label file that does not match the blinded cohort one-to-one is refused')

    # 6. Subgroup suppression.
    assert all(g.get('suppressed') or g['n'] >= ev.MIN_CELL for g in r['subgroups'])
    assert all(g.get('sepsis_n') is None or g['sepsis_n'] >= ev.MIN_CELL for g in r['subgroups'])
    print('6. subgroup cells under 10 patients or 10 sepsis patients are suppressed')
    guard['on'] = False

# 7. Boundaries: the blind module never imports this one; real results untouched by this test.
assert 'evaluation_v3' not in (ev.ROOT / 'fingerprint_v3.py').read_text()
assert hashlib.sha256((real / 'conformal_v3.json').read_bytes()).hexdigest() == conformal_before
now = (real / 'reveal_log.json').read_bytes() if (real / 'reveal_log.json').exists() else None
assert now == log_before
print('7. fingerprint never imports the evaluation module; real thresholds and real reveal log untouched')
print('ALL PASSED')
