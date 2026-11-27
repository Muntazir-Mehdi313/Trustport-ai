"""Phase 4 acceptance: the blind fingerprint runs with Hospital B labels physically absent.

Run: python test_fingerprint_v3.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import fingerprint_v3 as fp

FORBIDDEN = ('LABELS', 'EVALUATION_ONLY', 'PRIVATE', 'training_setB', 'processed_v3')
guard_on = False
opened = []


def audit(event, args):
    if guard_on and event == 'open' and isinstance(args[0], (str, bytes, Path)):
        path = str(args[0])
        opened.append(path)
        if any(f in path for f in FORBIDDEN):
            raise PermissionError(f'blind analysis tried to open {path}')


sys.addaudithook(audit)

# 1. Unit checks on the statistics.
assert fp.ess(np.ones(50)) == 50 and abs(fp.ess(np.r_[np.ones(9), 0.0]) - 9) < 1e-9
assert abs(fp.smd(pd.Series([0, 2.0]), pd.Series([1, 3.0])) - 1 / np.sqrt(2)) < 1e-9
assert fp.suppress(9) is None and fp.suppress(10) == 10
print('1. ESS, standardized difference and small-cell suppression')

# 2. The guard itself works: with it on, opening a label file fails.
guard_on = True
try:
    open(fp.ROOT / 'data/processed_v3/B_primary_LABELS_EVALUATION_ONLY.csv').close()
    raise AssertionError('guard did not block a label file')
except PermissionError:
    pass
guard_on = False
print('2. audit guard blocks label files')

# 3. Physically absent: a folder holding only the two allowed inputs, A's label column stripped.
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    a = pd.read_csv(fp.A_PATH, low_memory=False).drop(columns=['SepsisLabel'])
    a.to_csv(tmp / 'A_reference.csv', index=False)
    shutil.copy(fp.B_PATH, tmp / 'B_blinded.csv')
    for f in tmp.iterdir():  # nothing label-like exists in the folder
        cols = set(pd.read_csv(f, nrows=0).columns)
        assert not (cols & fp.LABEL_COLUMNS), (f.name, cols & fp.LABEL_COLUMNS)
    from v3_adapter import load_v3
    load_v3()  # model artifacts hold no Hospital B data; load before the guard so only data opens are checked
    opened.clear()
    guard_on = True
    result, inputs = fp.run(tmp / 'A_reference.csv', tmp / 'B_blinded.csv')
    guard_on = False
data_opens = [p for p in opened if p.endswith('.csv')]
assert {Path(p).name for p in data_opens} == {'A_reference.csv', 'B_blinded.csv'}, data_opens
print(f'3. ran with only the two blinded inputs present; files opened: {sorted({Path(p).name for p in data_opens})}')

# 4. The result carries no labels and says so.
assert result['labels_read'] is False and result['outcomes'] == 'HIDDEN'
text = repr(result)
assert 'SepsisLabel' not in text and 'positive' not in text.lower()
assert result['cohorts']['a']['n'] == 1985 and result['cohorts']['b']['n'] == 19941
assert 0.5 <= result['overlap']['domain_auc'] <= 1 and 0 < result['overlap']['ess'] <= 1985
assert all(g['a_n'] is None or g['a_n'] >= fp.MIN_CELL for g in result['subgroups'])
print(f"4. no label anywhere in the result; domain AUROC {result['overlap']['domain_auc']:.3f}, "
      f"{len(result['warnings'])} warnings")

# 5. Refuses a B input that carries labels.
with tempfile.TemporaryDirectory() as tmp:
    bad = Path(tmp) / 'B_with_labels.csv'
    pd.read_csv(fp.B_PATH, nrows=20).assign(SepsisLabel=0).to_csv(bad, index=False)
    try:
        fp.load_inputs(fp.A_PATH, bad)
        raise AssertionError('accepted a labelled B file')
    except RuntimeError as e:
        assert 'label' in str(e)
print('5. a Hospital B file with a label column is refused')

# 6. Ledger is append-only and deduplicates identical evidence.
with tempfile.TemporaryDirectory() as tmp:
    led = Path(tmp) / 'ledger.json'
    e1 = fp.append_ledger(result, inputs, led)
    e2 = fp.append_ledger(result, inputs, led)
    assert e1['entry_id'] == e2['entry_id'] == 1 and len(e1['content_sha256']) == 64
    changed = {**result, 'warnings': result['warnings'][:-1]} if result['warnings'] else {**result, 'warnings': [{'id': 'x'}]}
    e3 = fp.append_ledger(changed, inputs, led)
    assert e3['entry_id'] == 2 and e3['content_sha256'] != e1['content_sha256']
print('6. warning ledger: sealed by content hash, append-only, no duplicate entries')
print('ALL PASSED')
