"""Check V2 artifacts: split isolation, labels, and blinded Hospital B."""
import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=Path('data/processed_v2'))
args = parser.parse_args()
out = args.out
splits = ['train','validation','probability_calibration','conformal_calibration','source_test']
seen = set()
for name in splits:
    primary = pd.read_csv(out / f'A_{name}_primary.csv')
    multi = pd.read_csv(out / f'A_{name}_multi.csv')
    ids = set(primary.patient_id)
    assert len(primary) == len(ids), f'One-patient protocol violated in {name}'
    assert not (seen & ids), f'Patient data leakage in {name}'
    seen.update(ids)
    assert set(multi.patient_id) == ids, f'Mismatched IDs in {name}'
    assert set(primary.SepsisLabel.unique()).issubset({0, 1})
    assert not multi.duplicated(['patient_id','landmark_hour']).any()
    print(f'{name:24s}: {len(ids):6,d} patients; {int(primary.SepsisLabel.sum()):4,d} primary positives; {len(multi):6,d} multi-hour rows')
for mode in ['primary','multi']:
    b = pd.read_csv(out / f'B_{mode}_BLINDED.csv')
    y = pd.read_csv(out / f'B_{mode}_LABELS_EVALUATION_ONLY.csv')
    assert 'SepsisLabel' not in b.columns
    assert len(b) == len(y)
    assert not b.duplicated(['patient_id','landmark_hour']).any()
    print(f'Hospital B {mode:17s}: {len(b):6,d} BLINDED rows, labels in separate file')
print('\nPASS: files, splits, and B label blinding verified.')
