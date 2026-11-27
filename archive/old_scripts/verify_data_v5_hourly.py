r"""TRUSTPORT V5 hourly: read-only dataset, timing, and feature verification.

Usage from project root:
 python verify_data_v5_hourly.py --source .\data --v3 .\data\processed_v3 --sparse .\data\processed_v5 --hourly .\data\processed_v5_hourly

Checks: output SHA256 and counts, patient-level split isolation, unique hours,
6-hour positive-window geometry, original raw onset/follow-up checks on a
reproducible patient sample, exact shared-hour label/feature comparisons
against sparse V5, and feature comparisons to V3.
Never reads source-test or Hospital B. NEVER modifies training data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_data_v3 import feature_columns

COLS = ['patient_id','landmark_hour','SepsisLabel'] + [
    c for c in feature_columns() if c not in ('patient_id','hospital','landmark_hour','SepsisLabel')
]
FEATURES = COLS[3:]


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def fail(msg): raise ValueError('FAIL: '+str(msg))


def read_and_keys(path):
    d=pd.read_csv(path, dtype={'patient_id':str},low_memory=False)
    if list(d.columns)!=COLS: fail(f'{path.name}: unexpected columns or column order')
    if d[['patient_id','landmark_hour','SepsisLabel']].isna().any().any(): fail(f'{path.name}: missing id/hour/label')
    if not d['SepsisLabel'].isin((0,1)).all(): fail(f'{path.name}: nonbinary labels')
    if d.duplicated(['patient_id','landmark_hour']).any(): fail(f'{path.name}: duplicate patient-hour records')
    if not d.landmark_hour.between(6,48).all() or not np.allclose(d.landmark_hour, np.rint(d.landmark_hour)):
        fail(f'{path.name}: ICU hours outside 6..48 or fractional')
    for c in FEATURES:
        if not pd.api.types.is_numeric_dtype(d[c]): fail(f'{path.name}: nonnumeric column {c}')
        if np.isinf(d[c].to_numpy(dtype=np.float64)).any(): fail(f'{path.name}: inf in feature {c}')
    d.set_index(['patient_id','landmark_hour'],inplace=True,verify_integrity=True)
    return d


def compare_frames(a,b,where,rtol=3e-5,atol=1e-4):
    if len(a)!=len(b) or not a.index.equals(b.index): fail(f'{where}: mismatched index')
    if not np.array_equal(a.SepsisLabel.to_numpy(),b.SepsisLabel.to_numpy()):
        idx=np.flatnonzero(a.SepsisLabel.to_numpy()!=b.SepsisLabel.to_numpy())[0]
        fail(f'{where}: label disagreement at {a.index[idx]}')
    for col in FEATURES:
        x=a[col].to_numpy(dtype=np.float64)
        y=b[col].to_numpy(dtype=np.float64)
        good=np.isclose(x,y,rtol=rtol,atol=atol,equal_nan=True)
        if not good.all():
            idx=np.flatnonzero(~good)[0]
            fail(f'{where}: FEATURE DISAGREEMENT {col} at {a.index[idx]}: {x[idx]} vs {y[idx]}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path('data'))
    ap.add_argument('--v3',type=Path,default=Path('data/processed_v3'))
    ap.add_argument('--sparse',type=Path,default=Path('data/processed_v5'))
    ap.add_argument('--hourly',type=Path,default=Path('data/processed_v5_hourly'))
    ap.add_argument('--raw-check-patients',type=int,default=250)
    args=ap.parse_args()
    hourly_csv=args.hourly/'A_train_event6h.csv'
    sparse_csv=args.sparse/'A_train_event6h.csv'
    v3_csv=args.v3/'A_train_multi.csv'
    audit_path=args.hourly/'data_audit_v5_hourly.json'
    split_csv=args.v3/'A_split_manifest.csv'
    for p in (hourly_csv,sparse_csv,v3_csv,audit_path,split_csv):
        if not p.is_file(): fail('Missing file '+str(p))
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    if audit.get('status')!='complete' or audit.get('feature_count')!=len(FEATURES): fail('hourly audit incomplete/schema mismatch')
    if sha256(hourly_csv)!=audit.get('output_sha256'): fail('hourly CSV checksum mismatch / incomplete output')
    print('PASS: hourly output SHA256 matches audit.',flush=True)
    sp=pd.read_csv(split_csv,dtype={'patient_id':str})
    if sp.patient_id.duplicated().any(): fail('duplicate split IDs')
    trainids=set(sp.loc[sp['split'].eq('train'),'patient_id'])
    if len(trainids)!=int(audit['training_patients']): fail('train patient count mismatch')
    print('Loading hourly dataset; requires RAM proportional to 285k x 239 columns...',flush=True)
    d=read_and_keys(hourly_csv)
    pids=set(d.index.get_level_values(0))
    if not pids <= trainids: fail('non-train Hospital A patient in hourly dataset')
    if not all(x.startswith('A_') for x in pids): fail('non-Hospital A patient ID')
    if len(d)!=audit['retained_rows'] or int(d.SepsisLabel.sum())!=audit['positive_rows']:
        fail('hourly audit row or positive count mismatch')
    if len(pids)!=audit['eligible_patients']:
        fail('hourly eligible-patient count mismatch')
    pos=d.index.get_level_values(0)[d.SepsisLabel.to_numpy()==1]
    if len(set(pos))!=audit['positive_patients']:
        fail('hourly positive-patient count mismatch')
    pos_stats=d.loc[d.SepsisLabel.eq(1)].reset_index().groupby('patient_id')['landmark_hour'].agg(['min','max','size'])
    if (pos_stats['size']>6).any() or ((pos_stats['max']-pos_stats['min'])>=6).any():
        fail('positive event labels exceed one six-hour risk window')
    print(f'PASS: {len(d):,} hourly rows; {len(pids):,} train patients; {int(d.SepsisLabel.sum()):,} positive rows from {len(pos_stats):,} patients.',flush=True)
    print('Checking every shared sparse-landmark row and 236 feature values...',flush=True)
    sparse=read_and_keys(sparse_csv)
    if not sparse.index.isin(d.index).all():
        fail(f'{(~sparse.index.isin(d.index)).sum()} sparse records absent from hourly dataset')
    present=d.loc[sparse.index]
    compare_frames(sparse,present,'Sparse-V5 vs hourly-V5')
    print(f'PASS: {len(sparse):,} shared sparse V5 rows have matching labels and all historical features.',flush=True)
    print('Comparing V3 feature values at shared hours...',flush=True)
    v3=pd.read_csv(v3_csv,dtype={'patient_id':str},low_memory=False)
    if 'hospital' not in v3.columns or not v3.hospital.eq('A').all(): fail('V3 train file includes non-A hospital')
    if not set(FEATURES).issubset(v3.columns): fail('V3 feature schema changed')
    v3=v3.set_index(['patient_id','landmark_hour'],verify_integrity=True)
    keys=v3.index.intersection(d.index)
    if len(keys)<100: fail('Not enough shared V3 reference records')
    for col in FEATURES:
        x=v3.loc[keys,col].to_numpy(dtype=np.float64)
        y=d.loc[keys,col].to_numpy(dtype=np.float64)
        ok=np.isclose(x,y,rtol=3e-5,atol=1e-4,equal_nan=True)
        if not ok.all():
            idx=np.flatnonzero(~ok)[0]
            fail(f'V3 feature mismatch {col} at {keys[idx]}: {x[idx]} vs {y[idx]}')
    print(f'PASS: all 236 features match V3 at {len(keys):,} common patient-hour snapshots.',flush=True)
    # Independent validation of label timing using raw .psv on a fixed random sample,
    # oversampling positive patients so this check actually exercises true events.
    rng=np.random.default_rng(2026)
    posids=sorted(pos_stats.index.tolist())
    negids=sorted(pids-set(posids))
    count=min(args.raw_check_patients,len(pids))
    npick=min(len(posids), max(1,count//2))
    chosen=list(rng.choice(posids,size=npick,replace=False))
    chosen.extend(rng.choice(negids,size=count-npick,replace=False))
    root=args.source/'training_setA'
    if not root.is_dir(): fail('raw Hospital A training_setA missing')
    print(f'Independently validating timing/labels against {count} raw patient files...',flush=True)
    for pid in chosen:
        raw_path=root/(pid[2:]+'.psv')
        if not raw_path.is_file(): fail('missing raw patient '+str(raw_path))
        raw=pd.read_csv(raw_path,sep='|',usecols=['ICULOS','SepsisLabel'])
        hrs=raw.ICULOS.to_numpy(dtype=int)
        labels=raw.SepsisLabel.to_numpy(dtype=int)
        if not np.all(np.diff(hrs)>0) or not np.isin(labels,[0,1]).all(): fail(f'raw timing/labels invalid {pid}')
        positive_hour=hrs[np.flatnonzero(labels==1)[0]] if labels.any() else None
        onset=int(positive_hour)+6 if positive_hour is not None else None
        expected={int(t):int(onset is not None and t<onset<=t+6)
                  for t in hrs if 6<=int(t)<=48 and hrs[-1]>=t+6 and (onset is None or t<onset)}
        got=d.loc[pid]
        actual=dict(zip(got.index.astype(int),got.SepsisLabel.astype(int)))
        if expected!=actual:
            missing=set(expected)-set(actual); extra=set(actual)-set(expected)
            mismatch=[t for t in set(expected)&set(actual) if expected[t]!=actual[t]]
            fail(f'raw label/timing disagreement for {pid}; missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}, mismatched={mismatch[:5]}')
    print(f'PASS: {count} raw histories match eligibility and 6-hour event labels.',flush=True)
    if audit.get('excluded_at_or_after_onset',0)==0:
        print('REVIEW FLAG: zero post-onset exclusions. This may be explained by prior follow-up filtering; not proof of a bug.',flush=True)
    print('PASS: hourly V5 data structurally verified; no source-test/Hospital B accessed.',flush=True)
    print('LIMITATIONS: future follow-up selection bias remains; training outcomes cannot establish clinical safety.',flush=True)

if __name__=='__main__':
    try: main()
    except Exception as e:
        print(str(e),file=sys.stderr,flush=True)
        sys.exit(1)
