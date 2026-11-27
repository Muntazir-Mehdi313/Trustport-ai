"""Phase 1 acceptance checks for the frozen V3 adapter. Run: python test_v3_adapter.py"""
import numpy as np
import pandas as pd

from v3_adapter import ROOT, V3Model, load_v3, read_hourly

m = load_v3()
test = pd.read_csv(ROOT / 'data/processed_v3/A_source_test_primary.csv', low_memory=False)
saved = pd.read_csv(ROOT / 'data/model_runs/v3_gpu/final/test_predictions_PRIVATE.csv')

# 1. Processed source-test rows reproduce the saved finalize() predictions.
pred = m.predict_features(test.drop(columns=['patient_id', 'hospital', 'SepsisLabel']))
assert (test.patient_id.values == saved.patient_id.values).all()
assert np.allclose(pred.risk_raw, saved.risk_raw, atol=1e-6), np.abs(pred.risk_raw - saved.risk_raw).max()
assert np.allclose(pred.risk_calibrated, saved.risk_calibrated, atol=1e-6)
print(f'1. reproduced {len(saved)} saved source-test predictions')

# 2. Raw .psv -> features -> score matches, for a sample of patients (end-to-end pipeline).
for pid in saved.patient_id.sample(25, random_state=0):
    hourly = read_hourly(ROOT / 'data/training_setA' / f"{pid.split('_')[1]}.psv")
    got = m.predict_hour(hourly, 6)['risk_raw']
    want = saved.loc[saved.patient_id == pid, 'risk_raw'].item()
    assert abs(got - want) < 1e-6, (pid, got, want)
print('2. raw .psv -> features -> score matches for 25 patients')

# 3. Deterministic after reload.
again = V3Model().predict_features(test.drop(columns=['patient_id', 'hospital', 'SepsisLabel']))
assert np.array_equal(pred.risk_raw.values, again.risk_raw.values)
print('3. identical scores after reloading the model')

# 4. Feature contract rejects wrong inputs; column order does not matter (selected by name).
feats = test[m.features].head(3)
assert np.allclose(m.predict_features(feats[feats.columns[::-1]]).risk_raw, pred.risk_raw[:3])
for bad, why in [(feats.drop(columns=['HR_current']), 'Missing'),
                 (feats.assign(future_lactate=1.0), 'Unknown'),
                 (feats.astype(object).assign(HR_current='high'), 'Non-numeric')]:
    try:
        m.predict_features(bad)
        raise AssertionError(f'accepted bad input ({why})')
    except ValueError as e:
        assert why in str(e), e
print('4. missing / unknown / non-numeric features rejected')

# 5. No future leakage: appending later hours does not change an earlier hour's score.
hourly = read_hourly(ROOT / 'data/training_setA' / f"{saved.patient_id[0].split('_')[1]}.psv")
short = hourly[hourly.ICULOS <= 6]
assert m.predict_hour(short, 6)['risk_raw'] == m.predict_hour(hourly, 6)['risk_raw']
print(f'5. future rows ignored; replay gives {len(m.replay(hourly))} hourly scores')
print('ALL PASSED')
