"""Phase 2 acceptance checks. Run from project root: python -m backend.test_api"""
import math
import re

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import app
from v3_adapter import ROOT

c = TestClient(app)


def ok(r):
    assert r.status_code == 200, (r.status_code, r.text[:300])
    return r.json()


def no_leaks(r):
    """No labels and no raw PhysioNet patient IDs (p000123) in any public response."""
    # Look for label *fields*; the word SepsisLabel legitimately appears in target_definition text.
    assert not re.search(r'"(SepsisLabel|true_label|y_true|primary_label)"\s*:', r.text), 'label leaked'
    assert not re.search(r'p\d{6}', r.text), 'raw patient id leaked'


h = ok(c.get('/api/health'))
assert h['status'] == 'ok' and h['xgboost'] == '3.2.0' and h['conformal'] == 'MEASURED'
print('1. health ok')

cards = {m['model_id']: m for m in ok(c.get('/api/models'))}
assert set(cards) == {'v3', 'v4', 'v5_hourly'}
assert cards['v3']['served'] and cards['v3']['state'] == 'FROZEN'
assert not cards['v5_hourly']['served'] and cards['v5_hourly']['target_definition'] != cards['v3']['target_definition']
auprc = next(m for m in cards['v3']['metrics'] if m['metric'] == 'AUPRC')
assert abs(auprc['value'] - 0.05503) < 1e-4 and auprc['n'] == 1985 and auprc['source']
assert all(m['state'] in ('MEASURED', 'PENDING') for c_ in cards.values() for m in c_['metrics'])
print('2. model cards: V3 FROZEN/served, V4+V5 EXPERIMENTAL/not served, metrics carry n + source')

r = c.get('/api/patients'); pts = ok(r); no_leaks(r)
assert len(pts) == 14 and {p['hospital'] for p in pts} == {'A', 'B'}
assert all(p['outcomes'] == 'HIDDEN' and p['icu_hours'] >= 8 for p in pts)
print('3. 14 demo patients (8 A held-out, 6 B), anonymous keys, outcomes hidden')

for key in ('A-01', 'B-01'):
    r = c.get(f'/api/patients/{key}/replay'); rp = ok(r); no_leaks(r)
    hrs = rp['hours']
    assert len(hrs) == next(p['icu_hours'] for p in pts if p['key'] == key)
    assert all(0 < x['risk_calibrated'] < 1 for x in hrs)
    assert sum(x['validated_landmark'] for x in hrs) == 1
    for x in hrs:  # sets only at the calibrated landmark
        if x['landmark_hour'] == 6:
            assert x['conformal_state'] == 'CALIBRATED_A_HOUR6'
            assert x['prediction_sets']['class_conditional']['state'] in ('{No Sepsis}', '{Sepsis}', '{Both}', '{}')
        else:
            assert x['prediction_sets'] is None and x['conformal_state'] == 'NOT_CALIBRATED_FOR_THIS_HOUR'
    v = hrs[0]['values']
    assert all(v[n] is None or math.isfinite(v[n]) for n in v)
    assert all(hrs[0]['observed_now'][n] == (v[n] is not None) for n in v)  # mask matches values
print('4. replay works for A and B; one validated hour; masks match values; no labels/ids')

assert c.get('/api/patients/A-99/replay').status_code == 404
assert c.get('/api/patients/A-01/replay?model_id=v5_hourly').status_code == 422
print('5. unknown patient -> 404, experimental model -> 422')

r = c.get('/api/conformal'); conf = ok(r); no_leaks(r)
assert conf['state'] == 'MEASURED' and conf['calibration']['n'] == 1985 and conf['alpha'] == 0.1
cc = conf['methods']['class_conditional']['source_test']
assert cc['overall']['n'] == 1985 and len(cc['overall']['ci95']) == 2 and sum(cc['state_counts'].values()) == 1985
assert any(m['metric'].startswith('Conformal coverage') and m['ci95'] for m in cards['v3']['metrics'])
print('6a. /api/conformal: procedure, n, CIs; coverage on V3 card')

test = pd.read_csv(ROOT / 'data/processed_v3/A_source_test_primary.csv', low_memory=False).head(3)
saved = pd.read_csv(ROOT / 'data/model_runs/v3_gpu/final/test_predictions_PRIVATE.csv').head(3)
for (_, row), want in zip(test.iterrows(), saved.risk_raw):
    feats = {k: (None if pd.isna(v) else float(v)) for k, v in
             row.drop(['patient_id', 'hospital', 'SepsisLabel']).items()}
    body = {'model_id': 'v3', 'landmark_hour': 6, 'features': feats}
    r = c.post('/api/predict', json=body); p = ok(r); no_leaks(r)
    assert abs(p['risk_raw'] - want) < 1e-6 and p['conformal_state'] == 'CALIBRATED_A_HOUR6'
    rule = conf['methods']['class_conditional']['rule']
    labels = p['prediction_sets']['class_conditional']['labels']
    assert ('Sepsis' in labels) == (p['risk_calibrated'] >= rule['include_sepsis_if_p_at_least'])
    assert ('No Sepsis' in labels) == (p['risk_calibrated'] <= rule['include_no_sepsis_if_p_at_most'])
bad = [({**body, 'model_id': 'v5_hourly'}, 422),
       ({**body, 'landmark_hour': 12}, 422),
       ({**body, 'target_definition': 'next 6h event'}, 422),
       ({**body, 'features': {k: v for k, v in feats.items() if k != 'HR_current'}}, 422),
       ({**body, 'features': {**feats, 'future_lactate': 1.0}}, 422)]
for b, code in bad:
    assert c.post('/api/predict', json=b).status_code == code, b.keys()
r = c.post('/api/predict', json={**body, 'landmark_hour': 12, 'features': {**feats, 'landmark_hour': 12.0}})
assert ok(r)['prediction_sets'] is None and r.json()['conformal_state'] == 'NOT_CALIBRATED_FOR_THIS_HOUR'
print('6. /api/predict reproduces saved scores + sets match the rule; hour 12 gets no set; wrong model/landmark/task/features rejected')
r = c.get('/api/cohorts'); co = ok(r); no_leaks(r)
assert [h['id'] for h in co['hospitals']] == ['A', 'B'] and co['hospitals'][1]['outcomes'] == 'HIDDEN'
assert 'positive' not in r.text, 'outcome counts leaked into cohorts'
stages = ok(c.get('/api/pipeline'))
assert len(stages) == 8 and all((s['state'] == 'PENDING') == (s['evidence'] is None) for s in stages)
assert ok(c.get('/api/health'))['status'] == 'ok' and '<title>' in c.get('/').text
print('7. cohorts hide B outcomes; pipeline never marks a stage done without evidence; site served at /')
r = c.get('/api/fingerprint'); fpr = ok(r); no_leaks(r)
assert fpr['state'] == 'MEASURED' and fpr['labels_read'] is False and fpr['outcomes'] == 'HIDDEN'
assert fpr['cohorts']['b']['n'] == 19941 and 'positive' not in r.text.lower()
assert c.get('/api/fingerprint?mode=reveal').status_code == 400
led = ok(c.get('/api/warnings'))
assert led and all(len(e['content_sha256']) == 64 and e['labels_read'] is False for e in led)
assert next(s for s in ok(c.get('/api/pipeline')) if s['stage'] == 3)['state'] == 'MEASURED'
print('8. fingerprint is blind-only (no reveal mode), carries no labels; ledger sealed; stage 3 measured')
assert c.get('/app.js').headers['cache-control'] == 'no-cache'
print('9. site files are revalidated on every load (no stale app.js)')
r = c.get('/api/evaluation'); evr = ok(r); no_leaks(r)
if evr['state'] == 'NOT_REVEALED':  # the real reveal is the user's call; never trigger it from a test
    assert 'methods' not in evr and evr['sealed_ledger_entry'] and evr['confirm_phrase']
for body in ({'requested_by': 'test', 'confirm': 'yes please'}, {'requested_by': ' ', 'confirm': evr.get('confirm_phrase', 'x')}):
    assert c.post('/api/evaluation/reveal', json=body).status_code == 400, body
print(f"10. evaluation is {evr['state']}; reveal refuses a wrong phrase or an unnamed requester")
r = c.get('/api/autopsy'); aut = ok(r); no_leaks(r)
if aut['state'] == 'MEASURED':
    for m in aut['metrics'].values():
        assert set(m['estimable']) == {'case_mix', 'pattern', 'residual', 'case_mix_alone'}
        assert all(m['gate_failures'].get(k) for k in ('pattern', 'both') if not m['estimable']['pattern'])
print(f"11. autopsy is {aut['state']}; every non-estimable component carries its gate failure")
tw = ok(c.get('/api/twin'))
assert tw['state'] == 'SYNTHETIC' and any(x['id'] == 'reduced_testing' for x in tw['presets'])
sc = ok(c.post('/api/twin/scenario', json={'knobs': {'testing_rate': 0.15}, 'seed': 3}))
assert sc['synthetic'] and set(sc['error']) >= {'case_mix', 'pattern', 'residual'}
assert c.post('/api/twin/scenario', json={'knobs': {'testing_rate': 2}}).status_code == 422
assert c.post('/api/twin/scenario', json={'knobs': {}, 'seed': 0}).status_code == 422
print('12. twin: presets, synthetic scenario with oracle and error, bad knobs and seeds rejected')
rr = ok(c.get('/api/repairs'))
if rr['state'] == 'MEASURED':
    assert rr['methods']['weighted']['run'] in (True, False) and 'eval' in rr['methods']['local_recalibration']
    assert rr['split']['adaptation_n'] + rr['split']['evaluation_n'] == 19941
r = c.get('/api/passport'); pj = ok(r); no_leaks(r)
assert pj['research_only'] and pj['limitations'] and pj['unresolved_risks'] and pj['provenance']['files']
pdf = c.get('/api/passport?format=pdf')
assert pdf.status_code == 200 and pdf.content[:5] == b'%PDF-' and 'attachment' in pdf.headers['content-disposition']
assert c.get('/api/passport?format=docx').status_code == 400
assert all(s['state'] != 'PENDING' for s in ok(c.get('/api/pipeline')))
print(f"13. repairs {rr['state']}; passport JSON and PDF export ({len(pdf.content):,} bytes); every stage has evidence")

import backend.app as appmod  # noqa: E402
import evaluation_v3  # noqa: E402
log_before = (evaluation_v3.RESULTS / 'reveal_log.json').read_bytes()
appmod.READ_ONLY = True
try:
    r = c.post('/api/evaluation/reveal', json={'requested_by': 'read-only test', 'confirm': evaluation_v3.CONFIRM})
    assert r.status_code == 403, r.status_code
finally:
    appmod.READ_ONLY = False
assert (evaluation_v3.RESULTS / 'reveal_log.json').read_bytes() == log_before
site = c.get('/')
assert 'config.js' in site.text and c.get('/config.js').status_code == 200 and c.get('/hero3d.js').status_code == 200
print('14. read-only mode refuses the reveal without touching the log; site, config and 3D hero files are served')
print('ALL PASSED')
