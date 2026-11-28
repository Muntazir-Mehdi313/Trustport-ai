"""TRUSTPORT AI backend (research demo only, NOT for clinical use).

Run from the project root:   uvicorn backend.app:app --port 8000
Every number returned here comes from a saved artifact or a live call to the frozen V3 model.
No route in this file reads Hospital B labels or any *_EVALUATION_ONLY / *_PRIVATE file.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
import xgboost
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import evaluation_v3
import passport_v3
import twin_v3
from v3_adapter import MEASURED, METADATA, PRIMARY_HOUR, ROOT, load_v3, read_hourly

from backend.demo_patients import synthetic_patients

RUNS = ROOT / 'data' / 'model_runs'
API_VERSION = '0.8.0'

app = FastAPI(title='TRUSTPORT AI', version=API_VERSION,
              description='Research prototype only. No diagnosis or treatment use.')
# A frontend hosted elsewhere (e.g. Vercel) is allowed by listing its origin(s), comma-separated.
EXTRA_ORIGINS = [o.strip() for o in os.environ.get('TRUSTPORT_CORS_ORIGINS', '').split(',') if o.strip()]
# Public deployments set TRUSTPORT_READ_ONLY=1 so visitors cannot append to the permanent reveal log.
READ_ONLY = os.environ.get('TRUSTPORT_READ_ONLY', '') == '1' or os.environ.get('VERCEL') == '1'
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173', *EXTRA_ORIGINS],
                   allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])


def _json(path):
    return json.loads((RUNS / path).read_text())


def _clean(v):
    """NaN/inf are not valid JSON; send null (= not observed)."""
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _metric(value, metric, cohort, n, source, positives=None, state='MEASURED', ci=None):
    return {'value': value, 'metric': metric, 'cohort': cohort, 'n': n,
            'positives': positives, 'source': source, 'state': state, 'ci95': ci}


# ---------------------------------------------------------------- model cards
@lru_cache(maxsize=1)
def model_cards() -> list[dict]:
    v3 = _json('v3_gpu/final/source_test_report_v3.json')
    v3_val = _json('v3_gpu/leaderboard_v3.json')['ranking'][0]['validation']
    v4 = _json('v4_gpu/selected/fit_report_v4.json')
    v5 = _json('v5_hourly_gpu/selected/selected_features_v5_hourly.json')
    v5_lb = pd.read_csv(RUNS / 'v5_hourly_gpu/cv_hourly_leaderboard.csv').set_index('experiment')
    t = v3['source_test_calibrated']
    conf = load_v3().conformal
    src3 = 'v3_gpu/final/source_test_report_v3.json'
    src5 = 'v5_hourly_gpu/cv_hourly_leaderboard.csv'
    w3, w8 = v5_lb.loc['all_w3'], v5_lb.loc['all_w8']
    return [
        {**{k: METADATA[k] for k in ('model_id', 'model_version', 'feature_version', 'state',
                                       'target_definition', 'validated_landmark_hour',
                                       'training_landmark_hours', 'source_cohort')},
         'served': True,
         'task_label': 'Fixed ICU hour 6 (V3 baseline)',
         'feature_count': len(load_v3().features),
         'probability_calibration': 'Platt (logistic) on A probability-calibration split',
         'conformal': ({'state': 'PENDING', 'note': 'Run conformal_v3.py'} if conf is None else
                       {'state': 'MEASURED', 'alpha': conf['alpha'], 'landmark_hour': conf['landmark_hour'],
                        'methods': list(conf['methods']), 'default_method': 'class_conditional',
                        'calibration': conf['calibration'], 'details': '/api/conformal'}),
         'metrics': [
             *[_metric(e['coverage'], f'Conformal coverage, {name.replace("_", "-")} ({label})',
                       'A source test, ICU hour 6', e['n'], 'results/conformal_v3.json',
                       ci=e['ci95'])
               for name, r in (conf or {'methods': {}})['methods'].items()
               for label, e in [('all', r['source_test']['overall']),
                                ('true Sepsis', r['source_test']['by_true_class']['Sepsis'])]],
             _metric(t['auprc'], 'AUPRC', 'A source test, ICU hour 6', t['n'], src3, t['positives']),
             _metric(t['auroc'], 'AUROC', 'A source test, ICU hour 6', t['n'], src3, t['positives']),
             _metric(t['brier'], 'Brier (calibrated)', 'A source test, ICU hour 6', t['n'], src3,
                     t['positives']),
             _metric(v3_val['auprc'], 'AUPRC', 'A validation, ICU hour 6 (used for selection)',
                     v3_val['n'], 'v3_gpu/leaderboard_v3.json', v3_val['positives']),
             _metric(None, 'Coverage', 'Hospital B', None, None, state='PENDING'),
         ],
         'warnings': v3['warnings'] + METADATA['warnings'][1:]},
        {'model_id': 'v4', 'state': 'EXPERIMENTAL', 'served': False,
         'task_label': 'Same target as V3; patient-disjoint CV comparator',
         'model_version': 'v4_gpu/selected/selected_model_v4.json',
         'target_definition': METADATA['target_definition'],
         'feature_count': v4['chosen_experiment']['feature_count'],
         'selection': v4['selected_by'],
         'metrics': [
             _metric(v4['chosen_experiment']['auprc'], 'AUPRC (out-of-fold)', 'A train, CV',
                     v4['chosen_experiment']['n'], 'v4_gpu/selected/fit_report_v4.json',
                     v4['chosen_experiment']['positive']),
             _metric(v4['validation_development_only']['auprc'], 'AUPRC', 'A validation (development only)',
                     v4['validation_development_only']['n'], 'v4_gpu/selected/fit_report_v4.json',
                     v4['validation_development_only']['positive']),
         ],
         'warnings': v4['warnings'] + ['No independent test report; does not replace V3 evidence']},
        {'model_id': 'v5_hourly', 'state': 'EXPERIMENTAL', 'served': False,
         'task_label': 'Incident sepsis within next 6 h, hourly snapshots',
         'model_version': 'v5_hourly_gpu/selected/selected_model_v5_hourly.json',
         'target_definition': 'Incident sepsis event within the next 6 hours (different task from V3)',
         'feature_count': len(v5['feature_names']),
         'selection': v5['selection'],
         'selection_note': (f"all_w3 was selected by patient recall at a 10-false-alarm-patient budget "
                            f"({w3.recall_at_10fp_budget:.3f} vs all_w8 {w8.recall_at_10fp_budget:.3f}), "
                            f"not by row AUPRC, where all_w8 ranks higher"),
         'metrics': [
             _metric(float(w3.row_auprc), 'Row AUPRC (CV)', 'A hourly rows, 3-fold CV',
                     int(w3.n_rows), src5, int(w3.positive_rows)),
             _metric(float(w3.row_auroc), 'Row AUROC (CV)', 'A hourly rows, 3-fold CV',
                     int(w3.n_rows), src5, int(w3.positive_rows)),
         ],
         'warnings': [v5['warning'], 'Different target from V3: never compare or average scores',
                      'Hourly rows repeat patients; n is rows, not patients']},
    ]


# ---------------------------------------------------------------- demo patients
@lru_cache(maxsize=1)
def demo_patients() -> dict[str, dict]:
    """Small fixed set of held-out patients, addressed by anonymous keys only.

    A: source-test split (never used for training/selection), 4 positive + 4 negative at hour 6
       so the demo shows both kinds; labels are used ONLY to pick, never returned.
    B: random eligible patients chosen WITHOUT labels (Hospital B outcomes stay hidden).
    Only patients with >= 8 ICU hours (past the hour-6 landmark). Hour-6-positive A records are
    all short (8-14 h): PhysioNet truncates sepsis stays soon after onset.
    """
    # Public deployments never open real patient records.
    if os.environ.get('VERCEL') == '1' or os.environ.get('TRUSTPORT_SYNTHETIC_DEMO') == '1' or READ_ONLY:
        return synthetic_patients()
    manifest = pd.read_csv(ROOT / 'data/processed_v3/A_split_manifest.csv')
    test = manifest[manifest.split == 'source_test'].sample(frac=1, random_state=2026)
    b_ids = pd.read_csv(ROOT / 'data/processed_v3/B_primary_BLINDED.csv', usecols=['patient_id'])
    b_ids = b_ids.patient_id.sample(frac=1, random_state=2026)

    def long_enough(pid):
        folder = 'training_setA' if pid.startswith('A_') else 'training_setB'
        path = ROOT / 'data' / folder / f"{pid.split('_', 1)[1]}.psv"
        return path if sum(1 for _ in path.open()) - 1 >= 8 else None

    def pick(ids, k):
        out = []
        for pid in ids:
            if (p := long_enough(pid)) is not None:
                out.append(p)
                if len(out) == k:
                    break
        return out

    a = (pick(test[test.primary_label == 1].patient_id, 4) +
         pick(test[test.primary_label == 0].patient_id, 4))
    a = [a[i] for i in np.random.default_rng(2026).permutation(len(a))]  # don't leak label by order
    b = pick(b_ids, 6)
    keys = {f'A-{i + 1:02d}': ('A', p) for i, p in enumerate(a)}
    keys.update({f'B-{i + 1:02d}': ('B', p) for i, p in enumerate(b)})
    return {k: {'hospital': h, 'path': p} for k, (h, p) in keys.items()}


def _patient(key: str) -> tuple[str, pd.DataFrame]:
    p = demo_patients().get(key)
    if p is None:
        raise HTTPException(404, f'Unknown demo patient {key!r}')
    if p.get('synthetic'):
        return p['hospital'], p['hourly'].copy()
    return p['hospital'], read_hourly(p['path'])  # read_hourly drops SepsisLabel


def _require_v3(model_id: str):
    cards = {c['model_id']: c for c in model_cards()}
    if model_id not in cards:
        raise HTTPException(404, f'Unknown model {model_id!r}')
    if not cards[model_id]['served']:
        raise HTTPException(422, f'{model_id} is EXPERIMENTAL and not served for inference; use v3')


# ---------------------------------------------------------------- routes
@app.get('/api/health')
def health():
    m = load_v3()
    return {'status': 'ok', 'api_version': API_VERSION, 'model_loaded': 'v3',
            'model_version': m.metadata['model_version'], 'xgboost': xgboost.__version__,
            'conformal': 'PENDING' if m.conformal is None else 'MEASURED', 'research_only': True}


@app.get('/api/models')
def models():
    return model_cards()


@app.get('/api/conformal')
def conformal():
    """Procedure, thresholds and A source-test evaluation (aggregate numbers only)."""
    c = load_v3().conformal
    if c is None:
        return {'state': 'PENDING', 'note': 'Run conformal_v3.py to calibrate'}
    return {'state': 'MEASURED', 'default_method': 'class_conditional', **c}


@app.get('/api/patients')
def patients():
    out = []
    for key, p in demo_patients().items():
        synthetic = bool(p.get('synthetic'))
        hours = len(p['hourly']) if synthetic else sum(1 for _ in p['path'].open()) - 1
        out.append({'key': key, 'hospital': p['hospital'], 'icu_hours': hours,
                    'synthetic': synthetic,
                    'outcomes': 'NOT_GENERATED' if synthetic else 'HIDDEN',
                    'source': 'Synthetic scenario (not a hospital record)' if synthetic else
                    ('held-out A source test' if p['hospital'] == 'A' else 'Hospital B (target cohort)')})
    return out


@app.get('/api/patients/{key}/replay')
def replay(key: str, model_id: str = 'v3'):
    _require_v3(model_id)
    hospital, hourly = _patient(key)
    synthetic = bool(demo_patients()[key].get('synthetic'))
    scores = load_v3().replay(hourly)
    rows = hourly.to_dict('records')
    for s, r in zip(scores, rows):
        s['values'] = {n: _clean(float(r[n])) for n in MEASURED}
    return {'key': key, 'hospital': hospital, 'model_id': model_id,
            'target_definition': METADATA['target_definition'],
            'validated_landmark_hour': PRIMARY_HOUR,
            'context': {'age': _clean(float(rows[0]['Age'])), 'gender': _clean(float(rows[0]['Gender']))},
            'synthetic': synthetic, 'source': 'Synthetic scenario (not a hospital record)' if synthetic else 'Research patient replay',
            'outcomes': 'NOT_GENERATED' if synthetic else 'HIDDEN', 'hours': scores}


class PredictRequest(BaseModel):
    model_id: str
    landmark_hour: int
    features: dict[str, Optional[float]]
    target_definition: Optional[str] = None


@app.post('/api/predict')
def predict(req: PredictRequest):
    _require_v3(req.model_id)
    if req.target_definition and req.target_definition != METADATA['target_definition']:
        raise HTTPException(422, 'target_definition does not match the V3 task')
    if req.features.get('landmark_hour') != req.landmark_hour:
        raise HTTPException(422, 'features.landmark_hour must equal landmark_hour')
    row = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in req.features.items()}])
    m = load_v3()
    try:
        s = m.predict_features(row).iloc[0]
    except ValueError as e:
        raise HTTPException(422, str(e))
    state, sets = m.conformal_sets(req.landmark_hour, float(s.risk_calibrated))
    return {'model_id': 'v3', 'model_version': METADATA['model_version'],
            'feature_version': METADATA['feature_version'],
            'target_definition': METADATA['target_definition'],
            'landmark_hour': req.landmark_hour,
            'validated_landmark': req.landmark_hour == PRIMARY_HOUR,
            'risk_raw': float(s.risk_raw), 'risk_calibrated': float(s.risk_calibrated),
            'prediction_sets': sets, 'conformal_state': state,
            'evaluation_state': 'NOT_EVALUATED',
            'predicted_at': datetime.now(timezone.utc).isoformat()}


@app.get('/api/cohorts')
def cohorts():
    """Aggregate cohort counts from the V3 data audit (no patient-level data)."""
    a = json.loads((ROOT / 'data/processed_v3/data_audit_v3.json').read_text())
    return {'source': 'data/processed_v3/data_audit_v3.json', 'created_utc': a['created_utc'],
            'dataset': a['source'], 'primary_hour': a['primary_hour'],
            'hospitals': [
                {'id': 'A', 'role': 'Source: training, validation, calibration, source test',
                 'dataset_folder': 'training_setA', 'raw_files': a['hospital_a']['raw_files'],
                 'eligible_patients': a['hospital_a']['eligible_primary_patients'],
                 'outcomes': 'USED FOR DEVELOPMENT'},
                {'id': 'B', 'role': 'Target: never used to train or select models',
                 'dataset_folder': 'training_setB', 'raw_files': a['hospital_b']['raw_files'],
                 'eligible_patients': a['hospital_b']['eligible_primary_patients'],
                 'outcomes': 'HIDDEN'}],  # B positive counts exist in the audit but stay hidden until reveal
            'a_splits': {k: v['patients'] for k, v in a['splits'].items()}}


def _autopsy_evidence(au):
    m = au['metrics']['sepsis']
    text = f"Sepsis coverage change {m['change'] * 100:+.0f} pts. "
    if m['estimable']['case_mix_alone']:
        lo, hi = m['ci95']['case_mix_alone']
        text += f"Case mix alone {m['case_mix_alone'] * 100:+.0f} pts ({lo * 100:+.0f} to {hi * 100:+.0f}); "
    names = {'case_mix': 'case mix (both orders)', 'pattern': 'lab-observation pattern', 'residual': 'residual'}
    no = [v for k, v in names.items() if not m['estimable'][k]]
    text += f"not estimable: {', '.join(no)}" if no else 'all components estimable'
    return {'text': text, 'n': m['b_n'], 'ci95': None, 'source': 'results/autopsy_v3.json'}

def _repair_evidence(rp):
    m = rp['methods']
    lr = m['local_recalibration']
    text = (f"Held out: local recalibration {lr['vs_current']['gain'] * 100:+.0f} pts sepsis coverage "
            f"({lr['eval']['state_rates']['{Both}']:.0%} of sets say both); weighted repair not run, gate failed")
    return {'text': text, 'n': rp['split']['evaluation_sepsis'], 'ci95': None, 'source': 'results/repairs_v3.json'}

@app.get('/api/pipeline')
def pipeline():
    """Investigation stages and their real state. A stage is never shown as done without evidence."""
    c = load_v3().conformal
    cc = c['methods']['class_conditional']['source_test']['overall'] if c else None
    f = _result('fingerprint_v3.json')
    ev = _result('evaluation_b_v3.json')
    au = _result('autopsy_v3.json')
    rp = _result('repairs_v3.json')
    evb = ev['methods']['class_conditional']['b']['overall'] if ev else None
    evs = ev['methods']['class_conditional']['b']['by_true_class']['Sepsis'] if ev else None
    p = lambda stage, title, question, state, evidence=None, route=None: dict(
        stage=stage, title=title, question=question, state=state, evidence=evidence, route=route)
    return [
        p(1, 'Frozen predictor', 'Does the saved model run exactly as trained?', 'FROZEN',
          {'text': 'V3 reproduces its 1,985 saved source-test predictions', 'source': 'test_v3_adapter.py'},
          '#/patient'),
        p(2, 'Uncertainty sets', 'How often does the set contain the true outcome?',
          'MEASURED' if c else 'PENDING',
          {'text': f"{cc['coverage'] * 100:.1f}% coverage at a 90% target, Hospital A source test",
           'n': cc['n'], 'ci95': cc['ci95'], 'source': 'results/conformal_v3.json'} if c else None,
          '#/patient'),
        p(3, 'Hospital fingerprint', 'How does Hospital B differ, before anyone sees its outcomes?',
          'MEASURED' if f else 'PENDING',
          {'text': f"Features tell A from B with AUROC {f['overlap']['domain_auc']:.3f}; "
                   f"{len(f['warnings'])} warnings recorded before any reveal",
           'n': f['cohorts']['b']['n'], 'source': 'results/fingerprint_v3.json'} if f else None,
          '#/fingerprint'),
        p(4, 'Outcome reveal', 'Does coverage hold at Hospital B?', 'MEASURED' if ev else 'PENDING',
          {'text': f"Sepsis patients covered: {evs['coverage'] * 100:.1f}% at Hospital B against "
                   f"{ev['methods']['class_conditional']['a_source_test']['by_true_class']['Sepsis']['coverage'] * 100:.1f}% at A; "
                   f"overall coverage {evb['coverage'] * 100:.1f}% hides it", 'n': evs['n'], 'ci95': evs['ci95'],
           'source': 'results/evaluation_b_v3.json'} if ev else None, '#/autopsy'),
        p(5, 'Coverage autopsy', 'How much of any change is case mix, lab patterns, or unexplained?',
          'MEASURED' if au else 'PENDING', _autopsy_evidence(au) if au else None, '#/autopsy' if au else None),
        p(6, 'Digital twin', 'Does the method recover a cause we planted on purpose?', 'SYNTHETIC',
          {'text': f"Interactive synthetic world; {len(twin_v3.PRESETS)} presets graded against known truth, "
                   f"including one where the gates refuse", 'source': 'twin_v3.py, test_twin_v3.py'}, '#/twin'),
        p(7, 'Repair comparison', 'Does any repair hold up on held-out target patients?', 'MEASURED' if rp else 'PENDING',
          _repair_evidence(rp) if rp else None, '#/passport' if rp else None),
        p(8, 'Safety passport', 'What was tested, what changed, what is still unknown?', 'MEASURED' if rp else 'PENDING',
          {'text': 'Exports a PDF and JSON record with conclusions, limitations, unresolved risks and file hashes',
           'source': '/api/passport?format=pdf'} if rp else None, '#/passport' if rp else None),
    ]


def _result(name):
    path = evaluation_v3.RESULTS / name  # TRUSTPORT_RESULTS overrides, e.g. for a sandbox
    return json.loads(path.read_text()) if path.exists() else None


@app.get('/api/fingerprint')
def fingerprint(mode: str = 'blind'):
    """Hospital A vs B from features and model outputs only. There is no non-blind mode here."""
    if mode != 'blind':
        raise HTTPException(400, 'Only mode=blind exists; outcomes are evaluated through the separate reveal route')
    r = _result('fingerprint_v3.json')
    return {'state': 'PENDING', 'note': 'Run fingerprint_v3.py'} if r is None else {'state': 'MEASURED', **r}


@app.get('/api/warnings')
def warning_ledger():
    """Append-only ledger of outcome-blinded warnings, each sealed with a content hash."""
    return _result('warning_ledger.json') or []

# The website: served last so /api routes win. Open http://127.0.0.1:8000/
from fastapi.staticfiles import StaticFiles  # noqa: E402


@app.get('/api/evaluation')
def evaluation():
    """Hospital B evaluation. Before the reveal this returns only what a reveal would do; never a label."""
    r = _result('evaluation_b_v3.json')
    log = _result('reveal_log.json') or []
    if r is not None:
        return {**r, 'reveals': log}
    ledger = _result('warning_ledger.json') or []
    return {'state': 'NOT_REVEALED', 'confirm_phrase': evaluation_v3.CONFIRM, 'reveals': log,
            'sealed_ledger_entry': ({k: ledger[-1][k] for k in ('entry_id', 'recorded_at', 'content_sha256')}
                                    | {'warnings': len(ledger[-1]['warnings'])}) if ledger else None,
            'what_happens': ['Reads the Hospital B outcome file for the first time in this record',
                             'Scores Hospital B with the frozen V3 model and the frozen Hospital A thresholds',
                             'Measures coverage overall, by true outcome and by subgroup; nothing is refit',
                             'Writes who revealed and when to a permanent, append-only log']}


@app.get('/api/autopsy')
def autopsy():
    """Coverage decomposition with overlap gates. Locked until the logged reveal has happened."""
    if not _result('reveal_log.json'):
        return {'state': 'LOCKED', 'note': 'The autopsy needs Hospital B outcomes; reveal them first'}
    r = _result('autopsy_v3.json')
    return r or {'state': 'PENDING', 'note': 'Run autopsy_v3.py'}

@app.get('/api/twin')
def twin_setup():
    """Synthetic twin controls. No real data anywhere in this route or the next."""
    return {'state': 'SYNTHETIC', 'defaults': twin_v3.DEFAULTS, 'bounds': twin_v3.BOUNDS,
            'presets': [{'id': k, **v} for k, v in twin_v3.PRESETS.items()]}


class TwinRequest(BaseModel):
    knobs: dict[str, float]
    seed: int = 1


@app.post('/api/twin/scenario')
def twin_scenario(req: TwinRequest):
    if not 1 <= req.seed <= 1000:
        raise HTTPException(422, 'seed must be between 1 and 1000')
    try:
        return twin_v3.scenario(req.knobs, req.seed)
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.get('/api/repairs')
def repairs():
    """Repair comparison graded on the held-out Hospital B half. Locked until the reveal."""
    if not _result('reveal_log.json'):
        return {'state': 'LOCKED', 'note': 'Repairs are graded on Hospital B outcomes; reveal them first'}
    return _result('repairs_v3.json') or {'state': 'PENDING', 'note': 'Run repair_v3.py'}


@app.get('/api/passport')
def passport(format: str = 'json'):
    """AI Safety Passport. Rebuilt only when a result file is newer than the last build."""
    if format not in ('json', 'pdf'):
        raise HTTPException(400, 'format must be json or pdf')
    out_json, out_pdf = evaluation_v3.RESULTS / 'passport_v3.json', evaluation_v3.RESULTS / 'passport_v3.pdf'
    sources = [evaluation_v3.RESULTS / n for n in passport_v3.FILES if (evaluation_v3.RESULTS / n).exists()]
    newest = max((s.stat().st_mtime for s in sources), default=0)
    if not (out_json.exists() and out_pdf.exists() and out_json.stat().st_mtime >= newest):
        p = passport_v3.build()
        out_json.write_text(json.dumps(p, indent=2))
        out_pdf.write_bytes(passport_v3.render_pdf(p))
    if format == 'pdf':
        return FileResponse(out_pdf, media_type='application/pdf', filename='trustport_safety_passport.pdf')
    return JSONResponse(json.loads(out_json.read_text()), headers={
        'Content-Disposition': 'inline; filename="trustport_safety_passport.json"'})

class RevealRequest(BaseModel):
    requested_by: str
    confirm: str


@app.post('/api/evaluation/reveal')
def reveal(req: RevealRequest):
    """The only route that reads Hospital B labels: explicit phrase, named requester, logged."""
    if READ_ONLY:
        raise HTTPException(403, 'This deployment is read-only; the reveal is done from the research environment')
    try:
        result, entry = evaluation_v3.reveal(req.requested_by, req.confirm)
    except (PermissionError, ValueError) as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {**result, 'reveals': _result('reveal_log.json') or [entry]}

@app.middleware('http')
async def revalidate_site_files(request, call_next):
    """Browsers must re-check the site's files on every load, so a demo never runs a stale app.js."""
    response = await call_next(request)
    if not request.url.path.startswith('/api'):
        response.headers['Cache-Control'] = 'no-cache'
    return response


app.mount('/', StaticFiles(directory=ROOT / 'frontend', html=True), name='frontend')
