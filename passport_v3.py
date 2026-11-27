"""TRUSTPORT AI: AI Safety Passport (research only, NOT for clinical use).

Builds one record of what was tested, on which cohort and model version, what changed, and what remains
unknown. Every number is read from a versioned result file listed under `provenance` with its SHA-256;
two checks are re-run at build time (frozen-model reproduction, digital-twin presets). Stages that have
not run are reported as NOT RUN, never filled in.

Run: python passport_v3.py   -> results/passport_v3.json and results/passport_v3.pdf
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get('TRUSTPORT_RESULTS', ROOT / 'results'))
VERSION = '1.0'
FILES = ['conformal_v3.json', 'fingerprint_v3.json', 'warning_ledger.json', 'reveal_log.json',
         'evaluation_b_v3.json', 'autopsy_v3.json', 'repairs_v3.json']


def _load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reproduction_check(model) -> dict:
    test = pd.read_csv(ROOT / 'data/processed_v3/A_source_test_primary.csv', low_memory=False)
    saved = pd.read_csv(ROOT / 'data/model_runs/v3_gpu/final/test_predictions_PRIVATE.csv')
    p = model.predict_features(test[model.features]).risk_raw.to_numpy()
    diff = float(np.abs(p - saved.risk_raw.to_numpy()).max())
    return {'n': len(p), 'max_abs_difference': diff, 'reproduced': diff < 1e-6}


def twin_check() -> list[dict]:
    import twin_v3
    out = []
    for k, preset in twin_v3.PRESETS.items():
        r = twin_v3.scenario(preset['knobs'])
        e = r['estimate']
        out.append({'preset': preset['label'], 'true_change': r['oracle']['change'],
                    'truth': r['oracle']['average'], 'estimate': e['average'] if e['estimable']['residual'] else None,
                    'gates_refused': not e['estimable']['residual'],
                    'max_abs_error': None if not e['estimable']['residual'] else max(abs(v) for k2, v in r['error'].items() if k2 != 'case_mix_alone')})
    return out


def build() -> dict:
    from v3_adapter import METADATA, load_v3
    model = load_v3()
    r = {n: _load(n) for n in FILES}
    report = json.loads((ROOT / 'data/model_runs/v3_gpu/final/source_test_report_v3.json').read_text())
    audit = json.loads((ROOT / 'data/processed_v3/data_audit_v3.json').read_text())
    conf, fp, ledger, reveals, ev, au, rep = (r[n] for n in FILES)

    stages, conclusions = [], []
    rc = reproduction_check(model)
    stages.append({'stage': 'Frozen predictor', 'state': 'PASSED' if rc['reproduced'] else 'FAILED', **rc})
    if conf:
        cc = conf['methods']['class_conditional']['source_test']
        stages.append({'stage': 'Uncertainty sets (Hospital A)', 'state': 'MEASURED', 'alpha': conf['alpha'],
                       'calibration_n': conf['calibration']['n'], 'coverage': cc['overall'],
                       'sepsis_coverage': cc['by_true_class']['Sepsis'], 'avg_set_size': cc['avg_set_size']})
    if fp:
        stages.append({'stage': 'Hospital fingerprint (outcomes hidden)', 'state': 'MEASURED',
                       'domain_auroc': fp['overlap']['domain_auc'], 'ess': fp['overlap']['ess'],
                       'by_group': {k: {'domain_auroc': v['domain_auc'], 'ess': v['ess']} for k, v in fp['overlap']['by_group'].items()},
                       'warnings': len(fp['warnings']),
                       'ledger': [{k: e[k] for k in ('entry_id', 'recorded_at', 'content_sha256')} for e in ledger or []]})
    if ev:
        b = ev['methods']['class_conditional']
        stages.append({'stage': 'Outcome reveal and Hospital B coverage', 'state': 'MEASURED',
                       'reveals': [{k: e[k] for k in ('reveal_id', 'revealed_at', 'requested_by')} for e in reveals or []],
                       'follows_ledger_entry': ev['follows_ledger_entry'],
                       'b_coverage': b['b']['overall'], 'b_sepsis_coverage': b['b']['by_true_class']['Sepsis'],
                       'a_sepsis_coverage': b['a_source_test']['by_true_class']['Sepsis'],
                       'b_auroc': ev['discrimination']['b']['auroc'], 'a_auroc': ev['discrimination']['a_source_test']['auroc']})
        sb, sa = b['b']['by_true_class']['Sepsis'], b['a_source_test']['by_true_class']['Sepsis']
        conclusions.append(f"At Hospital B the prediction sets covered {sb['coverage']:.1%} of sepsis patients "
                           f"({sb['covered']} of {sb['n']}; 95% CI {sb['ci95'][0]:.1%} to {sb['ci95'][1]:.1%}) against "
                           f"{sa['coverage']:.1%} at Hospital A. Overall coverage ({b['b']['overall']['coverage']:.1%}) hides this "
                           f"because most patients do not have sepsis.")
    if fp:
        conclusions.append(f"Before any outcome was seen, features alone separated the hospitals (AUROC "
                           f"{fp['overlap']['domain_auc']:.3f}), mostly through what was measured rather than who was treated; "
                           f"{len(fp['warnings'])} warnings were sealed in the ledger first.")
    if au:
        m = au['metrics']['sepsis']
        stages.append({'stage': 'Coverage autopsy', 'state': 'MEASURED', 'sepsis': {
            'change': m['change'], 'change_ci95': m['ci95']['change'], 'estimable': m['estimable'],
            'case_mix_alone': m['case_mix_alone'] if m['estimable']['case_mix_alone'] else None,
            'case_mix_alone_ci95': m['ci95']['case_mix_alone'] if m['estimable']['case_mix_alone'] else None,
            'gate_failures': m['gate_failures']}, 'post_hoc': au.get('post_hoc', [])})
        if m['estimable']['case_mix_alone']:
            lo, hi = m['ci95']['case_mix_alone']
            conclusions.append(f"Case mix does not explain the drop: reweighting Hospital A's sepsis patients to Hospital B's case mix "
                               f"moves their coverage by {m['case_mix_alone'] * 100:+.0f} points ({lo * 100:+.0f} to {hi * 100:+.0f}). "
                               f"The lab-testing and residual parts are not estimable; the hospitals barely overlap in what they record.")
    twin = twin_check()
    stages.append({'stage': 'Digital twin (synthetic)', 'state': 'SYNTHETIC', 'presets': twin})
    if rep:
        rows = {}
        for k, mm in rep['methods'].items():
            row = {'label': mm['label'], 'run': mm['run']}
            if mm['run']:
                e = mm['eval']
                row.update({'sepsis_coverage': e['by_true_class']['Sepsis'], 'coverage': e['overall'],
                            'avg_set_size': e['avg_set_size'], 'both_rate': e['state_rates']['{Both}'],
                            'empty_rate': e['state_rates']['{}'], 'vs_current': mm.get('vs_current')})
            else:
                row['not_run_because'] = mm.get('gate')
            if 'fallback' in mm:
                row['fallback'] = mm['fallback']
            rows[k] = row
        stages.append({'stage': 'Repair comparison (held-out Hospital B half)', 'state': 'MEASURED', 'split': rep['split'], 'methods': rows})
        lr = rows.get('local_recalibration', {})
        if lr.get('run'):
            v = lr['vs_current']
            conclusions.append(f"On held-out Hospital B patients, recalibrating on a labelled Hospital B sample raised sepsis coverage by "
                               f"{v['gain'] * 100:+.0f} points ({v['ci95'][0] * 100:+.0f} to {v['ci95'][1] * 100:+.0f}), at the cost of "
                               f"{lr['both_rate']:.0%} of sets saying both outcomes are possible. The weighted repair was not run: its overlap gate failed.")
        mo = rows.get('mondrian_labs', {})
        if mo.get('fallback'):
            f = mo['fallback']
            conclusions.append(f"The lab-group (Mondrian) repair passes the held-out rule, but {f['eval_sepsis_share_in_fallback']:.0%} of its "
                               f"sepsis patients sit in groups too small to calibrate, where sepsis is always included. In the calibrated group "
                               f"it is worse than the current method ({f['calibrated_groups_coverage']['mondrian']:.0%} against "
                               f"{f['calibrated_groups_coverage']['class_conditional']:.0%}).")

    not_run = [n for n in FILES if r[n] is None]
    return {
        'passport_version': VERSION, 'title': 'TRUSTPORT AI Safety Passport',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'research_only': 'Research prototype. Not for diagnosis, treatment or any patient-care decision.',
        'model': {'id': 'v3', 'version': METADATA['model_version'], 'state': METADATA['state'],
                  'target_definition': METADATA['target_definition'], 'validated_landmark_hour': METADATA['validated_landmark_hour'],
                  'model_file_sha256': _sha(ROOT / 'data/model_runs/v3_gpu/final/selected_model_v3.json'),
                  'source_test': {k: report['source_test_calibrated'][k] for k in ('auroc', 'auprc', 'brier', 'n', 'positives')},
                  'feature_count': len(model.features)},
        'data': {'source': audit['source'], 'hospital_a_eligible': audit['hospital_a']['eligible_primary_patients'],
                 'hospital_b_eligible': audit['hospital_b']['eligible_primary_patients'], 'primary_hour': audit['primary_hour'],
                 'note': 'Public PhysioNet data; Hospital A and B are dataset sources, not partners. No Pakistan-specific validity is claimed.'},
        'conclusions': conclusions,
        'stages': stages,
        'not_run': not_run,
        'limitations': [
            'One fixed landmark (ICU hour 6) and one model (V3); V5 predicts a different target and was not evaluated',
            'Hospital A has 38 sepsis patients in each held-out split, so A-side sepsis figures are coarse',
            'Hospital A source test was examined in earlier model versions; it is not a fresh test',
            'Lab observation is a proxy for testing patterns, not evidence of why a test was ordered',
            'The autopsy is attribution under assumptions (covariate shift, correct density ratios), not causal proof',
            'The digital twin is synthetic and simpler than any real hospital',
        ],
        'unresolved_risks': [
            'Why sepsis coverage falls at Hospital B is not established: the lab-testing and residual parts are not estimable',
            'Restored coverage comes with mostly uninformative sets ({Both} for most patients)',
            'Local recalibration needs labelled patients from each new hospital before use',
            'Coverage is marginal over patients; it is not a guarantee for any individual',
            'No prospective or local (non-US) validation exists',
        ],
        'provenance': {'files': {n: _sha(RESULTS / n) for n in FILES if r[n] is not None},
                       'xgboost_model': 'data/model_runs/v3_gpu/final/selected_model_v3.json',
                       'code': ['v3_adapter.py', 'conformal_v3.py', 'fingerprint_v3.py', 'evaluation_v3.py',
                                'autopsy_v3.py', 'twin_v3.py', 'repair_v3.py', 'passport_v3.py']},
    }


# ---------------------------------------------------------------- PDF
_ASCII = str.maketrans({'−': '-', '–': '-', '—': '-', '≥': '>=', '≤': '<=', '±': '+/-', '→': '->', '’': "'", '‘': "'",
                        '“': '"', '”': '"', '×': 'x', 'µ': 'u', '₂': '2', '…': '...', ' ': ' '})


def _t(s) -> str:
    return str(s).translate(_ASCII).encode('latin-1', 'replace').decode('latin-1')


SHORT = {'standard': 'Standard (Hospital A)', 'class_conditional': 'Class-conditional (current)',
         'mondrian_labs': 'Mondrian by lab-testing group', 'weighted': 'Weighted toward Hospital B',
         'local_recalibration': 'Local recalibration on B'}


def render_pdf(p: dict) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(format='A4')
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_margins(18, 16, 18)
    pdf.add_page()
    W = pdf.w - pdf.l_margin - pdf.r_margin
    pct = lambda v: 'n/a' if v is None else f'{v * 100:.1f}%'

    def h(text, size=13):
        pdf.ln(3); pdf.set_font('Helvetica', 'B', size); pdf.multi_cell(W, 7, _t(text), new_x='LMARGIN', new_y='NEXT'); pdf.ln(1)

    def para(text, size=10, style=''):
        pdf.set_font('Helvetica', style, size); pdf.multi_cell(W, 5.2, _t(text), new_x='LMARGIN', new_y='NEXT'); pdf.ln(1)

    def table(header, rows, widths):
        pdf.set_font('Helvetica', 'B', 9)
        for col, w in zip(header, widths):
            pdf.cell(w * W, 6, _t(col), border='B')
        pdf.ln()
        pdf.set_font('Helvetica', '', 9)
        for row in rows:
            for col, w in zip(row, widths):
                pdf.cell(w * W, 6, _t(col), border='B')
            pdf.ln()
        pdf.ln(2)

    pdf.set_font('Helvetica', 'B', 20); pdf.multi_cell(W, 10, _t(p['title']), new_x='LMARGIN', new_y='NEXT')
    para(f"Passport {p['passport_version']}, generated {p['generated_at'][:19].replace('T', ' ')} UTC", 9)
    para(p['research_only'], 10, 'B')
    m = p['model']
    para(f"Model {m['id']} ({m['state']}): {m['version']}. Target: {m['target_definition']}. "
         f"Validated at ICU hour {m['validated_landmark_hour']} only. Hospital A source test AUROC {m['source_test']['auroc']:.3f}, "
         f"AUPRC {m['source_test']['auprc']:.3f} (n {m['source_test']['n']}, {m['source_test']['positives']} sepsis).", 9)
    para(f"Data: {p['data']['source']}. Hospital A {p['data']['hospital_a_eligible']:,} and Hospital B "
         f"{p['data']['hospital_b_eligible']:,} eligible patients. {p['data']['note']}", 9)

    h('What we found')
    for c in p['conclusions']:
        para(f'- {c}')
    if p['not_run']:
        para('Not run: ' + ', '.join(p['not_run']), 9, 'I')

    h('Evidence by stage')
    for s in p['stages']:
        pdf.set_font('Helvetica', 'B', 10); pdf.multi_cell(W, 6, _t(f"{s['stage']}  [{s['state']}]"), new_x='LMARGIN', new_y='NEXT')
        if s['stage'] == 'Frozen predictor':
            para(f"Re-run at build time: {s['n']:,} saved predictions, max difference {s['max_abs_difference']:.1e}.", 9)
        elif s['stage'].startswith('Uncertainty'):
            para(f"Class-conditional sets, alpha {s['alpha']}, calibrated on {s['calibration_n']:,} Hospital A patients. "
                 f"Hospital A coverage {pct(s['coverage']['coverage'])}, sepsis {pct(s['sepsis_coverage']['coverage'])} "
                 f"({s['sepsis_coverage']['covered']} of {s['sepsis_coverage']['n']}), mean set size {s['avg_set_size']:.2f}.", 9)
        elif s['stage'].startswith('Hospital fingerprint'):
            g = s['by_group']
            para(f"Domain AUROC {s['domain_auroc']:.3f}; effective A patients after reweighting {s['ess']:.0f}. Case mix only: "
                 f"AUROC {g['case_mix']['domain_auroc']:.3f}, ESS {g['case_mix']['ess']:.0f}. Observation pattern only: AUROC "
                 f"{g['observation_pattern']['domain_auroc']:.3f}, ESS {g['observation_pattern']['ess']:.0f}. {s['warnings']} warnings sealed: "
                 + '; '.join(f"entry {e['entry_id']} at {e['recorded_at'][:19]} ({e['content_sha256'][:12]})" for e in s['ledger']) + '.', 9)
        elif s['stage'].startswith('Outcome reveal'):
            para('Reveals: ' + '; '.join(f"#{e['reveal_id']} by {e['requested_by']} at {e['revealed_at'][:19]}" for e in s['reveals'])
                 + f" (after ledger entry {s['follows_ledger_entry']['entry_id']}).", 9)
            table(['', 'Hospital A', 'Hospital B'],
                  [['Sepsis patients covered', pct(s['a_sepsis_coverage']['coverage']), pct(s['b_sepsis_coverage']['coverage'])],
                   ['AUROC', f"{s['a_auroc']:.3f}", f"{s['b_auroc']:.3f}"],
                   ['All patients covered', '', pct(s['b_coverage']['coverage'])]], [0.5, 0.25, 0.25])
        elif s['stage'] == 'Coverage autopsy':
            a = s['sepsis']
            est = ', '.join(k.replace('_', ' ') for k, v in a['estimable'].items() if v) or 'none'
            para(f"Sepsis coverage change {a['change'] * 100:+.0f} points. Estimable: {est}. "
                 + (f"Case mix alone {a['case_mix_alone'] * 100:+.0f} points." if a['case_mix_alone'] is not None else '')
                 + ' Post hoc: ' + ' '.join(s['post_hoc']), 9)
        elif s['stage'].startswith('Digital twin'):
            table(['Synthetic preset', 'True change', 'Largest estimator error'],
                  [[t['preset'], f"{t['true_change'] * 100:+.1f} pts",
                    'gates refused' if t['gates_refused'] else f"{t['max_abs_error'] * 100:.1f} pts"] for t in s['presets']],
                  [0.5, 0.2, 0.3])
        elif s['stage'].startswith('Repair'):
            para(f"Hospital B split by patient (seed {s['split']['seed']}): {s['split']['adaptation_n']:,} adaptation, "
                 f"{s['split']['evaluation_n']:,} evaluation ({s['split']['evaluation_sepsis']} sepsis). Graded on evaluation only.", 9)
            rows = []
            for k, r in s['methods'].items():
                if not r['run']:
                    rows.append([SHORT.get(k, k), 'not run', '', 'gate failed'])
                    continue
                v = r.get('vs_current')
                rows.append([SHORT.get(k, k), pct(r['sepsis_coverage']['coverage']), f"{r['avg_set_size']:.2f}",
                             'current' if v is None else f"{v['gain'] * 100:+.0f} pts ({'improves' if v['improves'] else 'no'})"])
            table(['Method', 'Sepsis covered', 'Set size', 'Gain vs current'], rows, [0.5, 0.17, 0.13, 0.2])

    h('Limitations')
    for x in p['limitations']:
        para(f'- {x}', 9)
    h('Unresolved risks')
    for x in p['unresolved_risks']:
        para(f'- {x}', 9)
    h('Provenance', 11)
    for n, s in p['provenance']['files'].items():
        para(f'{n}  sha256 {s[:32]}', 8)
    return bytes(pdf.output())


def main():
    p = build()
    (RESULTS / 'passport_v3.json').write_text(json.dumps(p, indent=2))
    (RESULTS / 'passport_v3.pdf').write_bytes(render_pdf(p))
    print(f"passport {p['passport_version']}: {len(p['stages'])} stages, {len(p['conclusions'])} conclusions, not run: {p['not_run']}")
    for c in p['conclusions']:
        print(' -', c)


if __name__ == '__main__':
    main()
