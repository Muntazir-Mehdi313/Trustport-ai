// TRUSTPORT AI web app. Every figure comes from the backend; nothing is hardcoded or invented.
'use strict';

const main = document.getElementById('main');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v, d = 1) => (v == null ? 'not computed' : `${(v * 100).toFixed(d)}%`);
const int = (n) => (n == null ? 'not computed' : n.toLocaleString('en-US'));
const cache = new Map();

async function api(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(path).then(async (r) => {
      if (!r.ok) { const e = new Error(`${r.status} on ${path}`); e.status = r.status; throw e; }
      return r.json();
    }).catch((e) => { cache.delete(path); throw e; }));
  }
  return cache.get(path);
}

const CHIP = {
  FROZEN: ['cool', 'Frozen'], MEASURED: ['ok', 'Measured'], PENDING: ['', 'Not computed'],
  EXPERIMENTAL: ['amber', 'Experimental'], HIDDEN: ['amber', 'Outcomes hidden'], NEXT: ['amber', 'Next'],
  REVEALED: ['bad', 'Evaluation only'], SYNTHETIC: ['syn', 'Synthetic'],
};
const chip = (state, text) => {
  const [tone, label] = CHIP[state] || ['', state];
  return `<span class="chip${tone ? ` chip--${tone}` : ''}">${esc(text || label)}</span>`;
};

// PhysioNet 2019 signal names and units.
const SIGNALS = {
  HR: ['Heart rate', 'bpm'], O2Sat: ['SpO₂', '%'], Temp: ['Temperature', '°C'], SBP: ['Systolic BP', 'mmHg'],
  MAP: ['Mean arterial pressure', 'mmHg'], DBP: ['Diastolic BP', 'mmHg'], Resp: ['Respiratory rate', '/min'],
  EtCO2: ['End-tidal CO₂', 'mmHg'], BaseExcess: ['Base excess', 'mmol/L'], HCO3: ['Bicarbonate', 'mmol/L'],
  FiO2: ['FiO₂', ''], pH: ['pH', ''], PaCO2: ['PaCO₂', 'mmHg'], SaO2: ['SaO₂', '%'], AST: ['AST', 'IU/L'],
  BUN: ['BUN', 'mg/dL'], Alkalinephos: ['Alkaline phosphatase', 'IU/L'], Calcium: ['Calcium', 'mg/dL'],
  Chloride: ['Chloride', 'mmol/L'], Creatinine: ['Creatinine', 'mg/dL'], Bilirubin_direct: ['Direct bilirubin', 'mg/dL'],
  Glucose: ['Glucose', 'mg/dL'], Lactate: ['Lactate', 'mg/dL'], Magnesium: ['Magnesium', 'mmol/dL'],
  Phosphate: ['Phosphate', 'mg/dL'], Potassium: ['Potassium', 'mmol/L'], Bilirubin_total: ['Total bilirubin', 'mg/dL'],
  TroponinI: ['Troponin I', 'ng/mL'], Hct: ['Hematocrit', '%'], Hgb: ['Hemoglobin', 'g/dL'], PTT: ['PTT', 's'],
  WBC: ['WBC', '×10³/µL'], Fibrinogen: ['Fibrinogen', 'mg/dL'], Platelets: ['Platelets', '×10³/µL'],
};
const VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2'];
const fmtVal = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

// One provenance line per evidence block: model, method, source file, date.
const prov = (pairs) => `<dl class="dl dl--inline small prov">${pairs.filter(([, v]) => v != null).map(([k, v]) => `<dt>${esc(k)}</dt><dd class="measured">${esc(v)}</dd>`).join('')}</dl>`;
const day = (iso) => (iso ? iso.slice(0, 16).replace('T', ' ') + ' UTC' : null);

// ---------------------------------------------------------------- states
const skeleton = (blocks) => `<div class="stack" aria-busy="true" aria-label="Loading">${blocks.map((h) => `<div class="skel" style="--h:${h}"></div>`).join('')}</div>`;

function errorView(err, retry) {
  const down = !err.status;
  main.innerHTML = `
    <div class="notice notice--bad" role="alert">
      <h1>${down ? 'The Trustport backend is not reachable' : 'This result could not be loaded'}</h1>
      <p>${down ? 'Start it from the project folder with <code>./run_api.sh</code>, then try again.' : esc(err.message)}</p>
      <p><button type="button" class="btn" id="retry">Try again</button></p>
    </div>`;
  document.getElementById('retry').addEventListener('click', () => { cache.clear(); retry(); });
}

// ---------------------------------------------------------------- mission control
async function mission() {
  main.innerHTML = skeleton(['6rem', '28rem', '12rem']);
  let pipeline, models, cohorts, conformal;
  try {
    [pipeline, models, cohorts, conformal] = await Promise.all(
      ['/api/pipeline', '/api/models', '/api/cohorts', '/api/conformal'].map(api));
  } catch (e) { return errorView(e, mission); }

  const done = pipeline.filter((s) => s.state !== 'PENDING').length;
  const next = pipeline.find((s) => s.state === 'PENDING');
  const trail = pipeline.map((s) => {
    const ev = s.evidence;
    const isNext = s === next;
    return `
      <li data-state="${s.state === 'PENDING' ? 'pending' : 'done'}"${isNext ? ' data-next' : ''}>
        <span class="trail__n measured">${String(s.stage).padStart(2, '0')}</span>
        <div class="trail__body">
          <h3>${esc(s.title)}</h3>
          <p class="trail__q small">${esc(s.question)}</p>
          ${ev ? `<p class="trail__ev small">${esc(ev.text)}${ev.n ? `, <span class="measured">n ${int(ev.n)}</span>` : ''}${ev.ci95 ? `, 95% interval <span class="measured">${pct(ev.ci95[0])} to ${pct(ev.ci95[1])}</span>` : ''}</p>
                 <p class="trail__src measured">${esc(ev.source)}</p>` : ''}
        </div>
        <div class="trail__side">
          ${isNext ? chip('NEXT') : chip(s.state)}
          ${s.route ? `<a class="link small" href="${esc(s.route)}">Open the evidence</a>` : ''}
        </div>
      </li>`;
  }).join('');

  const cc = conformal.state === 'MEASURED' ? conformal.methods.class_conditional.source_test.overall : null;
  const readingPanel = cc ? (() => {
    const lo = 0.8, hi = 1.0, x = (v) => `${(Math.min(Math.max((v - lo) / (hi - lo), 0), 1) * 100).toFixed(2)}%`;
    const below = cc.ci95[1] < conformal.target_coverage;
    return `
      <section class="panel" aria-labelledby="cov-h">
        <div class="panel__head"><h2 id="cov-h">Uncertainty-set coverage</h2>${chip('MEASURED')}</div>
        <div class="panel__body reading-block">
          <p class="target small">Target <span class="measured">${pct(conformal.target_coverage)}</span>, class-conditional sets</p>
          <p class="reading">${pct(cc.coverage)}</p>
          <div>
            <div class="meter" role="img" aria-label="Measured ${pct(cc.coverage)}, 95% interval ${pct(cc.ci95[0])} to ${pct(cc.ci95[1])}, target ${pct(conformal.target_coverage)}">
              <span class="meter__ci" style="left:${x(cc.ci95[0])};width:calc(${x(cc.ci95[1])} - ${x(cc.ci95[0])})"></span>
              <span class="meter__val" style="left:${x(cc.coverage)}"></span>
              <span class="meter__target" style="left:${x(conformal.target_coverage)}"></span>
            </div>
            <div class="meter-scale measured"><span>80%</span><span>90%</span><span>100%</span></div>
          </div>
          <p class="small">${below
            ? 'Below target, and the 95% interval does not reach 90%. Reported as measured, not adjusted.'
            : 'The 95% interval includes the target.'}</p>
          <dl class="dl">
            <dt>Cohort</dt><dd class="small">${esc(conformal.evaluation_cohort.cohort)}</dd>
            <dt>Patients</dt><dd class="measured">${int(cc.n)}, ${int(conformal.evaluation_cohort.positives)} with sepsis</dd>
            <dt>95% interval</dt><dd class="measured">${pct(cc.ci95[0])} to ${pct(cc.ci95[1])}</dd>
            <dt>Calibrated on</dt><dd class="small">${int(conformal.calibration.n)} other Hospital A patients</dd>
            <dt>Source</dt><dd class="measured">results/conformal_v3.json</dd>
          </dl>
        </div>
      </section>`;
  })() : `
      <section class="panel"><div class="panel__head"><h2>Uncertainty-set coverage</h2>${chip('PENDING')}</div>
        <div class="panel__body"><p class="small muted">Conformal calibration has not been run. Run <span class="measured">conformal_v3.py</span>.</p></div></section>`;

  const hosp = cohorts.hospitals.map((h) => `
      <div>
        <div class="chips"><h3>Hospital ${esc(h.id)}</h3>${h.outcomes === 'HIDDEN' ? chip('HIDDEN') : ''}</div>
        <p class="small muted">${esc(h.role)}</p>
        <p class="measured">${int(h.eligible_patients)} patients</p>
        <p class="small muted">eligible at ICU hour ${esc(cohorts.primary_hour)}, from ${int(h.raw_files)} records</p>
      </div>`).join('');

  const head = (m) => m.metrics.find((x) => x.state === 'MEASURED' && /AUPRC/.test(x.metric)) || m.metrics[0];
  const rows = models.map((m) => {
    const h = head(m);
    return `
      <tr${m.served ? ' data-lead' : ''}>
        <td data-k="Model"><span class="measured">${esc(m.model_id)}</span></td>
        <td data-k="Task">${esc(m.task_label)}</td>
        <td data-k="State">${chip(m.state)}${m.served ? '' : ' <span class="small muted">not served</span>'}</td>
        <td data-k="${esc(h.metric)}" class="num measured">${h.value == null ? 'not computed' : h.value.toFixed(3)}</td>
        <td data-k="Measured on" class="small">${esc(h.metric)}, ${esc(h.cohort)}</td>
        <td data-k="n" class="num measured">${int(h.n)}</td>
      </tr>`;
  }).join('');
  const evidence = models.map((m) => `
      <details>
        <summary>${esc(m.model_id)} evidence and limitations</summary>
        <div class="stack">
          <p class="small muted">${esc(m.target_definition)}${m.selection_note ? `. ${esc(m.selection_note)}.` : ''}</p>
          <div class="table-wrap"><table class="stack-table">
            <thead><tr><th>Metric</th><th>Cohort</th><th class="num">Value</th><th class="num">n</th><th>Source</th></tr></thead>
            <tbody>${m.metrics.map((x) => `<tr>
              <td class="small">${esc(x.metric)}</td><td class="small" data-k="Cohort">${esc(x.cohort)}</td>
              <td class="num measured" data-k="Value">${x.value == null ? 'not computed' : x.value.toFixed(3)}${x.ci95 ? ` <span class="muted">(${x.ci95[0].toFixed(3)} to ${x.ci95[1].toFixed(3)})</span>` : ''}</td>
              <td class="num measured" data-k="n">${int(x.n)}</td><td class="measured muted" data-k="Source">${esc(x.source || 'pending')}</td></tr>`).join('')}</tbody>
          </table></div>
          <ul class="warn-list">${(m.warnings || []).map((w) => `<li>${esc(w)}</li>`).join('')}</ul>
        </div>
      </details>`).join('');

  main.innerHTML = `
    <header class="page-head">
      <h1>Can a sepsis model be trusted at another hospital?</h1>
      <p class="lead">One frozen model, built at Hospital A, examined before and after it meets Hospital B. Stages without evidence stay empty until they have it.</p>
      <p><a class="btn btn--primary" href="#/patient">Inspect a patient</a></p>
    </header>
    <div class="grid-main">
      <section class="panel" aria-labelledby="trail-h">
        <div class="panel__head"><h2 id="trail-h">The investigation</h2><span class="label">${done} of ${pipeline.length} with evidence</span></div>
        <ol class="trail">${trail}</ol>
      </section>
      <div class="stack">
        ${readingPanel}
        <section aria-labelledby="coh-h" class="stack">
          <h2 id="coh-h">Cohorts</h2>
          <div class="panels">${hosp}</div>
          <p class="small muted">PhysioNet Challenge 2019 public data. Hospital A and B are dataset sources, not partners.</p>
        </section>
      </div>
    </div>
    <section class="section" aria-labelledby="models-h">
      <div class="section__head"><h2 id="models-h">Models</h2><span class="label">V3 and V5 predict different things; their scores are never compared or blended</span></div>
      <div class="table-wrap"><table class="models stack-table">
        <thead><tr><th>Model</th><th>Task</th><th>State</th><th class="num">Headline</th><th>Measured on</th><th class="num">n</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      ${evidence}
    </section>`;
}

// ---------------------------------------------------------------- patient
let replayState = null;

async function patient(key, params) {
  main.innerHTML = skeleton(['3rem', '5rem', '30rem']);
  let list;
  try { list = await api('/api/patients'); } catch (e) { return errorView(e, () => patient(key, params)); }
  if (!list.length) {
    main.innerHTML = '<div class="notice"><h1>No demo patients</h1><p>The backend returned an empty list. Check that <code>data/processed_v3</code> is present, then reload.</p></div>';
    return;
  }
  if (!key) { location.replace(`#/patient/${list[0].key}`); return; }
  const meta = list.find((p) => p.key === key);
  if (!meta) {
    main.innerHTML = `<div class="notice"><h1>No demo patient ${esc(key)}</h1><p><a class="link" href="#/patient/${esc(list[0].key)}">Open ${esc(list[0].key)} instead</a></p></div>`;
    return;
  }
  let rp, models;
  try { [rp, models] = await Promise.all([api(`/api/patients/${encodeURIComponent(key)}/replay`), api('/api/models')]); }
  catch (e) { return errorView(e, () => patient(key, params)); }
  const v3 = models.find((m) => m.model_id === 'v3');
  const hours = rp.hours;
  const want = Number(params.get('h'));
  const idx0 = Math.max(0, hours.findIndex((h) => h.landmark_hour === (Number.isFinite(want) && want ? want : rp.validated_landmark_hour)));
  replayState = { key, rp, idx: idx0, method: params.get('m') === 'standard' ? 'standard' : 'class_conditional', conf: v3.conformal };

  const pickRow = (hosp, label) => `
    <div class="picker__row"><span class="label">${label}</span>
      ${list.filter((p) => p.hospital === hosp).map((p) => `<a class="pick" href="#/patient/${esc(p.key)}"${p.key === key ? ' aria-current="page"' : ''}>${esc(p.key)}</a>`).join('')}
    </div>`;
  const ctx = rp.context;
  main.innerHTML = `
    <nav class="picker" aria-label="Demo patients">
      ${pickRow('A', 'Hospital A, held-out test')}
      ${pickRow('B', 'Hospital B, outcomes hidden')}
    </nav>
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Patient ${esc(key)}</h1>${chip('', `Hospital ${rp.hospital}`)}${chip('HIDDEN')}</div>
      <p class="lead">At every hour the model sees only what was recorded up to that hour, never later.</p>
      <dl class="dl dl--inline"><dt>Age</dt><dd class="measured">${ctx.age == null ? 'not recorded' : `${Math.floor(ctx.age)} years`}</dd>
        <dt>Sex</dt><dd class="small">${ctx.gender == null ? 'not recorded' : ctx.gender === 1 ? 'male' : 'female'}</dd>
        <dt>ICU record</dt><dd class="measured">${hours.length} hours</dd></dl>
    </header>
    <div class="panels panels--tight task">
      <div><span class="label">Model</span><div class="chips"><span class="measured">v3</span>${chip(v3.state)}</div></div>
      <div><span class="label">Predicts</span><p class="small">${esc(rp.target_definition)}</p></div>
      <div><span class="label">Validated at</span><p class="small">ICU hour ${rp.validated_landmark_hour} only. Other hours are shown for replay and carry no validated metrics.</p></div>
    </div>
    <div class="grid-main">
      <section class="panel" aria-labelledby="replay-h">
        <div class="panel__head"><h2 id="replay-h">Risk and observations by ICU hour</h2><span class="label">Filled cells were measured that hour</span></div>
        <div class="panel__body">
          <div id="chart" class="chart"></div>
          <div class="scrub">
            <button type="button" class="btn btn--sq" id="prev" aria-label="Previous hour">‹</button>
            <input type="range" id="hour" min="0" max="${hours.length - 1}" step="1" value="${idx0}" aria-label="ICU hour">
            <button type="button" class="btn btn--sq" id="next" aria-label="Next hour">›</button>
          </div>
        </div>
      </section>
      <div class="stack" id="side" aria-live="polite"></div>
    </div>`;

  document.getElementById('hour').addEventListener('input', (e) => setHour(Number(e.target.value)));
  document.getElementById('prev').addEventListener('click', () => setHour(replayState.idx - 1));
  document.getElementById('next').addEventListener('click', () => setHour(replayState.idx + 1));
  new ResizeObserver(() => drawChart()).observe(document.getElementById('chart'));
  setHour(idx0);
}

function setHour(i) {
  const s = replayState;
  s.idx = Math.min(Math.max(i, 0), s.rp.hours.length - 1);
  document.getElementById('hour').value = s.idx;
  const h = s.rp.hours[s.idx].landmark_hour;
  history.replaceState(null, '', `#/patient/${s.key}?h=${h}&m=${s.method}`);
  drawChart();
  drawSide();
}

const SET_MEANING = {
  '{Both}': 'Both outcomes stay in the set: at 90% coverage the model cannot rule either out.',
  '{Sepsis}': 'Only sepsis stays in the set.',
  '{No Sepsis}': 'Only no sepsis stays in the set.',
  '{}': 'Empty set: neither outcome passes its threshold. The standard method does this for high scores, which is why it fails for a rare outcome.',
};

function drawSide() {
  const s = replayState, x = s.rp.hours[s.idx], landmark = s.rp.validated_landmark_hour;
  const sets = x.prediction_sets;
  let setHtml;
  if (sets) {
    const r = sets[s.method];
    setHtml = `
      <div class="setbox">
        <p class="setbox__labels">${r.labels.length ? esc(r.labels.join(', ')) : 'Empty'}</p>
        <p class="small">${esc(SET_MEANING[r.state])}</p>
      </div>
      <p class="small muted">Calibrated on ${int(s.conf.calibration?.n)} other Hospital A patients at ICU hour ${landmark}. Coverage is an average over patients, not a promise about this one.</p>`;
  } else {
    setHtml = `
      <div class="setbox">
        <p class="small">No set at hour ${x.landmark_hour}. Sets were calibrated at ICU hour ${landmark} only, so any set here would be unsupported.</p>
        <p><button type="button" class="btn btn--primary" id="go-landmark">Go to hour ${landmark}</button></p>
      </div>`;
  }
  const names = Object.keys(SIGNALS);
  const seen = names.filter((n) => x.observed_now[n]);
  document.getElementById('side').innerHTML = `
    <section class="panel" aria-labelledby="at-h">
      <div class="panel__head"><h2 id="at-h">At ICU hour <span class="measured">${x.landmark_hour}</span></h2>${x.validated_landmark ? chip('FROZEN', 'Validated hour') : chip('', 'Replay only')}</div>
      <div class="panel__body">
        <div><span class="label">Calibrated sepsis probability</span><p class="reading reading--s">${pct(x.risk_calibrated, 2)}</p>
          <p class="small muted">Uncalibrated model score <span class="measured">${x.risk_raw.toFixed(3)}</span>, not a probability</p></div>
        <div class="section__head"><h3>Prediction set</h3>
          <div class="seg" role="group" aria-label="Conformal method">
            <button type="button" data-m="class_conditional" aria-pressed="${s.method === 'class_conditional'}">Class-conditional</button>
            <button type="button" data-m="standard" aria-pressed="${s.method === 'standard'}">Standard</button>
          </div></div>
        ${setHtml}
      </div>
    </section>
    <section class="panel" aria-labelledby="obs-h">
      <div class="panel__head"><h2 id="obs-h">Measured this hour</h2><span class="label measured">${seen.length} of ${names.length}</span></div>
      <div class="panel__body">
        ${seen.length ? `<dl class="values">${seen.map((n) => `<dt>${esc(SIGNALS[n][0])}</dt><dd class="measured">${fmtVal(x.values[n])}${SIGNALS[n][1] ? `&nbsp;${esc(SIGNALS[n][1])}` : ''}</dd>`).join('')}</dl>`
          : '<p class="small muted">Nothing was recorded this hour. The model still uses the last known values.</p>'}
        <p class="small muted">Which tests were done reflects testing patterns, not why a clinician ordered them.</p>
      </div>
    </section>
    <section class="panel" aria-labelledby="why-h">
      <div class="panel__head"><h2 id="why-h">Why this output?</h2>${chip('PENDING')}</div>
      <div class="panel__body"><p class="small muted">No validated explanation method has been run, so none is shown.</p></div>
    </section>`;
  document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => { s.method = b.dataset.m; setHour(s.idx); }));
  document.getElementById('go-landmark')?.addEventListener('click', () => {
    setHour(s.rp.hours.findIndex((h) => h.landmark_hour === landmark));
    document.getElementById('hour').focus();
  });
}

function niceStep(max) {
  for (const st of [0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5]) if (max / st <= 4) return st;
  return 0.5;
}

function drawChart() {
  const box = document.getElementById('chart');
  if (!box || !replayState) return;
  const { rp, idx } = replayState, hrs = rp.hours, n = hrs.length;
  const W = Math.max(box.clientWidth, 280), narrow = W < 560;
  const L = narrow ? 92 : 150, R = 8, top = 12, chartH = 150, axisH = 26, rowH = narrow ? 11 : 14, groupGap = 22;
  const names = Object.keys(SIGNALS), labs = names.filter((k) => !VITALS.includes(k));
  const mTop = top + chartH + axisH + groupGap;
  const H = mTop + (VITALS.length + labs.length) * rowH + groupGap + 4;
  const bw = (W - L - R) / n, cx = (i) => L + bw * (i + 0.5);
  const maxR = Math.max(...hrs.map((h) => h.risk_calibrated)) * 1.1, step = niceStep(maxR);
  const yMax = Math.ceil(maxR / step) * step, cy = (v) => top + chartH - (v / yMax) * chartH;
  const out = [];
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    out.push(`<line class="grid" x1="${L}" x2="${W - R}" y1="${cy(v)}" y2="${cy(v)}"/>`,
      `<text x="${L - 6}" y="${cy(v) + 4}" text-anchor="end">${(v * 100).toFixed(step < 0.01 ? 2 : 1)}%</text>`);
  }
  const every = Math.ceil(n / (narrow ? 6 : 12));
  hrs.forEach((h, i) => { if ((i % every === 0 && n - 1 - i >= every / 2) || i === n - 1) out.push(`<text x="${cx(i)}" y="${top + chartH + 16}" text-anchor="middle">${h.landmark_hour}</text>`); });
  const li = hrs.findIndex((h) => h.validated_landmark);
  if (li >= 0) {
    out.push(`<line class="landmark" x1="${cx(li)}" x2="${cx(li)}" y1="${top}" y2="${H - 4}"/>`,
      `<text class="landmark-label" x="${cx(li) + 6}" y="${top + 10}">hour ${hrs[li].landmark_hour}, validated</text>`);
  }
  out.push(`<path class="line" d="${hrs.map((h, i) => `${i ? 'L' : 'M'}${cx(i).toFixed(1)},${cy(h.risk_calibrated).toFixed(1)}`).join('')}"/>`);
  const cw = Math.max(bw - 1, 1);
  const rowsFor = (keys, y0, title) => {
    out.push(`<text class="group-label" x="0" y="${y0 - 8}">${title}</text>`);
    keys.forEach((k, r) => {
      const y = y0 + r * rowH;
      out.push(`<text class="row-label" x="0" y="${y + rowH - 2}" font-size="${narrow ? 9 : 11}">${esc(narrow ? k : SIGNALS[k][0])}</text>`);
      hrs.forEach((h, i) => out.push(`<rect class="cell${h.observed_now[k] ? ' cell--on' : ''}" x="${(L + bw * i).toFixed(1)}" y="${y}" width="${cw.toFixed(1)}" height="${rowH - 2}"/>`));
    });
  };
  rowsFor(VITALS, mTop, 'Vital signs');
  rowsFor(labs, mTop + VITALS.length * rowH + groupGap, 'Laboratory tests');
  out.push(`<line class="cursor" x1="${cx(idx)}" x2="${cx(idx)}" y1="${top}" y2="${H - 4}"/>`,
    `<circle class="dot" cx="${cx(idx)}" cy="${cy(hrs[idx].risk_calibrated)}" r="4"/>`);
  hrs.forEach((h, i) => out.push(`<rect class="hit" data-i="${i}" x="${L + bw * i}" y="0" width="${bw}" height="${H}"><title>Hour ${h.landmark_hour}</title></rect>`));
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Calibrated sepsis risk over ${n} ICU hours, from ${pct(hrs[0].risk_calibrated, 2)} to ${pct(hrs[n - 1].risk_calibrated, 2)}, with a grid of which signals were measured each hour. Hour ${hrs[idx].landmark_hour} selected.">${out.join('')}</svg>`;
  box.querySelectorAll('.hit').forEach((r) => r.addEventListener('click', () => setHour(Number(r.dataset.i))));
}

// ---------------------------------------------------------------- fingerprint (outcomes hidden)
const signed = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return `${Number(s) === 0 ? '' : v > 0 ? '+' : '−'}${s}`; };
const pp = (v) => { const r = Math.round(v * 100); return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Math.abs(r)} pts`; };

function divBar(v, max, tone = '') {  // diverging bar centred on zero, for differences
  const W = 140, H = 14, c = W / 2, x = Math.max(-1, Math.min(1, v / max)) * (c - 2);
  return `<svg class="divbar" viewBox="0 0 ${W} ${H}" role="img" aria-label="${signed(v)}">
    <line class="divbar__zero" x1="${c}" x2="${c}" y1="0" y2="${H}"/>
    <rect class="divbar__bar${tone ? ` divbar__bar--${tone}` : ''}" x="${Math.min(c, c + x)}" y="3" width="${Math.abs(x)}" height="${H - 6}"/></svg>`;
}

function stack(rates, label) {  // parts of a whole: one stacked horizontal bar
  const order = ['{No Sepsis}', '{Both}', '{Sepsis}', '{}'];
  let x = 0;
  const segs = order.map((s, i) => { const w = rates[s] * 100; const r = `<span class="seg-${i}" style="left:${x}%;width:${w}%"></span>`; x += w; return r; }).join('');
  return `<div class="stackrow"><span class="label">${esc(label)}</span><div class="stackbar" role="img" aria-label="${esc(label)}: ${order.map((s) => `${s} ${pct(rates[s], 0)}`).join(', ')}">${segs}</div>
    <span class="measured small">${order.map((s) => pct(rates[s], 0)).join(' / ')}</span></div>`;
}

async function fingerprint() {
  main.innerHTML = skeleton(['5rem', '4rem', '30rem']);
  let f, ledger;
  try { [f, ledger] = await Promise.all([api('/api/fingerprint?mode=blind'), api('/api/warnings')]); }
  catch (e) { return errorView(e, fingerprint); }
  if (f.state !== 'MEASURED') return pending('fingerprint');
  const entry = ledger.find((e) => e.content_sha256 === f.ledger_entry?.content_sha256) || ledger[ledger.length - 1];
  const ov = f.overlap, A = f.cohorts.a, B = f.cohorts.b;
  const sev = { warning: ['bad', 'Warning'], caution: ['amber', 'Caution'] };
  const ws = [...entry.warnings].sort((x, y) => (x.severity === y.severity ? 0 : x.severity === 'warning' ? -1 : 1));
  const fmtObs = (w) => (/^obs_|^sets_/.test(w.id) ? pp(w.observed) : w.id.startsWith('casemix') ? signed(w.observed) : w.id === 'weak_overlap' ? pct(w.observed) : w.observed.toFixed(3));
  const fmtThr = (w) => (/^obs_|^sets_/.test(w.id) ? `±${(w.threshold * 100).toFixed(0)} pts` : w.id === 'weak_overlap' ? `under ${pct(w.threshold, 0)}` : w.id.startsWith('casemix') ? `±${w.threshold.toFixed(2)}` : `${w.threshold.toFixed(2)} or more`);
  const ledgerRow = (w) => `<li>
          <span class="chip chip--${sev[w.severity][0]}">${sev[w.severity][1]}</span>
          <div class="ledger__body"><p class="small">${esc(w.message)}</p>
            <p class="muted small">Observed <span class="measured">${fmtObs(w)}</span>, rule <span class="measured">${fmtThr(w)}</span></p></div></li>`;
  const grp = ov.by_group;
  const name = (s) => (SIGNALS[s] ? SIGNALS[s][0] : s);
  const sigRows = (rows) => rows.map((s) => `<tr>
      <td data-k="Signal">${esc(name(s.signal))} <span class="muted small">${s.kind}</span></td>
      <td data-k="Hospital A" class="num measured">${pct(s.a_rate_by_hour6, 0)}</td>
      <td data-k="Hospital B" class="num measured">${pct(s.b_rate_by_hour6, 0)}</td>
      <td data-k="B minus A" class="num"><span class="cellbar">${divBar(s.diff, 1)}<span class="measured">${pp(s.diff)}</span></span></td></tr>`).join('');
  const sigHead = '<thead><tr><th>Signal</th><th class="num">Hospital A</th><th class="num">Hospital B</th><th class="num">B minus A</th></tr></thead>';
  const fmtMean = (c) => (c.feature === 'Gender_current' || c.feature === 'unit_recorded' ? [pct(c.a_mean, 0), pct(c.b_mean, 0)] : [c.a_mean.toFixed(1), c.b_mean.toFixed(1)]);
  const cc = f.outputs.sets.class_conditional;

  main.innerHTML = `
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Hospital fingerprint</h1>${chip('HIDDEN')}${chip('MEASURED')}</div>
      <p class="lead">${esc('How does Hospital B differ, before anyone sees its outcomes?')}</p>
    </header>
    <div class="hidden-strip" role="note">
      <p><strong>Outcomes hidden.</strong> Everything here comes from patient features and model outputs. No Hospital B outcome was read; a test runs this analysis with the label files physically absent.</p>
      <dl class="dl dl--inline small"><dt>Hospital A reference</dt><dd class="measured">${int(A.n)}</dd><dt>Hospital B</dt><dd class="measured">${int(B.n)}</dd><dt>At</dt><dd class="small">ICU hour 6</dd></dl>
    </div>
    <div class="grid-main">
      <section class="panel" aria-labelledby="ledger-h">
        <div class="panel__head"><h2 id="ledger-h">Warning ledger</h2><span class="label">Entry ${entry.entry_id}, sealed before any reveal</span></div>
        <div class="panel__body">
          <dl class="dl"><dt>Recorded</dt><dd class="measured">${esc(entry.recorded_at.replace('T', ' ').slice(0, 19))} UTC</dd>
            <dt>Content hash</dt><dd class="measured">${esc(entry.content_sha256.slice(0, 16))}</dd>
            <dt>Model</dt><dd class="measured">${esc(entry.model_version.split(' ')[0])}</dd>
            <dt>Labels read</dt><dd class="small">none</dd></dl>
        </div>
        <ol class="ledger">${ws.filter((w) => w.severity === 'warning').map(ledgerRow).join('')}</ol>
        ${[['obs_', 'testing-pattern'], ['casemix_', 'case-mix'], ['group_', 'subgroup']].map(([pre, kind]) => {
          const rows = ws.filter((w) => w.severity !== 'warning' && w.id.startsWith(pre));
          return rows.length ? `<details class="ledger__more"><summary>${rows.length} ${kind} cautions</summary><ol class="ledger">${rows.map(ledgerRow).join('')}</ol></details>` : '';
        }).join('')}
      </section>
      <div class="stack">
        <section class="panel" aria-labelledby="sep-h">
          <div class="panel__head"><h2 id="sep-h">Can features alone tell the hospitals apart?</h2></div>
          <div class="panel__body reading-block">
            <span class="label">Domain classifier, cross-fitted AUROC</span>
            <p class="reading">${ov.domain_auc.toFixed(3)}</p>
            <p class="small">0.5 would mean the hospitals look alike. Reweighting Hospital A to resemble B keeps an effective <span class="measured">${Math.round(ov.ess)}</span> of <span class="measured">${int(ov.n_a)}</span> patients.</p>
            <div class="table-wrap"><table class="stack-table">
              <thead><tr><th>Using only</th><th class="num">AUROC</th><th class="num">Effective A patients</th></tr></thead>
              <tbody>
                <tr><td data-k="Using only">Who the patients are <span class="muted small">age, sex, admission timing, vital values</span></td><td data-k="AUROC" class="num measured">${grp.case_mix.domain_auc.toFixed(3)}</td><td data-k="Effective A patients" class="num measured">${Math.round(grp.case_mix.ess)} (${pct(grp.case_mix.ess_fraction)})</td></tr>
                <tr><td data-k="Using only">What was measured <span class="muted small">which vitals and labs were recorded</span></td><td data-k="AUROC" class="num measured">${grp.observation_pattern.domain_auc.toFixed(3)}</td><td data-k="Effective A patients" class="num measured">${Math.round(grp.observation_pattern.ess)} (${pct(grp.observation_pattern.ess_fraction)})</td></tr>
              </tbody></table></div>
            <p class="small muted">The hospitals differ most in what they record. A weighted correction for testing patterns would rest on a handful of patients.</p>
          </div>
        </section>
        <section class="panel" aria-labelledby="sets-h">
          <div class="panel__head"><h2 id="sets-h">Prediction sets at each hospital</h2><span class="label">Class-conditional</span></div>
          <div class="panel__body">
            ${stack(cc.a, 'Hospital A')}${stack(cc.b, 'Hospital B')}
            <ul class="legend small">${['{No Sepsis}', '{Both}', '{Sepsis}', '{}'].map((s, i) => `<li><span class="swatch seg-${i}"></span>${esc(s)}</li>`).join('')}</ul>
            <p class="small muted">Set sizes shift with no outcome known. Whether coverage still holds needs the separate reveal.</p>
          </div>
        </section>
      </div>
    </div>
    <section class="section" aria-labelledby="sig-h">
      <div class="section__head"><h2 id="sig-h">Testing patterns by ICU hour 6</h2><span class="label">Share of patients with each signal recorded at least once</span></div>
      <div class="table-wrap"><table class="stack-table">${sigHead}<tbody>${sigRows(f.signals.slice(0, 12))}</tbody></table></div>
      <details><summary>The other ${f.signals.length - 12} signals</summary>
        <div class="table-wrap"><table class="stack-table">${sigHead}<tbody>${sigRows(f.signals.slice(12))}</tbody></table></div></details>
      <p class="small muted">${esc(f.notes[0])}.</p>
    </section>
    <section class="section" aria-labelledby="mix-h">
      <div class="section__head"><h2 id="mix-h">Case mix</h2><span class="label">Standardized difference, B minus A; 0.2 and beyond is flagged</span></div>
      <div class="table-wrap"><table class="stack-table">
        <thead><tr><th>Feature</th><th class="num">Hospital A</th><th class="num">Hospital B</th><th class="num">Standardized difference</th></tr></thead>
        <tbody>${[...f.casemix].sort((x, y) => Math.abs(y.smd) - Math.abs(x.smd)).map((c) => { const [ma, mb] = fmtMean(c); return `<tr>
          <td data-k="Feature">${esc(c.name)}</td><td data-k="Hospital A" class="num measured">${ma}</td><td data-k="Hospital B" class="num measured">${mb}</td>
          <td data-k="Difference" class="num"><span class="cellbar">${divBar(c.smd, 1)}<span class="measured">${signed(c.smd)}</span></span></td></tr>`; }).join('')}</tbody>
      </table></div>
    </section>
    <section class="section" aria-labelledby="sub-h">
      <div class="section__head"><h2 id="sub-h">Subgroups</h2><span class="label">Counts under 10 are suppressed</span></div>
      <div class="table-wrap"><table class="stack-table">
        <thead><tr><th>Group</th><th class="num">Share of A</th><th class="num">Share of B</th><th class="num">B patients</th><th class="num">B with both outcomes in set</th></tr></thead>
        <tbody>${f.subgroups.map((g) => `<tr>
          <td data-k="Group">${esc(g.dimension)}: ${esc(g.level)}</td>
          <td data-k="Share of A" class="num measured">${pct(g.a_share, 0)}</td><td data-k="Share of B" class="num measured">${pct(g.b_share, 0)}</td>
          <td data-k="B patients" class="num measured">${g.b_n == null ? 'under 10' : int(g.b_n)}</td>
          <td data-k="B with both in set" class="num measured">${g.b_both_rate == null ? 'suppressed' : pct(g.b_both_rate, 0)}</td></tr>`).join('')}</tbody>
      </table></div>
      <p class="small muted">${esc(f.notes[1])}. Next, a separate and logged reveal measures whether coverage holds at Hospital B.</p>
    </section>`;
}

// ---------------------------------------------------------------- outcome reveal + hospital B evaluation
async function autopsy() {
  main.innerHTML = skeleton(['5rem', '24rem']);
  let ev, fpr, au;
  try { [ev, fpr, au] = await Promise.all([api('/api/evaluation'), api('/api/fingerprint?mode=blind'), api('/api/autopsy')]); }
  catch (e) { return errorView(e, autopsy); }
  return ev.state === 'REVEALED' ? revealed(ev, fpr, au) : gate(ev);
}

function gate(ev) {
  const L = ev.sealed_ledger_entry;
  main.innerHTML = `
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Outcome reveal</h1>${chip('HIDDEN')}</div>
      <p class="lead">Does coverage hold at Hospital B? Answering needs Hospital B outcomes, so this step is deliberate, named and logged.</p>
    </header>
    <div class="grid-main">
      <section class="panel" aria-labelledby="before-h">
        <div class="panel__head"><h2 id="before-h">Before you reveal</h2>${L ? chip('MEASURED', 'Warnings sealed') : chip('PENDING', 'No warnings yet')}</div>
        <div class="panel__body">
          ${L ? `<dl class="dl"><dt>Warning ledger</dt><dd class="small">entry <span class="measured">${L.entry_id}</span>, <span class="measured">${L.warnings}</span> warnings</dd>
            <dt>Sealed at</dt><dd class="measured">${esc(L.recorded_at.replace('T', ' ').slice(0, 19))} UTC</dd>
            <dt>Content hash</dt><dd class="measured">${esc(L.content_sha256.slice(0, 16))}</dd></dl>
            <p class="small"><a class="link" href="#/fingerprint">Read the sealed warnings</a></p>`
          : '<p class="small">Run the blind fingerprint first. A reveal is refused until warnings are recorded.</p>'}
          <h3>What revealing does</h3>
          <ol class="steps small">${ev.what_happens.map((w) => `<li>${esc(w)}</li>`).join('')}</ol>
        </div>
      </section>
      <section class="panel" aria-labelledby="rev-h">
        <div class="panel__head"><h2 id="rev-h">Reveal Hospital B outcomes</h2></div>
        <form class="panel__body form" id="reveal-form" novalidate>
          <div class="field">
            <label for="who">Who is revealing</label>
            <input id="who" name="requested_by" type="text" autocomplete="name" minlength="2" maxlength="80" required aria-describedby="who-help">
            <p class="help small muted" id="who-help">A name or role. It is written to the permanent log.</p>
          </div>
          <label class="check"><input type="checkbox" id="ack" name="ack" required>
            <span class="small">I understand this is logged and cannot be undone.</span></label>
          <p class="form-error small" id="reveal-error" role="alert"></p>
          <p><button type="submit" class="btn btn--primary" id="reveal-btn"${L ? '' : ' disabled'}>Reveal Hospital B outcomes</button></p>
        </form>
      </section>
    </div>`;
  const form = document.getElementById('reveal-form');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const who = form.requested_by.value.trim(), err = document.getElementById('reveal-error'), btn = document.getElementById('reveal-btn');
    err.textContent = '';
    if (who.length < 2) { err.textContent = 'Name who is revealing.'; form.requested_by.setAttribute('aria-invalid', 'true'); return form.requested_by.focus(); }
    form.requested_by.removeAttribute('aria-invalid');
    if (!form.ack.checked) { err.textContent = 'Confirm that you understand the reveal is logged.'; return form.ack.focus(); }
    btn.setAttribute('aria-busy', 'true'); btn.disabled = true; btn.textContent = 'Revealing…';
    try {
      const r = await fetch('/api/evaluation/reveal', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ requested_by: who, confirm: ev.confirm_phrase }) });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || `Reveal failed (${r.status})`);
      cache.clear();
      route();
    } catch (x) {
      err.textContent = x.message === 'Failed to fetch' ? 'The backend is not reachable. Nothing was revealed.' : x.message;
      btn.removeAttribute('aria-busy'); btn.disabled = false; btn.textContent = 'Reveal Hospital B outcomes';
    }
  });
}

function revealed(ev, fpr, au) {
  const cc = ev.methods.class_conditional, B = cc.b, A = cc.a_source_test, log = ev.reveals, last = log[log.length - 1];
  const SA = A.by_true_class.Sepsis, SB = B.by_true_class.Sepsis;
  const lo = 0.5, hi = 1.0, x = (v) => `${(Math.min(Math.max((v - lo) / (hi - lo), 0), 1) * 100).toFixed(2)}%`;
  const kn = (c) => `${int(c.covered)} of ${int(c.n)}`;
  const methodName = { class_conditional: 'Class-conditional', standard: 'Standard' };
  const d = ev.discrimination;
  const obsEss = fpr.overlap?.by_group?.observation_pattern;
  main.innerHTML = `
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Outcome reveal</h1>${chip('REVEALED')}</div>
      <p class="lead">Does coverage hold at Hospital B? Measured with the frozen model and the frozen Hospital A thresholds.</p>
    </header>
    <div class="hidden-strip hidden-strip--eval" role="note">
      <p><strong>Evaluation only.</strong> Revealed by <span class="who">${esc(last.requested_by)}</span> at <span class="measured">${esc(last.revealed_at.replace('T', ' ').slice(0, 19))} UTC</span>, after warning ledger entry <span class="measured">${ev.follows_ledger_entry.entry_id}</span> was sealed. Nothing was refit on Hospital B.</p>
      <dl class="dl dl--inline small"><dt>Labels</dt><dd class="measured">${esc(ev.label_source.file)}</dd></dl>
    </div>
    ${prov([['Model', ev.model_version.split(' ')[0]], ['Sets', 'class-conditional, alpha 0.10, frozen Hospital A thresholds'], ['Source', 'results/evaluation_b_v3.json'], ['Revealed', day(ev.revealed_at)]])}
    <div class="grid-main">
      <section class="panel" aria-labelledby="bcov-h">
        <div class="panel__head"><h2 id="bcov-h">Sepsis patients covered at Hospital B</h2><span class="label">Class-conditional sets, target ${pct(ev.target_coverage, 0)}</span></div>
        <div class="panel__body reading-block">
          <p class="target small">Hospital A source test <span class="measured">${pct(SA.coverage)}</span> (${kn(SA)})</p>
          <p class="reading">${pct(SB.coverage)}</p>
          <div>
            <div class="meter" role="img" aria-label="Hospital B ${pct(SB.coverage)}, interval ${pct(SB.ci95[0])} to ${pct(SB.ci95[1])}; Hospital A ${pct(SA.coverage)}; target ${pct(ev.target_coverage)}">
              <span class="meter__ci" style="left:${x(SB.ci95[0])};width:calc(${x(SB.ci95[1])} - ${x(SB.ci95[0])})"></span>
              <span class="meter__a" style="left:${x(SA.coverage)}"></span>
              <span class="meter__val" style="left:${x(SB.coverage)}"></span>
              <span class="meter__target" style="left:${x(ev.target_coverage)}"></span>
            </div>
            <div class="meter-scale measured"><span>50%</span><span>75%</span><span>100%</span></div>
            <ul class="legend small"><li><span class="swatch sw-b"></span>Hospital B</li><li><span class="swatch sw-a"></span>Hospital A</li><li><span class="swatch sw-t"></span>Target</li></ul>
          </div>
          ${B.overall.coverage >= ev.target_coverage && SB.coverage < ev.target_coverage
            ? `<p class="small">Overall coverage at Hospital B is <span class="measured">${pct(B.overall.coverage)}</span>, above target, only because ${pct(1 - ev.cohort.prevalence, 0)} of patients do not have sepsis. For the patients the sets exist to catch, coverage falls.</p>`
            : ''}
          <dl class="dl">
            <dt>Sepsis patients</dt><dd class="measured">${kn(SB)} covered</dd>
            <dt>95% interval</dt><dd class="measured">${pct(SB.ci95[0])} to ${pct(SB.ci95[1])}</dd>
            <dt>Change from A</dt><dd class="measured">${pp(SB.coverage - SA.coverage)}</dd>
            <dt>Overall coverage</dt><dd class="measured">${pct(B.overall.coverage)} at B, ${pct(A.overall.coverage)} at A</dd>
            <dt>Patients</dt><dd class="measured">${int(ev.cohort.n)}, ${int(ev.cohort.positives)} with sepsis</dd>
          </dl>
          <div class="table-wrap"><table class="stack-table">
            <thead><tr><th>Method</th><th class="num">A coverage</th><th class="num">B coverage</th><th class="num">B sepsis covered</th><th class="num">B no sepsis covered</th><th class="num">B set size</th></tr></thead>
            <tbody>${Object.entries(ev.methods).sort(([k]) => (k === 'class_conditional' ? -1 : 1)).map(([k, m]) => `<tr>
              <td data-k="Method">${methodName[k] || esc(k)}</td>
              <td data-k="A coverage" class="num measured">${pct(m.a_source_test.overall.coverage)}</td>
              <td data-k="B coverage" class="num measured">${pct(m.b.overall.coverage)}</td>
              <td data-k="B sepsis covered" class="num measured">${pct(m.b.by_true_class.Sepsis.coverage)}</td>
              <td data-k="B no sepsis covered" class="num measured">${pct(m.b.by_true_class['No Sepsis'].coverage)}</td>
              <td data-k="B set size" class="num measured">${m.b.avg_set_size.toFixed(2)}</td></tr>`).join('')}</tbody>
          </table></div>
        </div>
      </section>
      <div class="stack">
        <section class="panel" aria-labelledby="disc-h">
          <div class="panel__head"><h2 id="disc-h">Ranking at each hospital</h2></div>
          <div class="panel__body"><div class="table-wrap"><table class="stack-table">
            <thead><tr><th>Metric</th><th class="num">Hospital A</th><th class="num">Hospital B</th></tr></thead>
            <tbody>
              <tr><td data-k="Metric">AUROC</td><td data-k="A" class="num measured">${d.a_source_test.auroc?.toFixed(3) ?? 'not computed'}</td><td data-k="B" class="num measured">${d.b.auroc.toFixed(3)}</td></tr>
              <tr><td data-k="Metric">AUPRC</td><td data-k="A" class="num measured">${d.a_source_test.auprc?.toFixed(3) ?? 'not computed'}</td><td data-k="B" class="num measured">${d.b.auprc.toFixed(3)}</td></tr>
              <tr><td data-k="Metric">Sepsis rate at hour 6</td><td data-k="A" class="num measured">${pct(d.a_source_test.prevalence, 2)}</td><td data-k="B" class="num measured">${pct(d.b.observed_rate, 2)}</td></tr>
              <tr><td data-k="Metric">Mean predicted risk</td><td data-k="A" class="num measured muted">not stored</td><td data-k="B" class="num measured">${pct(d.b.mean_predicted, 2)}</td></tr>
            </tbody></table></div></div>
        </section>
        <section class="panel" aria-labelledby="log-h">
          <div class="panel__head"><h2 id="log-h">Reveal log</h2><span class="label">${log.length} ${log.length === 1 ? 'reveal' : 'reveals'}, append-only</span></div>
          <ol class="ledger">${log.map((r) => `<li><span class="measured">#${r.reveal_id}</span><div class="ledger__body">
            <p class="small"><span class="who">${esc(r.requested_by)}</span> at <span class="measured">${esc(r.revealed_at.replace('T', ' ').slice(0, 19))}</span></p>
            <p class="small muted">After ledger entry ${r.follows_ledger_entry.entry_id}; results hash <span class="measured">${esc(r.results_sha256.slice(0, 12))}</span></p></div></li>`).join('')}</ol>
        </section>
      </div>
    </div>
    <section class="section" aria-labelledby="bsub-h">
      <div class="section__head"><h2 id="bsub-h">Coverage by subgroup at Hospital B</h2><span class="label">Class-conditional; cells under 10 patients are suppressed</span></div>
      <div class="table-wrap"><table class="stack-table">
        <thead><tr><th>Group</th><th class="num">Patients</th><th class="num">Coverage</th><th class="num">95% interval</th><th class="num">Sepsis patients</th><th class="num">Sepsis covered</th></tr></thead>
        <tbody>${ev.subgroups.map((g) => g.suppressed ? `<tr><td data-k="Group">${esc(g.dimension)}: ${esc(g.level)}</td><td colspan="5" class="muted small">suppressed, under 10 patients</td></tr>` : `<tr>
          <td data-k="Group">${esc(g.dimension)}: ${esc(g.level)}</td>
          <td data-k="Patients" class="num measured">${int(g.n)}</td>
          <td data-k="Coverage" class="num measured">${pct(g.coverage)}</td>
          <td data-k="95% interval" class="num measured muted">${pct(g.ci95[0])} to ${pct(g.ci95[1])}</td>
          <td data-k="Sepsis patients" class="num measured">${g.sepsis_n == null ? 'under 10' : int(g.sepsis_n)}</td>
          <td data-k="Sepsis covered" class="num measured">${g.sepsis_coverage == null ? 'suppressed' : `${pct(g.sepsis_coverage, 0)} (${pct(g.sepsis_ci95[0], 0)} to ${pct(g.sepsis_ci95[1], 0)})`}</td></tr>`).join('')}</tbody>
      </table></div>
    </section>
    ${autopsySection(au, fpr)}`;
}

function autopsySection(au, fpr) {
  const obsEss = fpr.overlap?.by_group?.observation_pattern;
  if (!au || au.state !== 'MEASURED') {
    return `<section class="section" aria-labelledby="autopsy-h">
      <div class="section__head"><h2 id="autopsy-h">Coverage autopsy</h2>${chip('PENDING')}</div>
      <div class="notice"><p>Not computed yet. Run <span class="measured">autopsy_v3.py</span>.</p>
      ${obsEss ? `<p class="small muted">Before the reveal, reweighting on lab-observation patterns kept an effective <span class="measured">${Math.round(obsEss.ess)}</span> Hospital A patients, so that component may be reported as not estimable.</p>` : ''}</div></section>`;
  }
  const label = { sepsis: 'Sepsis patients', overall: 'All patients' };
  const gateName = { case_mix: 'Case mix', pattern: 'Lab-observation pattern', both: 'Both together' };
  const metricPanel = (key) => {
    const m = au.metrics[key], ci = m.ci95;
    const span = (k) => `${pp(ci[k][0])} to ${pp(ci[k][1])}`;
    const row = (name, k, value, note) => (m.estimable[k]
      ? `<tr><td data-k="Component">${name}${note ? ` <span class="muted small">${note}</span>` : ''}</td><td data-k="Estimate" class="num measured">${pp(value)}</td><td data-k="95% interval" class="num measured muted">${span(k)}</td><td data-k="Verdict">${chip('MEASURED', 'Estimable')}</td></tr>`
      : `<tr><td data-k="Component">${name}${note ? ` <span class="muted small">${note}</span>` : ''}</td><td data-k="Estimate" class="num muted small" colspan="2">no number shown</td><td data-k="Verdict">${chip('', 'Not estimable')}</td></tr>`);
    const alone = m.estimable.case_mix_alone;
    const summary = key === 'sepsis' && alone
      ? `Reweighting Hospital A's ${m.a_n} sepsis patients to Hospital B's case mix moves their coverage by <span class="measured">${pp(m.case_mix_alone)}</span> (${span('case_mix_alone')}). Case mix does not explain the drop. Whether lab-testing patterns do cannot be measured: ${pct(m.reweighted.pattern.b_outside_support, 0)} of Hospital B's patients have recording patterns no Hospital A patient shares.`
      : `The reweightings needed to attribute this change fail the overlap gates, so no part of it is attributed.`;
    return `<section class="panel" aria-labelledby="au-${key}">
      <div class="panel__head"><h3 id="au-${key}">${label[key]}</h3><span class="label">Hospital A ${pct(m.cov_a)} to Hospital B ${pct(m.cov_b)}</span></div>
      <div class="panel__body">
        <div class="table-wrap"><table class="stack-table">
          <thead><tr><th>Component</th><th class="num">Estimate</th><th class="num">95% interval</th><th>Verdict</th></tr></thead>
          <tbody>
            <tr><td data-k="Component">Measured change</td><td data-k="Estimate" class="num measured">${pp(m.change)}</td><td data-k="95% interval" class="num measured muted">${span('change')}</td><td data-k="Verdict">${chip('MEASURED')}</td></tr>
            ${row('Case mix alone', 'case_mix_alone', m.case_mix_alone, 'one order')}
            ${row('Case mix', 'case_mix', m.average.case_mix, 'both orders')}
            ${row('Lab-observation pattern', 'pattern', m.average.pattern)}
            ${row('Residual', 'residual', m.average.residual)}
          </tbody></table></div>
        <p class="small">${summary}</p>
      </div></section>`;
  };
  const gates = ['case_mix', 'pattern', 'both'].map((k) => {
    const s = au.metrics.sepsis.reweighted[k], o = au.metrics.overall.reweighted[k];
    const passS = !au.metrics.sepsis.gate_failures[k], passO = !au.metrics.overall.gate_failures[k];
    return `<tr><td data-k="Weights">${gateName[k]}</td>
      <td data-k="All patients" class="num measured">${o.ess.toFixed(0)} of ${int(o.n)} ${passO ? chip('MEASURED', 'Pass') : chip('', 'Fail')}</td>
      <td data-k="Sepsis patients" class="num measured">${s.ess.toFixed(1)} of ${int(s.n)} ${passS ? chip('MEASURED', 'Pass') : chip('', 'Fail')}</td>
      <td data-k="B outside A's range" class="num measured">${pct(o.b_outside_support, 0)}</td></tr>`;
  }).join('');
  const anyFull = Object.values(au.metrics).some((m) => m.estimable.residual);
  return `<section class="section" aria-labelledby="autopsy-h">
    <div class="section__head"><h2 id="autopsy-h">Coverage autopsy</h2>${anyFull ? chip('MEASURED') : chip('NEXT', 'Mostly not estimable')}</div>
    <p class="lead">Can the change be traced to who the patients are, to what was measured, or to neither? Only parts that pass the overlap gates get a number.</p>
    ${prov([['Model', au.model_version.split(' ')[0]], ['Cohorts', 'Hospital A source test against Hospital B, ICU hour 6'], ['Source', 'results/autopsy_v3.json'], ['Run', day(au.created_at)]])}
    <div class="grid-2">${metricPanel('sepsis')}${metricPanel('overall')}</div>
      <section class="panel" aria-labelledby="gates-h">
        <div class="panel__head"><h3 id="gates-h">Overlap gates</h3><span class="label">Effective Hospital A patients after reweighting</span></div>
        <div class="panel__body">
          <div class="table-wrap"><table class="stack-table">
            <thead><tr><th>Weights</th><th class="num">All patients</th><th class="num">Sepsis patients</th><th class="num">B outside A's range</th></tr></thead>
            <tbody>${gates}</tbody></table></div>
          <p class="small muted">Fixed before the autopsy ran: at least ${pct(au.gates.min_ess_fraction, 0)} of the patients being weighted and at least ${au.gates.min_ess} effective patients (${au.gates.min_ess_sepsis} for sepsis patients), with at most ${pct(au.gates.max_b_outside_support, 0)} of Hospital B outside Hospital A's range.</p>
          <details><summary>Method, assumptions and what changed after the first run</summary>
            <div class="stack small"><p class="muted">Hospital A's held-out patients are reweighted to look like Hospital B, on case mix, on lab-observation pattern, and on both, in both orders. Intervals come from ${au.n_boot} patient bootstrap draws.</p>
            <ul class="warn-list">${[...au.warnings, ...(au.post_hoc || [])].map((w) => `<li>${esc(w)}</li>`).join('')}</ul></div></details>
        </div>
      </section>
  </section>`;
}

// ---------------------------------------------------------------- digital twin (synthetic only)
const KNOBS = {
  severity_shift: { short: 'sev', label: 'Severity at Hospital T', fmt: (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)} SD`, note: 'How much sicker Hospital T patients are than Hospital S', step: 0.05 },
  testing_rate: { short: 'rate', label: 'Lactate testing at Hospital T', fmt: (v) => pct(v, 0), note: 'Share of patients tested by hour 6; Hospital S tests 50%', step: 0.05 },
  testing_follows_severity: { short: 'fol', label: 'Testing aimed at the sickest', fmt: (v) => v.toFixed(2), note: '0 tests at random; higher tests the sickest first', step: 0.1 },
  hidden_shift: { short: 'hid', label: 'Hidden risk factor at Hospital T', fmt: (v) => `+${v.toFixed(2)} SD`, note: 'Raises true risk but is never recorded, so no feature can show it', step: 0.05 },
};
let twinState = null, twinTimer = null;

async function twin(params) {
  main.innerHTML = skeleton(['5rem', '26rem']);
  let setup;
  try { setup = await api('/api/twin'); } catch (e) { return errorView(e, () => twin(params)); }
  const knobs = {};
  for (const [k, m] of Object.entries(KNOBS)) {
    const v = Number(params.get(m.short)), [lo, hi] = setup.bounds[k];
    knobs[k] = params.has(m.short) && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : setup.defaults[k];
  }
  const seed = Math.min(1000, Math.max(1, Number(params.get('seed')) || 1));
  twinState = { setup, knobs, seed };
  main.innerHTML = `
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Digital twin</h1>${chip('SYNTHETIC')}</div>
      <p class="lead">Two made-up hospitals where the cause of a coverage change is known, so the autopsy can be graded against the right answer.</p>
    </header>
    <div class="hidden-strip hidden-strip--syn" role="note"><p><strong>Synthetic world.</strong> No real patient record is read, used or changed. Every number on this screen is simulated.</p>
      ${prov([['Model', 'a synthetic risk model, not V3'], ['Sets', 'class-conditional, alpha 0.10'], ['Code', 'twin_v3.py']])}</div>
    <div class="grid-main">
      <section class="panel" aria-labelledby="twin-res-h" id="twin-results" aria-live="polite"><div class="panel__body">${skeleton(['14rem'])}</div></section>
      <section class="panel twin-controls" aria-labelledby="ctl-h">
        <div class="panel__head"><h2 id="ctl-h">Hospital T</h2>${chip('SYNTHETIC')}</div>
        <div class="panel__body form">
          <div class="chips" role="group" aria-label="Presets">${setup.presets.map((p) => `<button type="button" class="btn btn--chip" data-preset="${esc(p.id)}">${esc(p.label)}</button>`).join('')}</div>
          ${Object.entries(KNOBS).map(([k, m]) => { const [lo, hi] = setup.bounds[k]; return `
          <div class="field">
            <div class="section__head"><label for="k-${k}">${m.label}</label><output class="measured" id="o-${k}" for="k-${k}">${m.fmt(knobs[k])}</output></div>
            <input type="range" class="slider" id="k-${k}" data-k="${k}" min="${lo}" max="${hi}" step="${m.step}" value="${knobs[k]}" aria-describedby="n-${k}">
            <p class="help small muted" id="n-${k}">${m.note}</p>
          </div>`; }).join('')}
          <div class="section__head"><p class="small muted">Sample <span class="measured" id="seed-v">${seed}</span>, 6,000 patients per hospital</p>
            <button type="button" class="btn" id="reseed">Draw a new sample</button></div>
        </div>
      </section>
    </div>`;
  document.querySelectorAll('.slider').forEach((el) => el.addEventListener('input', () => {
    twinState.knobs[el.dataset.k] = Number(el.value);
    document.getElementById(`o-${el.dataset.k}`).textContent = KNOBS[el.dataset.k].fmt(Number(el.value));
    scheduleTwin();
  }));
  document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => {
    Object.assign(twinState.knobs, setup.presets.find((p) => p.id === b.dataset.preset).knobs);
    for (const k of Object.keys(KNOBS)) { document.getElementById(`k-${k}`).value = twinState.knobs[k]; document.getElementById(`o-${k}`).textContent = KNOBS[k].fmt(twinState.knobs[k]); }
    runTwin();
  }));
  document.getElementById('reseed').addEventListener('click', () => { twinState.seed = (twinState.seed % 1000) + 1; document.getElementById('seed-v').textContent = twinState.seed; runTwin(); });
  runTwin();
}

function scheduleTwin() { clearTimeout(twinTimer); twinTimer = setTimeout(runTwin, 250); }

async function runTwin() {
  const s = twinState, box = document.getElementById('twin-results');
  if (!box) return;
  const q = Object.entries(KNOBS).map(([k, m]) => `${m.short}=${s.knobs[k]}`).join('&');
  history.replaceState(null, '', `#/twin?${q}&seed=${s.seed}`);
  box.setAttribute('aria-busy', 'true');
  const ask = JSON.stringify({ knobs: s.knobs, seed: s.seed });
  s.pending = ask;
  try {
    const r = await fetch('/api/twin/scenario', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: ask });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || `Scenario failed (${r.status})`);
    if (s.pending === ask) box.innerHTML = twinResult(body);
  } catch (e) {
    box.innerHTML = `<div class="panel__body"><p class="form-error small" role="alert">${esc(e.message === 'Failed to fetch' ? 'The backend is not reachable.' : e.message)}</p></div>`;
  }
  box.removeAttribute('aria-busy');
}

function twinResult(r) {
  const o = r.oracle, e = r.estimate, max = Math.max(0.05, ...['case_mix', 'pattern', 'residual'].map((k) => Math.abs(o.average[k])), Math.abs(o.change));
  const bars = (truth, est) => `<span class="pair">${divBar(truth, max, 'truth')}${est == null ? '' : divBar(est, max)}</span>`;
  const row = (name, k, truth, est) => {
    const ok = k === 'change' || e.estimable[k];
    return `<tr><td data-k="Component">${name}</td>
      <td data-k="Truth" class="num measured">${pp(truth)}</td>
      <td data-k="Estimate" class="num measured">${ok ? pp(est) : '<span class="small muted">not estimable</span>'}</td>
      <td data-k="Error" class="num measured">${k === 'change' ? '' : ok ? pp(est - truth) : ''}</td>
      <td data-k="Truth and estimate" class="num">${bars(truth, ok ? est : null)}</td></tr>`;
  };
  const fails = Object.values(e.gate_failures || {}).flat();
  return `
    <div class="panel__head"><h2 id="twin-res-h">Known truth beside the estimate</h2>${chip('SYNTHETIC')}</div>
    <div class="panel__body">
      <div class="reading-block">
        <span class="label">Sepsis patients covered, Hospital S to Hospital T</span>
        <p class="reading reading--s">${pct(o.cov_s)} to ${pct(o.cov_t)}</p>
        <p class="small muted">True change <span class="measured">${pp(o.change)}</span>, from ${int(o.n)} simulated patients per world. The sample the estimator sees has ${int(r.sample.sepsis_s)} and ${int(r.sample.sepsis_t)} sepsis patients.</p>
      </div>
      <div class="table-wrap"><table class="stack-table">
        <thead><tr><th>Component</th><th class="num">Truth</th><th class="num">Estimate</th><th class="num">Error</th><th class="num">Truth and estimate</th></tr></thead>
        <tbody>
          ${row('Change in coverage', 'change', o.change, e.change)}
          ${row('Case mix alone <span class="muted small">one order</span>', 'case_mix_alone', o.case_mix_alone, e.case_mix_alone)}
          ${row('Case mix <span class="muted small">both orders</span>', 'case_mix', o.average.case_mix, e.average.case_mix)}
          ${row('Testing pattern', 'pattern', o.average.pattern, e.average.pattern)}
          ${row('Residual <span class="muted small">hidden cause</span>', 'residual', o.average.residual, e.average.residual)}
        </tbody></table></div>
      <ul class="legend small"><li><span class="swatch sw-a"></span>Truth</li><li><span class="swatch sw-b"></span>Estimate</li></ul>
      <p class="small">${fails.length ? `The overlap gates refuse here: ${esc(fails[0])}. The truth exists, but the estimator is not allowed to claim it.`
        : `Errors within about <span class="measured">±${(r.noise_2se * 100).toFixed(0)} pts</span> are sampling noise at this sample size.`}</p>
    </div>`;
}

// ---------------------------------------------------------------- repair + safety passport
async function passportScreen() {
  main.innerHTML = skeleton(['5rem', '20rem', '16rem']);
  let rp, pj;
  try { [rp, pj] = await Promise.all([api('/api/repairs'), api('/api/passport')]); }
  catch (e) { return errorView(e, passportScreen); }
  const order = ['class_conditional', 'local_recalibration', 'mondrian_labs', 'weighted', 'standard'];
  const verdict = (k, m) => {
    if (!m.run) return chip('', 'Not run');
    if (k === 'class_conditional') return chip('FROZEN', 'Current');
    if (m.fallback) return chip('NEXT', 'Passes rule, see note');
    return m.vs_current.improves ? chip('MEASURED', 'Improves, held out') : chip('', 'No improvement');
  };
  const repairRows = rp.state === 'MEASURED' ? order.map((k) => {
    const m = rp.methods[k];
    if (!m.run) return `<tr><td data-k="Method">${esc(m.label)}</td><td colspan="5" class="small muted">Overlap gate failed: effective sample ${m.gate.ess.toFixed(0)} of ${int(m.gate.n)} Hospital A patients, ${pct(m.gate.b_outside_support, 0)} of Hospital B outside Hospital A's range</td><td data-k="Verdict">${verdict(k, m)}</td></tr>`;
    const e = m.eval, s = e.by_true_class.Sepsis, v = m.vs_current;
    return `<tr${k === 'class_conditional' ? ' data-lead' : ''}>
      <td data-k="Method">${esc(m.label)}</td>
      <td data-k="Sepsis covered" class="num measured">${pct(s.coverage)}<br><span class="muted small">${pct(s.ci95[0], 0)} to ${pct(s.ci95[1], 0)}</span></td>
      <td data-k="All covered" class="num measured">${pct(e.overall.coverage)}</td>
      <td data-k="Set size" class="num measured">${e.avg_set_size.toFixed(2)}</td>
      <td data-k="Both outcomes" class="num measured">${pct(e.state_rates['{Both}'], 0)}</td>
      <td data-k="Gain vs current" class="num measured">${v ? `${pp(v.gain)}<br><span class="muted small">${pp(v.ci95[0])} to ${pp(v.ci95[1])}</span>` : ''}</td>
      <td data-k="Verdict">${verdict(k, m)}</td></tr>`;
  }).join('') : '';
  const fb = rp.methods?.mondrian_labs?.fallback;
  main.innerHTML = `
    <header class="page-head page-head--tight">
      <div class="chips"><h1>Repair and safety passport</h1>${rp.state === 'MEASURED' ? chip('REVEALED') : chip('PENDING')}</div>
      <p class="lead">Can coverage be restored at Hospital B, and what is the record of everything tested?</p>
    </header>
    ${rp.state === 'MEASURED' ? `
    <section aria-labelledby="rep-h" class="stack">
      <div class="section__head"><h2 id="rep-h">Repairs, graded on held-out Hospital B patients</h2>
        <span class="label">${int(rp.split.evaluation_n)} evaluation patients, ${int(rp.split.evaluation_sepsis)} with sepsis; never used to fit anything</span></div>
      ${prov([['Model', rp.model_version.split(' ')[0]], ['Metric', 'coverage at alpha 0.10, ICU hour 6'], ['Source', 'results/repairs_v3.json'], ['Run', day(rp.created_at)]])}
      <div class="table-wrap"><table class="stack-table">
        <thead><tr><th>Method</th><th class="num">Sepsis covered</th><th class="num">All covered</th><th class="num">Set size</th><th class="num">Both outcomes</th><th class="num">Gain vs current</th><th>Verdict</th></tr></thead>
        <tbody>${repairRows}</tbody></table></div>
      <div class="grid-2">
        <div class="notice"><h3>What the repairs cost</h3><p class="small">Coverage comes back mainly by saying both outcomes are possible for most patients. Local recalibration also needs labelled Hospital B patients first; this test used ${int(rp.split.adaptation_n)}, ${int(rp.split.adaptation_sepsis)} of them with sepsis.</p></div>
        ${fb ? `<div class="notice"><h3>Why the lab-group repair is not trusted</h3><p class="small">${pct(fb.eval_sepsis_share_in_fallback, 0)} of its sepsis patients sit in groups where Hospital A had too few sepsis patients to set a threshold, so sepsis is always included there. In the one calibrated group it covers ${pct(fb.calibrated_groups_coverage.mondrian, 0)} of sepsis patients against ${pct(fb.calibrated_groups_coverage.class_conditional, 0)} for the current method.</p></div>` : ''}
      </div>
    </section>` : `<div class="notice"><p>${esc(rp.note || 'Repairs are not computed yet.')}</p></div>`}
    <section class="section" aria-labelledby="pp-h">
      <div class="section__head"><h2 id="pp-h">AI safety passport</h2>
        <span class="label">Version ${esc(pj.passport_version)}, built ${esc(pj.generated_at.replace('T', ' ').slice(0, 16))} UTC</span></div>
      <div class="grid-main">
        <section class="panel" aria-labelledby="found-h">
          <div class="panel__head"><h3 id="found-h">What we found</h3>${pj.not_run.length ? chip('PENDING', `${pj.not_run.length} not run`) : chip('MEASURED', 'All stages')}</div>
          <div class="panel__body"><ol class="steps">${pj.conclusions.map((c) => `<li>${esc(c)}</li>`).join('')}</ol>
          <p class="small strong">${esc(pj.research_only)}</p></div>
        </section>
        <div class="stack">
          <section class="panel" aria-labelledby="exp-h">
            <div class="panel__head"><h3 id="exp-h">Export</h3></div>
            <div class="panel__body">
              <p class="chips"><a class="btn btn--primary" href="/api/passport?format=pdf" download>Download PDF</a>
                <a class="btn" href="/api/passport?format=json" download="trustport_safety_passport.json">Download JSON</a></p>
              <p class="small muted">Every number traces to a result file listed with its hash. The frozen model and the twin presets are re-checked when the passport is built.</p>
            </div>
          </section>
          <section class="panel" aria-labelledby="risk-h">
            <div class="panel__head"><h3 id="risk-h">Unresolved risks</h3></div>
            <div class="panel__body"><ul class="warn-list">${pj.unresolved_risks.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>
          </section>
        </div>
      </div>
      <details><summary>Limitations and provenance</summary>
        <div class="stack"><ul class="warn-list">${pj.limitations.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        <dl class="dl small">${Object.entries(pj.provenance.files).map(([f, h]) => `<dt>${esc(f)}</dt><dd class="measured">${esc(h.slice(0, 24))}</dd>`).join('')}</dl></div></details>
    </section>`;
}

// ---------------------------------------------------------------- pending stages
const PENDING_VIEWS = {
};

async function pending(name) {
  const [stageNo, what] = PENDING_VIEWS[name] || [3, 'Run fingerprint_v3.py to compute the blind comparison of Hospital A and B.'];
  let stage;
  try { stage = (await api('/api/pipeline')).find((s) => s.stage === stageNo); } catch (e) { return errorView(e, () => pending(name)); }
  main.innerHTML = `
    <header class="page-head">
      <div class="chips"><h1>${esc(stage.title)}</h1>${chip(stage.state)}</div>
      <p class="lead">${esc(stage.question)}</p>
    </header>
    <div class="notice">
      <h2>Nothing to show yet</h2>
      <p>${esc(what)}</p>
      <p class="small muted">This screen stays empty until stage ${stageNo} has real results. It never shows placeholder numbers.</p>
      <p><a class="link" href="#/">Back to the investigation</a></p>
    </div>`;
}

// ---------------------------------------------------------------- router
function route() {
  cache.clear();  // each screen loads fresh state, so a reveal or rerun elsewhere shows up without a reload
  const [path, query = ''] = location.hash.replace(/^#/, '').split('?');
  const parts = path.split('/').filter(Boolean);
  const params = new URLSearchParams(query);
  const screen = parts[0] || 'mission';
  document.querySelectorAll('[data-nav]').forEach((a) => {
    if (a.dataset.nav === screen) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  if (screen === 'patient') return patient(parts[1] ? decodeURIComponent(parts[1]) : null, params);
  if (screen === 'fingerprint') return fingerprint();
  if (screen === 'autopsy') return autopsy();
  if (screen === 'twin') return twin(params);
  if (screen === 'passport') return passportScreen();
  if (screen in PENDING_VIEWS) return pending(screen);
  return mission();
}

window.addEventListener('hashchange', route);
route();
