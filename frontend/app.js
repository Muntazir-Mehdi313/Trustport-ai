// TRUSTPORT AI web app. Every figure comes from the research API; nothing is hardcoded or invented.
'use strict';

const API_BASE = String(window.TRUSTPORT_API_BASE || '').replace(/\/$/, '');
const apiUrl = (p) => API_BASE + p;
const main = document.getElementById('main');
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v, d = 1) => (v == null ? 'not computed' : `${(v * 100).toFixed(d)}%`);
const int = (n) => (n == null ? 'not computed' : n.toLocaleString('en-US'));
const pp = (v) => { const r = Math.round(v * 100); return `${r > 0 ? '+' : r < 0 ? '−' : ''}${Math.abs(r)} pts`; };
const signed = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return `${Number(s) === 0 ? '' : v > 0 ? '+' : '−'}${s}`; };
const fmtDate = (iso, time = false) => {
  if (!iso) return 'not recorded';
  const d = new Date(iso);
  const s = d.toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC', ...(time ? { hour: '2-digit', minute: '2-digit' } : {}) });
  return time ? `${s} UTC` : s;
};
const cache = new Map();

async function api(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch(apiUrl(path)).then(async (r) => {
      if (!r.ok) { const e = new Error(`${r.status} on ${path}`); e.status = r.status; throw e; }
      return r.json();
    }).catch((e) => { cache.delete(path); throw e; }));
  }
  return cache.get(path);
}
async function postJSON(path, body) {
  const r = await fetch(apiUrl(path), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(out.detail || `Request failed (${r.status})`);
  return out;
}

// ---------------------------------------------------------------- icons (24px line icons)
const ICONS = {
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  chev: '<path d="M9 6l6 6-6 6"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/>',
  fingerprint: '<path d="M3.5 8A10 10 0 0 1 12 3c1.4 0 2.7.3 3.9.8"/><path d="M5 12a7 7 0 0 1 12.5-4.3"/><path d="M19 11.5V13c0 1.2-.1 2.4-.4 3.5"/><path d="M8.5 9.5A4 4 0 0 1 16 11v2c0 2.5-.5 4.6-1.4 6.5"/><path d="M12 11v3a8 8 0 0 1-1.6 5"/><path d="M8 13.5c0 2-.4 3.8-1.2 5.3"/>',
  microscope: '<path d="M6 18h8"/><path d="M3 22h18"/><path d="M14 22a7 7 0 1 0 0-14h-1"/><path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/><path d="M12 6V3a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/>',
  flask: '<path d="M9 3h6"/><path d="M10 3v6.5L4.6 18.4A1.7 1.7 0 0 0 6 21h12a1.7 1.7 0 0 0 1.4-2.6L14 9.5V3"/><path d="M7.5 15h9"/>',
  shield: '<path d="M12 3l7 3v6c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9V6z"/><path d="M9 12l2 2 4-4"/>',
  grid: '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
  lock: '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  hospital: '<path d="M4 21V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v16"/><path d="M2 21h20"/><path d="M12 7v6M9 10h6"/><path d="M10 21v-4h4v4"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  check: '<path d="M5 12l5 5 9-10"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  alert: '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/>',
  file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>',
  download: '<path d="M12 3v12M7 10l5 5 5-5"/><path d="M4 21h16"/>',
  bars: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
};
const icon = (name, cls = 'ico') => `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;

// ---------------------------------------------------------------- shared pieces
const TAGS = {
  frozen: ['primary', 'Frozen model', 'lock'], real: ['primary', 'Real data'], hidden: ['hidden', 'Outcomes hidden', 'lock'],
  revealed: ['b', 'Post-reveal evaluation', 'eye'], synth: ['synth', 'Synthetic simulation', 'flask'],
  measured: ['good', 'Measured'], pending: ['', 'Not computed yet'], a: ['a', 'Hospital A'], b: ['b', 'Hospital B'],
};
const tag = (key, text) => {
  const [tone, label, ic] = TAGS[key] || [key, text];
  return `<span class="tag${tone ? ` tag--${tone}` : ''}">${ic ? icon(ic) : ''}${esc(text || label)}</span>`;
};
const evidence = (title, body, open = false) => `
  <details class="evidence"${open ? ' open' : ''}><summary>${icon('chev', 'ico chev')}${esc(title)}</summary><div class="evidence__body">${body}</div></details>`;
const kv = (pairs, code = false) => `<dl class="kv${code ? ' kv--code' : ''}">${pairs.filter(([, v]) => v != null && v !== '').map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('')}</dl>`;
const downloads = new Map();
const downloadBtn = (name, data, label = 'Download research JSON') => {
  const id = `dl${downloads.size + 1}`; downloads.set(id, { name, data });
  return `<button type="button" class="btn btn--sm" data-download="${id}">${icon('download')}${label}</button>`;
};
// Level 2: full technical evidence (paths, hashes, versions, raw data), collapsed by default, with a JSON download.
const techEvidence = (body, name, data) => `
  <details class="evidence evidence--tech"><summary>${icon('chev', 'ico chev')}View full technical evidence</summary>
    <div class="evidence__body">${body}${data ? `<div class="actions" style="margin-top:4px">${downloadBtn(name, data)}</div>` : ''}</div></details>`;
// Long tables show the first `keep` rows (order unchanged) with a "Show all" toggle and a full JSON download.
function longTable(head, rows, { name, data, keep = 5, label = 'rows' } = {}) {
  const fold = rows.length > keep + 1;
  const body = rows.map((r, i) => (fold && i >= keep ? r.replace('<tr', '<tr data-extra') : r)).join('');
  return `<div class="table-wrap"><table class="table table--stack${fold ? ' is-collapsed' : ''}">${head}<tbody>${body}</tbody></table></div>
    <div class="table-more"><span data-count>${fold ? `Showing ${keep} of ${rows.length} ${label}` : `All ${rows.length} ${label}`}</span>
      <span class="actions" style="margin:0">${fold ? `<button type="button" class="btn btn--sm" data-toggle-rows data-keep="${keep}" data-total="${rows.length}" data-label="${label}" aria-expanded="false">Show all ${rows.length}</button>` : ''}${data ? downloadBtn(name, data, 'Download full results (JSON)') : ''}</span></div>`;
}
const openAndScroll = (d) => { if (!d) return; d.open = true; d.scrollIntoView({ block: 'center', behavior: 'smooth' }); d.querySelector('summary')?.focus({ preventScroll: true }); };
document.addEventListener('click', (e) => {
  const dl = e.target.closest('[data-download]');
  if (dl) {
    const x = downloads.get(dl.dataset.download); if (!x) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(x.data, null, 2)], { type: 'application/json' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: `trustport_${x.name}.json` });
    document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 2000);
    return;
  }
  const tg = e.target.closest('[data-toggle-rows]');
  if (tg) {
    const more = tg.closest('.table-more'), table = more.previousElementSibling.querySelector('table');
    const open = !table.classList.toggle('is-collapsed'), { keep, total, label } = tg.dataset;
    tg.setAttribute('aria-expanded', String(open)); tg.textContent = open ? 'Show fewer' : `Show all ${total}`;
    more.querySelector('[data-count]').textContent = open ? `Showing all ${total} ${label}` : `Showing ${keep} of ${total} ${label}`;
    return;
  }
  const st = e.target.closest('[data-open-stage]');
  if (st) return openAndScroll(document.getElementById(`stage-${st.dataset.openStage}`));
  const te = e.target.closest('[data-open-tech]');
  if (te) return openAndScroll(document.querySelector(`#${te.dataset.openTech} details`));
  const home = e.target.closest('.wordmark');
  if (home && ['', '#', '#/'].includes(location.hash)) { e.preventDefault(); window.scrollTo({ top: 0, behavior: 'smooth' }); }
});
const bullets = (items) => `<ul class="bullets">${items.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`;
const pageHead = ({ title, tags = '', lead, why }) => `
  <header class="page-head">
    <div class="page-head__top"><h1>${esc(title)}</h1>${tags}</div>
    ${lead ? `<p class="lead">${lead}</p>` : ''}
    ${why ? `<p class="why"><strong>Why it matters:</strong> ${why}</p>` : ''}
  </header>`;
const nextUp = (href, title, text) => `
  <aside class="next" aria-label="What to explore next"><div><p>Explore next</p><h2>${esc(title)}</h2><p>${esc(text)}</p></div>
    <a class="btn btn--light" href="${href}">Open ${esc(title.toLowerCase())}${icon('arrow')}</a></aside>`;
const skeleton = (blocks) => `<div class="container page"><div class="stack" aria-busy="true" aria-label="Loading">${blocks.map((h) => `<div class="skel" style="--h:${h}"></div>`).join('')}</div></div>`;
const page = (html) => { main.innerHTML = `<div class="container page">${html}</div>`; mountCharts(); };

function errorView(err, retry) {
  const down = !err.status;
  page(`
    <div class="note note--bad" role="alert">${icon('alert')}<div>
      <h1 class="h3">${down ? 'The research server is not reachable' : 'This result could not be loaded'}</h1>
      <p>${down ? 'The page needs the TRUSTPORT research API. Check that it is running, then try again.' : 'The server answered, but not with this result.'}</p>
      <p style="margin-top:12px"><button type="button" class="btn" id="retry">Try again</button></p>
    </div></div>
    <div style="margin-top:16px">${evidence('Technical details', kv([['Error', esc(err.message)], ['API', esc(API_BASE || 'same origin')], ['Local start', '<code>./run_api.sh</code> from the project folder']]))}</div>`);
  document.getElementById('retry').addEventListener('click', () => { cache.clear(); retry(); });
}

// PhysioNet 2019 signal names and units.
const SIGNALS = {
  HR: ['Heart rate', 'bpm'], O2Sat: ['Oxygen saturation (SpO₂)', '%'], Temp: ['Temperature', '°C'], SBP: ['Systolic blood pressure', 'mmHg'],
  MAP: ['Mean arterial pressure', 'mmHg'], DBP: ['Diastolic blood pressure', 'mmHg'], Resp: ['Respiratory rate', '/min'],
  EtCO2: ['End-tidal CO₂', 'mmHg'], BaseExcess: ['Base excess', 'mmol/L'], HCO3: ['Bicarbonate', 'mmol/L'],
  FiO2: ['Inspired oxygen (FiO₂)', ''], pH: ['Blood pH', ''], PaCO2: ['Arterial CO₂ (PaCO₂)', 'mmHg'], SaO2: ['Arterial O₂ saturation', '%'], AST: ['AST (liver enzyme)', 'IU/L'],
  BUN: ['Blood urea nitrogen', 'mg/dL'], Alkalinephos: ['Alkaline phosphatase', 'IU/L'], Calcium: ['Calcium', 'mg/dL'],
  Chloride: ['Chloride', 'mmol/L'], Creatinine: ['Creatinine', 'mg/dL'], Bilirubin_direct: ['Direct bilirubin', 'mg/dL'],
  Glucose: ['Glucose', 'mg/dL'], Lactate: ['Lactate', 'mg/dL'], Magnesium: ['Magnesium', 'mmol/dL'],
  Phosphate: ['Phosphate', 'mg/dL'], Potassium: ['Potassium', 'mmol/L'], Bilirubin_total: ['Total bilirubin', 'mg/dL'],
  TroponinI: ['Troponin I', 'ng/mL'], Hct: ['Hematocrit', '%'], Hgb: ['Hemoglobin', 'g/dL'], PTT: ['Clotting time (PTT)', 's'],
  WBC: ['White blood cells', '×10³/µL'], Fibrinogen: ['Fibrinogen', 'mg/dL'], Platelets: ['Platelets', '×10³/µL'],
};
const VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2'];
const SHORT = { O2Sat: 'SpO₂', SBP: 'Systolic BP', DBP: 'Diastolic BP', MAP: 'Mean art. pressure', EtCO2: 'End-tidal CO₂', FiO2: 'FiO₂', PaCO2: 'PaCO₂', SaO2: 'SaO₂', BUN: 'BUN', PTT: 'PTT', WBC: 'WBC', AST: 'AST', Alkalinephos: 'Alk. phosphatase', Bilirubin_direct: 'Direct bilirubin', Bilirubin_total: 'Total bilirubin', BaseExcess: 'Base excess', HCO3: 'Bicarbonate', Hct: 'Hematocrit', Hgb: 'Hemoglobin', pH: 'Blood pH', Resp: 'Respiratory rate' };
const sigName = (k) => SHORT[k] || (SIGNALS[k] ? SIGNALS[k][0] : k);
const fmtVal = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const SET_NAME = { '{No Sepsis}': 'No sepsis only', '{Both}': 'Both outcomes', '{Sepsis}': 'Sepsis only', '{}': 'Empty set' };

// ---------------------------------------------------------------- small charts (inline SVG)
function meter(points, ci, target, lo = 0.5, hi = 1) {
  const x = (v) => `${(Math.min(Math.max((v - lo) / (hi - lo), 0), 1) * 100).toFixed(2)}%`;
  const label = points.map((p) => `${p.name} ${pct(p.v)}`).join(', ') + `; target ${pct(target, 0)}`;
  return `<div><div class="meter" role="img" aria-label="${esc(label)}">
      ${ci ? `<span class="meter__ci${points.length === 1 && points[0].k === 'a' ? ' meter__ci--a' : ''}" style="left:${x(ci[0])};width:calc(${x(ci[1])} - ${x(ci[0])})"></span>` : ''}
      <span class="meter__target" style="left:${x(target)}"></span>
      ${points.map((p) => `<span class="meter__pt meter__pt--${p.k}" style="left:${x(p.v)}"></span>`).join('')}
    </div><div class="meter-scale"><span>${pct(lo, 0)}</span><span>${pct((lo + hi) / 2, 0)}</span><span>${pct(hi, 0)}</span></div></div>`;
}

function stack(rates, label) {
  const order = ['{No Sepsis}', '{Both}', '{Sepsis}', '{}'];
  let x = 0;
  const segs = order.map((s, i) => { const w = rates[s] * 100; const r = `<span class="s-${i}" style="left:${x}%;width:${w}%"></span>`; x += w; return r; }).join('');
  return `<div class="stackrow"><span class="small strong">${esc(label)}</span><div class="stackbar" role="img" aria-label="${esc(label)}: ${order.map((s) => `${SET_NAME[s]} ${pct(rates[s], 0)}`).join(', ')}">${segs}</div></div>`;
}
const stackLegend = (a, b) => `<ul class="legend">${['{No Sepsis}', '{Both}', '{Sepsis}', '{}'].map((s, i) => `<li><span class="sw s-${i}"></span>${SET_NAME[s]} <span class="muted">A ${pct(a[s], 0)}, B ${pct(b[s], 0)}</span></li>`).join('')}</ul>`;

// Charts are drawn at their real pixel width (so text stays 11-12px) and redrawn on resize or when a
// closed disclosure opens. chart(fn) leaves a slot; fn(width) returns the SVG markup.
const charts = new Map();
let chartObs = null;
const chart = (fn) => { const id = `ch${charts.size + 1}`; charts.set(id, fn); return `<div class="chart" data-chart="${id}"></div>`; };
function mountCharts(root = main) {
  chartObs ||= new ResizeObserver((entries) => requestAnimationFrame(() => entries.forEach(({ target: el }) => {
    const w = Math.floor(el.clientWidth), fn = charts.get(el.dataset.chart);
    if (fn && w > 0 && Number(el.dataset.w) !== w) { el.dataset.w = w; el.innerHTML = fn(w); }
  })));
  root.querySelectorAll('[data-chart]').forEach((el) => chartObs.observe(el));
}
const labelCol = (W, max) => Math.min(max, Math.round(W * 0.34));

// Dumbbell: A and B values per row on a 0..1 scale.
function dumbbell(rows, W, { fmt = (v) => pct(v, 0), right = (r) => pp(r.b - r.a) } = {}) {
  const L = labelCol(W, 190), R = 64, rowH = 30, top = 22, H = top + rows.length * rowH + 6;
  const x = (v) => L + v * (W - L - R);
  const out = [];
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => out.push(`<line class="c-grid" x1="${x(t)}" x2="${x(t)}" y1="${top - 6}" y2="${H}"/>`, `<text x="${x(t)}" y="${top - 10}" text-anchor="middle">${pct(t, 0)}</text>`));
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    out.push(`<text class="c-label" x="0" y="${y + 4}">${esc(r.name)}</text>`,
      `<line class="c-db-line" x1="${x(Math.min(r.a, r.b))}" x2="${x(Math.max(r.a, r.b))}" y1="${y}" y2="${y}"/>`,
      `<circle class="c-db-a" cx="${x(r.a)}" cy="${y}" r="6"><title>Hospital A ${fmt(r.a)}</title></circle>`,
      `<circle class="c-db-b" cx="${x(r.b)}" cy="${y}" r="6"><title>Hospital B ${fmt(r.b)}</title></circle>`,
      `<text class="c-val" x="${W}" y="${y + 4}" text-anchor="end">${esc(right(r))}</text>`);
  });
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(rows.map((r) => `${r.name}: A ${fmt(r.a)}, B ${fmt(r.b)}`).join('; '))}">${out.join('')}</svg>`;
}

// Horizontal bars around zero, optional interval whiskers; null value = "not estimable".
function zeroBars(rows, max, W, R = 110) {
  const L = labelCol(W, 230), rowH = 34, top = 10, H = top + rows.length * rowH;
  const c = L + (W - L - R) / 2, half = (W - L - R) / 2, sx = (v) => c + Math.max(-1, Math.min(1, v / max)) * half;
  const out = [`<line class="c-zero" x1="${c}" x2="${c}" y1="0" y2="${H}"/>`];
  rows.forEach((r, i) => {
    const y = top + i * rowH, mid = y + rowH / 2 - 4;
    out.push(`<text class="c-label" x="0" y="${mid + 4}">${esc(r.name)}</text>`);
    if (r.value == null) {
      out.push(`<rect x="${c + 6}" y="${mid - 10}" width="96" height="20" rx="10" class="c-na"/>`, `<text x="${c + 54}" y="${mid + 4}" text-anchor="middle" class="c-na-text">not estimable</text>`);
    } else {
      out.push(`<rect class="${r.cls || 'c-est'}" x="${Math.min(c, sx(r.value))}" y="${mid - 8}" width="${Math.max(Math.abs(sx(r.value) - c), 1.5)}" height="16" rx="3"/>`);
      if (r.ci) out.push(`<line stroke="currentColor" style="color:var(--color-ink)" x1="${sx(r.ci[0])}" x2="${sx(r.ci[1])}" y1="${mid}" y2="${mid}" stroke-width="1.5"/>`,
        `<line stroke="currentColor" style="color:var(--color-ink)" x1="${sx(r.ci[0])}" x2="${sx(r.ci[0])}" y1="${mid - 5}" y2="${mid + 5}" stroke-width="1.5"/>`,
        `<line stroke="currentColor" style="color:var(--color-ink)" x1="${sx(r.ci[1])}" x2="${sx(r.ci[1])}" y1="${mid - 5}" y2="${mid + 5}" stroke-width="1.5"/>`);
      if (r.value2 != null) out.push(`<rect class="c-truth" x="${Math.min(c, sx(r.value2))}" y="${mid + 9}" width="${Math.max(Math.abs(sx(r.value2) - c), 1.5)}" height="7" rx="2"/>`);
    }
    out.push(`<text class="c-val" x="${W}" y="${mid + 4}" text-anchor="end">${esc(r.label ?? (r.value == null ? '' : pp(r.value)))}</text>`);
  });
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(rows.map((r) => `${r.name}: ${r.value == null ? 'not estimable' : pp(r.value)}`).join('; '))}">${out.join('')}</svg>`;
}

// Grouped bars for coverage, with a dashed target line.
function coverageBars(groups, target, W) {
  const H = 250, L = 44, B = 40, top = 18, gw = (W - L) / groups.length, bw = Math.min(56, gw / 3.2);
  const y = (v) => top + (1 - v) * (H - top - B);
  const out = [];
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => out.push(`<line class="c-grid" x1="${L}" x2="${W}" y1="${y(t)}" y2="${y(t)}"/>`, `<text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${pct(t, 0)}</text>`));
  groups.forEach((g, i) => {
    const cx = L + gw * (i + 0.5);
    [['a', g.a, -1], ['b', g.b, 1]].forEach(([k, v, s]) => {
      const x0 = cx + (s < 0 ? -bw - 3 : 3);
      out.push(`<rect class="c-bar-${k}" x="${x0}" y="${y(v)}" width="${bw}" height="${y(0) - y(v)}" rx="4"><title>Hospital ${k.toUpperCase()} ${pct(v)}</title></rect>`,
        `<text class="c-val-in" x="${x0 + bw / 2}" y="${y(v) + 18}" text-anchor="middle">${pct(v, 0)}</text>`);
    });
    out.push(`<text class="c-label" x="${cx}" y="${H - 14}" text-anchor="middle">${esc(g.name)}</text>`);
  });
  out.push(`<line class="c-target" x1="${L}" x2="${W}" y1="${y(target)}" y2="${y(target)}"/>`, `<text class="c-target-label" x="${L + 6}" y="${y(target) - 6}">Target ${pct(target, 0)}</text>`);
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(groups.map((g) => `${g.name}: Hospital A ${pct(g.a)}, Hospital B ${pct(g.b)}`).join('; '))}; target ${pct(target, 0)}">${out.join('')}</svg>`;
}

// ================================================================ HOME
const EXPLORE = [
  ['patient', 'user', 'Patient', 'Explore patient-level predictions, ICU timelines and the observations recorded each hour.', '#/patient', ''],
  ['fingerprint', 'fingerprint', 'Fingerprint', 'See how Hospital A and Hospital B differ in their patients and testing patterns, before any outcome is known.', '#/fingerprint', ''],
  ['autopsy', 'microscope', 'Autopsy', 'Check whether prediction coverage and performance hold once Hospital B outcomes are revealed.', '#/autopsy', ''],
  ['twin', 'flask', 'Digital twin', 'Change conditions in controlled synthetic hospitals and see how the model and the analysis respond.', '#/twin', 'synth'],
  ['passport', 'shield', 'Passport', 'Compare repair strategies on held-out patients and read the complete safety record.', '#/passport', ''],
];

function bloodFallback() {  // static still, shown first and kept when motion is reduced or WebGL is unavailable
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const cells = Array.from({ length: 22 }, () => ({ x: rnd() * 400, y: rnd() * 400, r: 18 + rnd() * 26, a: rnd() * 180, f: 0.35 + rnd() * 0.65 }))
    .sort((p, q) => p.r - q.r);
  const bugs = Array.from({ length: 5 }, () => ({ x: 60 + rnd() * 280, y: 60 + rnd() * 280, a: rnd() * 180 }));
  return `<svg viewBox="0 0 400 400" aria-hidden="true">
    <defs>
      <radialGradient id="rbc" cx="40%" cy="35%"><stop offset="0" stop-color="#e2544a"/><stop offset="0.6" stop-color="#a8231f"/><stop offset="1" stop-color="#5c0d0f"/></radialGradient>
      <radialGradient id="dip"><stop offset="0" stop-color="#6f1213" stop-opacity="0.9"/><stop offset="1" stop-color="#6f1213" stop-opacity="0"/></radialGradient>
      <filter id="soft"><feGaussianBlur stdDeviation="3"/></filter>
    </defs>
    ${cells.map((c) => `<g transform="translate(${c.x.toFixed(1)} ${c.y.toFixed(1)}) rotate(${c.a.toFixed(0)})" opacity="${c.f.toFixed(2)}"${c.r < 26 ? ' filter="url(#soft)"' : ''}>
      <ellipse rx="${c.r.toFixed(1)}" ry="${(c.r * 0.62).toFixed(1)}" fill="url(#rbc)"/><ellipse rx="${(c.r * 0.45).toFixed(1)}" ry="${(c.r * 0.26).toFixed(1)}" fill="url(#dip)"/></g>`).join('')}
    ${bugs.map((b) => `<rect x="-14" y="-4.5" width="28" height="9" rx="4.5" fill="#7fb3a4" opacity="0.8" transform="translate(${b.x.toFixed(1)} ${b.y.toFixed(1)}) rotate(${b.a.toFixed(0)})"/>`).join('')}
  </svg>`;
}

function startHero() {
  const box = document.getElementById('hero-visual');
  if (!box || !window.WebGLRenderingContext) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const go = () => import('./hero3d.js').then((m) => m.start(box, { reduced })).catch(() => { /* keep the still */ });
  ('requestIdleCallback' in window ? requestIdleCallback : setTimeout)(go, { timeout: 1200 });
}

async function home(anchor) {
  main.innerHTML = `
    <section class="hero" aria-labelledby="hero-h">
      <div class="container hero__grid">
        <div>
          <h1 id="hero-h">Can an AI sepsis model be trusted at another hospital?</h1>
          <p class="hero__intro">TRUSTPORT AI investigates whether a sepsis prediction model developed using one hospital's data can maintain its reliability in a different hospital environment. Through patient-level investigation, hospital fingerprinting, uncertainty analysis and controlled simulations, the platform examines the reliability and limitations of AI across healthcare environments.</p>
          <div class="hero__actions">
            <a class="btn btn--light" href="#/mission">Explore the investigation${icon('arrow')}</a>
            <a class="btn btn--ghost-light" href="#/home/findings">View key findings</a>
          </div>
        </div>
        <figure class="hero__figure" style="margin:0">
          <div class="hero__visual" id="hero-visual">${bloodFallback()}</div>
          <figcaption class="hero__caption">Illustration of red blood cells and bacteria in plasma. The model itself reads routine ICU vital signs and lab results; it never sees microbes.</figcaption>
        </figure>
      </div>
    </section>

    <section class="band" aria-labelledby="what-h">
      <div class="container problem">
        <div>
          <div class="band__head" style="margin:0"><h2 id="what-h">What is TRUSTPORT AI?</h2><p>A safety investigation around one frozen sepsis model.</p></div>
          <div class="flow" role="img" aria-label="The model is built at Hospital A, frozen, then tested at Hospital B">
            <div class="flow__node flow__node--a"><strong>Hospital A</strong><span>Model built and calibrated here</span></div>${icon('arrow')}
            <div class="flow__node"><strong>V3 model</strong><span>Frozen, never retrained</span></div>${icon('arrow')}
            <div class="flow__node flow__node--b"><strong>Hospital B</strong><span>Does it still hold?</span></div>
          </div>
        </div>
        <div class="problem__text">
          <p>Sepsis models are usually built and tested with data from a single hospital. When the same model moves to a new hospital, the patients are different, the tests ordered are different, and the way data is recorded is different.</p>
          <p>A model can look reliable at home and quietly lose reliability elsewhere. TRUSTPORT AI measures whether that happens, tries to explain why, and tests whether it can be repaired, using two real hospital cohorts from the public PhysioNet 2019 challenge.</p>
        </div>
      </div>
    </section>

    <section class="band band--alt" aria-labelledby="how-h">
      <div class="container">
        <div class="band__head"><h2 id="how-h">How does it work?</h2><p>Three stages, in a fixed order, so the conclusions cannot be tuned after the fact.</p></div>
        <ol class="journey">
          <li><span class="ico-badge">${icon('hospital')}</span><span class="journey__n">Stage 1</span><h3>Establish the baseline at Hospital A</h3>
            <p>The model is frozen. Its uncertainty sets are calibrated on Hospital A patients it never trained on, and their coverage is measured.</p></li>
          <li><span class="ico-badge ico-badge--hidden">${icon('lock')}</span><span class="journey__n">Stage 2</span><h3>Investigate Hospital B blind</h3>
            <p>Hospital B is compared using patient features and model outputs only. Warnings are sealed in a ledger before any outcome is seen.</p></li>
          <li><span class="ico-badge ico-badge--eval">${icon('eye')}</span><span class="journey__n">Stage 3</span><h3>Evaluate after the logged reveal</h3>
            <p>Outcomes are revealed once, in a named and logged step. Coverage is measured, the drop is analysed, and repairs are tested on held-out patients.</p></li>
        </ol>
      </div>
    </section>

    <section class="band" aria-labelledby="explore-h">
      <div class="container">
        <div class="band__head"><h2 id="explore-h">Explore the investigation</h2><p>Five views, each answering one question. Mission control shows how they connect.</p></div>
        <ul class="explore">${EXPLORE.map(([, ic, t, d, href, tone]) => `<li><a href="${href}"><span class="ico-badge${tone ? ` ico-badge--${tone}` : ''}">${icon(ic)}</span><h3>${t}</h3><p>${d}</p><span class="link-arrow">Open ${t.toLowerCase()}${icon('arrow')}</span></a></li>`).join('')}</ul>
      </div>
    </section>

    <section class="band band--alt" id="findings" aria-labelledby="find-h">
      <div class="container">
        <div class="band__head"><h2 id="find-h">Key research findings</h2><p>Measured on real hospital data. Each links to its full evidence.</p></div>
        <div class="kpis" id="findings-grid">${['14rem', '14rem', '14rem', '14rem'].map((h) => `<div class="skel" style="--h:${h}"></div>`).join('')}</div>
      </div>
    </section>

    <section class="band" id="integrity" aria-labelledby="int-h">
      <div class="container">
        <div class="band__head"><h2 id="int-h">Research integrity</h2><p>Every result on this site carries one of four labels, so you always know what kind of evidence you are looking at.</p></div>
        <ul class="integrity">
          <li>${tag('real')}<p>Computed from the real PhysioNet hospital cohorts with the frozen model. Nothing is refit to make results look better.</p></li>
          <li>${tag('hidden')}<p>Hospital B outcomes were hidden while its differences were studied, so early warnings could not be shaped by the answers.</p></li>
          <li>${tag('revealed')}<p>Results that use Hospital B outcomes, available only after a single, named and logged reveal.</p></li>
          <li>${tag('synth')}<p>Made-up hospitals where the true cause is known. Used to test the method, never mixed with real results.</p></li>
        </ul>
        <div class="note" style="margin-top:24px">${icon('info')}<p>TRUSTPORT AI is a research prototype. It is not clinically validated and must not be used for diagnosis, treatment or any patient-care decision. Hospital A and B are public dataset sources (PhysioNet Challenge 2019), not partners.</p></div>
      </div>
    </section>`;
  startHero();
  if (anchor) document.getElementById(anchor)?.scrollIntoView({ behavior: 'instant' });
  homeFindings();
}

async function homeFindings() {
  const grid = document.getElementById('findings-grid');
  let ev, f, rp;
  try { [ev, f, rp] = await Promise.all(['/api/evaluation', '/api/fingerprint?mode=blind', '/api/repairs'].map(api)); }
  catch { grid.innerHTML = `<div class="note note--bad">${icon('alert')}<p>The findings could not be loaded because the research server is not reachable.</p></div>`; return; }
  const cards = [];
  if (ev.state === 'REVEALED') {
    const cc = ev.methods.class_conditional, SB = cc.b.by_true_class.Sepsis, SA = cc.a_source_test.by_true_class.Sepsis;
    cards.push(`<article class="card finding"><span class="kpi__label">Sepsis patients covered at Hospital B</span>
      <p class="finding__value" style="color:var(--color-bad-text)">${pct(SB.coverage)}</p>
      <p>The model's uncertainty sets were built to include the true outcome for 90% of patients. At Hospital A they caught ${pct(SA.coverage)} of sepsis patients; at Hospital B, far fewer.</p>
      <p class="n">${int(SB.n)} Hospital B sepsis patients, ${int(SA.n)} at Hospital A</p><a class="link-arrow" href="#/autopsy">See the evaluation${icon('arrow')}</a></article>`);
    cards.push(`<article class="card finding"><span class="kpi__label">Overall coverage at Hospital B</span>
      <p class="finding__value">${pct(cc.b.overall.coverage)}</p>
      <p>Looks above target, but only because ${pct(1 - ev.cohort.prevalence, 0)} of patients do not have sepsis. The average hides the failure for the patients that matter most.</p>
      <p class="n">${int(ev.cohort.n)} Hospital B patients</p><a class="link-arrow" href="#/autopsy">Why averages mislead${icon('arrow')}</a></article>`);
  } else {
    cards.push(`<article class="card finding">${tag('hidden')}<p>Hospital B outcomes have not been revealed yet, so coverage at Hospital B is not known.</p><a class="link-arrow" href="#/autopsy">Go to the reveal step${icon('arrow')}</a></article>`);
  }
  if (f.state === 'MEASURED') {
    const g = f.overlap.by_group;
    cards.push(`<article class="card finding"><span class="kpi__label">How distinguishable the hospitals are</span>
      <p class="finding__value">${f.overlap.domain_auc.toFixed(3)} <small>AUROC</small></p>
      <p>Before any outcome was seen, patient data alone told the hospitals apart almost perfectly, mostly through which tests were recorded (${g.observation_pattern.domain_auc.toFixed(2)}) rather than who the patients were (${g.case_mix.domain_auc.toFixed(2)}).</p>
      <p class="n">${int(f.cohorts.a.n)} Hospital A and ${int(f.cohorts.b.n)} Hospital B patients</p><a class="link-arrow" href="#/fingerprint">See the fingerprint${icon('arrow')}</a></article>`);
  }
  const lr = rp.state === 'MEASURED' ? rp.methods.local_recalibration : null;
  if (lr?.run) {
    cards.push(`<article class="card finding"><span class="kpi__label">Best repair, on held-out patients</span>
      <p class="finding__value" style="color:var(--color-good)">${pp(lr.vs_current.gain)}</p>
      <p>Recalibrating with labelled Hospital B patients restores sepsis coverage (${pp(lr.vs_current.ci95[0])} to ${pp(lr.vs_current.ci95[1])}), but ${pct(lr.eval.state_rates['{Both}'], 0)} of its answers then say "both outcomes possible". A fix with a cost.</p>
      <p class="n">${int(rp.split.evaluation_sepsis)} held-out sepsis patients</p><a class="link-arrow" href="#/passport">Compare repairs${icon('arrow')}</a></article>`);
  }
  grid.innerHTML = cards.join('');
}

// ================================================================ MISSION CONTROL
async function mission() {
  main.innerHTML = skeleton(['8rem', '6rem', '28rem']);
  let pipeline, models, cohorts, conformal, ev;
  try { [pipeline, models, cohorts, conformal, ev] = await Promise.all(['/api/pipeline', '/api/models', '/api/cohorts', '/api/conformal', '/api/evaluation'].map(api)); }
  catch (e) { return errorView(e, mission); }
  const done = pipeline.filter((s) => s.state !== 'PENDING').length;
  const revealedOk = ev.state === 'REVEALED';
  const SB = revealedOk ? ev.methods.class_conditional.b.by_true_class.Sepsis : null;
  const SA = revealedOk ? ev.methods.class_conditional.a_source_test.by_true_class.Sepsis : null;
  const cc = conformal.state === 'MEASURED' ? conformal.methods.class_conditional.source_test.overall : null;
  const stageTag = (s) => (s.state === 'SYNTHETIC' ? tag('synth', 'Synthetic') : s.state === 'PENDING' ? tag('pending') : s.state === 'FROZEN' ? tag('frozen', 'Frozen') : tag('measured', 'Complete'));
  const stages = pipeline.map((s) => {
    const e = s.evidence;
    return `<li><details class="stage">
      <summary><span class="stage__n">${s.stage}</span><span class="stage__title"><strong>${esc(s.title)}</strong><span>${esc(s.question)}</span></span>${stageTag(s)}${icon('chev', 'ico chev')}</summary>
      <div class="stage__body">
        ${e ? `<p>${esc(e.text)}.</p>${e.n || e.ci95 ? `<dl class="metrics">${e.n ? `<div><dt>Patients</dt><dd>${int(e.n)}</dd></div>` : ''}${e.ci95 ? `<div><dt>95% confidence interval</dt><dd>${pct(e.ci95[0])} to ${pct(e.ci95[1])}</dd></div>` : ''}</dl>` : ''}` : '<p>No evidence yet. This stage stays empty until it has real results.</p>'}
        ${s.route ? `<a class="link-arrow" href="${esc(s.route)}">Open the evidence${icon('arrow')}</a>` : ''}
        ${e?.source ? techEvidence(kv([['Source', `<code>${esc(e.source)}</code>`]]), `stage_${s.stage}`, s) : ''}
      </div></details></li>`;
  }).join('');
  const v3 = models.find((m) => m.model_id === 'v3'), others = models.filter((m) => m.model_id !== 'v3');
  const headline = (m) => m.metrics.find((x) => x.state === 'MEASURED' && /AUPRC/.test(x.metric)) || m.metrics[0];
  const modelEvidence = (m) => `
    <div class="table-wrap"><table class="table table--stack"><thead><tr><th>Metric</th><th>Measured on</th><th class="num">Value</th><th class="num">Patients or rows</th></tr></thead>
      <tbody>${m.metrics.map((x) => `<tr><td>${esc(x.metric)}</td><td data-k="Measured on">${esc(x.cohort)}</td>
        <td data-k="Value" class="num">${x.value == null ? 'not computed' : x.value.toFixed(3)}${x.ci95 ? `<span class="sub">${x.ci95[0].toFixed(3)} to ${x.ci95[1].toFixed(3)}</span>` : ''}</td>
        <td data-k="n" class="num">${int(x.n)}</td></tr>`).join('')}</tbody></table></div>
    ${m.warnings?.length ? `<p class="strong">Limitations</p>${bullets(m.warnings)}` : ''}
    ${techEvidence(kv([['Version', `<code>${esc(m.model_version)}</code>`], ['Sources', `<code>${esc([...new Set(m.metrics.map((x) => x.source).filter(Boolean))].join(', '))}</code>`]]), `model_${m.model_id}`, m)}`;

  // Uncertainty sets as a dashboard: Level 1 summary, graph, then the evidence actions.
  const covDash = cc ? (() => {
    const t = conformal.target_coverage, diff = cc.coverage - t;
    const st = cc.ci95[1] < t ? ['bad', 'Below target'] : cc.coverage >= t ? ['good', 'Meets target'] : ['caution', 'Slightly below target'];
    const graph = (W) => {
      const H = 100, L = 10, R = 10, lo = 0.8, hi = 1, y = 52, out = [];
      const x = (v) => L + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * (W - L - R);
      [0.8, 0.85, 0.9, 0.95, 1].forEach((v) => out.push(`<line class="c-grid" x1="${x(v)}" x2="${x(v)}" y1="26" y2="78"/>`,
        `<text x="${x(v)}" y="96" text-anchor="${v === 0.8 ? 'start' : v === 1 ? 'end' : 'middle'}">${pct(v, 0)}</text>`));
      out.push(`<rect class="c-ci-band" x="${x(cc.ci95[0])}" y="${y - 10}" width="${x(cc.ci95[1]) - x(cc.ci95[0])}" height="20" rx="10"><title>95% interval ${pct(cc.ci95[0])} to ${pct(cc.ci95[1])}</title></rect>`,
        `<line class="c-target" x1="${x(t)}" x2="${x(t)}" y1="18" y2="82"/>`, `<text class="c-target-label" x="${x(t) + 6}" y="16">Target ${pct(t, 0)}</text>`,
        `<circle class="c-${st[0]}" cx="${x(cc.coverage)}" cy="${y}" r="8" stroke="var(--color-surface)" stroke-width="3"><title>Measured ${pct(cc.coverage)}</title></circle>`,
        `<text class="c-val" x="${x(cc.coverage)}" y="${y - 16}" text-anchor="end">${pct(cc.coverage)}</text>`);
      return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Measured coverage ${pct(cc.coverage)}, 95% interval ${pct(cc.ci95[0])} to ${pct(cc.ci95[1])}, target ${pct(t, 0)}">${out.join('')}</svg>`;
    };
    const m = (k, v, cls = '') => `<div><dt>${k}</dt><dd${cls ? ` class="is-${cls}"` : ''}>${v}</dd></div>`;
    return `<section class="card section" aria-labelledby="cov-h" id="uncertainty">
      <div class="card__head"><div><h2 id="cov-h">Uncertainty sets at Hospital A</h2><p>How often the model's prediction set contains the true outcome, on held-out patients it never saw.</p></div>${tag(st[0], st[1])}</div>
      <div class="cov-split">
        <dl class="metrics">
          ${m('Measured coverage', pct(cc.coverage), st[0])}${m('Target coverage', pct(t))}
          ${m('Difference from target', `${diff < 0 ? '−' : '+'}${Math.abs(diff * 100).toFixed(1)} percentage points`)}
          ${m('Patients evaluated', int(cc.n))}${m('95% confidence interval', `${pct(cc.ci95[0])} to ${pct(cc.ci95[1])}`)}
          ${m('Evaluation cohort', 'Hospital A source test')}${m('Evaluation status', st[1], st[0])}
        </dl>
        <div>${chart(graph)}
          <ul class="legend" style="margin-top:8px"><li><span class="sw sw--${st[0]}" style="border-radius:50%"></span>Measured coverage</li><li><span class="sw sw--a" style="opacity:.4"></span>95% confidence interval</li><li><span class="sw sw--target"></span>Target</li></ul></div>
      </div>
      <p style="margin-top:16px">The model's uncertainty sets contained the true outcome for ${pct(cc.coverage)} of the evaluated patients, ${cc.coverage < t ? 'below' : 'at or above'} the intended ${pct(t, 0)} target.</p>
      <div class="actions"><button type="button" class="btn btn--sm" data-open-stage="2">Open detailed evidence</button>
        <button type="button" class="btn btn--sm" data-open-tech="cov-tech">View full technical evidence</button>${downloadBtn('uncertainty_sets', conformal)}</div>
      <div id="cov-tech" style="margin-top:12px">${techEvidence(kv([['Cohort', esc(conformal.evaluation_cohort.cohort)], ['Patients', `${int(cc.n)}, ${int(conformal.evaluation_cohort.positives)} with sepsis`],
        ['Calibrated on', `${int(conformal.calibration.n)} other Hospital A patients (${int(conformal.calibration.positives)} with sepsis)`], ['Method', 'Class-conditional split conformal, alpha 0.10, ICU hour 6'],
        ['Score', esc(conformal.score)], ['Calibration file', `<code>${esc(conformal.calibration.file)}</code>, hash <code>${esc(conformal.calibration.sha256_16)}</code>`],
        ['Source', '<code>results/conformal_v3.json</code>'], ['Created', fmtDate(conformal.created_at, true)]]))}</div>
    </section>`;
  })() : '';

  page(`
    ${pageHead({ title: 'Mission control', lead: 'The research question, where the investigation stands, and the evidence behind every stage.', why: 'A model that is trusted at one hospital is often deployed at another without checking. This is that check, done in a fixed order.' })}

    <section class="card" aria-labelledby="q-h">
      <div class="card__head"><h2 id="q-h">Can the frozen V3 model's uncertainty be trusted at Hospital B?</h2>${revealedOk ? tag('revealed') : tag('hidden')}</div>
      <p class="lead">${revealedOk
        ? `Not without repair. Its prediction sets caught ${pct(SA.coverage)} of sepsis patients at Hospital A but only <strong>${pct(SB.coverage)}</strong> at Hospital B, against a 90% target.`
        : 'Not known yet. Hospital B outcomes are still hidden; the answer arrives with the logged reveal.'}</p>
      <div style="margin-top:20px"><div class="section__head" style="margin-bottom:8px"><span class="small strong">${done} of ${pipeline.length} stages have evidence</span></div>
        <ol class="steps" aria-label="Investigation progress">${pipeline.map((s) => `<li data-state="${s.state === 'PENDING' ? 'pending' : s.state === 'SYNTHETIC' ? 'synthetic' : 'done'}"><span class="steps__bar"></span><a href="#stage-${s.stage}">${esc(s.title)}</a></li>`).join('')}</ol></div>
    </section>

    <div class="kpis" style="margin-top:24px">
      ${cc ? `<div class="card kpi"><span class="kpi__label">Coverage at Hospital A</span><span class="kpi__value">${pct(cc.coverage)}</span><span class="kpi__note">All patients, target ${pct(conformal.target_coverage, 0)}. ${int(cc.n)} held-out patients.</span></div>` : ''}
      ${revealedOk ? `<div class="card kpi"><span class="kpi__label">Sepsis patients covered at Hospital B</span><span class="kpi__value kpi__value--bad">${pct(SB.coverage)}</span><span class="kpi__note">${int(SB.covered)} of ${int(SB.n)}, 95% interval ${pct(SB.ci95[0])} to ${pct(SB.ci95[1])}.</span></div>` : ''}
      <div class="card kpi"><span class="kpi__label">Patients studied</span><span class="kpi__value">${int(cohorts.hospitals.reduce((t, h) => t + h.eligible_patients, 0))}</span><span class="kpi__note">Eligible at ICU hour ${esc(cohorts.primary_hour)} across both hospitals.</span></div>
    </div>
    ${covDash}

    <div class="grid-main section">
      <section aria-labelledby="stages-h">
        <div class="section__head"><h2 id="stages-h">The investigation, stage by stage</h2><p>Open a stage to see its evidence.</p></div>
        <ol class="stage-list">${stages}</ol>
      </section>
      <div class="stack">
        <section class="card" aria-labelledby="hosp-h">
          <div class="card__head"><h2 id="hosp-h">The two hospitals</h2></div>
          <div class="stack stack--s">${cohorts.hospitals.map((h) => `
            <div class="hosp hosp--${h.id.toLowerCase()}">
              <div class="page-head__top"><strong>Hospital ${esc(h.id)}</strong>${h.outcomes === 'HIDDEN' && !revealedOk ? tag('hidden') : ''}</div>
              <span class="hosp__n">${int(h.eligible_patients)}</span>
              <span class="small muted">${h.id === 'A' ? 'Where the model was built and calibrated.' : 'Where it is tested. Never used for training or model selection.'}</span>
            </div>`).join('')}</div>
          <p class="small muted" style="margin-top:12px">Public PhysioNet Challenge 2019 cohorts. Patients eligible at ICU hour ${esc(cohorts.primary_hour)}.</p>
        </section>
      </div>
    </div>

    <section class="section" aria-labelledby="models-h">
      <div class="section__head"><h2 id="models-h">Models</h2><p>V3 is the frozen model under investigation. Earlier research models are kept separate and are never compared or blended with V3.</p></div>
      <div class="card">
        <div class="model-row"><div><div class="page-head__top"><h3>V3 baseline</h3>${tag('frozen')}</div><p class="small muted">Fixed ICU hour 6. Predicts: ${esc(v3.target_definition)}.</p></div>
          <div class="kpi" style="text-align:right"><span class="kpi__label">${esc(headline(v3).metric)}</span><span class="figure" style="font-size:1.8rem">${headline(v3).value.toFixed(3)}</span></div></div>
        ${evidence('V3 evidence and limitations', modelEvidence(v3))}
        <div style="margin-top:12px">${evidence('Separate research models (V4, V5)', others.map((m) => `
          <div class="model-row"><div><div class="page-head__top"><h4>${esc(m.model_id.toUpperCase().replace('_HOURLY', ' hourly'))}</h4>${tag('', 'Research only')}</div><p class="small muted">${esc(m.task_label)}${m.model_id.startsWith('v5') ? '. Predicts a different target from V3, so its scores are never compared with V3.' : '.'}</p></div>
            <div class="kpi" style="text-align:right"><span class="kpi__label">${esc(headline(m).metric)}</span><span class="figure" style="font-size:1.5rem">${headline(m).value.toFixed(3)}</span></div></div>
          ${modelEvidence(m)}`).join(''))}</div>
      </div>
    </section>
    ${nextUp('#/patient', 'Patient', 'Start with one patient: what the model saw, hour by hour, and what it said.')}`);
  main.querySelectorAll('.stage').forEach((d, i) => { d.id = `stage-${pipeline[i].stage}`; });
  main.querySelectorAll('.steps a').forEach((a) => a.addEventListener('click', (e) => {
    e.preventDefault(); const d = document.querySelector(a.getAttribute('href')); d.open = true; d.scrollIntoView({ block: 'center' }); d.querySelector('summary').focus();
  }));
}

// ================================================================ PATIENT
let replayState = null;
let patientRequest = 0;
let patientObserver = null;

async function patient(key, params) {
  const request = ++patientRequest;
  const active = () => request === patientRequest;
  patientObserver?.disconnect();
  main.innerHTML = skeleton(['6rem', '5rem', '30rem']);
  let list;
  try { list = await api('/api/patients'); } catch (e) { if (active()) return errorView(e, () => patient(key, params)); }
  if (!active()) return;
  if (!list.length) { page(`<div class="note">${icon('info')}<p>No demo patients are available from the research server.</p></div>`); return; }
  if (!key) { location.replace(`#/patient/${list[0].key}`); return; }
  const meta = list.find((p) => p.key === key);
  if (!meta) { page(`<div class="note">${icon('info')}<p>There is no demo patient ${esc(key)}. <a href="#/patient/${esc(list[0].key)}">Open ${esc(list[0].key)} instead</a>.</p></div>`); return; }
  let rp, models;
  try { [rp, models] = await Promise.all([api(`/api/patients/${encodeURIComponent(key)}/replay`), api('/api/models')]); }
  catch (e) { if (active()) return errorView(e, () => patient(key, params)); }
  if (!active()) return;
  const v3 = models.find((m) => m.model_id === 'v3');
  const hours = rp.hours;
  if (!Array.isArray(hours) || !hours.length || !v3) return errorView(Object.assign(new Error('Incomplete patient replay or model metadata'), {status: 200}), () => patient(key, params));
  const want = Number(params.get('h'));
  const idx0 = Math.max(0, hours.findIndex((h) => h.landmark_hour === (Number.isFinite(want) && want ? want : rp.validated_landmark_hour)));
  replayState = { key, rp, idx: idx0, method: params.get('m') === 'standard' ? 'standard' : 'class_conditional', conf: v3.conformal };
  const pickRow = (hosp, label, ic) => `
    <div class="picker__row"><span class="picker__label">${icon(ic)}${label}</span>
      ${list.filter((p) => p.hospital === hosp).map((p) => `<a class="pick pick--${hosp.toLowerCase()}" href="#/patient/${esc(p.key)}"${p.key === key ? ' aria-current="page"' : ''}>${esc(p.key)}</a>`).join('')}</div>`;
  const ctx = rp.context, L = rp.validated_landmark_hour;
  page(`
    ${pageHead({ title: 'Patient', lead: 'Follow one ICU stay hour by hour: the sepsis risk the model estimated, and which measurements it had to work with.', why: 'Seeing single patients makes clear what the model can and cannot know at each moment, and where its uncertainty lies.' })}
    ${rp.synthetic ? `<div class="note" style="margin-bottom:16px"><strong>SYNTHETIC DEMONSTRATION — </strong>All patient measurements are invented; A and B are scenario groups, not real hospital records. Predictions use the frozen V3 model. No outcomes were generated; no clinical performance or coverage is established by these scenarios.</div>` : ''}
    <nav class="picker" aria-label="Choose a demo patient">
      ${pickRow('A', rp.synthetic ? 'Synthetic group A' : 'Hospital A, held-out test patients', 'hospital')}
      ${pickRow('B', rp.synthetic ? 'Synthetic group B' : 'Hospital B, outcomes hidden', 'lock')}
    </nav>
    <div class="card" style="margin-bottom:24px">
      <div class="card__head" style="margin-bottom:12px"><div class="page-head__top"><h2>Patient ${esc(key)}</h2>${rp.synthetic ? '<strong>SYNTHETIC</strong>' : tag(rp.hospital.toLowerCase()) + tag('hidden')}</div></div>
      <dl class="facts">
        <div><dt>Age</dt><dd>${ctx.age == null ? 'not recorded' : `${Math.floor(ctx.age)} years`}</dd></div>
        <div><dt>Sex</dt><dd>${ctx.gender == null ? 'not recorded' : ctx.gender === 1 ? 'Male' : 'Female'}</dd></div>
        <div><dt>ICU record</dt><dd>${hours.length} hours</dd></div>
        <div><dt>Model</dt><dd>V3 baseline, frozen</dd></div>
        <div><dt>Model calibration landmark</dt><dd>ICU hour ${L} only</dd></div>
      </dl>
    </div>
    <div class="grid-main">
      <section class="card" aria-labelledby="replay-h" data-h="${rp.hospital.toLowerCase()}">
        <div class="card__head"><h2 id="replay-h">Risk and measurements over the ICU stay</h2></div>
        <ul class="legend" style="margin-bottom:12px">
          <li><span class="sw sw--risk"></span>Estimated sepsis risk</li>
          <li><span class="sw sw--valid"></span>Evaluation landmark (${L})</li>
          <li><span class="sw sw--sel"></span>Selected hour</li>
          <li><span class="sw sw--on"></span>Measured that hour</li>
        </ul>
        <div id="chart" class="chart"></div>
        <div class="scrub">
          <div class="scrub__label"><span id="hour-label"></span><span class="muted">Click the chart or drag to move through the stay</span></div>
          <button type="button" class="btn btn--sq" id="prev" aria-label="Previous hour">‹</button>
          <input type="range" id="hour" min="0" max="${hours.length - 1}" step="1" value="${idx0}" aria-label="ICU hour">
          <button type="button" class="btn btn--sq" id="next" aria-label="Next hour">›</button>
        </div>
      </section>
      <div class="stack" id="side" aria-live="polite"></div>
    </div>
    <div class="section">${techEvidence(kv([
      ['Predicts', esc(rp.target_definition)], ['Model', 'V3, frozen; no retraining or tuning in this platform'],
      ['Validated hour', `ICU hour ${L}; other hours are replay only and carry no validated metrics`],
      ['Prediction sets', `Split conformal, alpha 0.10, calibrated on ${int(v3.conformal?.calibration?.n)} other Hospital A patients at hour ${L}`],
      ['Patient source', esc(meta.source)], ['Outcome', rp.synthetic ? 'Not generated; synthetic scenario only' : 'Never sent to this page']]), `patient_${key}_replay`, rp)}</div>
    ${nextUp('#/fingerprint', 'Fingerprint', 'Now compare the two hospitals as a whole, before anyone sees Hospital B outcomes.')}`);
  document.getElementById('hour').addEventListener('input', (e) => setHour(Number(e.target.value)));
  document.getElementById('prev').addEventListener('click', () => setHour(replayState.idx - 1));
  document.getElementById('next').addEventListener('click', () => setHour(replayState.idx + 1));
  patientObserver = new ResizeObserver(() => requestAnimationFrame(() => { if (active()) drawChart(); }));
  patientObserver.observe(document.getElementById('chart'));
  setHour(idx0);
}

function setHour(i) {
  const s = replayState;
  if (!s || !document.getElementById('hour')) return;
  s.idx = Math.min(Math.max(i, 0), s.rp.hours.length - 1);
  document.getElementById('hour').value = s.idx;
  const x = s.rp.hours[s.idx];
  document.getElementById('hour-label').innerHTML = `<strong>Selected: ICU hour ${x.landmark_hour}</strong> of ${s.rp.hours.length}${x.validated_landmark ? ' (evaluation landmark)' : ''}`;
  history.replaceState(null, '', `#/patient/${s.key}?h=${x.landmark_hour}&m=${s.method}`);
  drawChart();
  drawSide();
}

const SET_MEANING = {
  '{Both}': 'Both labels pass the calibrated inclusion thresholds. The set is uncertain; it is not a diagnosis.',
  '{Sepsis}': 'Only the sepsis label passes the inclusion thresholds. This is not a diagnosis or a patient-specific confidence guarantee.',
  '{No Sepsis}': 'Only the no-sepsis label passes the inclusion thresholds. This does not rule sepsis out clinically.',
  '{}': 'Neither label passes its threshold. An empty set is not a clinical conclusion.',
};

function drawSide() {
  const s = replayState, x = s.rp.hours[s.idx], L = s.rp.validated_landmark_hour, sets = x.prediction_sets;
  let setHtml;
  if (sets?.[s.method]) {
    const r = sets[s.method];
    setHtml = `<div class="setbox"><div class="setbox__labels">${r.labels.length ? r.labels.map((l) => `<span${l === 'Sepsis' ? ' class="is-sepsis"' : ''}>${esc(l)}</span>`).join('') : '<span>Empty set</span>'}</div>
      <p class="small">${esc(SET_MEANING[r.state])}</p></div>
      <p class="small muted">The nominal coverage target is 90% on the calibration population under the method’s assumptions. Measured coverage can differ; this is not a guarantee for an individual or a synthetic scenario.</p>`;
  } else {
    setHtml = `<div class="setbox"><p class="small">${x.landmark_hour === L ? "No calibrated set is available for this method." : `Prediction sets are only calibrated at ICU hour ${L}, so none is shown at hour ${x.landmark_hour}.`}</p>
      ${x.landmark_hour !== L ? `<p><button type="button" class="btn btn--primary" id="go-landmark">Go to hour ${L}</button></p>` : ""}</div>`;
  }
  const names = Object.keys(SIGNALS), seen = names.filter((n) => x.observed_now[n]);
  document.getElementById('side').innerHTML = `
    <section class="card" aria-labelledby="at-h">
      <div class="card__head"><h2 id="at-h">At ICU hour ${x.landmark_hour}</h2>${x.validated_landmark ? tag('caution', 'Evaluation landmark') : tag('', 'Replay only')}</div>
      <span class="kpi__label">Estimated sepsis risk</span>
      <p class="risk">${pct(x.risk_calibrated, 2)}</p>
      <p class="small muted" style="margin-top:6px">The model's calibrated output using only inputs available up to this hour. ${s.rp.synthetic ? 'Synthetic input; not a clinical risk estimate.' : 'Research only.'}</p>
      ${techEvidence(kv([['Uncalibrated score', x.risk_raw.toFixed(3)], ['Calibration', 'Platt (logistic) on a separate Hospital A split'], ['ICU hour', String(x.landmark_hour)]]), `patient_${s.key}_hour_${x.landmark_hour}`, x)}
    </section>
    <section class="card" aria-labelledby="set-h">
      <div class="card__head"><h2 id="set-h">Prediction set</h2>
        <div class="seg" role="group" aria-label="Uncertainty method">
          <button type="button" data-m="class_conditional" aria-pressed="${s.method === 'class_conditional'}">Class-conditional</button>
          <button type="button" data-m="standard" aria-pressed="${s.method === 'standard'}">Standard</button>
        </div></div>
      <p class="small muted" style="margin-bottom:12px">Every outcome the model cannot rule out. Class-conditional is the main method; standard is shown for comparison.</p>
      ${setHtml}
    </section>
    <section class="card" aria-labelledby="obs-h">
      <div class="card__head"><h2 id="obs-h">Measured this hour</h2><span class="small muted">${seen.length} of ${names.length} signals</span></div>
      ${seen.length ? `<dl class="values">${seen.map((n) => `<dt>${esc(SIGNALS[n][0])}</dt><dd>${fmtVal(x.values[n])}${SIGNALS[n][1] ? `&nbsp;<span class="muted">${esc(SIGNALS[n][1])}</span>` : ''}</dd>`).join('')}</dl>`
        : '<p class="small muted">Nothing was recorded this hour. The model carries forward the last known values.</p>'}
      <p class="small muted" style="margin-top:12px">${s.rp.synthetic ? "These measurement schedules are invented for demonstration." : "Which tests were done reflects testing patterns, not why a clinician ordered them."}</p>
    </section>
    <div class="note">${icon('info')}<div class="stack stack--s" style="flex:1"><p><strong>Explanation not available.</strong> No validated explanation method has been run for this model.</p>
      ${evidence('Why no explanation is shown', '<p>Methods that attribute a prediction to individual measurements have not been validated for this model and setting. An unvalidated explanation could mislead, so none is shown and none is generated.</p>')}</div></div>`;
  document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => { s.method = b.dataset.m; setHour(s.idx); }));
  document.getElementById('go-landmark')?.addEventListener('click', () => {
    setHour(s.rp.hours.findIndex((h) => h.landmark_hour === L));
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
  const Lm = narrow ? 96 : 160, R = 8, top = 22, chartH = 160, axisH = 28, rowH = narrow ? 11 : 13, groupGap = 26;
  const names = Object.keys(SIGNALS), labs = names.filter((k) => !VITALS.includes(k));
  const mTop = top + chartH + axisH + groupGap;
  const H = mTop + (VITALS.length + labs.length) * rowH + groupGap + 4;
  const bw = (W - Lm - R) / n, cx = (i) => Lm + bw * (i + 0.5);
  const maxR = Math.max(...hrs.map((h) => h.risk_calibrated)) * 1.15, step = niceStep(maxR);
  const yMax = Math.max(step, Math.min(1, Math.ceil(maxR / step) * step)), cy = (v) => top + chartH - (v / yMax) * chartH;
  const out = [];
  const li = hrs.findIndex((h) => h.validated_landmark);
  if (li >= 0) out.push(`<rect class="c-valid" x="${Lm + bw * li}" y="${top - 16}" width="${bw}" height="${H - top + 12}"/>`,
    `<line class="c-valid-line" x1="${cx(li)}" x2="${cx(li)}" y1="${top - 16}" y2="${H - 4}"/>`,
    `<text class="c-valid-label" x="${cx(li) + (li > n * 0.7 ? -8 : 8)}" y="${top - 4}" text-anchor="${li > n * 0.7 ? 'end' : 'start'}">Evaluation hour ${hrs[li].landmark_hour}</text>`);
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    out.push(`<line class="c-grid" x1="${Lm}" x2="${W - R}" y1="${cy(v)}" y2="${cy(v)}"/>`,
      `<text x="${Lm - 8}" y="${cy(v) + 4}" text-anchor="end">${(v * 100).toFixed(step < 0.01 ? 2 : 1)}%</text>`);
  }
  out.push(`<text x="0" y="${top + 4}" class="c-group">Sepsis risk</text>`);
  const every = Math.ceil(n / (narrow ? 6 : 12));
  hrs.forEach((h, i) => { if ((i % every === 0 && n - 1 - i >= every / 2) || i === n - 1) out.push(`<text x="${cx(i)}" y="${top + chartH + 18}" text-anchor="middle">${h.landmark_hour}</text>`); });
  out.push(`<text x="${Lm - 8}" y="${top + chartH + 18}" text-anchor="end">ICU hour</text>`);
  const pts = hrs.map((h, i) => `${cx(i).toFixed(1)},${cy(h.risk_calibrated).toFixed(1)}`);
  out.push(`<path class="c-area" d="M${cx(0).toFixed(1)},${cy(0)}L${pts.join('L')}L${cx(n - 1).toFixed(1)},${cy(0)}Z"/>`, `<path class="c-risk" d="M${pts.join('L')}"/>`);
  const cw = Math.max(bw - 1.5, 1);
  const rowsFor = (keys, y0, title) => {
    out.push(`<text class="c-group" x="0" y="${y0 - 8}">${title}</text>`);
    keys.forEach((k, r) => {
      const y = y0 + r * rowH;
      out.push(`<text class="c-row" x="0" y="${y + rowH - 2}" font-size="${narrow ? 9 : 11}">${esc(narrow ? k : sigName(k))}</text>`);
      hrs.forEach((h, i) => out.push(`<rect class="c-cell${h.observed_now[k] ? ' c-cell--on' : ''}" x="${(Lm + bw * i).toFixed(1)}" y="${y}" width="${cw.toFixed(1)}" height="${rowH - 2}" rx="1.5"/>`));
    });
  };
  rowsFor(VITALS, mTop, 'Vital signs');
  rowsFor(labs, mTop + VITALS.length * rowH + groupGap, 'Laboratory tests');
  out.push(`<line class="c-cursor" x1="${cx(idx)}" x2="${cx(idx)}" y1="${top}" y2="${H - 4}"/>`,
    `<circle class="c-dot" cx="${cx(idx)}" cy="${cy(hrs[idx].risk_calibrated)}" r="5"/>`);
  hrs.forEach((h, i) => out.push(`<rect class="c-hit" data-i="${i}" x="${Lm + bw * i}" y="0" width="${bw}" height="${H}"><title>ICU hour ${h.landmark_hour}: risk ${pct(h.risk_calibrated, 2)}</title></rect>`));
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Estimated sepsis risk over ${n} ICU hours, from ${pct(hrs[0].risk_calibrated, 2)} to ${pct(hrs[n - 1].risk_calibrated, 2)}, with a grid of which signals were measured each hour. Hour ${hrs[idx].landmark_hour} selected.">${out.join('')}</svg>`;
  box.querySelectorAll('.c-hit').forEach((r) => r.addEventListener('click', () => setHour(Number(r.dataset.i))));
}

// ================================================================ FINGERPRINT (outcomes hidden)
async function fingerprint() {
  main.innerHTML = skeleton(['6rem', '10rem', '30rem']);
  let f, ledger;
  try { [f, ledger] = await Promise.all([api('/api/fingerprint?mode=blind'), api('/api/warnings')]); }
  catch (e) { return errorView(e, fingerprint); }
  if (f.state !== 'MEASURED') return pending('fingerprint');
  const entry = ledger.find((e) => e.content_sha256 === f.ledger_entry?.content_sha256) || ledger[ledger.length - 1];
  const ov = f.overlap, A = f.cohorts.a, B = f.cohorts.b, grp = ov.by_group;
  const ws = [...entry.warnings].sort((x, y) => (x.severity === y.severity ? 0 : x.severity === 'warning' ? -1 : 1));
  const nWarn = ws.filter((w) => w.severity === 'warning').length;
  const fmtObs = (w) => (/^obs_|^sets_/.test(w.id) ? pp(w.observed) : w.id.startsWith('casemix') ? signed(w.observed) : w.id === 'weak_overlap' ? pct(w.observed) : w.observed.toFixed(3));
  const fmtThr = (w) => (/^obs_|^sets_/.test(w.id) ? `±${(w.threshold * 100).toFixed(0)} pts` : w.id === 'weak_overlap' ? `under ${pct(w.threshold, 0)}` : w.id.startsWith('casemix') ? `±${w.threshold.toFixed(2)}` : `${w.threshold.toFixed(2)} or more`);
  const ledgerRow = (w) => `<li>${w.severity === 'warning' ? tag('bad', 'Warning') : tag('caution', 'Caution')}
    <div><p>${esc(w.message)}</p><p class="meta">Observed ${fmtObs(w)}; flagged at ${fmtThr(w)}</p></div></li>`;
  const sig = f.signals.map((s) => ({ name: sigName(s.signal), a: s.a_rate_by_hour6, b: s.b_rate_by_hour6 }));
  const cc = f.outputs.sets.class_conditional, o = f.outputs;
  const bins = o.score_bins, ta = o.a_hist.reduce((t, v) => t + v, 0), tb = o.b_hist.reduce((t, v) => t + v, 0);
  const hist = (W) => {
    const H = 220, L = 40, Bm = 44, top = 10, n = o.a_hist.length, gw = (W - L) / n, bw = gw * 0.36;
    const mx = Math.max(...o.a_hist.map((v) => v / ta), ...o.b_hist.map((v) => v / tb));
    const y = (v) => top + (1 - v / mx) * (H - top - Bm), out = [];
    [0, mx / 2, mx].forEach((t) => out.push(`<line class="c-grid" x1="${L}" x2="${W}" y1="${y(t)}" y2="${y(t)}"/>`, `<text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${pct(t, 0)}</text>`));
    for (let i = 0; i < n; i++) {
      const cx = L + gw * (i + 0.5), va = o.a_hist[i] / ta, vb = o.b_hist[i] / tb;
      out.push(`<rect class="c-hist-a" x="${cx - bw - 1}" y="${y(va)}" width="${bw}" height="${y(0) - y(va)}" rx="2"><title>Hospital A ${pct(va, 1)}</title></rect>`,
        `<rect class="c-hist-b" x="${cx + 1}" y="${y(vb)}" width="${bw}" height="${y(0) - y(vb)}" rx="2"><title>Hospital B ${pct(vb, 1)}</title></rect>`,
        `<text x="${cx}" y="${H - 26}" text-anchor="middle">${i === n - 1 ? `${(bins[i] * 100).toFixed(0)}%+` : `${(bins[i] * 100).toFixed(1).replace('.0', '')}`}</text>`);
    }
    out.push(`<text x="${(W + L) / 2}" y="${H - 6}" text-anchor="middle">Estimated sepsis risk (%)</text>`);
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Distribution of estimated sepsis risk. Median ${pct(o.a_median, 2)} at Hospital A and ${pct(o.b_median, 2)} at Hospital B.">${out.join('')}</svg>`;
  };
  const mix = [...f.casemix].sort((x, y) => Math.abs(y.smd) - Math.abs(x.smd));
  const fmtMean = (c) => (c.feature === 'Gender_current' || c.feature === 'unit_recorded' ? [pct(c.a_mean, 0), pct(c.b_mean, 0)] : [c.a_mean.toFixed(1), c.b_mean.toFixed(1)]);

  page(`
    ${pageHead({ title: 'Hospital fingerprint', tags: tag('hidden') + tag('real'), lead: 'How Hospital B differs from Hospital A: in its patients, in which tests it records, and in what the model says about it.', why: 'The prediction sets assume Hospital B patients resemble Hospital A. If they do not, the 90% promise may not hold, and we want to know that before looking at outcomes.' })}
    <div class="note note--hidden">${icon('lock')}<div><p><strong>Outcomes are hidden on this page.</strong> Everything here uses patient features and model outputs only. No Hospital B outcome was read, so these warnings could not be shaped by the answers.</p></div></div>

    <div class="kpis" style="margin-top:24px">
      <div class="card kpi"><span class="kpi__label">Can the data tell the hospitals apart?</span><span class="kpi__value">${ov.domain_auc.toFixed(3)}</span>
        <span class="kpi__note">AUROC of a classifier guessing the hospital. 0.5 would mean they look alike; 1.0 means perfectly separable.</span></div>
      <div class="card kpi"><span class="kpi__label">What drives the difference</span>
        <span class="kpi__value" style="font-size:1.6rem;margin-top:6px">Testing ${grp.observation_pattern.domain_auc.toFixed(2)}<br><span class="muted">Patients ${grp.case_mix.domain_auc.toFixed(2)}</span></span>
        <span class="kpi__note">AUROC using only which tests were recorded, against only who the patients are.</span></div>
      <div class="card kpi"><span class="kpi__label">Warnings sealed before any reveal</span><span class="kpi__value">${nWarn}</span>
        <span class="kpi__note">and ${ws.length - nWarn} cautions, locked with a content hash on ${fmtDate(entry.recorded_at)}.</span></div>
    </div>

    <section class="card section" aria-labelledby="sig-h">
      <div class="card__head"><div><h2 id="sig-h">Testing patterns</h2><p>Share of patients with each measurement recorded at least once by ICU hour 6.</p></div>
        <ul class="legend"><li><span class="sw sw--a"></span>Hospital A</li><li><span class="sw sw--b"></span>Hospital B</li></ul></div>
      ${chart((W) => dumbbell(sig.slice(0, 12), W))}
      <div style="margin-top:12px">${evidence(`The other ${sig.length - 12} measurements`, chart((W) => dumbbell(sig.slice(12), W)))}</div>
      <p class="small muted" style="margin-top:12px">Hospital B records many lab tests far less often. Recording rates reflect testing patterns, not clinician intent.</p>
    </section>

    <div class="grid-2 section">
      <section class="card" aria-labelledby="mix-h">
        <div class="card__head"><div><h2 id="mix-h">Patient characteristics</h2><p>Standardised difference, Hospital B minus A. Beyond ±0.2 is flagged.</p></div></div>
        ${chart((W) => zeroBars(mix.map((c) => ({ name: c.name, value: c.smd, label: signed(c.smd), cls: Math.abs(c.smd) >= 0.2 ? 'c-bar-b' : 'c-truth' })), 1, W, 56))}
        <div style="margin-top:12px">${evidence('Averages at each hospital', `<div class="table-wrap"><table class="table table--stack"><thead><tr><th>Characteristic</th><th class="num">Hospital A</th><th class="num">Hospital B</th><th class="num">Difference</th></tr></thead>
          <tbody>${mix.map((c) => { const [ma, mb] = fmtMean(c); return `<tr><td>${esc(c.name)}</td><td data-k="Hospital A" class="num">${ma}</td><td data-k="Hospital B" class="num">${mb}</td><td data-k="Difference" class="num">${signed(c.smd)}</td></tr>`; }).join('')}</tbody></table></div>`)}</div>
      </section>
      <section class="card" aria-labelledby="sets-h">
        <div class="card__head"><div><h2 id="sets-h">What the model says at each hospital</h2><p>Class-conditional prediction sets at ICU hour 6.</p></div></div>
        <div class="stack stack--s">${stack(cc.a, 'Hospital A')}${stack(cc.b, 'Hospital B')}</div>
        <div style="margin-top:12px">${stackLegend(cc.a, cc.b)}</div>
        <p class="small muted" style="margin-top:12px">The mix of answers shifts with no outcome known. Whether the sets still contain the truth needs the separate reveal.</p>
      </section>
    </div>

    <section class="card section" aria-labelledby="hist-h">
      <div class="card__head"><div><h2 id="hist-h">Estimated risk at each hospital</h2><p>Share of patients in each risk band at ICU hour 6. Median ${pct(o.a_median, 2)} at A, ${pct(o.b_median, 2)} at B.</p></div>
        <ul class="legend"><li><span class="sw sw--a"></span>Hospital A</li><li><span class="sw sw--b"></span>Hospital B</li></ul></div>
      ${chart(hist)}
    </section>

    <div class="stack section">
      <section class="card" aria-labelledby="ledger-h">
        <div class="card__head"><div><h2 id="ledger-h">Warning ledger</h2><p>Recorded and sealed on ${fmtDate(entry.recorded_at)}, before any Hospital B outcome was revealed.</p></div></div>
        <ol class="ledger">${ws.filter((w) => w.severity === 'warning').map(ledgerRow).join('')}</ol>
        ${[['obs_', 'testing-pattern'], ['casemix_', 'patient-mix'], ['group_', 'subgroup']].map(([pre, kind]) => {
          const rows = ws.filter((w) => w.severity !== 'warning' && w.id.startsWith(pre));
          return rows.length ? `<div style="margin-top:12px">${evidence(`${rows.length} ${kind} cautions`, `<ol class="ledger">${rows.map(ledgerRow).join('')}</ol>`)}</div>` : '';
        }).join('')}
        <div style="margin-top:12px">${techEvidence(kv([['Ledger entry', String(entry.entry_id)], ['Recorded', fmtDate(entry.recorded_at, true)], ['Content hash', `<code>${esc(entry.content_sha256)}</code>`], ['Model', `<code>${esc(entry.model_version)}</code>`], ['Outcome labels read', 'none'], ['Hospital A reference', `${int(A.n)} patients (${esc(A.name)})`], ['Hospital B', `${int(B.n)} patients`], ['Reweighting overlap', `effective ${Math.round(ov.ess)} of ${int(ov.n_a)} Hospital A patients`], ['Source', '<code>results/fingerprint_v3.json</code>, <code>results/warning_ledger.json</code>']]), 'fingerprint_and_warning_ledger', { fingerprint: f, warning_ledger_entry: entry })}</div>
      </section>
      <section class="card" aria-labelledby="sub-h">
        <div class="card__head"><div><h2 id="sub-h">Subgroups</h2><p>Share of each hospital in each group. Groups under 10 patients are suppressed.</p></div></div>
        ${longTable('<thead><tr><th>Group</th><th class="num">Share of Hospital A</th><th class="num">Share of Hospital B</th><th class="num">B "both outcomes" answers</th></tr></thead>',
          f.subgroups.map((g) => `<tr><td>${esc(g.dimension)}: ${esc(g.level)}</td><td data-k="Share of A" class="num">${pct(g.a_share, 0)}</td><td data-k="Share of B" class="num">${pct(g.b_share, 0)}</td>
            <td data-k="B both outcomes" class="num">${g.b_both_rate == null ? 'suppressed' : pct(g.b_both_rate, 0)}</td></tr>`), { name: 'fingerprint_subgroups', data: f.subgroups, label: 'groups' })}
      </section>
    </div>
    ${nextUp('#/autopsy', 'Autopsy', 'Reveal Hospital B outcomes in a logged step and measure whether coverage held.')}`);
}

// ================================================================ AUTOPSY (outcome reveal + evaluation)
async function autopsy() {
  main.innerHTML = skeleton(['6rem', '24rem']);
  let ev, fpr, au;
  try { [ev, fpr, au] = await Promise.all([api('/api/evaluation'), api('/api/fingerprint?mode=blind'), api('/api/autopsy')]); }
  catch (e) { return errorView(e, autopsy); }
  return ev.state === 'REVEALED' ? revealed(ev, fpr, au) : gate(ev);
}

function gate(ev) {
  const L = ev.sealed_ledger_entry;
  page(`
    ${pageHead({ title: 'Autopsy', tags: tag('hidden'), lead: 'Does coverage hold at Hospital B? Answering needs Hospital B outcomes, so revealing them is a deliberate, named and logged step.', why: 'Keeping outcomes hidden until warnings are sealed stops the analysis from being tuned to the answer.' })}
    <div class="grid-2">
      <section class="card" aria-labelledby="before-h">
        <div class="card__head"><h2 id="before-h">Before you reveal</h2>${L ? tag('measured', 'Warnings sealed') : tag('pending', 'No warnings yet')}</div>
        ${L ? `<p class="small">${L.warnings} warnings were sealed on ${fmtDate(L.recorded_at)}. <a href="#/fingerprint">Read them first</a>.</p>` : '<p class="small">Run the blind fingerprint first. A reveal is refused until warnings are recorded.</p>'}
        <h3 style="margin-top:16px">What revealing does</h3>
        <ol class="numbered" style="margin-top:8px">${ev.what_happens.map((w) => `<li>${esc(w)}</li>`).join('')}</ol>
        ${L ? `<div style="margin-top:12px">${techEvidence(kv([['Ledger entry', String(L.entry_id)], ['Content hash', `<code>${esc(L.content_sha256)}</code>`]]), 'sealed_warning_ledger', L)}</div>` : ''}
      </section>
      <section class="card" aria-labelledby="rev-h">
        <div class="card__head"><h2 id="rev-h">Reveal Hospital B outcomes</h2></div>
        <form class="form" id="reveal-form" novalidate>
          <div class="field"><label for="who">Who is revealing</label>
            <input id="who" name="requested_by" type="text" autocomplete="name" minlength="2" maxlength="80" required aria-describedby="who-help">
            <p class="small muted" id="who-help">A name or role. It is written to the permanent log.</p></div>
          <label class="check"><input type="checkbox" id="ack" name="ack" required><span>I understand this is logged and cannot be undone.</span></label>
          <p class="form-error" id="reveal-error" role="alert"></p>
          <p><button type="submit" class="btn btn--primary" id="reveal-btn"${L ? '' : ' disabled'}>${icon('eye')}Reveal Hospital B outcomes</button></p>
        </form>
      </section>
    </div>`);
  const form = document.getElementById('reveal-form');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const who = form.requested_by.value.trim(), err = document.getElementById('reveal-error'), btn = document.getElementById('reveal-btn');
    err.textContent = '';
    if (who.length < 2) { err.textContent = 'Name who is revealing.'; form.requested_by.setAttribute('aria-invalid', 'true'); return form.requested_by.focus(); }
    form.requested_by.removeAttribute('aria-invalid');
    if (!form.ack.checked) { err.textContent = 'Confirm that you understand the reveal is logged.'; return form.ack.focus(); }
    btn.setAttribute('aria-busy', 'true'); btn.disabled = true; btn.textContent = 'Revealing…';
    try { await postJSON('/api/evaluation/reveal', { requested_by: who, confirm: ev.confirm_phrase }); cache.clear(); route(); }
    catch (x) {
      err.textContent = x.message === 'Failed to fetch' ? 'The research server is not reachable. Nothing was revealed.' : x.message;
      btn.removeAttribute('aria-busy'); btn.disabled = false; btn.textContent = 'Reveal Hospital B outcomes';
    }
  });
}

function revealed(ev, fpr, au) {
  const cc = ev.methods.class_conditional, B = cc.b, A = cc.a_source_test, log = ev.reveals, last = log[log.length - 1];
  const SA = A.by_true_class.Sepsis, SB = B.by_true_class.Sepsis, d = ev.discrimination;
  const methodName = { class_conditional: 'Class-conditional (main method)', standard: 'Standard split conformal' };
  page(`
    ${pageHead({ title: 'Autopsy', tags: tag('revealed'), lead: 'Does the model\'s 90% coverage promise hold at Hospital B? Measured with the frozen model and the unchanged Hospital A thresholds.', why: 'Coverage is the safety promise of the prediction sets. If it fails for sepsis patients, the sets miss exactly the patients they exist to catch.' })}

    <div class="grid-main">
      <section class="card" aria-labelledby="bcov-h">
        <div class="card__head"><h2 id="bcov-h">Sepsis patients covered at Hospital B</h2>${tag('revealed')}</div>
        <p class="risk" style="font-size:4rem;color:var(--color-bad-text)">${pct(SB.coverage)}</p>
        <p class="lead" style="margin-top:8px">against ${pct(SA.coverage)} at Hospital A and a 90% target: a fall of <strong>${pp(SB.coverage - SA.coverage).replace('−', '')}</strong>.</p>
        <div style="margin-top:16px">${meter([{ k: 'a', v: SA.coverage, name: 'Hospital A' }, { k: 'b', v: SB.coverage, name: 'Hospital B' }], SB.ci95, ev.target_coverage)}</div>
        <ul class="legend" style="margin-top:10px"><li><span class="sw sw--b"></span>Hospital B (shaded: 95% interval ${pct(SB.ci95[0], 0)} to ${pct(SB.ci95[1], 0)})</li><li><span class="sw sw--a"></span>Hospital A</li><li><span class="sw sw--target"></span>90% target</li></ul>
        <p class="small muted" style="margin-top:12px">${int(SB.covered)} of ${int(SB.n)} Hospital B sepsis patients had "sepsis" in their prediction set, against ${int(SA.covered)} of ${int(SA.n)} at Hospital A.</p>
      </section>
      <section class="card" aria-labelledby="hide-h">
        <div class="card__head"><h2 id="hide-h">Why the overall number looks fine</h2></div>
        ${chart((W) => coverageBars([{ name: 'All patients', a: A.overall.coverage, b: B.overall.coverage }, { name: 'Sepsis patients', a: SA.coverage, b: SB.coverage }], ev.target_coverage, W))}
        <ul class="legend"><li><span class="sw sw--a"></span>Hospital A</li><li><span class="sw sw--b"></span>Hospital B</li></ul>
        <p class="small" style="margin-top:12px">Overall coverage at Hospital B is ${pct(B.overall.coverage)}, above target, only because ${pct(1 - ev.cohort.prevalence, 0)} of patients do not have sepsis. Averages can hide a failure in the group that matters most.</p>
      </section>
    </div>

    <section class="card section" aria-labelledby="meth-h">
      <div class="card__head"><h2 id="meth-h">Evaluation methodology</h2></div>
      ${kv([['Model', 'Frozen V3 baseline'], ['Prediction method', 'Class-conditional prediction sets'], ['Target coverage', pct(ev.target_coverage, 0)],
        ['Evaluation environment', `Hospital B, ${int(ev.cohort.n)} patients, ${int(ev.cohort.positives)} with sepsis`], ['Evaluation date', fmtDate(last.revealed_at)],
        ['Revealed by', esc(last.requested_by)], ['Refit on Hospital B', 'Nothing. Hospital A thresholds were used unchanged.']])}
      <div style="margin-top:12px">${techEvidence(kv([['Model version', `<code>${esc(ev.model_version)}</code>`], ['Thresholds', `<code>${esc(ev.frozen.thresholds_from)}</code>, hash <code>${esc(ev.frozen.conformal_sha256_16)}</code>`],
        ['Outcome file', `<code>${esc(ev.label_source.file)}</code>, hash <code>${esc(ev.label_source.sha256_16)}</code>`], ['Follows ledger entry', `${ev.follows_ledger_entry.entry_id}, hash <code>${esc(ev.follows_ledger_entry.content_sha256.slice(0, 16))}</code>`],
        ['Revealed at', fmtDate(ev.revealed_at, true)], ['Results', '<code>results/evaluation_b_v3.json</code>']]), 'hospital_b_evaluation', ev)}</div>
    </section>

    <div class="stack section">
      <section class="card" aria-labelledby="mc-h">
        <div class="card__head"><h2 id="mc-h">Method comparison</h2></div>
        <div class="table-wrap"><table class="table table--stack"><thead><tr><th>Method</th><th class="num">Sepsis covered</th><th class="num">No-sepsis covered</th><th class="num">All covered</th><th class="num">Set size</th></tr></thead>
          <tbody>${Object.entries(ev.methods).sort(([k]) => (k === 'class_conditional' ? -1 : 1)).map(([k, m]) => `<tr${k === 'class_conditional' ? ' data-lead' : ''}>
            <td>${methodName[k] || esc(k)}</td>
            <td data-k="Sepsis covered" class="num">${pct(m.b.by_true_class.Sepsis.coverage)}<span class="sub">A ${pct(m.a_source_test.by_true_class.Sepsis.coverage)}</span></td>
            <td data-k="No-sepsis covered" class="num">${pct(m.b.by_true_class['No Sepsis'].coverage)}</td>
            <td data-k="All covered" class="num">${pct(m.b.overall.coverage)}<span class="sub">A ${pct(m.a_source_test.overall.coverage)}</span></td>
            <td data-k="Set size" class="num">${m.b.avg_set_size.toFixed(2)}</td></tr>`).join('')}</tbody></table></div>
        <p class="small muted" style="margin-top:8px">Hospital B values, with Hospital A underneath. Set size is the average number of outcomes per set (1 or 2).</p>
      </section>
      <section class="card" aria-labelledby="disc-h">
        <div class="card__head"><h2 id="disc-h">How well the model ranks patients</h2></div>
        <div class="table-wrap"><table class="table table--stack"><thead><tr><th>Measure</th><th class="num">Hospital A</th><th class="num">Hospital B</th></tr></thead>
          <tbody>
            <tr><td>AUROC</td><td data-k="Hospital A" class="num">${d.a_source_test.auroc?.toFixed(3) ?? 'not computed'}</td><td data-k="Hospital B" class="num">${d.b.auroc.toFixed(3)}</td></tr>
            <tr><td>AUPRC</td><td data-k="Hospital A" class="num">${d.a_source_test.auprc?.toFixed(3) ?? 'not computed'}</td><td data-k="Hospital B" class="num">${d.b.auprc.toFixed(3)}</td></tr>
            <tr><td>Sepsis rate at hour 6</td><td data-k="Hospital A" class="num">${pct(d.a_source_test.prevalence, 2)}</td><td data-k="Hospital B" class="num">${pct(d.b.observed_rate, 2)}</td></tr>
            <tr><td>Mean estimated risk</td><td data-k="Hospital A" class="num muted">not stored</td><td data-k="Hospital B" class="num">${pct(d.b.mean_predicted, 2)}</td></tr>
          </tbody></table></div>
        <p class="small muted" style="margin-top:8px">AUROC of 0.5 is chance and 1.0 is perfect. Ranking also weakens at Hospital B.</p>
      </section>
    </div>

    <section class="card section" aria-labelledby="bsub-h">
      <div class="card__head"><div><h2 id="bsub-h">Coverage by subgroup at Hospital B</h2><p>All patients and sepsis patients covered in each group, with 95% intervals. Groups under 10 patients, or under 10 sepsis patients, are suppressed.</p></div></div>
      ${longTable('<thead><tr><th>Group</th><th class="num">Patients</th><th class="num">Coverage</th><th class="num">Sepsis patients</th><th class="num">Sepsis covered</th></tr></thead>',
      ev.subgroups.map((g) => g.suppressed ? `<tr><td>${esc(g.dimension)}: ${esc(g.level)}</td><td colspan="4" class="muted">suppressed, under 10 patients</td></tr>` : `<tr>
        <td>${esc(g.dimension)}: ${esc(g.level)}</td><td data-k="Patients" class="num">${int(g.n)}</td>
        <td data-k="Coverage" class="num">${pct(g.coverage)}<span class="sub">${pct(g.ci95[0], 0)} to ${pct(g.ci95[1], 0)}</span></td>
        <td data-k="Sepsis patients" class="num">${g.sepsis_n == null ? 'under 10' : int(g.sepsis_n)}</td>
        <td data-k="Sepsis covered" class="num">${g.sepsis_coverage == null ? 'suppressed' : `${pct(g.sepsis_coverage, 0)}<span class="sub">${pct(g.sepsis_ci95[0], 0)} to ${pct(g.sepsis_ci95[1], 0)}</span>`}</td></tr>`), { name: 'hospital_b_subgroup_coverage', data: ev.subgroups, label: 'groups' })}
    </section>

    ${autopsySection(au, fpr)}

    <section class="card section" aria-labelledby="log-h">
      <div class="card__head"><div><h2 id="log-h">Reveal log</h2><p>Permanent and append-only. ${log.length} ${log.length === 1 ? 'reveal' : 'reveals'} so far.</p></div></div>
      <ol class="ledger">${log.map((r) => `<li>${tag('b', 'Logged reveal')}<div><p><strong>${esc(r.requested_by)}</strong> on ${fmtDate(r.revealed_at, true)}</p><p class="meta">After the outcome-blind warnings were sealed.</p></div></li>`).join('')}</ol>
      <div style="margin-top:12px">${techEvidence(log.map((r) => kv([['Reveal', String(r.reveal_id)], ['Results hash', `<code>${esc(r.results_sha256)}</code>`], ['Thresholds hash', `<code>${esc(r.conformal_sha256_16)}</code>`], ['Outcome file hash', `<code>${esc(r.label_source.sha256_16)}</code>`], ['After ledger entry', String(r.follows_ledger_entry.entry_id)]])).join(''), 'reveal_log', log)}</div>
    </section>
    ${nextUp('#/twin', 'Digital twin', 'Test the autopsy method itself in synthetic hospitals where the true cause is known.')}`);
}

function autopsySection(au, fpr) {
  const obsEss = fpr.overlap?.by_group?.observation_pattern;
  if (!au || au.state !== 'MEASURED') {
    return `<section class="card section"><div class="card__head"><h2>Why did coverage change?</h2>${tag('pending')}</div>
      <p class="small muted">The coverage autopsy has not been computed yet.${obsEss ? ` Before the reveal, reweighting on testing patterns kept only ${Math.round(obsEss.ess)} effective Hospital A patients, so that part may be reported as not estimable.` : ''}</p></section>`;
  }
  const m = au.metrics.sepsis, ci = m.ci95;
  const max = Math.max(0.3, Math.abs(m.change) * 1.25);
  const rows = [
    { name: 'Measured change', value: m.change, ci: ci.change, cls: 'c-bar-b' },
    { name: 'Patient mix alone', value: m.estimable.case_mix_alone ? m.case_mix_alone : null, ci: ci.case_mix_alone },
    { name: 'Patient mix (both orders)', value: m.estimable.case_mix ? m.average.case_mix : null, ci: ci.case_mix },
    { name: 'Testing patterns', value: m.estimable.pattern ? m.average.pattern : null, ci: ci.pattern },
    { name: 'Unexplained (residual)', value: m.estimable.residual ? m.average.residual : null, ci: ci.residual },
  ];
  const span = (k) => (ci[k] ? `${pp(ci[k][0])} to ${pp(ci[k][1])}` : '');
  const gateName = { case_mix: 'Patient mix', pattern: 'Testing patterns', both: 'Both together' };
  const gates = ['case_mix', 'pattern', 'both'].map((k) => {
    const s = au.metrics.sepsis.reweighted[k], o = au.metrics.overall.reweighted[k];
    const passS = !au.metrics.sepsis.gate_failures[k], passO = !au.metrics.overall.gate_failures[k];
    return `<tr><td>${gateName[k]}</td><td data-k="All patients" class="num">${o.ess.toFixed(0)} of ${int(o.n)} ${passO ? tag('good', 'Pass') : tag('bad', 'Fail')}</td>
      <td data-k="Sepsis patients" class="num">${s.ess.toFixed(1)} of ${int(s.n)} ${passS ? tag('good', 'Pass') : tag('bad', 'Fail')}</td><td data-k="B outside A's range" class="num">${pct(o.b_outside_support, 0)}</td></tr>`;
  }).join('');
  const om = au.metrics.overall;
  return `<section class="card section" aria-labelledby="autopsy-h">
    <div class="card__head"><div><h2 id="autopsy-h">Why did coverage change?</h2><p>Each part gets a number only if the data overlap enough to support it. Otherwise it is marked not estimable rather than guessed.</p></div>${tag('revealed')}</div>
    ${chart((W) => zeroBars(rows, max, W))}
    <p class="small" style="margin-top:16px">${m.estimable.case_mix_alone
      ? `Reweighting Hospital A's ${m.a_n} sepsis patients to Hospital B's patient mix moves their coverage by ${pp(m.case_mix_alone)} (${span('case_mix_alone')}), so <strong>patient mix does not explain the drop</strong>. Whether testing patterns do cannot be measured: ${pct(m.reweighted.pattern.b_outside_support, 0)} of Hospital B patients have recording patterns no Hospital A patient shares.`
      : 'The reweightings needed to attribute this change fail the overlap checks, so no part of it is attributed.'}</p>
    <div class="stack stack--s" style="margin-top:16px">
      ${evidence('All patients (not only sepsis)', `<p>Coverage went from ${pct(om.cov_a)} at Hospital A to ${pct(om.cov_b)} at Hospital B (${pp(om.change)}).</p>${chart((W) => zeroBars([
        { name: 'Measured change', value: om.change, ci: om.ci95.change, cls: 'c-bar-b' }, { name: 'Patient mix alone', value: om.estimable.case_mix_alone ? om.case_mix_alone : null, ci: om.ci95.case_mix_alone },
        { name: 'Patient mix (both orders)', value: om.estimable.case_mix ? om.average.case_mix : null, ci: om.ci95.case_mix }, { name: 'Testing patterns', value: om.estimable.pattern ? om.average.pattern : null, ci: om.ci95.pattern },
        { name: 'Unexplained (residual)', value: om.estimable.residual ? om.average.residual : null, ci: om.ci95.residual }], Math.max(0.2, Math.abs(om.change) * 1.5), W))}`)}
      ${evidence('Overlap checks (fixed before the analysis ran)', `<div class="table-wrap"><table class="table table--stack"><thead><tr><th>Reweighting on</th><th class="num">All patients</th><th class="num">Sepsis patients</th><th class="num">B outside A's range</th></tr></thead><tbody>${gates}</tbody></table></div>
        <p>Effective Hospital A patients left after reweighting. A part passes with at least ${pct(au.gates.min_ess_fraction, 0)} of the patients and at least ${au.gates.min_ess} effective patients (${au.gates.min_ess_sepsis} for sepsis), with at most ${pct(au.gates.max_b_outside_support, 0)} of Hospital B outside Hospital A's range.</p>`)}
      ${evidence('Method, assumptions and changes after the first run', `<p>Hospital A's held-out patients are reweighted to resemble Hospital B on patient mix, on testing patterns, and on both, in both orders. Intervals come from ${au.n_boot} patient bootstrap draws. This is attribution under assumptions, not causal proof.</p>${bullets([...au.warnings, ...(au.post_hoc || [])])}`)}
      ${techEvidence(kv([['Model version', `<code>${esc(au.model_version)}</code>`], ['Bootstrap draws', String(au.n_boot)], ['Run', fmtDate(au.created_at, true)], ['Source', '<code>results/autopsy_v3.json</code>']]), 'coverage_autopsy', au)}
    </div>
  </section>`;
}

// ================================================================ DIGITAL TWIN (synthetic)
const KNOBS = {
  severity_shift: { short: 'sev', label: 'How much sicker Hospital T is', fmt: (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)} SD`, note: 'Shifts patient severity at Hospital T, in standard deviations.', step: 0.05 },
  testing_rate: { short: 'rate', label: 'Lactate testing at Hospital T', fmt: (v) => pct(v, 0), note: 'Share of patients tested by hour 6. Hospital S tests 50%.', step: 0.05 },
  testing_follows_severity: { short: 'fol', label: 'Testing aimed at the sickest', fmt: (v) => v.toFixed(2), note: '0 tests at random; higher values test the sickest first.', step: 0.1 },
  hidden_shift: { short: 'hid', label: 'Hidden risk factor', fmt: (v) => `+${v.toFixed(2)} SD`, note: 'Raises true risk but is never recorded, so no feature can reveal it.', step: 0.05 },
};
let twinState = null, twinTimer = null;

async function twin(params) {
  main.innerHTML = skeleton(['6rem', '26rem']);
  let setup;
  try { setup = await api('/api/twin'); } catch (e) { return errorView(e, () => twin(params)); }
  const knobs = {};
  for (const [k, m] of Object.entries(KNOBS)) {
    const v = Number(params.get(m.short)), [lo, hi] = setup.bounds[k];
    knobs[k] = params.has(m.short) && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : setup.defaults[k];
  }
  const seed = Math.min(1000, Math.max(1, Number(params.get('seed')) || 1));
  twinState = { setup, knobs, seed };
  page(`
    ${pageHead({ title: 'Digital twin', tags: tag('synth'), lead: 'Two made-up hospitals, S and T, where we choose what changes. Because the true cause is known, the autopsy method can be graded against the right answer.', why: 'On real data the cause of a coverage drop is unknown. A method should first prove it can find a cause we planted on purpose, and refuse when it cannot.' })}
    <div class="note note--synth">${icon('flask')}<p><strong>Synthetic simulation — no real patient records are used.</strong></p></div>
    <div class="grid-main section" style="margin-top:24px">
      <section class="card card--synth" aria-labelledby="twin-res-h" id="twin-results" aria-live="polite"><div class="skel" style="--h:22rem"></div></section>
      <section class="card" aria-labelledby="ctl-h">
        <div class="card__head"><h2 id="ctl-h">Set up Hospital T</h2></div>
        <div class="form">
          <div><span class="small strong">Scenarios</span><div class="presets" role="group" aria-label="Scenario presets" style="margin-top:8px">${setup.presets.map((p) => `<button type="button" class="btn btn--chip" data-preset="${esc(p.id)}" aria-pressed="false">${esc(p.label)}</button>`).join('')}</div></div>
          ${Object.entries(KNOBS).map(([k, m]) => { const [lo, hi] = setup.bounds[k]; return `
          <div class="slider-field">
            <div class="slider-field__top"><label for="k-${k}">${m.label}</label><output id="o-${k}" for="k-${k}">${m.fmt(knobs[k])}</output></div>
            <input type="range" class="slider" id="k-${k}" data-k="${k}" min="${lo}" max="${hi}" step="${m.step}" value="${knobs[k]}" aria-describedby="n-${k}">
            <p class="small muted" id="n-${k}">${m.note}</p>
          </div>`; }).join('')}
          <div class="section__head" style="margin:0"><p class="small muted">Sample <span id="seed-v">${seed}</span>, 6,000 patients per hospital</p>
            <button type="button" class="btn" id="reseed">Draw a new sample</button></div>
        </div>
      </section>
    </div>
    <div class="section stack stack--s">${evidence('Research methodology', `<p>Every number on this page is simulated and is never mixed with the real Hospital A and B results. Each world simulates 200,000 patients to compute the true coverage change and its true parts. The autopsy method then sees only a 6,000-patient sample per hospital, exactly as it would with real data, and its estimates are compared with the truth.</p>
      ${bullets(['The risk model here is a synthetic model, not V3.', 'Prediction sets: class-conditional, alpha 0.10, calibrated at Hospital S.', 'The same overlap checks as the real autopsy decide when an estimate is allowed.', 'Presets were graded against the known truth in the project tests.'])}
`)}
      ${techEvidence(kv([['Code', '<code>twin_v3.py</code>'], ['Tests', '<code>test_twin_v3.py</code>'], ['Simulated patients per world (truth)', '200,000'], ['Sample per hospital (estimator)', '6,000']]), 'twin_setup', setup)}</div>
    ${nextUp('#/passport', 'Passport', 'See which repairs restore coverage on held-out patients, and the full safety record.')}`);
  document.querySelectorAll('.slider').forEach((el) => el.addEventListener('input', () => {
    twinState.knobs[el.dataset.k] = Number(el.value);
    document.getElementById(`o-${el.dataset.k}`).textContent = KNOBS[el.dataset.k].fmt(Number(el.value));
    markPreset(); scheduleTwin();
  }));
  document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => {
    Object.assign(twinState.knobs, setup.presets.find((p) => p.id === b.dataset.preset).knobs);
    for (const k of Object.keys(KNOBS)) { document.getElementById(`k-${k}`).value = twinState.knobs[k]; document.getElementById(`o-${k}`).textContent = KNOBS[k].fmt(twinState.knobs[k]); }
    markPreset(); runTwin();
  }));
  document.getElementById('reseed').addEventListener('click', () => { twinState.seed = (twinState.seed % 1000) + 1; document.getElementById('seed-v').textContent = twinState.seed; runTwin(); });
  markPreset(); runTwin();
}

function markPreset() {
  const s = twinState;
  document.querySelectorAll('[data-preset]').forEach((b) => {
    const p = s.setup.presets.find((x) => x.id === b.dataset.preset);
    const on = Object.keys(KNOBS).every((k) => Math.abs((p.knobs[k] ?? s.setup.defaults[k]) - s.knobs[k]) < 1e-9);
    b.setAttribute('aria-pressed', String(on));
  });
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
    const body = await postJSON('/api/twin/scenario', { knobs: s.knobs, seed: s.seed });
    if (s.pending === ask) { box.innerHTML = twinResult(body); mountCharts(box); }
  } catch (e) {
    box.innerHTML = `<p class="form-error" role="alert">${esc(e.message === 'Failed to fetch' ? 'The research server is not reachable.' : e.message)}</p>`;
  }
  box.removeAttribute('aria-busy');
}

function twinResult(r) {
  const o = r.oracle, e = r.estimate;
  const max = Math.max(0.05, ...['case_mix', 'pattern', 'residual'].map((k) => Math.abs(o.average[k])), Math.abs(o.change), Math.abs(e.change)) * 1.15;
  const parts = [['Change in coverage', 'change', o.change, e.change], ['Patient mix alone', 'case_mix_alone', o.case_mix_alone, e.case_mix_alone],
    ['Patient mix (both orders)', 'case_mix', o.average.case_mix, e.average.case_mix], ['Testing pattern', 'pattern', o.average.pattern, e.average.pattern],
    ['Hidden cause (residual)', 'residual', o.average.residual, e.average.residual]];
  const ok = (k) => k === 'change' || e.estimable[k];
  const fails = Object.values(e.gate_failures || {}).flat();
  return `
    <div class="card__head"><h2 id="twin-res-h">Known truth beside the estimate</h2>${tag('synth', 'Synthetic')}</div>
    <span class="kpi__label">Sepsis patients covered, Hospital S to Hospital T</span>
    <p class="risk" style="color:var(--color-synth)">${pct(o.cov_s)} to ${pct(o.cov_t)}</p>
    <p class="small muted" style="margin-top:6px">True change ${pp(o.change)}. The estimator sees a sample with ${int(r.sample.sepsis_s)} and ${int(r.sample.sepsis_t)} sepsis patients.</p>
    <ul class="legend" style="margin-top:16px"><li><span class="sw sw--syn"></span>Estimate from the sample</li><li><span class="sw sw--truth"></span>Known truth</li></ul>
    ${chart((W) => zeroBars(parts.map(([name, k, t, est]) => ({ name, cls: 'c-syn', value: ok(k) ? est : null, value2: t, label: ok(k) ? `${pp(est)} (truth ${pp(t)})` : `truth ${pp(t)}` })), max, W, 140))}
    <div class="note ${fails.length ? 'note--caution' : 'note--synth'}" style="margin-top:16px">${icon(fails.length ? 'alert' : 'check')}<p>${fails.length
      ? `The overlap checks refuse here: ${esc(fails[0])}. The truth exists, but the method is not allowed to claim it, just as it refused on the real data.`
      : `Differences from the truth within about ±${(r.noise_2se * 100).toFixed(0)} pts are sampling noise at this sample size.`}</p></div>
    <div style="margin-top:12px">${evidence('All numbers', `<div class="table-wrap"><table class="table table--stack"><thead><tr><th>Part</th><th class="num">Truth</th><th class="num">Estimate</th><th class="num">Error</th></tr></thead><tbody>
      ${parts.map(([name, k, t, est]) => `<tr><td>${name}</td><td data-k="Truth" class="num">${pp(t)}</td><td data-k="Estimate" class="num">${ok(k) ? pp(est) : 'not estimable'}</td><td data-k="Error" class="num">${k === 'change' || !ok(k) ? '' : pp(est - t)}</td></tr>`).join('')}
      </tbody></table></div><p>Truth from ${int(o.n)} simulated patients per world.</p><div class="actions" style="margin:0">${downloadBtn('twin_scenario', r, 'Download this scenario (JSON)')}</div>`)}</div>`;
}

// ================================================================ PASSPORT (repairs + safety record)
async function passportScreen() {
  main.innerHTML = skeleton(['6rem', '20rem', '16rem']);
  let rp, pj;
  try { [rp, pj] = await Promise.all([api('/api/repairs'), api('/api/passport')]); }
  catch (e) { return errorView(e, passportScreen); }
  const order = ['class_conditional', 'local_recalibration', 'mondrian_labs', 'weighted', 'standard'];
  const NAME = { class_conditional: 'Current method (class-conditional, Hospital A)', local_recalibration: 'Recalibrate with Hospital B patients', mondrian_labs: 'Separate thresholds per lab-testing group', weighted: 'Weight Hospital A toward Hospital B', standard: 'Standard split conformal' };
  const verdict = (k, m) => {
    if (!m.run) return tag('caution', 'Required condition not met');
    if (k === 'class_conditional') return tag('primary', 'Current baseline');
    if (m.fallback) return tag('caution', 'Improvement not trusted');
    return m.vs_current?.improves ? tag('good', 'Improves on held-out data') : tag('', 'No improvement');
  };
  const ok = rp.state === 'MEASURED';
  const fb = ok ? rp.methods.mondrian_labs?.fallback : null;
  const lr = ok ? rp.methods.local_recalibration : null;
  const CHECK = { PASSED: ['good', 'Passed'], MEASURED: ['primary', 'Measured'], SYNTHETIC: ['synth', 'Synthetic'] };
  const runRows = ok ? order.filter((k) => rp.methods[k].run) : [];
  const covChart = (W) => {
    const L = labelCol(W, 290), R = 60, rowH = 40, top = 22, H = top + runRows.length * rowH + 4, x = (v) => L + v * (W - L - R), out = [];
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => out.push(`<line class="c-grid" x1="${x(t)}" x2="${x(t)}" y1="${top - 6}" y2="${H}"/>`, `<text x="${x(t)}" y="${top - 10}" text-anchor="middle">${pct(t, 0)}</text>`));
    runRows.forEach((k, i) => {
      const s = rp.methods[k].eval.by_true_class.Sepsis, y = top + i * rowH + rowH / 2;
      out.push(`<text class="c-label" x="0" y="${y + 4}">${esc(NAME[k])}</text>`,
        `<rect class="${k === 'class_conditional' ? 'c-truth' : rp.methods[k].fallback ? 'c-caution' : rp.methods[k].vs_current?.improves ? 'c-good' : 'c-bad'}" x="${x(0)}" y="${y - 9}" width="${x(s.coverage) - x(0)}" height="18" rx="4"/>`,
        `<line stroke="var(--color-ink)" stroke-width="1.5" x1="${x(s.ci95[0])}" x2="${x(s.ci95[1])}" y1="${y}" y2="${y}"/>`,
        `<text class="c-val" x="${W}" y="${y + 4}" text-anchor="end">${pct(s.coverage, 0)}</text>`);
    });
    out.push(`<line class="c-target" x1="${x(0.9)}" x2="${x(0.9)}" y1="${top - 4}" y2="${H}"/>`);
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Sepsis coverage on held-out Hospital B patients: ${runRows.map((k) => `${NAME[k]} ${pct(rp.methods[k].eval.by_true_class.Sepsis.coverage)}`).join('; ')}">${out.join('')}</svg>`;
  };
  const rows = ok ? order.map((k) => {
    const m = rp.methods[k];
    if (!m.run) return `<tr><td>${esc(NAME[k])}<span class="sub">Not evaluated: overlap too weak (effective ${m.gate.ess.toFixed(0)} of ${int(m.gate.n)} Hospital A patients)</span></td><td colspan="4" class="muted small">not run</td><td data-k="Verdict">${verdict(k, m)}</td></tr>`;
    const e = m.eval, s = e.by_true_class.Sepsis, v = m.vs_current;
    return `<tr${k === 'class_conditional' ? ' data-lead' : ''}><td>${esc(NAME[k])}</td>
      <td data-k="Sepsis covered" class="num">${pct(s.coverage)}<span class="sub">${pct(s.ci95[0], 0)} to ${pct(s.ci95[1], 0)}</span></td>
      <td data-k="All covered" class="num">${pct(e.overall.coverage)}</td>
      <td data-k="Both-outcome answers" class="num">${pct(e.state_rates['{Both}'], 0)}</td>
      <td data-k="Gain vs current" class="num">${v ? `${pp(v.gain)}<span class="sub">${pp(v.ci95[0])} to ${pp(v.ci95[1])}</span>` : ''}</td>
      <td data-k="Verdict">${verdict(k, m)}</td></tr>`;
  }).join('') : '';
  page(`
    ${pageHead({ title: 'Repair and safety passport', tags: ok ? tag('revealed') : tag('pending'), lead: 'Can coverage be restored at Hospital B, and what is the complete record of what was tested?', why: 'A failure is only useful if it comes with evidence of what fixes it, what that fix costs, and what is still unknown.' })}
    ${ok ? `
    <div class="kpis" style="margin-bottom:24px">
      <div class="card kpi"><span class="kpi__label">Current method, sepsis patients covered</span><span class="kpi__value kpi__value--bad">${pct(rp.methods.class_conditional.eval.by_true_class.Sepsis.coverage)}</span><span class="kpi__note">Held-out Hospital B, target 90%. ${int(rp.split.evaluation_sepsis)} sepsis patients.</span></div>
      ${lr?.run ? `<div class="card kpi"><span class="kpi__label">Best repair: recalibrate with Hospital B</span><span class="kpi__value kpi__value--good">${pp(lr.vs_current.gain)}</span><span class="kpi__note">95% interval ${pp(lr.vs_current.ci95[0])} to ${pp(lr.vs_current.ci95[1])}, on held-out patients.</span></div>
      <div class="card kpi"><span class="kpi__label">Cost of that repair</span><span class="kpi__value">${pct(lr.eval.state_rates['{Both}'], 0)}</span><span class="kpi__note">of its answers say "both outcomes possible".</span></div>` : ''}
      <div class="card kpi"><span class="kpi__label">Safety checks completed</span><span class="kpi__value">${pj.stages.length - pj.not_run.length} of ${pj.stages.length}</span><span class="kpi__note">Each check is listed below with its result.</span></div>
    </div>
    <section class="card" aria-labelledby="rep-h">
      <div class="card__head"><div><h2 id="rep-h">Repairs, graded on held-out Hospital B patients</h2><p>${int(rp.split.evaluation_n)} patients, ${int(rp.split.evaluation_sepsis)} with sepsis, never used to fit anything. Bars show sepsis coverage with 95% intervals.</p></div></div>
      ${chart(covChart)}
      <ul class="legend" style="margin-top:8px"><li><span class="sw sw--truth"></span>Current baseline</li><li><span class="sw sw--good"></span>Improves on held-out data</li><li><span class="sw sw--caution"></span>Improvement not trusted</li><li><span class="sw sw--bad"></span>No improvement</li><li><span class="sw sw--target"></span>90% target</li></ul>
      <div class="table-wrap" style="margin-top:16px"><table class="table table--stack"><thead><tr><th>Repair</th><th class="num">Sepsis covered</th><th class="num">All covered</th><th class="num">"Both" answers</th><th class="num">Gain vs current</th><th>Verdict</th></tr></thead><tbody>${rows}</tbody></table></div>
    </section>
    <div class="grid-2 section">
      <div class="note note--caution">${icon('info')}<div><p><strong>What the repairs cost.</strong> Coverage comes back mainly by answering "both outcomes possible" for most patients. Recalibration also needs labelled Hospital B patients first; this test used ${int(rp.split.adaptation_n)}, ${int(rp.split.adaptation_sepsis)} of them with sepsis.</p></div></div>
      ${fb ? `<div class="note note--caution">${icon('alert')}<div><p><strong>Why the lab-group repair is not trusted.</strong> ${pct(fb.eval_sepsis_share_in_fallback, 0)} of its sepsis patients sit in groups where Hospital A had too few sepsis patients to set a threshold, so sepsis is always included there. In the one properly calibrated group it covers ${pct(fb.calibrated_groups_coverage.mondrian, 0)} of sepsis patients against ${pct(fb.calibrated_groups_coverage.class_conditional, 0)} for the current method.</p></div></div>` : ''}
    </div>
    <div class="section">${techEvidence(kv([['Model version', `<code>${esc(rp.model_version)}</code>`], ['Metric', 'Coverage at alpha 0.10, ICU hour 6'], ['Held-out split', `fixed seed; ${int(rp.split.adaptation_n)} adaptation and ${int(rp.split.evaluation_n)} evaluation patients`], ['Run', fmtDate(rp.created_at, true)], ['Source', '<code>results/repairs_v3.json</code>']]), 'repair_comparison', rp)}</div>`
    : `<div class="note note--hidden">${icon('lock')}<p>${esc(rp.note || 'Repairs are graded on Hospital B outcomes and are not available yet.')}</p></div>`}

    <section class="section" aria-labelledby="pp-h">
      <div class="section__head"><h2 id="pp-h">AI safety passport</h2><p>A reviewable record of what was tested, what changed and what is still unknown.</p></div>
      <div class="grid-main">
        <section class="card" aria-labelledby="found-h">
          <div class="card__head"><h3 id="found-h">Key conclusions</h3>${pj.not_run.length ? tag('pending', `${pj.not_run.length} checks not run`) : tag('measured', 'All checks complete')}</div>
          <ol class="numbered" style="font-size:var(--text-md)">${pj.conclusions.map((c) => `<li>${esc(c)}</li>`).join('')}</ol>
        </section>
        <div class="stack">
          <section class="card" aria-labelledby="chk-h">
            <div class="card__head"><h3 id="chk-h">Safety checks</h3></div>
            <ul class="checks">${pj.stages.map((s) => { const [tone, label] = CHECK[s.state] || ['caution', s.state.toLowerCase()]; return `<li><span>${esc(s.stage)}</span>${tag(tone, label)}</li>`; }).join('')}
              ${pj.not_run.map((s) => `<li><span>${esc(typeof s === 'string' ? s : s.stage || JSON.stringify(s))}</span>${tag('caution', 'Not run')}</li>`).join('')}</ul>
          </section>
          <section class="card" aria-labelledby="exp-h">
            <div class="card__head"><h3 id="exp-h">Export the passport</h3></div>
            <div class="presets"><a class="btn btn--primary" href="${apiUrl('/api/passport?format=pdf')}" download>${icon('download')}Download PDF</a>
              <a class="btn" href="${apiUrl('/api/passport?format=json')}" download="trustport_safety_passport.json">Download JSON</a></div>
          </section>
        </div>
      </div>
      <div class="grid-2" style="margin-top:24px">
        <section class="card" aria-labelledby="risk-h"><div class="card__head"><h3 id="risk-h">Unresolved risks</h3></div>${bullets(pj.unresolved_risks)}</section>
        <section class="card" aria-labelledby="lim-h"><div class="card__head"><h3 id="lim-h">Limitations</h3></div>${bullets(pj.limitations)}<p class="small strong" style="margin-top:12px">${esc(pj.research_only)}</p></section>
      </div>
      <div style="margin-top:16px">${techEvidence(kv([['Passport version', esc(pj.passport_version)], ['Built', fmtDate(pj.generated_at, true)], ['Model', `<code>${esc(pj.model.version || pj.model.id)}</code>`],
        ...Object.entries(pj.provenance.files).map(([f, h]) => [f, `<code>${esc(h.slice(0, 24))}</code>`])], true), 'safety_passport', pj)}</div>
    </section>
    ${nextUp('#/mission', 'Mission control', 'Return to the overview of the whole investigation.')}`);
}

// ================================================================ pending stages
async function pending(name) {
  let stage;
  try { stage = (await api('/api/pipeline')).find((s) => s.stage === 3); } catch (e) { return errorView(e, () => pending(name)); }
  page(`${pageHead({ title: stage.title, tags: tag('pending'), lead: esc(stage.question) })}
    <div class="note">${icon('info')}<div><p><strong>Nothing to show yet.</strong> This page stays empty until its stage has real results. It never shows placeholder numbers.</p>
      <p><a href="#/mission">Back to mission control</a></p></div></div>`);
}

// ================================================================ router
function route() {
  ++patientRequest; patientObserver?.disconnect(); replayState = null;
  cache.clear(); charts.clear(); downloads.clear();  // each screen loads fresh state, so a reveal elsewhere shows up without a reload
  const [path, query = ''] = location.hash.replace(/^#/, '').split('?');
  const parts = path.split('/').filter(Boolean);
  const params = new URLSearchParams(query);
  const screen = parts[0] || 'home';
  document.querySelectorAll('[data-nav]').forEach((a) => {
    if (a.dataset.nav === screen) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  window.scrollTo({ top: 0, behavior: 'instant' });  // also cancels a smooth scroll still running from the last page
  if (screen === 'mission') return mission();
  if (screen === 'patient') return patient(parts[1] ? decodeURIComponent(parts[1]) : null, params);
  if (screen === 'fingerprint') return fingerprint();
  if (screen === 'autopsy') return autopsy();
  if (screen === 'twin') return twin(params);
  if (screen === 'passport') return passportScreen();
  return home(parts[1]);
}

window.addEventListener('hashchange', route);
route();
