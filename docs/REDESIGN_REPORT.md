# TRUSTPORT AI website redesign report

Branch: `redesign`. Nothing here changes the model, thresholds, calibration, patient splits, feature
transformations or any result file. `main` (and GitHub) still hold the original website until this branch is approved.

## 1. Audit of the original website

| Area | What was there | Problem for a first-time visitor |
|---|---|---|
| Stack | Plain HTML, CSS and JS served by FastAPI from `frontend/`; no build step; 17 API routes | Fine, kept as is |
| Landing | Mission control was the home page; 8 dense stage records first | No hook, no plain-language story |
| Navigation | Top bar with a permanent "Research only. Not for patient care." note | Repeated disclaimer took space on every screen |
| Developer text | File paths (`results/*.json`, `v3_gpu/...`), Python file names, hashes, raw UTC timestamps, config strings | Read like an ML dashboard; judges had to decode it |
| Typography | Monospace for every number, dark console theme | Code-like, hard to read on projectors |
| Tables | Many dense tables with little interpretation | Findings had to be dug out |
| Charts | Patient chart, meters and stacked bars only | Hospital differences shown as tables, not visuals |
| Interpretation | Few "why it matters" cues; no "what next" | Visitors did not know where to go next |

## 2. Feature-preservation checklist

Every item was checked in the browser or by the test suite after the redesign.

| Feature | Where now | Status |
|---|---|---|
| V3 model functionality (replay, sets, prediction API) | Patient, `/api/predict` | Kept, unchanged |
| V5 (and V4) research kept separate | Mission control, "Separate research models" | Kept, never compared with V3 |
| Patient selectors, Hospital A and B groups | Patient | Kept |
| ICU-hour navigation (slider, prev/next, chart click, URL `?h=`) | Patient | Kept, tested |
| Prediction timeline, vital-sign and lab observation heatmap | Patient | Kept, clearer legend and validated-hour band |
| Prediction sets, class-conditional vs standard toggle | Patient | Kept (A-07: {Sepsis} vs empty set, tested) |
| "Why this output" status (no explanation method run) | Patient | Kept |
| Hospital fingerprint, domain classifier, overlap (ESS) | Fingerprint | Kept, summary cards added |
| Testing patterns (all 34 signals) | Fingerprint | Kept, now a dumbbell chart |
| Case mix (standardised differences) | Fingerprint | Kept, now a diverging bar chart plus table |
| Prediction-set distribution | Fingerprint | Kept |
| Risk score distribution (histogram) | Fingerprint | New view of existing data |
| Subgroup analysis | Fingerprint | Kept |
| Outcome-hiding mechanism and wording | Fingerprint, Patient, Autopsy gate | Kept, calm "locked" styling |
| Warning ledger (warnings, cautions, hash) | Fingerprint | Kept; hash in Technical evidence |
| Outcome reveal form (name, acknowledgement, logged) | Autopsy (before reveal) | Kept, checked on a sandbox copy |
| Coverage overall, by outcome, by subgroup, with CIs | Autopsy | Kept |
| Hospital A/B ranking metrics | Autopsy | Kept |
| Method comparison | Autopsy | Kept |
| Coverage autopsy, gates, not-estimable parts, post-hoc notes | Autopsy | Kept, now a chart |
| Reveal log | Autopsy | Kept |
| Digital twin presets, sliders, seed, truth vs estimate, error | Digital twin | Kept, active preset highlighted |
| Repair comparison, held-out results, verdicts, failed gate | Passport | Kept, chart added |
| Passport conclusions, risks, limitations, provenance, PDF/JSON export | Passport | Kept |
| Every backend route and result file | Backend | Unchanged; 2 deployment settings added |

## 3. HCI redesign specification

**Information architecture.** A new Home page (`#/`) tells the story: hero, what TRUSTPORT AI is, how it works (3 stages), the 5 investigation views, key findings (live from the API), and research integrity. Mission control moved to `#/mission`. Every screen follows the same pattern:
- a title;
- a lead sentence ("what am I looking at");
- a "Why it matters" line;
- content with the main finding first;
- an "Explore next" card at the bottom.

**Progressive disclosure.** File paths, hashes, model version strings, exact timestamps and code names now sit in collapsed "Technical evidence" sections. Nothing was deleted: provenance is one click away on every screen.

**Colour system (chosen, not prescribed).**
- **Light paper surfaces** for reading and charts. Light themes survive projectors and bright judging rooms, and they match scientific publishing conventions.
- **One deep navy and plasma-red band** for the hero only. That is where the bloodstream visual needs contrast.
- **Each colour means one thing everywhere:**

| Role | Colour | Why |
|---|---|---|
| Actions, links | Deep teal | Calm and clinical; 5:1+ contrast on white |
| Hospital A | Blue | Blue/orange pair stays distinct for the common colour-vision deficiencies |
| Hospital B | Orange | as above |
| Meets target / improves | Green | Paired with text labels, never colour alone |
| Below target / fails | Red | Used sparingly, so it keeps its weight |
| Validated hour / caution | Amber | Warm, separates "needs care" from "failed" |
| Synthetic simulation | Violet plus a dashed edge | The dash carries the meaning without colour |
| Outcomes hidden | Slate with a lock icon | Calm. It is an integrity condition, not an error |

**Typography.**
- **Headings: Newsreader**, a serif with a scientific-journal feel.
- **Text and numbers: Public Sans**, designed for public-service accessibility, with tabular figures.
- **Monospace** only inside Technical evidence.

**Status language** (Passport repairs): Current baseline, Improves on held-out data, Improvement not trusted, Required condition not met, No improvement. A method that was not run or failed its gate is never shown as successful.

**Disclaimer.** Removed from the navigation. A short research-use statement sits in Home → Research integrity, a one-line footer, Passport → Limitations, and the 3D caption ("the model never sees microbes").

**3D hero.**
- Three.js 0.160 from jsdelivr, loaded only after the page is idle (`hero3d.js`).
- Instanced biconcave red blood cells (Evans-Fung profile), rod-shaped bacteria and plasma particles, with fog for depth and slow camera drift.
- Pauses off-screen and in background tabs.
- `prefers-reduced-motion` renders one still frame.
- No WebGL or no network leaves a static SVG illustration in place.

**Accessibility.**
- One `h1` per screen; every chart has an `aria-label` summary.
- Visible focus rings, 44px touch targets on main controls, a skip link.
- Charts redraw at their real width, so text stays readable at every size.

## 4. Changed and new files (replacement paths)

| File | Status | Replaces |
|---|---|---|
| `frontend/index.html` | changed | `Hackathon/frontend/index.html` |
| `frontend/app.js` | rewritten (same API calls and interactions) | `Hackathon/frontend/app.js` |
| `frontend/app.css` | rewritten | `Hackathon/frontend/app.css` |
| `frontend/tokens.css` | rewritten (colour, type, spacing tokens) | `Hackathon/frontend/tokens.css` |
| `frontend/base.css` | rewritten | `Hackathon/frontend/base.css` |
| `frontend/hero3d.js` | new | `Hackathon/frontend/hero3d.js` |
| `frontend/config.js` | new (API address for separate hosting) | `Hackathon/frontend/config.js` |
| `backend/app.py` | 11 lines: CORS origins and read-only mode from environment variables | `Hackathon/backend/app.py` |
| `backend/test_api.py` | test 14 added | `Hackathon/backend/test_api.py` |

No model, data, result or analysis file changed.

## 5. Testing report (28 Nov 2026)

| Check | Result |
|---|---|
| `test_v3_adapter`, `test_conformal_v3`, `test_fingerprint_v3`, `test_evaluation_v3`, `test_autopsy_v3`, `test_twin_v3`, `test_repair_v3` | All pass |
| `python -m backend.test_api` (14 checks, including no label or patient-ID leaks, and the new read-only check) | All pass |
| `results/` files after testing | Unchanged (git shows no difference) |
| All 7 screens at 1280×800: render, no JavaScript errors | Pass |
| All 7 screens at 375px phone width: no horizontal scroll, all disclosures opened | Pass |
| Patient: method toggle, previous/next, slider, chart click, "Go to hour 6", URL state | Pass |
| Digital twin: presets (active one highlighted), sliders, "Little overlap" refusal shown | Pass |
| Passport: verdict labels, PDF/JSON links | Pass |
| Before reveal (sandbox copy of results, port 8002): calm locked states, reveal form, pending stages | Pass |
| Read-only mode: reveal refused with 403, log untouched | Pass |
| CORS: unknown origin refused | Pass |
| 3D hero renders in Chromium and headless capture | Pass |

**Not tested:**
- Safari and Firefox rendering;
- a real screen reader;
- `prefers-reduced-motion` in a real browser setting (the code path renders one frame).

## 6. Deployment

The website is static. The API needs Python, the frozen model and the `data/` folder, so it cannot run as Vercel functions. Host the two parts separately.

**API (any host that runs a Python web service with a private disk, e.g. Render, Railway, Fly.io, a VM):**
1. Upload the project including `data/processed_v3/`, `data/model_runs/` and `results/`. Keep them private, never in a public repo.
2. Install `requirements.txt` (keep xgboost 3.2.0).
3. Start: `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`.
4. Set environment variables:
   - `TRUSTPORT_READ_ONLY=1`, so visitors cannot append to the permanent reveal log;
   - `TRUSTPORT_CORS_ORIGINS=https://<your-site>.vercel.app`.

**Website on Vercel:**
1. New project from the repo, root directory `frontend`, framework "Other", no build command.
2. In `frontend/config.js` set `window.TRUSTPORT_API_BASE = 'https://<your-api-host>'`.
3. Deploy. The site needs no secrets; the model files never leave the API host.

**Local (unchanged):** `./run_api.sh`, then http://127.0.0.1:8000 serves both parts together.
