# TRUSTPORT AI

**Research prototype. Not for diagnosis, treatment or any patient-care decision.**

TRUSTPORT asks whether a frozen sepsis model's uncertainty still holds when it moves from one hospital to
another. It runs the V3 model (PhysioNet 2019, Hospital A), wraps it in conformal prediction sets, inspects
Hospital B before anyone sees its outcomes, reveals those outcomes in a logged step, tries to explain and repair
what changed, and exports an AI Safety Passport. Every number on screen comes from a saved, hashed result file or a
live call to the frozen model.

## Run it

Python 3.10 or newer (3.11 tested). The model was saved with **xgboost 3.2.0**; older xgboost loads it without error
but shifts every score, so keep the pinned versions.

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_api.sh
```

If `python3 --version` is older than 3.10 (Xcode's Python on a Mac is 3.9), make the environment with `uv` instead:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Then open <http://127.0.0.1:8000>. API docs are at `/docs`.

On a Mac without Homebrew's `libomp`, `run_api.sh` already points xgboost at scikit-learn's bundled OpenMP. To run
Python scripts by hand on such a Mac, first:

```bash
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs"
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn backend.app:app --port 8000
```

The `data/` folder (PhysioNet files, processed splits, saved models) must be present; it is not in Git.

To host the website separately (e.g. on Vercel), see `docs/REDESIGN_REPORT.md`, section 6.

## The screens

| Screen | Question it answers | State |
|---|---|---|
| Home | What is TRUSTPORT AI, how does it work, what did it find? | 3D hero, key findings live from the API |
| Mission control | Where is the investigation, and what is the evidence for each stage? | 8 stages with evidence |
| Patient | What did the model see and say, hour by hour, for one patient? | V3 frozen; sets at ICU hour 6 only |
| Fingerprint | How does Hospital B differ before anyone sees its outcomes? | Outcomes hidden; 20 warnings sealed |
| Autopsy | Does coverage hold at Hospital B, and why not? | Revealed once, logged; autopsy mostly not estimable |
| Digital twin | Does the autopsy method find a cause we planted on purpose? | Synthetic only |
| Passport | Can anything repair it, and what is the full record? | Repairs graded on held-out B; PDF and JSON export |

## Three-minute demo

| Time | Click | Say |
|---|---|---|
| 0:00 | Home (3D hero, key findings), then **Patient**, patient **A-07** | "A frozen sepsis model. A risk score alone does not tell us whether its uncertainty can be trusted." Toggle the prediction set between class-conditional (**{Sepsis}**) and standard (**empty set**): the standard method fails for a rare outcome. |
| 0:25 | **Fingerprint** | "Before looking at any outcome: features alone tell the hospitals apart (AUROC 0.998), mostly through what they record, not who they treat. 20 warnings were sealed with a hash first." |
| 0:55 | **Autopsy** | "Then a named, logged reveal. Overall coverage looks fine at 96%, but sepsis-patient coverage fell from 87% to 66%. Case mix does not explain it; whether lab-testing patterns do is not estimable, so we do not draw a number." |
| 1:25 | **Digital twin**, preset **Reduced lactate testing**, then **Little overlap** | "Here we know the truth. The estimator lands near it with good overlap, sometimes misattributes, and refuses when overlap is poor, just as it did on the real data." |
| 2:05 | **Passport**, repair table | "Recalibrating on labelled Hospital B patients restores sepsis coverage by 25 points on held-out patients, at the cost of mostly 'both outcomes' sets. The lab-group repair only looks good because tiny groups always include sepsis." |
| 2:40 | **Download PDF** | "The passport records what was tested, what changed, and what is still unknown, with a hash for every result." |

## Key results

| | Hospital A | Hospital B |
|---|---|---|
| Sepsis patients covered (class-conditional, alpha 0.10) | 86.8% (33 of 38) | **65.6%** (214 of 326; CI 60 to 71%) |
| All patients covered | 88.1% | 96.0% |
| AUROC | 0.716 | 0.633 |

Repairs on the held-out B half (156 sepsis patients): local recalibration **+25 pts** (+19 to +31), with 72% of
sets {Both}; Mondrian by lab group +28 pts but mostly from always-include fallback cells; weighted conformal not
run (overlap gate failed, effective sample 6).

## Pipeline (order matters)

| Step | Command | Reads Hospital B labels? | Writes |
|---|---|---|---|
| 1 Frozen model | `v3_adapter.py` (library) | no | nothing |
| 2 Conformal sets | `python conformal_v3.py` | no | `results/conformal_v3.json` |
| 3 Blind fingerprint | `python fingerprint_v3.py` | **no** (test proves the files are absent) | `fingerprint_v3.json`, appends `warning_ledger.json` |
| 4 Reveal | `python evaluation_v3.py --requested-by "<name or role>" --confirm "reveal hospital b outcomes"` or the Autopsy screen | yes, logged | `evaluation_b_v3.json`, appends `reveal_log.json` |
| 5 Autopsy | `python autopsy_v3.py` | yes, after reveal | `autopsy_v3.json` |
| 6 Twin | live, `twin_v3.py` | synthetic only | nothing |
| 7 Repairs | `python repair_v3.py` | yes, after reveal | `repairs_v3.json` |
| 8 Passport | `python passport_v3.py` or `/api/passport?format=pdf` | reads result files | `passport_v3.json`, `passport_v3.pdf` |

The reveal has already happened (reveal #1, "TRUSTPORT team", after warning ledger entry 2). `conformal_v3.py`
now refuses to overwrite its thresholds, because the reveal recorded their hash. Nothing in this pipeline retrains
the model.

## Tests

```bash
for t in test_v3_adapter test_conformal_v3 test_fingerprint_v3 test_evaluation_v3 test_autopsy_v3 test_twin_v3 test_repair_v3; do python $t.py; done
python -m backend.test_api
```

Each prints `ALL PASSED`. `test_evaluation_v3.py` uses synthetic labels and never counts as a reveal.

## Data and privacy

- `.gitignore` keeps `data/`, `*.psv`, `*PRIVATE*` and `*EVALUATION_ONLY*` out of Git. `results/` holds aggregates
  only and contains no patient IDs.
- Demo patients appear under anonymous keys (`A-01`, `B-01`). The browser never receives a label or a raw PhysioNet ID.
- Hospital A and B are PhysioNet dataset sources (Beth Israel and Emory), not partners. No Pakistan-specific
  validity is claimed.

## Say these out loud

- V3 is validated at ICU hour 6 only. V5 predicts a different target and is never compared or blended with V3.
- Hospital A has 38 sepsis patients per held-out split, so A-side sepsis figures are coarse.
- The Hospital A source test was examined in earlier model versions; it is not a fresh test.
- Hour-6-positive Hospital A records are short (8 to 14 hours) because PhysioNet truncates sepsis stays, so a
  judge could guess demo outcomes from record length.
- The autopsy's "case mix alone" line was added after the first run showed the full split was not estimable. It
  uses the same pre-registered gates. The case-mix reweighting is sensitive to the weight model.
- The Mondrian repair passes the pre-registered rule, but its gain comes from small groups that always include sepsis.
- Lab observation is a proxy for testing patterns, not evidence of clinician intent. The autopsy is attribution
  under assumptions, not causal proof.

## Layout

```
backend/app.py        FastAPI: model, sets, fingerprint, reveal, autopsy, twin, repairs, passport; serves frontend/
frontend/             plain HTML, CSS and JS (no build step)
v3_adapter.py         frozen V3 inference using the training-time feature builder
conformal_v3.py       split and class-conditional conformal sets
fingerprint_v3.py     outcome-blinded comparison and warning ledger
evaluation_v3.py      the only code that reads Hospital B labels; logged reveal
autopsy_v3.py         coverage decomposition with overlap gates
twin_v3.py            synthetic oracle twin
repair_v3.py          repair comparison on a held-out B split
passport_v3.py        AI Safety Passport, JSON and PDF
results/              versioned aggregate outputs
```
