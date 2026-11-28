# TRUSTPORT AI

### Cross-Hospital Sepsis Prediction, Uncertainty Evaluation and AI Safety

**Live Website:** [https://trustport-ai-psi.vercel.app/](https://trustport-ai-psi.vercel.app/)

**GitHub Repository:** [TRUSTPORT AI](https://github.com/Muntazir-Mehdi313/Trustport-ai)

**Research prototype. Not for diagnosis, treatment or any patient-care decision.**

## Project Overview

TRUSTPORT AI is a research-oriented artificial intelligence framework designed to investigate whether a trained sepsis prediction model remains reliable when transferred from one hospital to another.

Traditional machine learning models can achieve promising results during development but lose reliability when deployed in environments with different patient populations, measurement practices and laboratory testing patterns.

TRUSTPORT addresses this problem through a systematic investigation of model uncertainty, distribution shift, coverage degradation, potential explanations and corrective strategies.

The system uses a frozen XGBoost V3 model trained on Hospital A from the PhysioNet 2019 dataset. It integrates probability calibration, conformal prediction, outcome-blinded hospital fingerprinting, coverage autopsy, synthetic digital twins and an AI Safety Passport.

The project does not claim to eliminate uncertainty. Instead, it makes uncertainty measurable, transparent and auditable.

## Live Demonstration

The complete web application is hosted on Vercel.

| Module | Access |
|---|---|
| Homepage | [Open Homepage](https://trustport-ai-psi.vercel.app/) |
| Mission Control | Accessible through website navigation |
| Patient Analysis | [Open Patient Analysis](https://trustport-ai-psi.vercel.app/#/patient) |
| Hospital Fingerprint | [Open Fingerprint](https://trustport-ai-psi.vercel.app/#/fingerprint) |
| Coverage Autopsy | [Open Autopsy](https://trustport-ai-psi.vercel.app/#/autopsy) |
| Digital Twin | [Open Digital Twin](https://trustport-ai-psi.vercel.app/#/twin) |
| AI Safety Passport | [Open Passport](https://trustport-ai-psi.vercel.app/#/passport) |
| API Documentation | [Open FastAPI Documentation](https://trustport-ai-psi.vercel.app/docs) |

The public Patient module uses synthetic demonstration scenarios with live inference through the original frozen V3 model. The synthetic inputs are not real hospital records or additional clinical validation evidence.

The measured research findings are derived from the original PhysioNet dataset and saved evaluation artifacts.

## Problem Statement

Healthcare AI models face several challenges when transferred between hospitals:

- Differences in patient populations and clinical characteristics.
- Differences in laboratory testing frequency.
- Missing or irregularly recorded clinical measurements.
- Changes in model discrimination and uncertainty coverage.
- Poor reliability for rare but critical outcomes.
- Limited transparency regarding why model performance deteriorates.
- Lack of structured documentation for deployment safety.

A model can demonstrate high overall coverage while simultaneously failing to provide adequate coverage for sepsis patients.

TRUSTPORT AI investigates these limitations through an evidence-driven safety evaluation pipeline.

## Project Objectives

1. Develop and preserve a frozen sepsis prediction model.
2. Generate calibrated risk probabilities and conformal prediction sets.
3. Detect cross-hospital distribution shifts without accessing target outcomes.
4. Record and seal warnings before outcome evaluation.
5. Measure uncertainty coverage after a controlled outcome reveal.
6. Investigate potential explanations for coverage degradation.
7. Validate investigation methods using synthetic digital twins.
8. Compare corrective strategies on held-out target patients.
9. Generate a reproducible AI Safety Passport.

## System Architecture

```text
PhysioNet 2019 Dataset
         |
         v
Data Preparation and Feature Engineering
         |
         v
Frozen XGBoost V3 Model
         |
         v
Probability Calibration
         |
         v
Conformal Prediction Sets
         |
         v
Outcome-Blinded Hospital Fingerprint
         |
         v
Controlled Outcome Reveal
         |
         v
Coverage Autopsy
         |
         v
Digital Twin and Repair Evaluation
         |
         v
AI Safety Passport
         |
         v
FastAPI Backend
         |
         v
Interactive Web Application
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Machine learning | XGBoost |
| Statistical analysis | NumPy, Pandas, Scikit-learn |
| Probability calibration | Logistic calibration |
| Uncertainty estimation | Conformal prediction |
| Backend | FastAPI |
| API server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Data visualization | Interactive SVG charts |
| PDF generation | FPDF2 |
| Version control | Git and GitHub |
| Cloud deployment | Vercel |

## Application Modules

| Module | Purpose | Implementation |
|---|---|---|
| Home | Introduces TRUSTPORT AI and its research findings | Interactive 3D hero and API-driven findings |
| Mission Control | Displays the investigation pipeline | Eight stages with supporting evidence |
| Patient | Examines hourly measurements and model predictions | Frozen V3 inference and prediction sets at ICU hour 6 |
| Fingerprint | Identifies cross-hospital differences before outcome access | Outcome-blinded analysis and sealed warning ledger |
| Autopsy | Investigates uncertainty coverage degradation | Coverage decomposition with overlap gates |
| Digital Twin | Evaluates investigation methods against known synthetic conditions | Interactive controlled simulation |
| Passport | Documents findings, repairs and unresolved risks | PDF and JSON export |

## Model Development

TRUSTPORT includes three model development versions.

| Model | Purpose | Status |
|---|---|---|
| V3 | Fixed ICU hour-6 sepsis prediction | Frozen and served |
| V4 | Patient-disjoint cross-validation comparator | Experimental |
| V5 | Incident sepsis prediction within the next six hours | Experimental |

V3 is the model used for deployed inference.

V4 and V5 remain experimental. V5 addresses a different prediction target and must not be directly compared, averaged or combined with V3.

The V3 model retains its original trained XGBoost parameters, feature engineering, probability calibrator and conformal prediction thresholds.

No model retraining occurs during normal application operation.

## Key Research Results

Class-conditional conformal prediction with alpha = 0.10.

| Metric | Hospital A | Hospital B |
|---|---:|---:|
| Sepsis patients covered | 86.8% | 65.6% |
| Covered sepsis patients | 33 of 38 | 214 of 326 |
| Overall coverage | 88.1% | 96.0% |
| AUROC | 0.716 | 0.633 |

Hospital B sepsis coverage has a reported confidence interval of approximately 60% to 71%.

The central finding is that overall coverage can conceal substantial deterioration in minority-class coverage.

Although Hospital B achieved 96.0% overall coverage, coverage among sepsis patients decreased considerably.

This demonstrates why aggregate performance metrics alone are insufficient for evaluating healthcare AI safety.

## Hospital Fingerprint

The fingerprint module investigates differences between Hospital A and Hospital B without accessing Hospital B outcomes during the initial investigation.

Key findings include:

- Hospital discrimination AUROC of 0.998.
- Substantial differences in recorded clinical measurements.
- Evidence of laboratory observation-pattern differences.
- Twenty warnings sealed before outcome reveal.
- Cryptographically hashed warning records for auditability.

Laboratory observation patterns are proxies for testing practices and must not be interpreted as direct evidence of clinician intent.

## Coverage Autopsy

The coverage autopsy investigates whether cross-hospital coverage degradation can be attributed to identifiable factors.

The investigation considers:

- Patient case mix.
- Laboratory observation patterns.
- Residual differences.
- Statistical overlap.
- Effective sample size.

When the available evidence does not support a reliable estimate, the system reports the component as not estimable rather than presenting an unsupported numerical conclusion.

The autopsy provides attribution under assumptions, not proof of causality.

## Digital Twin

The Digital Twin module provides controlled synthetic environments in which the underlying conditions are known.

Users can modify simulated hospital characteristics and investigate how the analytical methods respond.

The module demonstrates both successful attribution and situations where inadequate overlap prevents reliable estimation.

Digital Twin results are explicitly synthetic and are not additional clinical validation results.

## Repair Evaluation

Corrective strategies were evaluated on a held-out Hospital B subset containing 156 sepsis patients.

| Strategy | Result |
|---|---|
| Local recalibration | Approximately 25 percentage-point improvement in sepsis coverage |
| Local recalibration interval | +19 to +31 percentage points |
| Both-outcome prediction sets | 72% after local recalibration |
| Mondrian laboratory-group repair | Approximately 28 percentage-point improvement |
| Weighted conformal prediction | Not executed because the overlap gate failed |
| Effective sample size for weighting | Approximately 6 |

The Mondrian repair improvement largely comes from small fallback groups that always include sepsis.

These findings demonstrate that improved coverage can come at the expense of prediction-set informativeness.

## AI Safety Passport

The AI Safety Passport consolidates the investigation into an auditable research document.

It records:

- Model information.
- Calibration methodology.
- Conformal prediction results.
- Cross-hospital findings.
- Outcome reveal history.
- Coverage degradation.
- Repair evaluation.
- Statistical limitations.
- Unresolved risks.
- Result-file hashes.

The passport is available in PDF and JSON formats through the deployed application.

## Investigation Pipeline

The execution order is important for preserving the integrity of the investigation.

| Step | Command or Component | Reads Hospital B Labels |
|---|---|---|
| 1. Frozen Model | `v3_adapter.py` | No |
| 2. Conformal Prediction | `python conformal_v3.py` | No |
| 3. Blind Fingerprint | `python fingerprint_v3.py` | No |
| 4. Controlled Reveal | `python evaluation_v3.py` | Yes, logged |
| 5. Coverage Autopsy | `python autopsy_v3.py` | Yes, after reveal |
| 6. Digital Twin | `twin_v3.py` | Synthetic only |
| 7. Repair Evaluation | `python repair_v3.py` | Yes, after reveal |
| 8. Safety Passport | `python passport_v3.py` | Saved result files |

The controlled outcome reveal has already been recorded as reveal number 1, requested by the TRUSTPORT team after warning ledger entry 2.

The conformal prediction thresholds are protected against overwriting following the recorded reveal.

## Local Installation

### Prerequisites

- Python 3.10 or newer.
- Python 3.11 recommended.
- Git.
- Required model artifacts.
- Original research datasets for full local research reproduction.

The V3 model was saved with XGBoost 3.2.0. Older XGBoost versions may load the model while producing different scores.

### Windows PowerShell

```powershell
git clone https://github.com/Muntazir-Mehdi313/Trustport-ai.git

cd Trustport-ai

python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

$env:TRUSTPORT_SYNTHETIC_DEMO = "1"

$env:TRUSTPORT_READ_ONLY = "1"

python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### macOS and Linux

```bash
git clone https://github.com/Muntazir-Mehdi313/Trustport-ai.git

cd Trustport-ai

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

export TRUSTPORT_SYNTHETIC_DEMO=1

export TRUSTPORT_READ_ONLY=1

python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open the following addresses:

- Website: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

For full research reproduction, the original datasets and private research artifacts must be available locally.

On macOS without Homebrew's `libomp`, the existing `run_api.sh` script supports the bundled scikit-learn OpenMP library. Manual Python execution may require the appropriate `DYLD_LIBRARY_PATH`.

## Vercel Deployment

TRUSTPORT AI is deployed as an integrated FastAPI and frontend application.

**Production URL:** https://trustport-ai-psi.vercel.app/

### Deployment Configuration

| Setting | Value |
|---|---|
| Framework | FastAPI |
| Root directory | Project root |
| Application entry point | `backend.app:app` |
| Production branch | `main` |
| Frontend API connection | Same origin |
| Deployment platform | Vercel |

The FastAPI entry point is configured through `pyproject.toml`.

```toml
[tool.vercel]
entrypoint = "backend.app:app"
```

### Environment Variables

| Variable | Value |
|---|---|
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | `1` |
| `TRUSTPORT_SYNTHETIC_DEMO` | `1` |
| `TRUSTPORT_READ_ONLY` | `1` |

The large-function variable reflects the project's existing deployment configuration.

Synthetic demonstration mode removes the public Patient module's dependency on local patient records.

Read-only mode prevents visitors from executing the protected Hospital B outcome reveal operation.

### Deployment Challenges Resolved

| Problem | Resolution |
|---|---|
| FastAPI entry point not detected | Explicit entry point configured in `pyproject.toml` |
| Git commit authorization | Corrected repository commit identity |
| Deployment bundle exceeded size limit | Adjusted Vercel deployment configuration |
| Missing trained model files | Uploaded required model artifacts |
| Missing Mission Control data | Added aggregate cohort audit |
| Patient API returned HTTP 500 | Implemented deployment-safe synthetic patient scenarios |
| Patient replay dependencies unavailable | Connected synthetic inputs to the original V3 inference adapter |
| Frontend visualization issues | Improved timeline reliability and graph contrast |

The deployment preserves the original trained models and measured research results.

## API Endpoints

| Endpoint | Description |
|---|---|
| `/api/health` | Backend and model health |
| `/api/models` | Model information and evaluation metrics |
| `/api/cohorts` | Aggregate hospital cohort information |
| `/api/pipeline` | Investigation pipeline |
| `/api/patients` | Available demonstration patients |
| `/api/patients/A-01/replay` | Hourly patient replay |
| `/api/predict` | V3 prediction endpoint |
| `/api/conformal` | Conformal prediction results |
| `/api/fingerprint` | Outcome-blinded hospital fingerprint |
| `/api/warnings` | Warning ledger |
| `/api/evaluation` | Outcome evaluation results |
| `/api/autopsy` | Coverage decomposition |
| `/api/twin` | Digital Twin configuration |
| `/api/twin/scenario` | Synthetic scenario execution |
| `/api/repairs` | Repair evaluation |
| `/api/passport` | Safety Passport JSON |
| `/api/passport?format=pdf` | Safety Passport PDF |

## Three-Minute Demonstration

| Time | Module | Explanation |
|---|---|---|
| 0:00 | Homepage | Introduce cross-hospital AI reliability and the TRUSTPORT framework. |
| 0:15 | Patient | Demonstrate live V3 model inference, hourly measurements and prediction sets using synthetic inputs on the public deployment. |
| 0:40 | Fingerprint | Explain hospital distribution differences and the twenty sealed warnings. |
| 1:05 | Autopsy | Demonstrate why overall coverage conceals reduced sepsis coverage. |
| 1:35 | Digital Twin | Show controlled testing conditions and the effect of inadequate overlap. |
| 2:05 | Passport | Compare corrective strategies and their limitations. |
| 2:40 | PDF Export | Present the complete auditable AI Safety Passport. |

## Testing

The project includes tests covering model inference, statistical evaluation, privacy and API functionality.

```bash
python test_v3_adapter.py
python test_conformal_v3.py
python test_fingerprint_v3.py
python test_evaluation_v3.py
python test_autopsy_v3.py
python test_twin_v3.py
python test_repair_v3.py
python -m backend.test_api
```

The complete research test suite requires the corresponding local datasets and saved evaluation artifacts.

The evaluation test uses synthetic labels and does not constitute a real outcome reveal.

The original research API tests and public synthetic demonstration should be tested under their respective configurations.

## Data Privacy and Security

- Raw patient records and private prediction files are excluded from public deployment.
- Required trained model artifacts and aggregate reports are selectively included for deployment.
- Original patient identifiers are not intentionally returned through public Patient endpoints.
- Public demonstration scenarios contain synthetic measurements.
- Synthetic predictions are not used as evidence of clinical performance.
- Hospital B outcome reveal operations are protected in public deployment.
- Research data and public demonstration functionality remain separate.
- Git tracking should be audited independently because `.gitignore` does not remove previously tracked files.

Hospital A and Hospital B refer to PhysioNet dataset sources, not institutional partnerships.

No Pakistan-specific clinical validity is claimed.

## Project Limitations

- V3 evaluation is restricted to the ICU hour-6 landmark.
- Prediction replay outside hour 6 is illustrative.
- Conformal prediction sets are calibrated at hour 6 only.
- Hospital A has a limited number of sepsis patients in each held-out split.
- The source test was examined during earlier model development.
- The Hospital A hour-6-positive records are generally short because of PhysioNet truncation practices.
- Coverage decomposition depends on statistical overlap and modeling assumptions.
- Laboratory observation patterns do not establish clinician intent.
- Mondrian repair gains are influenced by small fallback groups.
- Synthetic demonstrations do not establish clinical safety or real-world performance.
- Further independent prospective validation is required before considering any clinical application.

## Repository Structure

```text
Trustport-ai/
|
|-- backend/
|   |-- app.py
|   |-- demo_patients.py
|   |-- test_api.py
|
|-- frontend/
|   |-- index.html
|   |-- app.js
|   |-- app.css
|   |-- tokens.css
|
|-- data/
|   |-- model_runs/
|   |-- processed_v3/
|
|-- results/
|
|-- v3_adapter.py
|-- prepare_data_v3.py
|-- train_sepsis_model_v3.py
|-- conformal_v3.py
|-- fingerprint_v3.py
|-- evaluation_v3.py
|-- autopsy_v3.py
|-- twin_v3.py
|-- repair_v3.py
|-- passport_v3.py
|-- requirements.txt
|-- pyproject.toml
|-- README.md
```

The local research directory may contain additional datasets, scripts and private artifacts that are intentionally excluded from public deployment.

## Conclusion

TRUSTPORT AI demonstrates that healthcare AI safety requires more than predictive accuracy.

By combining frozen model inference, uncertainty estimation, outcome-blinded hospital comparison, controlled evaluation, statistical investigation and transparent safety documentation, TRUSTPORT provides a structured framework for investigating cross-hospital model reliability.

Its primary contribution is making model limitations visible rather than hiding them behind aggregate performance metrics.

**Live Application:** [https://trustport-ai-psi.vercel.app/](https://trustport-ai-psi.vercel.app/)

**Developed by the TRUSTPORT AI Team.**

**Research use only. Not intended for clinical deployment.**
