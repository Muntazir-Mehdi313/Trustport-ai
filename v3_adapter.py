"""TRUSTPORT AI: frozen V3 inference adapter (research only, NOT for clinical use).

Reuses the exact training-time feature builder (prepare_data_v3.record_at) and the
saved V3 XGBoost booster + logistic probability calibrator. No retraining.

    from v3_adapter import load_v3, read_hourly
    m = load_v3()
    df = read_hourly('data/training_setA/<record>.psv')
    m.predict_hour(df, 6)       # one landmark
    m.replay(df)                # every ICU hour, past/current data only
"""
from __future__ import annotations

import json
import math
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from conformal_v3 import predict_sets, set_labels, set_state
from prepare_data_v3 import INPUTS, LABS, VITALS, record_at

MEASURED = VITALS + LABS  # signals whose per-hour observed/not-observed mask is shown

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / 'data' / 'model_runs' / 'v3_gpu' / 'final'
PRIMARY_HOUR = 6  # prepare_data_v3 --primary-hour default; all reported V3 metrics are at this hour

METADATA = {
    'model_id': 'v3',
    'model_version': 'v3_gpu/final/selected_model_v3.json (xgb_d4_eta005_w10_leaf10)',
    'feature_version': 'prepare_data_v3.record_at',
    'state': 'FROZEN',
    'target_definition': ('PhysioNet 2019 SepsisLabel (official label, shifted 6 h earlier) '
                          'at the current ICU hour'),
    'validated_landmark_hour': PRIMARY_HOUR,
    'training_landmark_hours': [6, 12, 18, 24, 30, 36, 42, 48],
    'outputs': {'risk_raw': 'XGBoost score',
                'risk_calibrated': 'logistic (Platt) probability calibration on A calibration split; '
                                   'NOT conformal'},
    'source_cohort': 'Hospital A (training_setA)',
    'warnings': ['Research only; never use clinically',
                 'Metrics are validated only at ICU hour 6; other hours are replay/illustrative',
                 'Hospital B was not used for training or selection'],
}


class V3Model:
    def __init__(self, final_dir: Path = FINAL):
        spec = json.loads((final_dir / 'feature_columns_v3.json').read_text())
        if spec.get('kind') != 'xgb':
            raise ValueError(f"Expected xgb V3 artifact, got {spec.get('kind')!r}")
        self.features: list[str] = spec['features']
        self.booster = xgb.Booster(model_file=str(final_dir / 'selected_model_v3.json'))
        self.booster.set_param({'device': 'cpu'})
        if self.booster.feature_names not in (None, self.features):
            raise ValueError('Saved booster feature names differ from feature_columns_v3.json')
        # 1-feature logistic (Platt) calibrator. Apply its coefficients directly so scoring does not
        # depend on the sklearn version it was pickled with (1.9.1) matching the installed one.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cal = joblib.load(final_dir / 'probability_calibrator_v3.joblib')
        self.cal_coef = float(np.ravel(cal.coef_)[0])
        self.cal_intercept = float(np.ravel(cal.intercept_)[0])
        self.metadata = {**METADATA, 'calibrator': {'coef': self.cal_coef,
                                                    'intercept': self.cal_intercept}}
        cpath = ROOT / 'results' / 'conformal_v3.json'  # written by conformal_v3.py
        self.conformal = json.loads(cpath.read_text()) if cpath.exists() else None

    def check_features(self, rows: pd.DataFrame) -> np.ndarray:
        """Feature contract: every expected column present, no unknown model columns, numeric."""
        missing = [c for c in self.features if c not in rows.columns]
        if missing:
            raise ValueError(f'Missing {len(missing)} V3 features, e.g. {missing[:5]}')
        extra = set(rows.columns) - set(self.features) - {'patient_id', 'hospital', 'SepsisLabel'}
        if extra:
            raise ValueError(f'Unknown columns (wrong feature version?): {sorted(extra)[:5]}')
        x = rows[self.features].apply(pd.to_numeric, errors='coerce')
        bad = [c for c in self.features if (x[c].isna() & rows[c].notna()).any()]
        if bad:
            raise ValueError(f'Non-numeric values in {bad[:5]}')
        return x.to_numpy(dtype=np.float32)  # selected by name, so column order is always training order

    def predict_features(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Score already-built V3 feature rows. Same math as train_sepsis_model_v3.finalize."""
        x = self.check_features(rows)
        raw = self.booster.predict(xgb.DMatrix(x, feature_names=self.features, missing=np.nan))
        raw = np.clip(raw, 1e-6, 1 - 1e-6)
        logit = np.log(raw / (1 - raw)).astype(np.float64)
        cal = 1.0 / (1.0 + np.exp(-(self.cal_coef * logit + self.cal_intercept)))
        return pd.DataFrame({'risk_raw': raw, 'risk_calibrated': cal}, index=rows.index)

    def features_at(self, hourly: pd.DataFrame, hour: int) -> dict:
        """Build features using rows with ICULOS <= hour only (no future data)."""
        hourly = hourly.reset_index(drop=True)
        hits = np.flatnonzero(hourly['ICULOS'].to_numpy() == hour)
        if len(hits) != 1:
            raise ValueError(f'ICU hour {hour} not present exactly once')
        past = hourly.iloc[:hits[0] + 1].copy()
        past['SepsisLabel'] = 0  # record_at copies the label; never let it reach the features
        row = record_at(past, hits[0], 'input', 'input')
        return {k: row[k] for k in self.features}

    def predict_hour(self, hourly: pd.DataFrame, hour: int = PRIMARY_HOUR) -> dict:
        return self._records([hour], [self.features_at(hourly, hour)])[0]

    def replay(self, hourly: pd.DataFrame) -> list[dict]:
        hours = [int(h) for h in hourly['ICULOS']]
        return self._records(hours, [self.features_at(hourly, h) for h in hours])

    def conformal_sets(self, hour: int, p1: float) -> tuple[str, dict | None]:
        """Sets only where they were calibrated: ICU hour 6, from results/conformal_v3.json."""
        if self.conformal is None:
            return 'PENDING', None
        if hour != PRIMARY_HOUR:
            return 'NOT_CALIBRATED_FOR_THIS_HOUR', None
        out = {}
        for name, m in self.conformal['methods'].items():
            q = [math.inf if v is None else v for v in m['q']]
            row = predict_sets(np.array([p1]), q)[0]
            out[name] = {'labels': set_labels(row), 'state': set_state(row)}
        return 'CALIBRATED_A_HOUR6', out

    def _records(self, hours: list[int], feats: list[dict]) -> list[dict]:
        scores = self.predict_features(pd.DataFrame(feats))
        out = []
        for h, f, s in zip(hours, feats, scores.itertuples()):
            state, sets = self.conformal_sets(h, float(s.risk_calibrated))
            out.append({'landmark_hour': h,
                        'validated_landmark': h == PRIMARY_HOUR,
                        'risk_raw': float(s.risk_raw),
                        'risk_calibrated': float(s.risk_calibrated),
                        'conformal_state': state,
                        'prediction_sets': sets,
                        'observed_now': {n: bool(f[f'{n}_observed_now']) for n in MEASURED},
                        'model_version': self.metadata['model_version']})
        return out


def read_hourly(path: str | Path) -> pd.DataFrame:
    """Read one PhysioNet .psv patient file. Only INPUTS are kept; SepsisLabel is dropped."""
    df = pd.read_csv(path, sep='|', na_values=['NaN', 'nan', ''])
    missing = [c for c in INPUTS if c not in df.columns]
    if missing:
        raise ValueError(f'Patient file missing columns: {missing[:5]}')
    df = df[INPUTS].apply(pd.to_numeric, errors='coerce')
    t = df['ICULOS'].to_numpy(dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('ICULOS must be finite and strictly increasing')
    return df


@lru_cache(maxsize=1)
def load_v3() -> V3Model:
    return V3Model()
