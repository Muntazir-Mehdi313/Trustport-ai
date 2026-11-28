"""Deterministic, wholly invented ICU timelines for public research demos.
No real records, outcomes, cohort sampling, or measured performance claims.
"""
import numpy as np
import pandas as pd
from prepare_data_v3 import INPUTS


def synthetic_patients():
    patients = {}
    for group, count in [('A', 8), ('B', 6)]:
        for i in range(count):
            rng = np.random.default_rng(7300 + i + (100 if group == 'B' else 0))
            n = 12 + (i % 4) * 2
            h = np.arange(1, n + 1)
            drift = np.maximum(h - 3, 0) * (0.12 if i % 2 else 0.02)
            df = pd.DataFrame(np.nan, index=range(n), columns=INPUTS, dtype=float)
            def put(name, values):
                if name in df.columns:
                    df[name] = values
            put('ICULOS', h)
            put('Age', 40 + i * 5)
            put('Gender', i % 2)
            put('Unit1', 1.0)
            put('Unit2', 0.0)
            put('HospAdmTime', -3.0)
            for name, base, slope, noise in [
                ('HR', 82, 13, 2), ('O2Sat', 97, -2, .4),
                ('Temp', 37, .65, .1), ('SBP', 122, -10, 3),
                ('MAP', 82, -6, 2), ('DBP', 64, -4, 2),
                ('Resp', 17, 4, 1)]:
                put(name, base + slope * drift + rng.normal(0, noise, n))
            for name, base, slope in [('Lactate', 1.2, .65), ('WBC', 8, 2),
                ('Creatinine', .9, .15), ('Glucose', 105, 8), ('Platelets', 240, -12),
                ('BUN', 15, 2), ('Hgb', 12, -.2), ('Potassium', 4, .12)]:
                values = np.full(n, np.nan)
                interval = 3 if group == 'A' else 4
                mask = (h - 1) % interval == 0
                values[mask] = base + slope * drift[mask]
                put(name, values)
            patients[f'{group}-{i+1:02d}'] = {'hospital': group, 'hourly': df, 'synthetic': True}
    return patients
