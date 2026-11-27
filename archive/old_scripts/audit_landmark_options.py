
from pathlib import Path
import pandas as pd

ROOT = Path("data")
HOURS = [6, 12, 24, 36, 48, 72]

for hospital in ["training_setA", "training_setB"]:
    folder = ROOT / hospital
    files = sorted(folder.glob("*.psv"))

    results = {
        hour: {
            "available": 0,
            "positive": 0,
            "negative": 0,
            "past_warning_window": 0
        }
        for hour in HOURS
    }

    print(f"\nAnalyzing {hospital}...")

    for path in files:
        df = pd.read_csv(
            path,
            sep="|",
            usecols=["ICULOS", "SepsisLabel"]
        )

        df["ICULOS"] = pd.to_numeric(
            df["ICULOS"], errors="coerce"
        )
        df["SepsisLabel"] = pd.to_numeric(
            df["SepsisLabel"], errors="coerce"
        )

        positives = df.loc[
            df["SepsisLabel"] == 1, "ICULOS"
        ]

        first_positive = (
            positives.min()
            if not positives.empty else None
        )

        for hour in HOURS:
            landmark = df[df["ICULOS"] == hour]

            if len(landmark) != 1:
                continue

            result = results[hour]

            # Approximate exclusion for cases whose
            # six-hour early-warning window has passed.
            if (
                first_positive is not None
                and hour >= first_positive + 6
            ):
                result["past_warning_window"] += 1
                continue

            result["available"] += 1

            label = landmark.iloc[0]["SepsisLabel"]

            if label == 1:
                result["positive"] += 1
            elif label == 0:
                result["negative"] += 1

    print(f"\nRESULTS FOR {hospital}")
    print(
        "Hour | Eligible | Positive | "
        "Negative | Past window"
    )

    for hour, r in results.items():
        print(
            f"{hour:>4} | "
            f"{r['available']:>8} | "
            f"{r['positive']:>8} | "
            f"{r['negative']:>8} | "
            f"{r['past_warning_window']:>11}"
        )

print("\nLANDMARK AUDIT COMPLETE")
