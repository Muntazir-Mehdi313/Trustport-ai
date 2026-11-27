
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path("data")

for hospital in ["training_setA", "training_setB"]:
    folder = ROOT / hospital
    files = sorted(folder.glob("*.psv"))

    counts = Counter()
    first_positive_hours = []

    print(f"\nChecking {hospital}...")

    for index, path in enumerate(files, start=1):
        df = pd.read_csv(
            path,
            sep="|",
            usecols=["ICULOS", "SepsisLabel"]
        )

        positive = df[df["SepsisLabel"] == 1]

        if positive.empty:
            counts["never_positive"] += 1
        else:
            counts["ever_positive"] += 1

            hour = positive.iloc[0]["ICULOS"]
            first_positive_hours.append(hour)

            if hour < 6:
                counts["first_before_6"] += 1
            elif hour < 12:
                counts["first_6_to_before_12"] += 1
            elif hour == 12:
                counts["first_at_12"] += 1
            elif hour <= 18:
                counts["first_after_12_to_18"] += 1
            else:
                counts["first_after_18"] += 1

        if index % 5000 == 0:
            print(f"Checked {index:,} patients")

    print(f"\nRESULTS: {hospital}")
    print(f"Total files: {len(files):,}")

    for key, value in counts.items():
        print(f"{key}: {value:,}")

    if first_positive_hours:
        hours = pd.Series(first_positive_hours)
        print("\nFirst positive label hour:")
        print(hours.describe().round(2).to_string())

print("\nAUDIT COMPLETE")
