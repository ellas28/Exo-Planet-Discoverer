import json, pandas as pd
from prepare import load_kepler_koi

DATA_CSV = "data/kepler_koi.csv"
MODEL_DIR = "models/kepler_dense"

df, FEATURES, _ = load_kepler_koi(DATA_CSV)
medians = {f: float(df[f].median()) for f in FEATURES}

with open(f"{MODEL_DIR}/feature_medians.json", "w") as f:
    json.dump(medians, f)

print(f"Saved medians for {len(FEATURES)} features to {MODEL_DIR}/feature_medians.json")
