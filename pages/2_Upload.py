# pages/2_Upload.py
from pathlib import Path
import json, pandas as pd, numpy as np, streamlit as st, tensorflow as tf

MODEL_DIR = Path("models/kepler_dense")
st.set_page_config(page_title="Upload")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_DIR / "model.keras")
    fdf = pd.read_csv(MODEL_DIR / "features.csv", header=None)
    FEATURES = [str(x).strip() for x in fdf.iloc[:,0].dropna().tolist()]
    while FEATURES and FEATURES[0].lower() in ("0","index","unnamed: 0"):
        FEATURES = FEATURES[1:]
    mdf = pd.read_csv(MODEL_DIR / "idx_to_class.csv", header=None)
    if not str(mdf.iloc[0,0]).isdigit(): mdf = mdf.iloc[1:]
    mdf = mdf.dropna(); mdf.iloc[:,0] = mdf.iloc[:,0].astype(int)
    IDX2CLASS = dict(zip(mdf.iloc[:,0], mdf.iloc[:,1]))
    med = MODEL_DIR / "feature_medians.json"
    MEDIANS = json.loads(med.read_text()) if med.exists() else {}
    return model, FEATURES, IDX2CLASS, MEDIANS

model, FEATURES, IDX2CLASS, MEDIANS = load_artifacts()

st.title("Upload Data")
st.write("Upload a CSV for batch predictions. Required features are validated; missing features are filled with training medians when possible.")

thr_conf = st.slider("Threshold for CONFIRMED", 0.3, 0.95, 0.6, 0.01)
thr_cand = st.slider("Threshold for CANDIDATE", 0.3, 0.95, 0.5, 0.01)

file = st.file_uploader("Upload CSV", type=["csv"])

TESS_MAP = {
    "koi_period": "pl_orbper",
    "koi_duration": "pl_trandurh",
    "koi_depth": "pl_trandep",
    "koi_prad": "pl_rade",
    "koi_srad": "st_rad",
    "koi_steff": "st_teff",
    "koi_slogg": "st_logg",
}

if file:
    df = pd.read_csv(file, sep=None, engine="python", comment="#")
    for koi_col, tess_col in TESS_MAP.items():
        if koi_col not in df.columns and tess_col in df.columns:
            df[koi_col] = df[tess_col]

    for c in FEATURES:
        if c not in df.columns:
            df[c] = MEDIANS.get(c, 0.0)

    before = len(df)
    df = df.dropna(subset=FEATURES)
    dropped = before - len(df)
    if dropped:
        st.warning(f"Dropped {dropped} rows with missing values in required features.")

    X = df[FEATURES].astype("float32").values
    probs = model.predict(X, verbose=0)
    argmax = probs.argmax(axis=1)
    names = [IDX2CLASS[i] for i in argmax]

    final = []
    for p in probs:
        if p[0] >= thr_conf: final.append("CONFIRMED")
        elif p[1] >= thr_cand: final.append("CANDIDATE")
        else: final.append("FALSE_POSITIVE")

    out = df.copy()
    out["pred_CONFIRMED"] = probs[:,0]
    out["pred_CANDIDATE"] = probs[:,1]
    out["pred_FALSE_POSITIVE"] = probs[:,2]
    out["pred_argmax"] = names
    out["pred_thresh"] = final

    st.dataframe(out.head(30))
    st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")
