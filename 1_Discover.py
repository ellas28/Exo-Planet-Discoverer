from __future__ import annotations
import math, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

MODEL_DIR = Path("models/kepler_dense")

st.set_page_config(page_title="Discover", layout="wide")
st.title("Exo-Planet Discoverer")

THEME_BG = st.get_option("theme.backgroundColor") or "#0e1117"  # fallback dark
plt.rcParams.update({"figure.facecolor": THEME_BG, "axes.facecolor": THEME_BG})


st.markdown(
    """
This page lets you explore how transit features influence a model’s decision.
Adjust the inputs, then click **Evaluate** to see class probabilities and the final decision.
"""
)

# ---------- Load model & artifacts ----------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_DIR / "model.keras")

    # features.csv (robust read)
    fdf = pd.read_csv(MODEL_DIR / "features.csv", header=None)
    features = [str(x).strip() for x in fdf.iloc[:, 0].dropna().tolist()]
    while features and features[0].lower() in ("0", "index", "unnamed: 0"):
        features = features[1:]

    # idx_to_class.csv (robust read)
    mdf = pd.read_csv(MODEL_DIR / "idx_to_class.csv", header=None)
    if not str(mdf.iloc[0, 0]).isdigit():
        mdf = mdf.iloc[1:]
    mdf = mdf.dropna()
    mdf.iloc[:, 0] = mdf.iloc[:, 0].astype(int)
    idx_to_class = dict(zip(mdf.iloc[:, 0], mdf.iloc[:, 1]))

    # optional medians for inference backfill
    med = MODEL_DIR / "feature_medians.json"
    medians = json.loads(med.read_text()) if med.exists() else {}

    return model, features, idx_to_class, medians

model, FEATURES, IDX2CLASS, MEDIANS = load_artifacts()

# ---------- Sidebar controls (with hover tooltips) ----------
with st.sidebar:
    st.header("Controls")

    period = st.slider(
        "Orbital period (days)",
        0.5, 200.0, 10.0, 0.1,
        help="Time between successive transits. Shorter periods mean more frequent dips; plausible durations for a given period help indicate a planet."
    )
    duration_h = st.slider(
        "Transit duration (hours)",
        0.2, 24.0, 3.0, 0.1,
        help="How long the dip lasts. For a given star and period, duration should fall in a plausible range; extreme values can indicate false positives."
    )
    depth_ppm = st.slider(
        "Transit depth (ppm)",
        50, 80000, 1500, 50,
        help="How deep the dip is. Deeper dips imply a larger object relative to the star; very deep dips may indicate eclipsing binaries."
    )
    prad_re = st.slider(
        "Planet radius (R⊕)",
        0.3, 30.0, 3.0, 0.1,
        help="Approximate size of the transiting body. Implausibly large radii suggest a stellar companion rather than a planet."
    )
    srad_rsun = st.slider(
        "Stellar radius (R☉)",
        0.2, 10.0, 1.0, 0.1,
        help="Larger stars produce shallower depth for the same planet size; star size also constrains plausible transit duration."
    )
    steff_k = st.slider(
        "Stellar effective temperature (K)",
        2500, 12000, 5772, 50,
        help="Characteristic temperature of the star. Helps contextualize the system and relates to stellar size and gravity."
    )
    slogg = st.slider(
        "Stellar log g (cgs)",
        2.5, 5.0, 4.4, 0.05,
        help="Surface gravity. Used with other stellar properties to judge whether a duration/depth/period combo is physically plausible."
    )

    st.markdown("---")
    thr_conf = st.slider(
        "Decision threshold: CONFIRMED",
        0.30, 0.95, 0.60, 0.01,
        help="If the model’s CONFIRMED probability is at least this value, we label it CONFIRMED."
    )
    thr_cand = st.slider(
        "Decision threshold: CANDIDATE",
        0.30, 0.95, 0.50, 0.01,
        help="If not CONFIRMED but the CANDIDATE probability exceeds this value, we label it CANDIDATE; otherwise FALSE_POSITIVE."
    )

    evaluate = st.button("Evaluate")

# ---------- Layout: Visuals and Results ----------
left, mid, right = st.columns([1.05, 1.05, 1.0], gap="large")

# A) Orbit schematic (left)
with left:
    st.subheader("Orbit schematic")

    fig1, ax1 = plt.subplots(figsize=(5.4, 4.6), facecolor=THEME_BG)  # ← set figure bg
    ax1.set_facecolor(THEME_BG)                                       # ← set axes bg
    ax1.axis("off")
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # star
    star = plt.Circle((0, 0), 1.0, color="tab:orange", alpha=0.25)
    ax1.add_patch(star)
    # qualitative semi-major axis scale ~ period^(2/3)
    a = period ** (2.0 / 3.0) / 5.0
    orb = plt.Circle((0, 0), a, color="tab:blue", fill=False, linestyle="--", alpha=0.8)
    ax1.add_patch(orb)
    # planet at an arbitrary phase
    phi = 0.15 * 2 * math.pi
    px, py = a * math.cos(phi), a * math.sin(phi)
    planet_r = (prad_re / 11.2) * 0.2  # just for drawing scale
    ax1.add_patch(plt.Circle((px, py), max(0.02, planet_r), color="tab:blue"))
    ax1.set_aspect("equal")
    ax1.set_xlim(-a * 1.4, a * 1.4)
    ax1.set_ylim(-a * 1.4, a * 1.4)
    ax1.axis("off")
    st.pyplot(fig1, use_container_width=True)

# B) Synthetic light curve (middle)
with mid:
    st.subheader("Transit light curve (simulated)")

    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.facecolor": "#111111",
        "figure.facecolor": "#111111",
        "axes.edgecolor": "#E0E0E0",
        "axes.labelcolor": "#E0E0E0",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "grid.color":  "#2A2A2A",
    })

    # --- Fixed, unitless canvas (beginner view) ---
    n = 900
    t = np.linspace(-1.0, 1.0, n)            # "Time" (no units)
    y = np.ones_like(t, dtype="float64")     # "Brightness"

    # Map real sliders -> visible shape (so changes are obvious)
    # Visible depth: 0.5%..6% using log scaling of depth_ppm (50..80,000)
    d_ppm = float(np.clip(depth_ppm, 50, 80000))
    s_depth = (np.log10(d_ppm) - np.log10(50)) / (np.log10(80000) - np.log10(50))
    amp = 0.005 + 0.055 * np.clip(s_depth, 0, 1)   # 0.005..0.060 dip amplitude

    # Visible width: 0.08..0.40 half-width using duty cycle (more width for longer duration/shorter period)
    duty = (duration_h / 24.0) / max(period, 1e-6)          # fraction of orbit
    duty_clamped = np.clip(duty, 0.0005, 0.05)              # typical range
    s_width = np.sqrt(duty_clamped / 0.05)                  # emphasize small changes
    half = 0.08 + 0.32 * np.clip(s_width, 0, 1)             # 0.08..0.40 on the -1..1 axis

    # Draw a box-shaped transit; dots get a bit of noise to feel like data
    in_tr = np.abs(t) <= half
    y[in_tr] -= amp
    noise = np.random.normal(0.0, max(amp * 0.18, 0.001), size=n)
    y_scatter = y + noise

    fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
    ax2.plot(t, y_scatter, ".", ms=2.2)
    ax2.plot(t, y, "-", linewidth=2.4, alpha=0.95)
    ax2.grid(alpha=0.45)

    # Minimal axes: labels only, no numbers; fixed limits so shape (not axes) changes
    ax2.set_xlabel("Time", labelpad=8)
    ax2.set_ylabel("Brightness", labelpad=8)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(0.94, 1.01)   # tight, readable window
    ax2.set_xticks([]); ax2.set_yticks([])

    st.pyplot(fig2, use_container_width=True)


# C) Results (right) — moved up, no “derived features” box
with right:
    st.subheader("Model output")

    # Build one input row for the model: start with medians, override with sliders
    x = {f: MEDIANS.get(f, 0.0) for f in FEATURES}
    # Override if present in the model inputs
    if "koi_period" in x: x["koi_period"] = period
    if "koi_duration" in x: x["koi_duration"] = duration_h
    if "koi_depth"   in x: x["koi_depth"]   = float(depth_ppm)
    if "koi_prad"    in x: x["koi_prad"]    = prad_re
    if "koi_srad"    in x: x["koi_srad"]    = srad_rsun
    if "koi_steff"   in x: x["koi_steff"]   = steff_k
    if "koi_slogg"   in x: x["koi_slogg"]   = slogg
    # If you later retrain with engineered features, these will be used automatically:
    duty_cycle = duration_h / 24.0 / period
    if "duty_cycle" in x: x["duty_cycle"] = duty_cycle
    if "log_depth"  in x: x["log_depth"]  = float(np.log1p(depth_ppm))

    if evaluate:
        X = np.array([[x[f] for f in FEATURES]], dtype="float32")
        probs = model.predict(X, verbose=0)[0]
        names = [IDX2CLASS[i] for i in range(len(probs))]

        # Thresholded decision
        if probs[0] >= thr_conf:
            decision = "CONFIRMED"
        elif probs[1] >= thr_cand:
            decision = "CANDIDATE"
        else:
            decision = "FALSE_POSITIVE"

        st.markdown("**Class probabilities**")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=names))
        st.markdown(f"**Decision:** {decision}")
        st.caption("Thresholds control how strict the decision is. Increase the CONFIRMED threshold to reduce false confirmations; lower the CANDIDATE threshold to catch more potential planets.")
    else:
        st.info("Set the controls, then click **Evaluate** to run the model.")
