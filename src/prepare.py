# src/prepare.py
"""
Data loading & preprocessing for the Kepler KOI cumulative table.

- Robustly reads NASA's KOI CSV (handles comment lines and unknown separators)
- Normalizes label column to 3 classes: CONFIRMED / CANDIDATE / FALSE_POSITIVE
- Selects a safe set of numeric features (auto-filters to those present)
- Returns the cleaned DataFrame, the feature list, and an optional system id (kepid)

Usage:
    from prepare import load_kepler_koi, TARGET_CLASSES
    df, features, sys_id = load_kepler_koi("data/kepler_koi.csv")
"""

from __future__ import annotations
import pandas as pd
from typing import List, Optional, Tuple

# Final 3-class task
TARGET_CLASSES: List[str] = ["CONFIRMED", "CANDIDATE", "FALSE_POSITIVE"]

# Candidate numeric features found in KOI cumulative exports
# (The code will keep only the ones that actually exist in your file.)
CANDIDATE_FEATURES: List[str] = [
    "koi_period",     # orbital period (days)
    "koi_duration",   # transit duration (hours)
    "koi_depth",      # transit depth (ppm)
    "koi_impact",     # impact parameter
    "koi_snr",        # signal-to-noise (may be missing in some exports)
    "koi_prad",       # planetary radius (Earth radii)
    "koi_srad",       # stellar radius (Solar radii)
    "koi_slogg",      # stellar log g
    "koi_steff",      # stellar effective temperature (K)
]

# Possible label column names across KOI variants
LABEL_COL_CANDIDATES: List[str] = [
    "koi_disposition",
    "Disposition Using Kepler Data",
]


def _robust_read_csv(path_csv: str) -> pd.DataFrame:
    """
    Read CSV with auto delimiter detection and skip comment lines beginning with '#'.
    """
    try:
        return pd.read_csv(path_csv, sep=None, engine="python", comment="#")
    except Exception:
        # Fallback brute force over a few common separators
        for sep in [",", "\t", "|", ";"]:
            try:
                return pd.read_csv(path_csv, sep=sep, engine="python", comment="#")
            except Exception:
                continue
        raise


def _find_label_col(df: pd.DataFrame, candidates: List[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Label column not found. Tried: {candidates}\n"
                     f"Available columns: {list(df.columns)[:20]} ... (total {len(df.columns)})")


def _normalize_labels(series: pd.Series) -> pd.Series:
    """
    Map the dataset's disposition values to our 3 target classes.
    Unknown values are mapped to NaN and later dropped.
    """
    mapping = {
        "CONFIRMED": "CONFIRMED",
        "CANDIDATE": "CANDIDATE",
        "FALSE POSITIVE": "FALSE_POSITIVE",
    }
    # Uppercase to be safer, then map
    s = series.astype(str).str.upper()
    # Some columns may already be uppercase & exact; that's fine.
    s = s.map(mapping)
    return s


def load_kepler_koi(path_csv: str) -> Tuple[pd.DataFrame, List[str], Optional[str]]:
    """
    Load and clean the KOI cumulative table.

    Returns:
        df_clean:  DataFrame with selected numeric features + 'label' (final classes)
        features:  List[str] of feature column names kept
        sys_id:    Optional[str], the system/star id column ('kepid') if present
    """
    df = _robust_read_csv(path_csv)

    # Pick the label column present in this file and normalize to 3 classes
    label_col = _find_label_col(df, LABEL_COL_CANDIDATES)
    df["label"] = _normalize_labels(df[label_col])

    # Keep only rows with one of our target classes
    df = df[df["label"].isin(TARGET_CLASSES)].copy()

    # Keep only the candidate features that exist in this file
    features = [c for c in CANDIDATE_FEATURES if c in df.columns]
    if not features:
        raise ValueError(
            "No expected KOI numeric feature columns were found. "
            f"Tried: {CANDIDATE_FEATURES}\n"
            f"Available: {list(df.columns)[:25]} ..."
        )

    # Simple NA policy: drop rows missing any selected feature or label
    df = df.dropna(subset=features + ["label"])

    # Optional system id to split by system and avoid leakage across train/test
    sys_id = "kepid" if "kepid" in df.columns else None

    # Final column order: features + label (+ sys_id if present)
    cols = features + ["label"] + ([sys_id] if sys_id else [])
    df = df[cols].copy()

    return df, features, sys_id
