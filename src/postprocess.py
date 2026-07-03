"""
This module applies physical and geological constraints to raw machine learning predictions.

Key functions:
    - Enforce absolute continuity at the Prediction Start (PS) handoff point.
    - Apply a Savitzky-Golay filter to smooth out jagged tree-based predictions 
      without eroding valid geological bed boundaries.
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# Column constants matching data_loader.py
COL_WELL_ID   = "well_id"
COL_IS_PRED   = "is_pred"
COL_TVT_INPUT = "TVT_input"


def smooth_well_predictions(
    df: pd.DataFrame, 
    pred_col: str, 
    window_length: int = 31, 
    polyorder: int = 2
) -> np.ndarray:
    """
    Applies a Savitzky-Golay filter to a single well's predictions.
    
    Savitzky-Golay is ideal for geological log data because it uses local least-squares 
    polynomial regressions to smooth noise while cleanly preserving sharp, valid 
    structural shifts (like crossing into a new formation).
    """
    preds = df[pred_col].values.copy()
    
    # If the well sequence length is shorter than our window, scale the window down
    if len(preds) <= window_length:
        window_length = len(preds) if len(preds) % 2 != 0 else len(preds) - 1
        
    if window_length < 5:
        return preds  # Sequence too short to safely smooth
        
    smoothed = savgol_filter(preds, window_length=window_length, polyorder=polyorder)
    return smoothed


def enforce_physical_constraints(df: pd.DataFrame, raw_preds: np.ndarray) -> np.ndarray:
    """
    Orchestrates post-processing on a single well:
    1. Blends predictions smoothly with the final known TVT_input anchor.
    2. Runs the Savitzky-Golay smoothing pass.

    Note on indexing:
        We deliberately avoid df.loc[ps_idx - 1] because ps_idx is a label,
        not a positional index, and label arithmetic is fragile after concat/reset.
        Instead we use TVT_input.dropna().iloc[-1] — always the last known value
        regardless of how the DataFrame's index was constructed.
    """
    df = df.copy()
    df["__raw_pred"] = raw_preds

    is_pred_mask = df[COL_IS_PRED].astype(bool)

    if not is_pred_mask.any() or COL_TVT_INPUT not in df.columns:
        return raw_preds

    # Safe anchor extraction (positional, not label-based)
    # Last known TVT before PS — the geological handoff point
    known_tvt_series = df.loc[~is_pred_mask, COL_TVT_INPUT].dropna()
    if known_tvt_series.empty:
        last_known_tvt = 0.0
    else:
        last_known_tvt = float(known_tvt_series.iloc[-1])

    # Gap correction
    # The model's first prediction after PS may not equal the last known TVT.
    # We blend the gap out over 50 rows so the transition is smooth,
    # not a sudden jump that would look like a data error.
    pred_indices = df.index[is_pred_mask]  # Label indices of prediction rows

    if len(pred_indices) > 0:
        first_pred_label = pred_indices[0]
        first_pred_val   = df.loc[first_pred_label, "__raw_pred"]
        gap_offset       = last_known_tvt - first_pred_val

        decay_steps = min(50, len(pred_indices))
        for i, label in enumerate(pred_indices[:decay_steps]):
            # Weight goes from 1.0 (full correction) → 0.0 (model's own prediction)
            weight = 1.0 - (i / decay_steps)
            df.loc[label, "__raw_pred"] += gap_offset * weight

    # Savitzky-Golay smoothing
    df["__smoothed_pred"] = smooth_well_predictions(df, "__raw_pred")

    # Final output: keep known TVT for pre-PS rows
    # Only alter the prediction zone (is_pred == True)
    final_preds = np.where(
        is_pred_mask,
        df["__smoothed_pred"].values,
        df[COL_TVT_INPUT].fillna(0.0).values,
    )

    return final_preds