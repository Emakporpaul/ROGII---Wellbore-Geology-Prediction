"""
This is the feature engineering module for ROGII Wellbore Geology Prediction.

Core insight (from competition PPT + EDA plots):
    When GR from the horizontal well is plotted against the TVT axis,
    it matches the typewell GR almost exactly. So the problem reduces to:
        "At each row, find where in the typewell GR this GR signature best fits"
    That typewell TVT depth = our TVT prediction.

Feature groups built here:
    A. GR signal features       — raw, smoothed, derivatives, multi-scale
    B. Typewell correlation     — sliding-window GR matching against typewell
    C. TVT continuity features  — slope/dip from known TVT_input before PS
    D. Depth & trajectory      — MD, XYZ, dip from Z changes
    E. Lag / lead context       — GR values at neighboring depths
    F. Formation-top TVT estimators
    G. Null flags               — tells model which GR values were imputed

All functions are designed to be called WELL-BY-WELL.
Never call these on a concatenated multi-well DataFrame — rolling windows
and lag features would bleed across well boundaries.
"""

import numpy as np
import pandas as pd
from scipy import interpolate

# Column name constants (it matches data_loader.py)
COL_MD          = "MD"
COL_X           = "X"
COL_Y           = "Y"
COL_GR          = "GR"
COL_Z           = "Z"
COL_TVT_INPUT   = "TVT_input"
COL_ROW_IDX     = "row_idx"
COL_PS_ROW      = "ps_row"
COL_IS_PRED     = "is_pred"
COL_WELL_ID     = "well_id"


# A. GR IMPUTATION

def impute_gr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing GR values within a single well using forward-fill + back-fill.

    Why forward-fill first?
        The last valid GR reading is the best proxy for the current reading
        when the sensor temporarily fails. Physically: rock doesn't change
        instantaneously, so nearby readings are similar.

    We also create a 'gr_was_null' flag so the model can learn that
    imputed values are less reliable than real readings.

    Args:
        df: Single well's horizontal DataFrame (must contain GR column)

    Returns:
        DataFrame with GR nulls filled and 'gr_was_null' column added.
    """
    df = df.copy()

    # Flag positions where GR was originally missing
    # The model uses this as a reliability signal
    df["gr_was_null"] = df[COL_GR].isna().astype(np.int8)

    # Forward-fill: propagate last valid reading forward
    # Back-fill: handle NaNs at the very start of the well
    df[COL_GR] = df[COL_GR].ffill().bfill()

    # Last resort: if the entire well has no GR, fill with 100
    # (rough median from our EDA: all wells have GR ~85-90 mean)
    df[COL_GR] = df[COL_GR].fillna(100.0)

    return df


# B. TYPEWELL CORRELATION FEATURES

def build_typewell_interp(tw_df: pd.DataFrame):
    """
    Build a fast interpolator from typewell data.

    The typewell GR is sampled at 0.5 ft intervals on the TVT axis.
    We build a scipy interpolator so we can query GR at any TVT value.

    Args:
        tw_df: Typewell DataFrame with columns [TVT, GR]

    Returns:
        scipy interp1d object: call it as tw_gr_interp(tvt_value)
    """
    tw_sorted = tw_df.sort_values("TVT")

    return interpolate.interp1d(
        tw_sorted["TVT"].values,
        tw_sorted["GR"].values,
        kind="linear",
        bounds_error=False,
        fill_value=(tw_sorted["GR"].iloc[0], tw_sorted["GR"].iloc[-1]),
        # 'extrapolate' would be risky at boundaries; clamp to edge values
    )


def sliding_window_correlation(
    horiz_gr: np.ndarray,
    tw_gr: np.ndarray,
    tw_tvt: np.ndarray,
    half_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each position in the horizontal well, find the typewell TVT depth
    whose surrounding GR window best correlates with the horizontal GR window.

    Optimized Version: Uses matrix vectorization instead of a nested loop 
    to prevent notebook timeouts while scaling.

    Args:
        horiz_gr   : 1D array of horizontal well GR (already imputed)
        tw_gr      : 1D array of typewell GR values
        tw_tvt     : 1D array of typewell TVT depths (same length as tw_gr)
        half_window: Half-size of the sliding window in rows (feet)
                     Small window (5-10) = captures thin beds
                     Large window (25-50) = captures formation-level trends

    Returns:
        matched_tvt  : Best-matching typewell TVT at each horizontal row
        matched_corr : Normalized correlation score (-1 to 1) at each row
    """
    n_h = len(horiz_gr)
    n_tw = len(tw_gr)
    w = half_window

    matched_tvt = np.full(n_h, np.nan, dtype=np.float64)
    matched_corr = np.full(n_h, np.nan, dtype=np.float64)

    # Edge case: If window sizes exceed dataset depth limits, safely bypass
    if n_tw <= 2 * w or n_h <= 2 * w:
        return np.full(n_h, tw_tvt[0]), np.zeros(n_h)

    # 1. Vectorized Matrix Assembly: Extract all rolling typewell sub-windows
    tw_matrix = []
    valid_tw_js = list(range(w, n_tw - w))
    for j in valid_tw_js:
        tw_matrix.append(tw_gr[j - w : j + w])
    tw_matrix = np.array(tw_matrix)
    
    # 2. Normalize the Typewell Matrix Rows to Zero-Mean & Unit Variance
    tw_matrix_means = tw_matrix.mean(axis=1, keepdims=True)
    tw_matrix_stds = tw_matrix.std(axis=1, keepdims=True) + 1e-9
    tw_matrix_norm = (tw_matrix - tw_matrix_means) / tw_matrix_stds

    # 3. Slide across the horizontal well sequence
    for i in range(w, n_h - w):
        h_win = horiz_gr[i - w : i + w]
        h_std = h_win.std()

        # Skip if window is flat — can't correlate a constant signal
        if h_std < 1e-6:
            continue

        # Normalize horizontal slice
        h_norm = (h_win - h_win.mean()) / h_std

        # 4. Instantaneous Matrix-Vector Multiplication replaces the inner loop!
        corrs = np.dot(tw_matrix_norm, h_norm) / (2 * w)
        best_idx = np.argmax(corrs)

        matched_tvt[i] = tw_tvt[valid_tw_js[best_idx]]
        matched_corr[i] = corrs[best_idx]

    # Clean up empty window edge margins with safe fallback fills
    matched_tvt = pd.Series(matched_tvt).ffill().bfill().values
    matched_corr = pd.Series(matched_corr).fillna(0.0).values

    return matched_tvt, matched_corr


def add_typewell_features(
    df: pd.DataFrame,
    tw_df: pd.DataFrame | None,
    last_known_tvt: float,
) -> pd.DataFrame:
    """
    Add all typewell-derived features to a single well's DataFrame.

    Features added:
        tw_tvt_match_{w}  : Best-match typewell TVT at window size w
        tw_corr_{w}       : Quality of that match (0=poor, 1=perfect)
        tw_tvt_delta_{w}  : Matched TVT minus last known TVT (relative position)
        tw_gr_expected    : Typewell GR at the TVT_input position (expected GR)
        gr_vs_expected    : Actual GR minus expected GR (residual from typewell)

    Args:
        df             : Single well horizontal DataFrame (GR already imputed)
        tw_df          : Typewell DataFrame or None
        last_known_tvt : TVT value at PS-1 (the geological anchor)
    """
    df = df.copy()

    if tw_df is None:
        # No typewell — fill all typewell features with NaN
        # LightGBM handles NaN natively, so this is safe
        for w in [10, 25, 50]:
            df[f"tw_tvt_match_{w}"] = np.nan
            df[f"tw_corr_{w}"]      = np.nan
            df[f"tw_tvt_delta_{w}"] = np.nan
        df["tw_gr_expected"] = np.nan
        df["gr_vs_expected"] = np.nan
        return df

    tw_gr = tw_df["GR"].values
    tw_tvt = tw_df["TVT"].values
    gr = df[COL_GR].values

    # Multi-scale sliding window correlation
    # Small window (10): captures thin beds and fine GR variation
    # Medium window (25): captures individual formation layers
    # Large window (50): captures formation-level trends
    # Using multiple scales makes the features robust to different geological settings
    for half_w in [10, 25, 50]:
        matched_tvt, matched_corr = sliding_window_correlation(
            gr, tw_gr, tw_tvt, half_window=half_w
        )
        df[f"tw_tvt_match_{half_w}"] = matched_tvt
        df[f"tw_corr_{half_w}"]      = matched_corr
        # Delta from anchor: positive = we've moved deeper in the typewell
        df[f"tw_tvt_delta_{half_w}"] = matched_tvt - last_known_tvt

    # Build typewell interpolator for point-wise GR lookups
    tw_interp = build_typewell_interp(tw_df)

    # For each row, what GR does the typewell show at the current TVT_input depth?
    # Where TVT_input is NaN (after PS), forward-fill the last known TVT_input
    tvt_for_lookup = df[COL_TVT_INPUT].ffill().bfill().fillna(last_known_tvt)
    df["tw_gr_expected"] = tw_interp(tvt_for_lookup.values)

    # Residual: how different is the actual GR from what the typewell predicts?
    # Near zero = we're exactly where the typewell says we should be
    # Large positive = we're in higher-GR rock than expected (drilling up into shale)
    # Large negative = we're in lower-GR rock than expected (drilling into sandstone)
    df["gr_vs_expected"] = df[COL_GR] - df["tw_gr_expected"]

    return df


# C. GR SIGNAL FEATURES

def add_gr_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add multi-scale GR signal features.

    Why multiple window sizes?
        The GR signal contains information at different geological scales.
        A 5-ft window captures thin interbeds (cm-scale beds).
        A 100-ft window captures the formation-level GR background.
        Using both gives the model context at every scale.

    Why derivatives?
        A spike in |dGR/dMD| means the drill crossed a bed boundary.
        This is exactly when TVT changes sharply.

    Args:
        df: Single well DataFrame with imputed GR column

    Returns:
        DataFrame with GR features added in-place (copy returned).
    """
    df = df.copy()
    gr = df[COL_GR]

    # Rolling statistics at multiple scales
    # center=True: window is centered on the current row (uses data on both sides)
    # min_periods=1: compute even at edges where window is incomplete
    for w in [5, 15, 30, 50, 100]:
        roll = gr.rolling(w, center=True, min_periods=1)
        df[f"gr_mean_{w}"]  = roll.mean()
        df[f"gr_std_{w}"]   = roll.std().fillna(0)
        df[f"gr_min_{w}"]   = roll.min()
        df[f"gr_max_{w}"]   = roll.max()
        # Range = how variable is GR in this window?
        # Wide range = heterogeneous zone (likely near a formation boundary)
        df[f"gr_range_{w}"] = df[f"gr_max_{w}"] - df[f"gr_min_{w}"]

    # Derivatives
    df["gr_diff1"]     = gr.diff(1).fillna(0)   # Step-by-step change
    df["gr_diff5"]     = gr.diff(5).fillna(0)   # 5-row trend
    df["gr_diff20"]    = gr.diff(20).fillna(0)  # 20-row trend
    df["gr_abs_diff1"] = df["gr_diff1"].abs()   # Magnitude of change

    # Normalization features
    gr_mean = gr.mean()
    gr_std  = gr.std() + 1e-9
    # Z-score within the well: accounts for well-to-well GR scale differences
    df["gr_zscore"]  = (gr - gr_mean) / gr_std
    # Percentile rank: 0 = lowest GR in well (sandstone), 1 = highest (shale)
    df["gr_rank"]    = gr.rank(pct=True)
    # Deviation from well mean
    df["gr_demean"]  = gr - gr_mean

    return df


# D. TVT CONTINUITY FEATURES

def add_tvt_continuity_features(df: pd.DataFrame, last_known_tvt: float) -> pd.DataFrame:
    """
    Add features derived from the known TVT_input (available before PS).

    Key insight from EDA:
        The TVT slope (dTVT/dMD) before PS = geological dip.
        Dip is nearly constant over hundreds of feet (geology changes slowly).
        So the slope measured before PS is our best predictor of TVT after PS.

    Measured dip rates from our 3 test wells:
        000d7d20: ~0.011 ft/ft (nearly flat)
        00bbac68: ~0.017 ft/ft (gentle dip)
        00e12e8b: ~0.042 ft/ft (steeper dip)

    Args:
        df             : Single well DataFrame
        last_known_tvt : TVT at PS-1 (the anchor point)
    """
    df = df.copy()
    tvt_in = df[COL_TVT_INPUT]
    ps = int(df[COL_PS_ROW].iloc[0])

    # Rows relative to PS
    # How far are we from the last known TVT?
    # After PS: this increases monotonically → models the uncertainty growing
    df["rows_since_ps"] = (df[COL_ROW_IDX] - ps).clip(lower=0)
    df["rows_before_ps"] = (ps - df[COL_ROW_IDX]).clip(lower=0)
    
    # The last known TVT value — constant across all rows of this well
    # It anchors the model: all predictions must be continuous from here
    df["last_known_tvt"] = last_known_tvt

    # TVT slope (geological dip)
    # Computed only from the known TVT_input before PS
    # Rolling slope at multiple windows captures how stable the dip is
    df["tvt_diff1"] = tvt_in.diff(1).fillna(0)   # Per-row TVT change
    df["tvt_diff5"] = tvt_in.diff(5).fillna(0)   # 5-row TVT change
    df["tvt_slope_10"] = tvt_in.diff(10).fillna(0) / 10  # ft of TVT per ft of MD
    df["tvt_slope_50"] = tvt_in.diff(50).fillna(0) / 50
    df["tvt_slope_100"] = tvt_in.diff(100).fillna(0) / 100

    # Linear TVT extrapolation
    # Simple linear projection: TVT = last_known_tvt + slope * rows_since_ps
    # Safe boundary bounds constraint applied to protect fully-labeled training sets
    safe_ps_idx = max(0, min(ps - 1, len(df) - 1))
    if safe_ps_idx < len(df) and safe_ps_idx >= 0:
        slope_at_ps = df["tvt_slope_10"].iloc[safe_ps_idx] if safe_ps_idx >= 10 else df["tvt_diff1"].iloc[safe_ps_idx]
    else:
        slope_at_ps = 0.0

    df["tvt_linear_proj"] = last_known_tvt + slope_at_ps * df["rows_since_ps"]
    return df


# E. DEPTH & TRAJECTORY FEATURES

def add_trajectory_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features from the well's 3D trajectory (MD, X, Y, Z coordinates).

    Why trajectory matters:
        - Z is the true vertical depth (negative = below surface)
        - dZ/dMD = inclination of the well (cosine of inclination angle)
        - dX, dY = horizontal direction of drilling
        - Azimuth from dX/dY tells us the geological dip direction (PPT slide 12)
        - Dog-leg severity (DLS) = rate of direction change = steering events

    Args:
        df: Single well DataFrame with MD, X, Y, Z columns
    """
    df = df.copy()
    md = df[COL_MD]
    x = df[COL_X]
    y = df[COL_Y]
    z = df[COL_Z]

    # MD features
    md_min, md_max = md.min(), md.max()
    df["md_norm"] = (md - md_min) / (md_max - md_min + 1e-9)  # 0→1 progress
    df["md_from_start"] = md - md_min   # Feet drilled from well start

    # XYZ derivatives
    for col, arr in [("X", x), ("Y", y), ("Z", z)]:
        # 1-step change: instantaneous rate
        df[f"d{col}_1"] = arr.diff(1).fillna(0)
        # 10-step change: smoothed rate (less noisy)
        df[f"d{col}_10"] = arr.diff(10).fillna(0) / 10

    # Inclination proxy from Z
    # In a horizontal well, dZ/dMD ≈ 0 (perfectly horizontal)
    # When steering up: dZ/dMD > 0  (Z becomes less negative = shallower)
    # When steering down: dZ/dMD < 0 (Z becomes more negative = deeper)
    df["inclination_proxy"] = df["dZ_10"]

    # Azimuth from XY direction
    # arctan2(dX, dY) gives the compass bearing of drilling direction
    # Important: azimuths ~90° apart can have opposite dip effects (PPT slide 12)
    dx = x.diff(10).fillna(0)
    dy = y.diff(10).fillna(0)
    df["azimuth_rad"] = np.arctan2(dx.values, dy.values)
    df["azimuth_cos"] = np.cos(df["azimuth_rad"])  # Use cos/sin not raw angle
    df["azimuth_sin"] = np.sin(df["azimuth_rad"])  # (handles 360°→0° discontinuity)

    # Horizontal distance from wellhead
    # Total lateral displacement (Euclidean distance in XY plane)
    x0, y0 = x.iloc[0], y.iloc[0]
    df["horiz_dist"] = np.sqrt((x - x0)**2 + (y - y0)**2)

    # Dog-leg severity proxy
    # DLS = rate of change in drilling direction (bends in the wellpath)
    # Large DLS = the driller was steering hard = likely approaching a formation boundary
    df["dls_proxy"] = np.sqrt(df["dX_1"]**2 + df["dY_1"]**2 + df["dZ_1"]**2).diff(1).abs().fillna(0)

    return df


# F. LAG / LEAD FEATURES

def add_lag_lead_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add GR lag and lead features for sequence context.

    Why these matter:
        GR at depth N carries information about what's coming at depth N+20.
        The typewell shows the upcoming GR signature — the model can use
        nearby GR values to anticipate where TVT is heading.

        At TRAIN time: we have the full GR log (past and future).
        At TEST time: we also have the full GR log for the entire well.
        So lead features (GR ahead of current position) ARE available and valid.

    Args:
        df: Single well DataFrame with imputed GR
    """
    df = df.copy()
    gr = df[COL_GR]

    for lag in [1, 2, 5, 10, 20, 50, 100]:
        # Lag: GR reading X rows ABOVE current position (past)
        df[f"gr_lag{lag}"] = gr.shift(lag).bfill()
        # Lead: GR reading X rows BELOW current position (future)
        # Valid because we have the full horizontal well CSV at inference time
        df[f"gr_lead{lag}"] = gr.shift(-lag).ffill()

    return df


# MASTER INTERFACE

def build_features_for_well(df: pd.DataFrame, tw_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Build ALL features for a single well. Entry point for the pipeline.

    Call order matters:
        1. Impute GR first (all subsequent features depend on GR being clean)
        2. Add GR features
        3. Add typewell features (needs imputed GR)
        4. Add TVT continuity features
        5. Add trajectory features
        6. Add lag/lead features (needs imputed GR)

    Args:
        df    : Single well horizontal DataFrame from data_loader.load_well_pair()
        tw_df : Typewell DataFrame or None

    Returns:
        Enriched DataFrame with all features added.
    """
    # Sort by row index to ensure correct depth order throughout
    df = df.sort_values(COL_ROW_IDX).copy()

    # Extract metadata needed for features
    last_known_tvt = float(df[COL_TVT_INPUT].dropna().iloc[-1]) if df[COL_TVT_INPUT].notna().any() else 0.0
    
    # Feature engineering pipeline
    df = impute_gr(df)
    df = add_gr_features(df)
    df = add_typewell_features(df, tw_df, last_known_tvt)
    
    # Direct geometric TVT estimates from formation tops
    df = add_tvt_continuity_features(df, last_known_tvt)
    df = add_trajectory_features(df)
    df = add_lag_lead_features(df)

    return df


def build_features_all_wells(df: pd.DataFrame, tw_dict: dict, verbose: bool = True) -> pd.DataFrame:
    """
    Apply feature engineering to ALL wells and concatenate.

    Processes each well independently to prevent cross-well data bleeding.

    Args:
        df       : Concatenated multi-well DataFrame from data_loader
        tw_dict  : {well_id: typewell_DataFrame}
        verbose  : Show progress bar

    Returns:
        Feature-engineered DataFrame with all wells concatenated.
    """
    from tqdm.auto import tqdm

    well_ids = df[COL_WELL_ID].unique()
    results = []

    iterator = tqdm(well_ids, desc="Feature engineering") if verbose else well_ids

    for wid in iterator:
        well_df = df[df[COL_WELL_ID] == wid].copy()
        tw_df = tw_dict.get(wid)
        enriched = build_features_for_well(well_df, tw_df)
        results.append(enriched)

    combined = pd.concat(results, ignore_index=False)

    if verbose:
        print(f"Features built: {combined.shape[0]:,} rows × {combined.shape[1]} columns")

    return combined