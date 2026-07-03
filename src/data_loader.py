"""
This module handles all raw data loading for the ROGII Wellbore Geology Prediction competition.

Responsibilities:
    - Find and pair horizontal well + typewell CSV files
    - Detect the Prediction Start (PS) point per well
    - Load train and test splits into clean DataFrames
    - Load and parse the sample submission template

Key insights from the competition data:
    - Each well has exactly 2 files: *__horizontal_well.csv and *__typewell.csv
    - The submission row ID = well_id + '_' + csv_row_index (0-based)
    - Prediction Start (PS) is detected as the first row where TVT_input is NaN
    - Typewell has 3 columns: TVT (depth), GR (gamma ray), Geology (formation label)

Column availability by split:
    - MD, X, Y, Z, GR, TVT_input          → present in BOTH train and test
    - ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA → present in TEST only
    - TVT (true label)                     → present in train; absent in real Kaggle test
    Formation top columns appear as NaN for all train rows after concat.
    LightGBM handles this natively via its NaN branching logic.
"""

from pathlib import Path
import pandas as pd
import numpy as np

# Column name constants
# Using constants prevents typos throughout the codebase.
# If a column is ever renamed in the source data, we change it here only.

COL_MD          = "MD"           # Measured depth along the well path (feet)
COL_X           = "X"            # X coordinate
COL_Y           = "Y"            # Y coordinate
COL_Z           = "Z"            # Z coordinate (negative = below surface)
COL_GR          = "GR"           # Gamma Ray sensor reading (gAPI units)
COL_TVT_INPUT   = "TVT_input"    # Partial TVT label — NaN after Prediction Start
COL_TVT         = "TVT"          # True TVT label (train only, what we predict)
COL_TW_TVT      = "TVT"          # Typewell depth column (same name, different file)
COL_TW_GR       = "GR"           # Typewell GR column

# Metadata columns we add during loading
COL_WELL_ID     = "well_id"      # Unique well identifier string
COL_SPLIT       = "split"        # 'train' or 'test'
COL_ROW_IDX     = "row_idx"      # Original 0-based CSV row index
COL_PS_ROW      = "ps_row"       # Row index of Prediction Start
COL_IS_PRED     = "is_pred"      # Boolean: True = must be predicted

# Formation top columns — present in test wells only, NaN for train wells.
# These are the Z-depths of geological horizons at each XY position.
# Combined with the typewell Geology column, they enable direct TVT derivation.
FORMATION_TOP_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


# Core loading functions

def find_ps_row(df: pd.DataFrame) -> int:
    """
    Detect the Prediction Start (PS) row index for a horizontal well.

    The PS is the first row where TVT_input is NaN.
    - Before PS: TVT_input is populated (geologist's known interpretation)
    - From PS onward: TVT_input is NaN (must be predicted by our model)

    Args:
        df: Horizontal well DataFrame (must contain TVT_input column)

    Returns:
        Integer row index of PS. Returns len(df) if TVT_input is never NaN
        (meaning the entire well is labeled — only possible in train).
    """
    if COL_TVT_INPUT not in df.columns:
        # Well has no TVT_input column at all — treat entire well as labeled
        return len(df)

    nan_mask = df[COL_TVT_INPUT].isna()

    if not nan_mask.any():
        # All rows have TVT_input → fully labeled well (some train wells)
        return len(df)

    # argmax on a boolean array returns the position of the first True value
    # This is the first row where TVT_input is NaN = Prediction Start
    return int(nan_mask.values.argmax())


def load_well_pair(
    well_id: str,
    split_dir: Path,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Load one horizontal well + its paired typewell.

    Args:
        well_id  : The well's unique identifier (e.g. '000d7d20')
        split_dir: Path to the train/ or test/ directory
        split    : 'train' or 'test'

    Returns:
        horiz_df: Horizontal well DataFrame with metadata columns added
        tw_df   : Typewell DataFrame (TVT, GR, Geology), sorted by TVT ascending.
                  None if no typewell file found.
    """
    # Load horizontal well
    h_path = split_dir / f"{well_id}__horizontal_well.csv"

    if not h_path.exists():
        raise FileNotFoundError(f"Horizontal well file not found: {h_path}")

    horiz = pd.read_csv(h_path)

    # Store the original CSV row index BEFORE any sorting or filtering.
    # CRITICAL: the submission ID uses this exact 0-based index.
    # e.g. ID '000d7d20_1442' = well '000d7d20', row 1442 of its CSV.
    horiz[COL_ROW_IDX] = horiz.index.astype(int)

    # Tag every row with its well identity and which split it belongs to
    horiz[COL_WELL_ID] = well_id
    horiz[COL_SPLIT]   = split

    # Detect and record the Prediction Start row for this well
    ps = find_ps_row(horiz)
    horiz[COL_PS_ROW]  = ps
    # Mark every row at or after PS as a prediction row
    horiz[COL_IS_PRED] = horiz[COL_ROW_IDX] >= ps

    # Load typewell
    # Typewell filename uses the well_id as a prefix but may have extra text,
    # e.g. '000d7d20__typewell__Typewell20001.csv' — glob handles this safely
    tw_matches = list(split_dir.glob(f"{well_id}__typewell*.csv"))

    if not tw_matches:
        print(f"  No typewell found for well {well_id}")
        tw = None
    else:
        tw = pd.read_csv(tw_matches[0])
        # Always sort typewell by depth — interpolation requires ascending order
        tw = tw.sort_values(COL_TW_TVT).reset_index(drop=True)

    return horiz, tw


def load_split(
    data_dir: Path,
    split: str,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Load ALL wells for a given split ('train' or 'test').

    Iterates over all horizontal_well.csv files in the split directory,
    loads each well pair, and concatenates into one big DataFrame.

    Important — column availability differs by split:
        Train wells: MD, X, Y, Z, GR, TVT_input, TVT
        Test wells : MD, X, Y, Z, GR, TVT_input  +  ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA
        After concat, formation top columns will be NaN for all train rows.
        This is expected and handled by LightGBM's native NaN branching.

    Args:
        data_dir: Root data directory (contains train/ and test/ subdirectories)
        split   : 'train' or 'test'
        verbose : Print progress summary if True

    Returns:
        all_horiz : Concatenated DataFrame of all horizontal wells in this split
        tw_dict   : {well_id: typewell_DataFrame} for per-well typewell access
    """
    split_dir = data_dir / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    # Discover all well IDs by scanning for horizontal well CSV files
    h_files  = sorted(split_dir.glob("*__horizontal_well.csv"))
    well_ids = [f.stem.replace("__horizontal_well", "") for f in h_files]

    if not well_ids:
        raise ValueError(f"No horizontal well files found in {split_dir}")

    if verbose:
        print(f"📂 Found {len(well_ids)} wells in {split}/")

    all_horiz = []
    tw_dict   = {}

    for wid in well_ids:
        horiz, tw = load_well_pair(wid, split_dir, split)
        all_horiz.append(horiz)
        if tw is not None:
            tw_dict[wid] = tw

    # Concatenate all wells.
    # ignore_index=False preserves the original CSV row indices in the index,
    # which keeps COL_ROW_IDX perfectly aligned with submission IDs.
    # Wells with different column sets (e.g. train missing formation tops)
    # are aligned by column name — missing columns become NaN automatically.
    combined = pd.concat(all_horiz, ignore_index=False)

    # CRITICAL: the concatenated index has duplicates (each well's CSV index
    # restarts at 0). row_idx (the actual per-well CSV row) already preserves
    #  what we need for submission IDs — the DataFrame's own index must be
    #  unique so that later .loc-based lookups (e.g. in generate_inference)
    #  don't accidentally match rows across different wells.
    combined = combined.reset_index(drop=True)

    if verbose:
        n_wells = len(well_ids)
        n_rows  = len(combined)
        n_pred  = int(combined[COL_IS_PRED].sum())
        n_tw    = len(tw_dict)
        print(f"   {n_rows:,} total rows | {n_pred:,} prediction rows | {n_tw}/{n_wells} typewells loaded")

        # Report TVT label coverage
        if COL_TVT in combined.columns:
            n_labeled = int(combined[COL_TVT].notna().sum())
            print(f"   {n_labeled:,} rows with TVT label")

        # Report formation top column presence — expected only in test
        ft_present = [c for c in FORMATION_TOP_COLS if c in combined.columns]
        ft_null_pct = (
            combined[ft_present].isna().mean().mean() * 100
            if ft_present else 100.0
        )
        if ft_present:
            print(f"   Formation top cols present: {ft_present}")
            print(f"   Formation top null rate: {ft_null_pct:.1f}% "
                  f"({'expected — train wells lack these cols' if split == 'train' else 'OK'})")

    return combined, tw_dict


def load_submission_template(data_dir: Path) -> pd.DataFrame:
    """
    Load the sample_submission.csv and parse the compound row ID.

    The ID format is: {well_id}_{row_index}
    Example: '000d7d20_1442' → well_id='000d7d20', row_idx=1442

    Returns:
        DataFrame with columns: id, tvt, well_id, row_idx
    """
    path = data_dir / "sample_submission.csv"

    if not path.exists():
        raise FileNotFoundError(f"sample_submission.csv not found at {path}")

    sub = pd.read_csv(path)

    # rsplit('_', n=1) splits from the RIGHT with a max of 1 split.
    # This correctly handles well IDs that themselves contain underscores.
    sub[COL_WELL_ID] = sub["id"].str.rsplit("_", n=1).str[0]
    sub[COL_ROW_IDX] = sub["id"].str.rsplit("_", n=1).str[1].astype(int)

    print(f"📋 Submission template: {len(sub):,} rows across {sub[COL_WELL_ID].nunique()} wells")
    for wid, g in sub.groupby(COL_WELL_ID):
        print(f"   {wid}: rows {g[COL_ROW_IDX].min()}–{g[COL_ROW_IDX].max()} ({len(g):,} predictions)")

    return sub


def get_last_known_tvt(horiz_df: pd.DataFrame) -> float:
    """
    Get the last known TVT value immediately before the Prediction Start.

    This is the geological anchor point — the geologist's last confirmed
    position. All model predictions must be continuous from this value.

    Args:
        horiz_df: Single well's horizontal DataFrame

    Returns:
        Float TVT value at PS-1 (last row where TVT_input is not NaN).
        Returns 0.0 if no known TVT exists (edge case).
    """
    known = horiz_df[COL_TVT_INPUT].dropna()

    if len(known) == 0:
        # No known TVT at all — use 0 as a safe fallback
        return 0.0

    # iloc[-1] gives the last non-NaN value, which is exactly at PS-1
    return float(known.iloc[-1])