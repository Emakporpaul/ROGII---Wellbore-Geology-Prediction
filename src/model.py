"""
This module manages training, cross-validation loops, and model inference.

Features:
    - Implements Well-Grouped Cross Validation (GroupKFold) to stop spatial leakage.
    - Trains LightGBM with robust early stopping.
    - Prepares predictions cleanly formatted for submission.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, root_mean_squared_error

import pyarrow.parquet as pq

from src.postprocess import enforce_physical_constraints

COL_WELL_ID = "well_id"
COL_TVT     = "TVT"
COL_IS_PRED = "is_pred"


def load_train_lean(
    parquet_path,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Load the train parquet file column-by-column to stay within RAM.

    Why column-by-column?
        pd.read_parquet loads ALL requested columns as float64 first,
        then a cast creates a SECOND copy — peak RAM = 3.5 GB (float64)
        + 1.8 GB (float32 copy) = 5.3 GB. That crashes an 8 GB laptop.

        Reading one column at a time means peak RAM per column is only
        ~38 MB (float64) + ~19 MB (float32) = ~57 MB before the float64
        copy is released. The accumulated float32 result grows to ~1.6 GB
        total — well within normal laptop RAM.

    Args:
        parquet_path : Path to train_features.parquet
        feature_cols : List of model feature column names

    Returns:
        Lean DataFrame with feature_cols + metadata, features as float32.
    """
    parquet_path = str(parquet_path)

    # Metadata columns — kept as-is (small, mixed types)
    meta_cols = [
        "TVT", "TVT_input", "well_id",
        "row_idx", "ps_row", "is_pred", "split",
    ]

    # Check which columns actually exist in the file
    available = set(pq.read_schema(parquet_path).names)
    feat_to_load = [c for c in feature_cols if c in available]
    meta_to_load = [c for c in meta_cols     if c in available]

    print(f"  Reading {len(feat_to_load)} feature cols + "
          f"{len(meta_to_load)} meta cols column-by-column...")

    # Open the parquet file once — reuse the handle for every column read
    pf = pq.ParquetFile(parquet_path)

    # Read metadata columns first (small, not cast)
    meta_df = pf.read(columns=meta_to_load).to_pandas()

    # Read each feature column individually
    # After reading each column as float64 we immediately cast to float32
    # and discard the float64 array — peak per column is ~57 MB
    feat_arrays = {}
    for i, col in enumerate(feat_to_load, 1):
        if i % 20 == 0 or i == len(feat_to_load):
            print(f"  {i}/{len(feat_to_load)} columns loaded...")

        # Read single column as a pyarrow Table, convert to numpy float32
        col_array = (
            pf.read(columns=[col])      # float64 pyarrow array (~38 MB)
              .column(col)              # extract the column
              .to_pydict()[col]         # list of values
        )
        # Cast directly to float32 — the float64 list is released immediately
        feat_arrays[col] = np.array(col_array, dtype=np.float32)

    # Assemble the final lean DataFrame
    feat_df = pd.DataFrame(feat_arrays)

    # Combine features and metadata
    df = pd.concat([feat_df, meta_df], axis=1)

    del feat_arrays, feat_df, meta_df   # release intermediate objects

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Returns the columns the model will train and predict on.

    Explicitly excludes:
      - Target and partial label columns (TVT, TVT_input)
      - Metadata columns added during loading (well_id, row_idx etc.)
      - Internal pipeline columns (__raw_pred etc.)
      - Formation top raw columns (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA)
        These exist in train wells but NOT in test wells, so including them
        would cause a KeyError when predicting on test_feat.
        Their derived features (dist_to_, tvt_from_) were already removed
        from the pipeline — these raw columns must be excluded here too.
      - Any object (string) dtype columns
    """
    drop_cols = {
        # Target and label columns — never a feature
        "TVT", "TVT_input",
        # Loading metadata
        "well_id", "split", "row_idx", "ps_row", "is_pred",
        # Internal pipeline temporaries
        "id", "__raw_pred", "__smoothed_pred", "__raw_model_pred", "__final_pred",
        # Formation top raw columns — train-only, absent from test wells
        # Keeping these would cause KeyError during test inference
        "ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA",
    }

    return [
        c for c in df.columns
        if c not in drop_cols
        and df[c].dtype != "object"   # exclude string columns
    ]


def load_train_lean(
    parquet_path,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Load the train parquet file using minimum RAM.

    Strategy:
        1. Read only the columns we actually need (features + metadata)
           — parquet is columnar so unneeded columns are never decompressed
        2. Cast numeric feature columns to float32 immediately
           — halves the memory footprint vs the float64 default

    Args:
        parquet_path : Path to train_features.parquet
        feature_cols : List of model feature column names

    Returns:
        Lean DataFrame containing only feature_cols + essential metadata,
        with all feature columns cast to float32.
    """
    # Columns we must keep alongside the features
    meta_cols = ["TVT", "TVT_input", "well_id", "row_idx", "ps_row", "is_pred", "split"]

    # Only read columns that exist in the parquet file
    # (some meta cols may not be present in every version of the file)
    import pyarrow.parquet as pq
    parquet_schema = pq.read_schema(parquet_path)
    available_cols = set(parquet_schema.names)

    read_cols = [c for c in feature_cols + meta_cols if c in available_cols]

    # Read only the needed columns — parquet skips all others at the byte level
    # This alone saves ~(99-90)/99 = ~9% of IO, but the real saving is the cast below
    df = pd.read_parquet(parquet_path, columns=read_cols)

    # Cast feature columns to float32 immediately before any other operation.
    # This halves their RAM: 5M rows × 86 cols × 8 bytes → × 4 bytes = 1.63 GB
    float_cols = [c for c in feature_cols if c in df.columns]
    df[float_cols] = df[float_cols].astype(np.float32)

    return df


def train_evaluate_lgb(
    train_df: pd.DataFrame,
    n_splits: int = 3,
) -> tuple[list, pd.Series, float]:
    """
    Train a LightGBM ensemble using GroupKFold cross-validation by well_id.

    Memory strategy:
        - Expects features already cast to float32 (done in load_train_lean)
        - Slices per fold directly from the float32 DataFrame — no extra copy
        - Releases fold data explicitly after each fold with del
        - Saves each fold model to models/ folder immediately after training
          so we don't hold all fold models in RAM simultaneously

    Returns:
        models    : List of trained LightGBM boosters (one per fold)
        oof_preds : Series of OOF predictions indexed like train_df input
        oof_rmse  : Global OOF RMSE across all folds
    """
    features = get_feature_columns(train_df)

    # Filter to labeled rows — rows where TVT is not NaN
    labeled_mask = train_df[COL_TVT].notna()
    train_clean  = train_df[labeled_mask]

    print(f"Training on {len(train_clean):,} rows × {len(features)} features")
    print(f"GroupKFold n_splits={n_splits} across {train_clean[COL_WELL_ID].nunique()} wells")

    # Features are already float32 from load_train_lean — just select columns
    # Using .values converts to numpy array which LightGBM prefers
    X      = train_clean[features]
    y      = train_clean[COL_TVT].values.astype(np.float32)
    groups = train_clean[COL_WELL_ID].values

    gkf       = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(train_clean), dtype=np.float32)
    models    = []

    # Ensure models directory exists — created by user, but guard anyway
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    lgb_params = {
        "objective"         : "regression",
        "metric"            : "rmse",
        "learning_rate"     : 0.05,
        "num_leaves"        : 127,
        "max_depth"         : -1,     # controlled by num_leaves
        "feature_fraction"  : 0.8,    # use 80% of features per tree
        "bagging_fraction"  : 0.8,    # use 80% of rows per tree
        "bagging_freq"      : 1,
        "min_child_samples" : 20,     # prevents overfitting on small leaf groups
        "reg_alpha"         : 0.1,    # L1 regularisation
        "reg_lambda"        : 1.0,    # L2 regularisation
        "verbose"           : -1,     # silence per-iteration output
        "random_state"      : 42,
        "n_jobs"            : -1,     # use all CPU cores
    }

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups), start=1
    ):
        print(f"\n{'─'*50}")
        print(f"Fold {fold}/{n_splits}")
        print(f"  Train : {len(train_idx):,} rows | Val : {len(val_idx):,} rows")

        # Slice directly — no copy, just a view into the float32 DataFrame
        X_tr,  y_tr  = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx],   y[val_idx]

        # free_raw_data=True releases the raw array after LightGBM builds
        # its internal bin structure — saves ~0.5 GB during training
        ds_train = lgb.Dataset(X_tr,  label=y_tr,  free_raw_data=True)
        ds_val   = lgb.Dataset(X_val, label=y_val,
                               reference=ds_train, free_raw_data=True)

        model = lgb.train(
            params          = lgb_params,
            train_set       = ds_train,
            num_boost_round = 1500,
            valid_sets      = [ds_train, ds_val],
            valid_names     = ["train", "val"],
            callbacks       = [
                # Stop if val RMSE doesn't improve for 100 rounds
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                # Print score every 300 rounds so we know it's running
                lgb.log_evaluation(period=300),
            ],
        )

        # OOF predictions for this fold's validation wells
        oof_preds[val_idx] = model.predict(
            X_val, num_iteration=model.best_iteration
        )

        fold_rmse = float(root_mean_squared_error(y_val, oof_preds[val_idx]))
        print(f"  Fold {fold} OOF RMSE : {fold_rmse:.5f} ft")
        print(f"  Best iteration      : {model.best_iteration}")

        # Save model to disk immediately — each fold saved independently
        # so you can reload specific folds without re-training everything
        model_path = model_dir / f"lgb_fold_{fold}.txt"
        model.save_model(str(model_path))
        print(f"  Saved → {model_path}")

        models.append(model)

        # Explicitly release fold data before the next fold loads
        # This prevents two folds' worth of data sitting in RAM simultaneously
        del ds_train, ds_val, X_tr, X_val, y_tr, y_val

    print(f"\n{'─'*50}")

    # Rebuild OOF Series with the correct index for downstream merging
    oof_series = pd.Series(
        oof_preds,
        index=train_clean.index,
        name="oof_pred",
    )

    global_rmse = float(root_mean_squared_error(y, oof_preds))
    print(f"Global OOF RMSE : {global_rmse:.5f} ft")
    print(f"Models saved to : {model_dir.resolve()}")

    return models, oof_series, global_rmse


def generate_inference(
    models: list,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Average fold predictions on test rows, apply physical constraints
    per well, and return a DataFrame with (well_id, row_idx, tvt).

    The write-back uses a pre-allocated numpy array indexed positionally
    rather than df.loc[label] — this avoids the ValueError that occurs
    when test_df has non-contiguous index labels (which happens because
    we loaded with ignore_index=False, preserving original CSV row indices
    that repeat across wells: well1 has 0..5277, well2 has 0..7558 etc).

    Returns:
        DataFrame with columns [well_id, row_idx, tvt] for submission merging.
    """
    features = get_feature_columns(test_df)

    # Cast to float32 to match training dtype
    X_test = test_df[features].astype(np.float32)

    # Average raw predictions across all fold models — reduces variance
    raw_preds = np.zeros(len(test_df), dtype=np.float32)
    for model in models:
        raw_preds += model.predict(X_test).astype(np.float32) / len(models)

    # Pre-allocate final predictions array — same length as test_df
    # We fill this positionally to avoid any label-index misalignment
    final_preds = np.full(len(test_df), np.nan, dtype=np.float64)

    # Build a positional lookup: original label index → integer position
    # test_df.index contains the original CSV row indices (non-contiguous)
    # We need to map well_group.index labels back to positions in test_df
    label_to_pos = {label: pos for pos, label in enumerate(test_df.index)}

    for well_id, well_group in test_df.groupby(COL_WELL_ID, sort=True):
        # Get the integer positions of this well's rows in test_df
        positions = np.array([label_to_pos[lbl] for lbl in well_group.index])

        # Extract this well's raw predictions by position
        well_raw_preds = raw_preds[positions]

        # Attach raw predictions so enforce_physical_constraints can read them
        well_group = well_group.copy()
        well_group["__raw_model_pred"] = well_raw_preds

        # Apply gap correction + Savitzky-Golay smoothing
        well_final = enforce_physical_constraints(
            well_group,
            well_raw_preds,
        )

        # Write back by position — avoids all label-index issues
        final_preds[positions] = well_final

    # Build output DataFrame using test_df's metadata columns
    result = pd.DataFrame({
        "well_id" : test_df[COL_WELL_ID].values,
        "row_idx" : test_df[COL_ROW_IDX].values,
        "tvt"     : final_preds,
    })

    # Return only the rows the submission requires (is_pred == True)
    pred_mask = test_df[COL_IS_PRED].astype(bool).values
    return result[pred_mask].reset_index(drop=True)