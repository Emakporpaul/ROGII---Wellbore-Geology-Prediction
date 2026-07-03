"""
This makes src a proper Python package and exposes a clean top-level API.

Usage from any notebook:
    from src import load_split, build_features_all_wells, COL_GR
"""

from src.data_loader import (
    load_split,
    load_submission_template,
    get_last_known_tvt,
    find_ps_row,
    COL_MD, COL_X, COL_Y, COL_Z,
    COL_GR, COL_TVT, COL_TVT_INPUT,
    COL_WELL_ID, COL_ROW_IDX, COL_PS_ROW, COL_IS_PRED,
    FORMATION_TOP_COLS,
)

from src.features import (
    build_features_all_wells,
    build_features_for_well
)

from src.postprocess import (
    enforce_physical_constraints,
    smooth_well_predictions,
)

from src.model import (
    train_evaluate_lgb,
    generate_inference,
    get_feature_columns,
    load_train_lean
)

__all__ = [
    # data_loader
    "load_split", "load_submission_template",
    "get_last_known_tvt", "find_ps_row",
    # features
    "build_features_all_wells", "build_features_for_well",
    # postprocess
    "enforce_physical_constraints", "smooth_well_predictions",
    # model
    "train_evaluate_lgb", "generate_inference", "get_feature_columns",
    # constants
    "COL_MD", "COL_X", "COL_Y", "COL_Z",
    "COL_GR", "COL_TVT", "COL_TVT_INPUT",
    "COL_WELL_ID", "COL_ROW_IDX", "COL_PS_ROW", "COL_IS_PRED",
    "FORMATION_TOP_COLS",
]