"""
prepare.py — One-time data preparation for the AutoResearch pipeline.

Loads a raw parquet file, engineers base features, encodes categoricals,
derives targets, generates locked Stratified 5-Fold indices, and saves
everything to prepared_data.pkl for fast, reproducible re-use by train.py.

Usage:
    python prepare.py                                  # uses default DATA_PATH
    python prepare.py data/scan_data_01.parquet        # explicit input
    python prepare.py data/scan_data_01.parquet prepared_data.pkl
"""
import gc
import os
import pickle
import sys
import warnings
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH        = "data/scan_data_*.parquet"
OUTPUT_PATH      = "prepared_data.pkl"
N_FOLDS          = 5
RANDOM_STATE     = 42

# SOYO physical thresholds — a package is SOYO (label=0) if it exceeds ANY of these.
# Voluntary SOYO (seller chose own carrier but package fits) is labeled 1 (fits).
# carrier_billing_account is NOT used as a label signal — only these thresholds are.
SOYO_VOLUME_THRESHOLD  = 12376   # cubic inches:  scan_l × scan_w × scan_h
SOYO_DIM_THRESHOLD     = 45      # inches:         max single scan dimension
SOYO_WEIGHT_OZ_THRESHOLD = 1600  # ounces:         label_weight_lb × 16

# Columns cast to float32 (all numeric columns used anywhere in the pipeline)
NUM_COLS = [
    "seller_input_length", "seller_input_width", "seller_input_height",
    "label_length",        "label_width",        "label_height",
    "label_weight_lb",
    "scan_length",         "scan_width",          "scan_height",
]

# Optional numeric columns — included in X_base only if present in the downloaded data.
# To activate: add these columns to the BigQuery download query and re-run prepare.py.
OPTIONAL_NUM_COLS = [
    "label_min_weight_lb",       # minimum weight for the chosen shipping class
    "max_suggested_weight_lb",   # suggested class ceiling shown to seller
    "min_suggested_weight_lb",   # suggested class floor shown to seller
]

# Categorical columns — saved as raw strings; re-encoded per fold in train.py to prevent leakage
CAT_COLS = ["shipping_class_name", "service_class", "carrier"]

# Optional categorical columns — encoded globally here (not per fold).
# Geographic features; low target-leakage risk so global encoding is acceptable.
# zip_code_from is derived to zip3_from (3-digit SCF zone) in engineer_base_features().
OPTIONAL_CAT_COLS = [
    "state_from",    # seller's state (~50 unique values)
]

# M1 raw features (subset of NUM_COLS + CAT_COLS)
M1_FEATURE_COLS = [
    "seller_input_length", "seller_input_width", "seller_input_height",
    "label_weight_lb",
    "shipping_class_name", "service_class", "carrier",
]

# M1 regression targets (saved as y_dims)
M1_TARGET_COLS = ["scan_length", "scan_width", "scan_height"]

# Base listing-time features — shared across all three modeling approaches:
#   Approach A (seller-direct):  use X_base as-is, no M1 predictions added
#   Approach B (M1 + rules):     use X_m1 for M1; apply soyo_thresholds to M1 output
#   Approach C (M1 + M2):        use X_m1 for M1; X_base + M1 predictions for M2
# Optional columns (OPTIONAL_NUM_COLS, OPTIONAL_CAT_COLS, derived) are appended
# dynamically at build time if present in the loaded data.
BASE_M2_FEATURE_COLS = [
    # Seller-reported dims
    "seller_input_length", "seller_input_width", "seller_input_height",
    # Seller-derived volumetric
    "seller_volume", "seller_girth", "seller_max_dim",
    "seller_dim_wt", "seller_dim_wt_ratio",
    # Threshold proximity — signed distance from each SOYO rule at listing time
    # (positive = within threshold, negative = already exceeds)
    "margin_to_max_dim", "margin_to_volume", "margin_to_weight_oz",
    # Hard flags: seller dims exceed threshold regardless of M1 correction
    "seller_exceeds_max_dim", "seller_exceeds_volume",
    # Label dims (0-filled when absent; has_label_dims is the explicit indicator)
    "label_length", "label_width", "label_height",
    "label_volume", "label_girth", "has_label_dims",
    # Weight and shipping metadata
    "label_weight_lb",
    "shipping_class_name", "service_class", "carrier",
]

# Columns that must be non-null for the row to be usable
# label_length/width/height are optional M2 features — rows missing them are still valid
REQUIRED_NONNULL_COLS = [
    "seller_input_length", "seller_input_width", "seller_input_height",
    "label_weight_lb",
    "scan_length",         "scan_width",          "scan_height",
    "shipping_class_name", "service_class",        "carrier",
]

# Rows must be strictly positive in these dimension columns
REQUIRED_POSITIVE_COLS = [
    "seller_input_length", "seller_input_width", "seller_input_height",
    "scan_length",         "scan_width",          "scan_height",
]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_raw(path: str) -> pd.DataFrame:
    files = glob.glob(path)
    print(f"  Found {len(files)} files matching {path}")
    
    # Strip BigQuery parquet metadata (contains 'dbdate' and NUMERIC types that
    # pandas/numpy cannot handle) then load with date_as_object=True so that
    # any remaining date columns come through as plain Python objects rather
    # than triggering "TypeError: data type 'dbdate' not understood".
    df_list = [
        pq.read_table(f).replace_schema_metadata({}).to_pandas(date_as_object=True)
        for f in files
    ]
    df = pd.concat(df_list, ignore_index=True)
    
    print(f"  Total rows combined: {len(df):,}")
    return df


# ── Numeric casting to float32 ────────────────────────────────────────────────
def cast_numerics(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUM_COLS + OPTIONAL_NUM_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


# ── Target derivation ─────────────────────────────────────────────────────────
def derive_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label = 0 (SOYO) if the package exceeds ANY physical threshold.
    Label = 1 (fits Mercari) otherwise — including voluntary SOYO rows where
    the seller chose their own carrier but the package is within all thresholds.

    carrier_billing_account is intentionally NOT used here: it conflates forced
    SOYO (threshold exceeded) with voluntary SOYO (seller preference), which
    would add label noise and teach the model seller behavior instead of physics.
    """
    scan_volume  = df["scan_length"] * df["scan_width"] * df["scan_height"]
    scan_max_dim = df[["scan_length", "scan_width", "scan_height"]].max(axis=1)
    weight_oz    = df["label_weight_lb"] * 16

    soyo = (
        (scan_volume  > SOYO_VOLUME_THRESHOLD) |
        (scan_max_dim > SOYO_DIM_THRESHOLD)    |
        (weight_oz    > SOYO_WEIGHT_OZ_THRESHOLD)
    )
    # Encoding: 0 = SOYO (minority, positive class for F1), 1 = fits Mercari
    df["is_shipped_with_Mercari"] = (~soyo).astype("int8")
    return df


# ── Derived base features ─────────────────────────────────────────────────────
def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    # ── Seller-reported dim derivatives ───────────────────────────────────────
    df["seller_volume"]  = (
        df["seller_input_length"] *
        df["seller_input_width"]  *
        df["seller_input_height"]
    ).astype("float32")
    df["seller_girth"]   = (
        df["seller_input_length"] +
        df["seller_input_width"]  +
        df["seller_input_height"]
    ).astype("float32")
    df["seller_max_dim"] = df[
        ["seller_input_length", "seller_input_width", "seller_input_height"]
    ].max(axis=1).astype("float32")

    # ── Label dims (optional; 0-filled when absent) ────────────────────────────
    # has_label_dims: 1 if label dims are present, 0 if missing.
    # Makes the "missing" signal explicit rather than hidden in NaN structure.
    df["has_label_dims"] = df["label_length"].notna().astype("float32")

    if all(c in df.columns for c in ["label_length", "label_width", "label_height"]):
        # Fill NaN with 0 for ALL label dim columns so X_base is fully finite.
        # has_label_dims=0 is the clean signal for "no label dims"; the 0-filled
        # values prevent silent NaN propagation in feature interactions.
        for col in ["label_length", "label_width", "label_height"]:
            df[col] = df[col].fillna(0).astype("float32")
        df["label_volume"] = (
            df["label_length"] * df["label_width"] * df["label_height"]
        ).astype("float32")
        df["label_girth"]  = (
            df["label_length"] + df["label_width"] + df["label_height"]
        ).astype("float32")
    else:
        for col in ["label_length", "label_width", "label_height",
                    "label_volume", "label_girth"]:
            df[col] = np.float32(0)

    # ── Threshold proximity features ───────────────────────────────────────────
    # Signed distance from each SOYO threshold using seller-reported values.
    # Positive = within threshold (safe), negative = already exceeds at listing time.
    df["margin_to_max_dim"]   = (SOYO_DIM_THRESHOLD    - df["seller_max_dim"]).astype("float32")
    df["margin_to_volume"]    = (SOYO_VOLUME_THRESHOLD  - df["seller_volume"]).astype("float32")
    df["margin_to_weight_oz"] = (SOYO_WEIGHT_OZ_THRESHOLD - df["label_weight_lb"] * 16).astype("float32")

    # Hard binary flags: seller dims already exceed threshold →
    # package is deterministic SOYO even before any M1 correction.
    df["seller_exceeds_max_dim"] = (df["seller_max_dim"] > SOYO_DIM_THRESHOLD).astype("float32")
    df["seller_exceeds_volume"]  = (df["seller_volume"]  > SOYO_VOLUME_THRESHOLD).astype("float32")

    # ── DIM weight features ────────────────────────────────────────────────────
    # Carriers bill by max(actual_weight, dim_weight). dim_wt_ratio encodes
    # how "light for size" a package is — high ratio = suspect oversized.
    df["seller_dim_wt"]       = (df["seller_volume"] / 139).astype("float32")
    df["seller_dim_wt_ratio"] = (df["seller_dim_wt"] / (df["label_weight_lb"] + 1e-3)).astype("float32")

    # ── Optional: shipping class boundary features ─────────────────────────────
    # Available only if label_min_weight_lb is in the downloaded data.
    if "label_min_weight_lb" in df.columns:
        df["weight_class_ratio"] = (
            df["label_weight_lb"] / (df["label_min_weight_lb"] + 1e-3)
        ).astype("float32")
        df["weight_above_min"] = (
            df["label_weight_lb"] - df["label_min_weight_lb"]
        ).astype("float32")

    # ── Optional: geographic features ─────────────────────────────────────────
    # Available only if zip_code_from is in the downloaded data.
    # Truncated to 3-digit SCF zone to reduce cardinality (~40k zips → ~1k zones).
    if "zip_code_from" in df.columns:
        df["zip3_from"] = df["zip_code_from"].astype(str).str[:3].fillna("000")

    return df


# ── Cleaning ──────────────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=[c for c in REQUIRED_NONNULL_COLS if c in df.columns])
    df = df[(df[REQUIRED_POSITIVE_COLS] > 0).all(axis=1)]
    df = df.reset_index(drop=True)
    print(f"  Rows after cleaning: {len(df):,}  (dropped {before - len(df):,})")
    return df


# ── Main preparation ──────────────────────────────────────────────────────────
def prepare(data_path: str = DATA_PATH, output_path: str = OUTPUT_PATH) -> dict:
    print("\n── Step 1: Load raw data ────────────────────────────────────────────")
    df = load_raw(data_path)

    print("\n── Step 2: Cast numerics to float32 ─────────────────────────────────")
    df = cast_numerics(df)

    print("\n── Step 3: Derive target ─────────────────────────────────────────────")
    df = derive_target(df)

    print("\n── Step 4: Engineer base features ───────────────────────────────────")
    df = engineer_base_features(df)

    print("\n── Step 5: Clean rows ────────────────────────────────────────────────")
    df = clean(df)

    n_rows = len(df)
    n_soyo = int((df["is_shipped_with_Mercari"] == 0).sum())
    print(f"  Class balance — Fits Mercari: {n_rows - n_soyo:,} "
          f"({(n_rows - n_soyo)/n_rows*100:.1f}%) | "
          f"SOYO: {n_soyo:,} ({n_soyo/n_rows*100:.1f}%)")

    print("\n── Step 6: Encode categoricals ──────────────────────────────────────")
    # Save raw strings BEFORE encoding — train.py re-fits encoder per fold to prevent leakage
    cat_raw = df[CAT_COLS].astype(str).values          # (n, 3) object array, preserved for CV
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df[CAT_COLS] = enc.fit_transform(df[CAT_COLS].astype(str)).astype("float32")
    print(f"  Encoded (per-fold re-encodable): {CAT_COLS}")

    # Encode optional categorical columns globally — geographic, low leakage risk.
    # These are NOT added to cat_raw so train.py's per-fold re-encoding is unaffected.
    opt_cats_present = [
        c for c in OPTIONAL_CAT_COLS + (["zip3_from"] if "zip_code_from" in df.columns else [])
        if c in df.columns
    ]
    if opt_cats_present:
        enc_opt = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df[opt_cats_present] = enc_opt.fit_transform(
            df[opt_cats_present].astype(str)
        ).astype("float32")
        print(f"  Encoded (global, optional): {opt_cats_present}")
    else:
        enc_opt = None
        print("  No optional categorical columns present in data.")

    print("\n── Step 7: Build feature matrices ───────────────────────────────────")
    # X_m1: features fed into Model 1 (regression) — unchanged
    X_m1 = df[M1_FEATURE_COLS].values.astype("float32")

    # X_base: all listing-time features, shared across Approaches A, B, and C.
    #   Approach A uses X_base directly (no M1 predictions).
    #   Approach C passes X_base to extra_features() in train.py, which appends M1 predictions.
    # Start with the fixed base columns, then append optional derived columns present in data.
    optional_derived = []
    if "weight_class_ratio" in df.columns:
        optional_derived += ["weight_class_ratio", "weight_above_min"]
    if "max_suggested_weight_lb" in df.columns:
        optional_derived += ["max_suggested_weight_lb", "min_suggested_weight_lb"]
    optional_derived += opt_cats_present

    available_base = [c for c in BASE_M2_FEATURE_COLS if c in df.columns] + optional_derived
    X_base = df[available_base].values.astype("float32")

    # Regression targets (scan dims — M1 supervision signal for Approaches B and C)
    y_dims = df[M1_TARGET_COLS].values.astype("float32")

    # Classification target (all approaches)
    y_class = df["is_shipped_with_Mercari"].values.astype("int8")

    # Column positions of CAT_COLS within each feature matrix (for per-fold re-encoding)
    m1_cat_indices   = [M1_FEATURE_COLS.index(c)  for c in CAT_COLS if c in M1_FEATURE_COLS]
    base_cat_indices = [available_base.index(c)   for c in CAT_COLS if c in available_base]

    print(f"  X_m1   shape: {X_m1.shape}   cat cols at indices {m1_cat_indices}")
    print(f"  X_base shape: {X_base.shape}  cat cols at indices {base_cat_indices}")
    if optional_derived:
        print(f"  Optional columns in X_base: {optional_derived}")
    print(f"  y_dims shape: {y_dims.shape}")
    print(f"  y_class shape: {y_class.shape}")

    print("\n── Step 8: Generate locked Stratified 5-Fold indices ────────────────")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for fold_i, (train_val_idx, test_idx) in enumerate(skf.split(X_base, y_class)):
        # Each fold gets its own seed so inner val splits are independently randomised
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=0.2, random_state=RANDOM_STATE + fold_i
        )
        tr_rel, val_rel = next(sss.split(X_base[train_val_idx], y_class[train_val_idx]))
        train_idx = train_val_idx[tr_rel]
        val_idx   = train_val_idx[val_rel]
        folds.append((train_idx.copy(), val_idx.copy(), test_idx.copy()))
    for i, (tr, val, te) in enumerate(folds):
        soyo_rate = (y_class[te] == 0).mean() * 100
        print(f"  Fold {i+1}: train={len(tr):,}  val={len(val):,}  test={len(te):,}  "
              f"soyo-in-test={soyo_rate:.1f}%")

    print("\n── Step 9: Free raw dataframe from memory ───────────────────────────")
    del df
    gc.collect()
    print("  Raw dataframe freed.")

    artifact = {
        # ── Feature matrices ──────────────────────────────────────────────────
        "X_m1":               X_m1,    # (n, m1_features) — M1 regression input
        "X_base":             X_base,  # (n, base_features) — all listing-time features
        "m1_feature_names":   M1_FEATURE_COLS,
        "base_feature_names": available_base,
        # ── Targets ───────────────────────────────────────────────────────────
        "y_dims":          y_dims,    # (n, 3) float32 — scan_length/width/height (M1 target)
        "y_class":         y_class,   # (n,)   int8    — 0=SOYO, 1=fits (M2/classifier target)
        "dim_target_names": M1_TARGET_COLS,
        # ── Fold indices ──────────────────────────────────────────────────────
        "folds": folds,               # list of (train_idx, val_idx, test_idx)
        # ── Categorical encoding ──────────────────────────────────────────────
        "cat_raw":           cat_raw,          # (n, 3) object — raw strings for per-fold re-encoding
        "m1_cat_indices":    m1_cat_indices,   # positions of CAT_COLS in X_m1
        "base_cat_indices":  base_cat_indices, # positions of CAT_COLS in X_base
        "encoder":           enc,              # global OrdinalEncoder (inspection / inference only)
        "encoder_optional":  enc_opt,          # global encoder for optional cat cols (or None)
        "cat_cols":          CAT_COLS,
        "optional_cat_cols": opt_cats_present,
        # ── SOYO thresholds ───────────────────────────────────────────────────
        # Used for: target derivation (all approaches) and Approach B's
        # deterministic threshold check on M1-predicted dimensions.
        "soyo_thresholds": {
            "volume_in3":  SOYO_VOLUME_THRESHOLD,   # scan_l × scan_w × scan_h > this
            "max_dim_in":  SOYO_DIM_THRESHOLD,      # max(scan_l, scan_w, scan_h) > this
            "weight_oz":   SOYO_WEIGHT_OZ_THRESHOLD, # label_weight_lb × 16 > this
        },
        # ── Approach routing ──────────────────────────────────────────────────
        "approach_support": {
            "A_seller_direct":  "X_base only — no M1 predictions; use seller dims + threshold proximity features",
            "B_m1_plus_rules":  "X_m1 → M1 regression → apply soyo_thresholds to predicted dims",
            "C_m1_plus_m2":     "X_m1 → M1 regression → X_base + pred_dims for M2 classifier",
        },
        # ── Metadata ──────────────────────────────────────────────────────────
        "meta": {
            "n_rows":      n_rows,
            "n_folds":     N_FOLDS,
            "n_soyo":      n_soyo,
            "soyo_pct":    round(n_soyo / n_rows * 100, 2),
            "source_file": data_path,
            "optional_cols_present": optional_derived,
        },
    }

    print(f"\n── Step 10: Save to {output_path} ────────────────────────────────────")
    with open(output_path, "wb") as f:
        pickle.dump(artifact, f, protocol=5)
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Saved {output_path}  ({size_mb:.1f} MB)")

    return artifact


# ── Public API for train.py ───────────────────────────────────────────────────
def get_cv_folds(pkl_path: str = OUTPUT_PATH) -> dict:
    """
    Load prepared data and return a dict with everything train.py needs.

    Returns
    -------
    dict with keys:
        X_m1                float32 array (n, m1_features) — M1 regression input
        X_base              float32 array (n, base_features) — all listing-time features,
                            all finite (no NaN). Supports all three modeling approaches:
                              A: use directly (seller dims + threshold proximity features)
                              B: use X_m1 for M1; apply soyo_thresholds to M1 output
                              C: use X_m1 for M1; X_base + pred_dims for M2 classifier
        y_dims              float32 array (n, 3) — scan_length/width/height (M1 target)
        y_class             int8 array (n,) — 0=SOYO, 1=fits Mercari (classifier target)
        folds               list of (train_idx, val_idx, test_idx) — N_FOLDS tuples
        cat_raw             object array (n, 3) — raw categorical strings for per-fold re-encoding
        m1_cat_indices      list[int] — positions of CAT_COLS in X_m1
        base_cat_indices    list[int] — positions of CAT_COLS in X_base
        encoder             OrdinalEncoder fitted on full dataset (inspection / inference only)
        encoder_optional    OrdinalEncoder for optional cat cols, or None if absent
        cat_cols            list[str] — the 3 main categorical columns
        optional_cat_cols   list[str] — optional categorical columns present in this dataset
        soyo_thresholds     dict — volume_in3, max_dim_in, weight_oz thresholds
        approach_support    dict — human-readable routing notes per approach
        m1_feature_names    list[str]
        base_feature_names  list[str]
        dim_target_names    list[str]
        meta                dict — n_rows, n_folds, soyo_pct, source_file, optional_cols_present
    """
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data_path   = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    output_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH
    prepare(data_path, output_path)
    print("\nDone. Import with:")
    print("  from prepare import get_cv_folds")
    print(f"  data = get_cv_folds('{output_path}')")
