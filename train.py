"""
train.py — Mutable experiment sandbox for Autoresearch-mlx optimization.
Objective: Maximize F1-Score of the "Oversized" class (is_shipped_with_Mercari = False).

CONTRACT (do not break):
  - Must print exactly one line at the end: val_metric: <float>
  - Loads pre-processed data from prepared_data.pkl via prepare.get_cv_folds()
  - Must complete in < 10 minutes on MacBook Air M2 (16 GB unified memory)

The agent may freely edit the BEGIN EXPERIMENT … END EXPERIMENT block only.
"""
import warnings
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

from prepare import get_cv_folds

warnings.filterwarnings("ignore")

PREPARED_DATA = "prepared_data.pkl"
RANDOM_STATE  = 42

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          BEGIN EXPERIMENT                                   ║
# ║  Agent: modify ONLY this block. Keep everything outside it unchanged.      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── Model 1 hyperparameters (XGBoost Regressor — predicts scan dims) ──────────
M1_PARAMS = dict(
    n_estimators    = 400,
    max_depth       = 8,
    learning_rate   = 0.03,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = RANDOM_STATE,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)

# ── Model 2 hyperparameters (XGBoost Classifier — eligibility) ────────────────
M2_PARAMS = dict(
    n_estimators    = 200,
    max_depth       = 6,
    learning_rate   = 0.05,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    eval_metric     = "logloss",
    random_state    = RANDOM_STATE,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)


def build_sample_weights(y_cl_tr: np.ndarray) -> np.ndarray:
    """
    Compute per-sample weights for M2 training.

    Called once per fold with the training labels. Return a float array of the
    same length as y_cl_tr, or None to use uniform weights.

    Notes for the agent
    -------------------
    - Default: upweight oversized (class 0) by the inverse class frequency.
    - To use XGBoost's native scale_pos_weight instead: return None here AND
      set scale_pos_weight in M2_PARAMS. Note that scale_pos_weight still applies
      when sample_weight=None — do NOT return inverse-freq weights while also
      setting scale_pos_weight or you will double-count the imbalance.
    - class 0 = oversized (minority), class 1 = fits Mercari (majority)
    """
    n_minority, n_majority = np.bincount(y_cl_tr)  # index 0 = oversized, index 1 = fits
    return np.where(y_cl_tr == 0, n_majority / n_minority, 1.0).astype("float32")


def extra_features(X_base: np.ndarray, pred_dims: np.ndarray,
                   base_names: list) -> np.ndarray:
    """
    Engineer additional M2 features from base features + M1 predictions.

    Parameters
    ----------
    X_base      : float32 array (n, p) — pre-computed base features from prepare.py
    pred_dims   : float32 array (n, 3) — M1-predicted [scan_length, scan_width, scan_height]
    base_names  : list[str]            — column names for X_base

    Returns
    -------
    X_augmented : float32 array (n, p + k) — base features + new columns appended

    Notes for the agent
    -------------------
    - Keep new feature arrays as float32 to stay within 16 GB unified memory.
    - Avoid one-hot encoding high-cardinality columns — use ordinal or numerical.
    - pred_dims[:, 0] = pred_scan_length
      pred_dims[:, 1] = pred_scan_width
      pred_dims[:, 2] = pred_scan_height
    - has_label_dims (in base_names) is 1.0 if label_length/width/height were
      present in the source data, 0.0 otherwise. label_volume and label_girth
      are 0 when has_label_dims=0.
    """
    # Helper: allow agent to find indices by name easily
    idx = {name: i for i, name in enumerate(base_names)}

    # Example: agent can now use X_base[:, idx['label_weight_lb']]
    pred_l, pred_w, pred_h = pred_dims[:, 0], pred_dims[:, 1], pred_dims[:, 2]

    pred_volume = (pred_l * pred_w * pred_h).astype("float32")
    pred_girth  = (pred_l + pred_w + pred_h).astype("float32")

    seller_dim_wt = (X_base[:, idx["seller_input_length"]] *
                     X_base[:, idx["seller_input_width"]]  *
                     X_base[:, idx["seller_input_height"]] / 139).astype("float32")
    pred_dim_wt   = (pred_volume / 139).astype("float32")
    dim_wt_ratio  = (seller_dim_wt / (X_base[:, idx["label_weight_lb"]] + 1e-3)).astype("float32")

    diff_l   = (X_base[:, idx["label_length"]] - X_base[:, idx["seller_input_length"]]).astype("float32")
    diff_w   = (X_base[:, idx["label_width"]]  - X_base[:, idx["seller_input_width"]]).astype("float32")
    diff_h   = (X_base[:, idx["label_height"]] - X_base[:, idx["seller_input_height"]]).astype("float32")
    max_diff = np.maximum(np.maximum(np.abs(diff_l), np.abs(diff_w)), np.abs(diff_h)).astype("float32")

    new_cols = np.column_stack([
        pred_l,
        pred_w,
        pred_h,
        pred_volume,
        pred_girth,
        seller_dim_wt,
        pred_dim_wt,
        dim_wt_ratio,
        diff_l,
        diff_w,
        diff_h,
        max_diff,
    ]).astype("float32")

    return np.hstack([X_base, new_cols])

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           END EXPERIMENT                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


# ── Threshold sweep — maximise F1 for oversized class (pos_label=0) ───────────
def best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.10, 0.0
    for t in np.arange(0.10, 0.90, 0.01):
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ── CV loop ───────────────────────────────────────────────────────────────────
def run_cv() -> float:
    data = get_cv_folds(PREPARED_DATA)

    X_m1       = data["X_m1"]               # (n, 7)  M1 inputs
    X_base     = data["X_base"]             # (n, p)  pre-computed M2 base features
    y_dims     = data["y_dims"]             # (n, 3)  scan_length/width/height
    y_class    = data["y_class"]            # (n,)    is_shipped_with_Mercari
    folds      = data["folds"]
    base_names = data["base_feature_names"]

    # Categorical raw strings + column positions — used for per-fold re-encoding
    cat_raw          = data["cat_raw"]
    m1_cat_indices   = data["m1_cat_indices"]
    base_cat_indices = data["base_cat_indices"]

    fold_f1s = []

    for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
        # ── Split (fancy indexing returns copies — safe to overwrite) ──────────
        X_m1_tr,    X_m1_val,    X_m1_te    = X_m1[train_idx],   X_m1[val_idx],   X_m1[test_idx]
        X_base_tr,  X_base_val,  X_base_te  = X_base[train_idx], X_base[val_idx], X_base[test_idx]
        y_dims_tr                            = y_dims[train_idx]
        y_cl_tr,    y_cl_val,    y_cl_te    = y_class[train_idx], y_class[val_idx], y_class[test_idx]

        # ── Per-fold OrdinalEncoder — fit on train only, no test-category leakage ──
        fold_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        fold_enc.fit(cat_raw[train_idx])
        enc_tr  = fold_enc.transform(cat_raw[train_idx]).astype("float32")
        enc_val = fold_enc.transform(cat_raw[val_idx]).astype("float32")
        enc_te  = fold_enc.transform(cat_raw[test_idx]).astype("float32")
        for j, col_pos in enumerate(m1_cat_indices):
            X_m1_tr[:, col_pos]  = enc_tr[:, j]
            X_m1_val[:, col_pos] = enc_val[:, j]
            X_m1_te[:, col_pos]  = enc_te[:, j]
        for j, col_pos in enumerate(base_cat_indices):
            X_base_tr[:, col_pos]  = enc_tr[:, j]
            X_base_val[:, col_pos] = enc_val[:, j]
            X_base_te[:, col_pos]  = enc_te[:, j]

        # ── Model 1: predict scan dims (fit on train only) ────────────────────
        pred_tr  = np.zeros((len(train_idx), 3), dtype="float32")
        pred_val = np.zeros((len(val_idx),   3), dtype="float32")
        pred_te  = np.zeros((len(test_idx),  3), dtype="float32")

        for i in range(3):                  # scan_length, width, height
            m1 = xgb.XGBRegressor(**M1_PARAMS)
            # OOF predictions for train — prevents in-sample leakage into M2 training
            pred_tr[:, i]  = cross_val_predict(
                xgb.XGBRegressor(**M1_PARAMS), X_m1_tr, y_dims_tr[:, i], cv=3
            ).astype("float32")
            m1.fit(X_m1_tr, y_dims_tr[:, i])
            pred_val[:, i] = m1.predict(X_m1_val).astype("float32")
            pred_te[:, i]  = m1.predict(X_m1_te).astype("float32")

        # ── Feature engineering ────────────────────────────────────────────────
        X_tr  = extra_features(X_base_tr,  pred_tr,  base_names)
        X_val = extra_features(X_base_val, pred_val, base_names)
        X_te  = extra_features(X_base_te,  pred_te,  base_names)

        # ── Class weighting ────────────────────────────────────────────────────
        sample_weights = build_sample_weights(y_cl_tr)

        # ── Model 2: classify eligibility (fit on train only) ─────────────────
        # eval_set is always passed so the agent can enable early stopping by
        # adding early_stopping_rounds to M2_PARAMS without touching this loop.
        m2 = xgb.XGBClassifier(**M2_PARAMS)
        m2.fit(X_tr, y_cl_tr, sample_weight=sample_weights,
               eval_set=[(X_val, y_cl_val)], verbose=False)

        # ── Threshold tuning on val, evaluation on test ───────────────────────
        y_prob_val = m2.predict_proba(X_val)[:, 1]
        t          = best_threshold(y_cl_val, y_prob_val)
        y_prob     = m2.predict_proba(X_te)[:, 1]
        y_pred     = (y_prob >= t).astype(int)

        fold_f1 = f1_score(y_cl_te, y_pred, pos_label=0, zero_division=0)
        fold_f1s.append(fold_f1)
        print(f"  fold {fold_i+1}/5  oversized-F1={fold_f1:.4f}  threshold={t:.2f}")

    mean_f1 = float(np.mean(fold_f1s))
    std_f1  = float(np.std(fold_f1s))
    print(f"\n  CV oversized-F1: {mean_f1:.4f} ± {std_f1:.4f}")
    return mean_f1


if __name__ == "__main__":
    mean_f1 = run_cv()
    # CONTRACT: this line must stay exactly as-is — eval.py and the runner parse it
    print(f"val_metric: {mean_f1:.6f}")
