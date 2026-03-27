"""
train.py — Mutable experiment sandbox for Autoresearch-mlx optimization.
Objective: Maximize F1-Score of the "Oversized" class (is_shipped_with_Mercari = False).

CONTRACT (do not break):
  - Must print exactly one line at the end: val_metric: <float>
  - Loads pre-processed data from prepared_data.pkl via prepare.get_cv_folds()
  - Must complete in < 10 minutes on MacBook Air M2 (16 GB unified memory)

The agent may freely edit the BEGIN EXPERIMENT … END EXPERIMENT block only.

Switching pipeline approach (human only — not the agent):
  Change the module name in the import below, then update the experiment block
  to match the new approach's template (shown in each approach file's docstring).
    approach_control  — deterministic SOYO rule on seller dims (baseline)
    approach_a        — seller dims → direct classifier (no M1)
    approach_b        — M1 regression → deterministic SOYO thresholds (no M2)
    approach_c        — M1 regression → M2 learned classifier  ← current

Switching model architecture (human only — not the agent):
  Change the module name in the HUMAN section below, then let the agent tune
  from the new defaults. Model files: model_xgb, model_lgbm, model_rf, model_lr,
  model_catboost. The agent may also change the "architecture" key inside
  M1_PARAMS / M2_PARAMS as a hypothesis (see program.md).
"""
import warnings
import numpy as np
from approach_a import approach          # ← human changes "approach_control" to switch pipeline

warnings.filterwarnings("ignore")

# ── HUMAN: set model architecture (change "model_xgb" to switch) ─────────────
from model_svm import configure          # ← human changes "model_xgb" to switch architecture
configure(approach)                      # loads M1_PARAMS + M2_PARAMS with library defaults
# ─────────────────────────────────────────────────────────────────────────────

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          BEGIN EXPERIMENT                                    ║
# ║  Agent: modify ONLY this block. Keep everything outside it unchanged.        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── M1 target mode ────────────────────────────────────────────────────────────
# "absolute": M1 predicts scan_length/width/height directly.
# "delta":    M1 predicts (scan_dim − seller_dim); seller dims added back post-prediction.
#             Try "delta" when seller dims are already close to scan dims.
approach.M1_TARGET = "absolute"   # "absolute" | "delta"

# ── Model 1 hyperparameters (regression — predicts scan dims) ─────────────────
# architecture key selects the model class — keep it in every params dict you write.
# See model_*.py files for library-appropriate param templates.
approach.M1_PARAMS = dict(
    architecture    = "xgb",
    n_estimators    = 200,
    max_depth       = 6,
    learning_rate   = 0.05,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = 42,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)

# ── Model 2 hyperparameters (classifier — predicts eligibility) ───────────────
approach.M2_PARAMS = dict(
    architecture    = "xgb",
    n_estimators    = 200,
    max_depth       = 6,
    learning_rate   = 0.05,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    eval_metric     = "logloss",
    random_state    = 42,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)

# Monkey-patch: LGBM 4.6 removed 'verbose' from fit() but approach_a passes it.
# Strip it so eval_set + early stopping can activate properly.
import lightgbm as _lgb
_orig_lgbm_fit = _lgb.LGBMClassifier.fit
def _lgbm_fit_compat(self, X, y, **kwargs):
    kwargs.pop("verbose", None)
    return _orig_lgbm_fit(self, X, y, **kwargs)
_lgb.LGBMClassifier.fit = _lgbm_fit_compat

# approach_a uses CLASSIFIER_PARAMS — early stopping with aucpr (minority-class aware)
approach.CLASSIFIER_PARAMS = dict(
    architecture            = "lgbm",
    n_estimators            = 1000,         # max iterations; early stopping controls actual count
    early_stopping_round    = 50,           # LGBM 4.6 constructor kwarg → activates with eval_set
    metric                  = "auc",        # ROC-AUC for early stopping (rank-based like aucpr)
    num_leaves              = 63,           # ≈ depth 6
    learning_rate           = 0.04,
    subsample               = 0.8,          # row sampling (subsample_freq required)
    subsample_freq          = 1,            # enable row sampling
    colsample_bytree        = 0.7,          # column sampling
    min_child_samples       = 20,           # leaf protection
    random_state            = 42,
    n_jobs                  = -1,
    verbosity               = -1,
)


def build_sample_weights(y_cl_tr: np.ndarray) -> np.ndarray:
    """
    Compute per-sample weights for M2 training.

    Called once per fold with the training labels. Return a float array of the
    same length as y_cl_tr, or None to use uniform weights.

    Notes for the agent
    -------------------
    - Default: upweight oversized (class 0) by the inverse class frequency.
    - To use the model's native imbalance handling instead: return None here AND
      set the appropriate key in M2_PARAMS (scale_pos_weight for XGBoost,
      is_unbalance=True for LightGBM, class_weight for sklearn models).
      Do NOT combine both or the imbalance correction is applied twice.
    - class 0 = oversized (minority), class 1 = fits Mercari (majority)
    """
    return np.where(y_cl_tr == 0, 2.0, 1.0).astype("float32")


approach.build_sample_weights = build_sample_weights

# ── Resampling strategy (optional — Lever 7) ──────────────────────────────────
# Default: no resampling (no-op). Uncomment one of the lines below to override.
# If resampling balances the classes, return None from build_sample_weights above
# to avoid applying imbalance correction twice.
#
# from resample_strategies import undersample_majority, smote_oversample
# approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)
# approach.resample_training = smote_oversample   # requires imbalanced-learn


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
    - idx = {name: i for i, name in enumerate(base_names)} to look up column positions.
    - pred_dims[:, 0] = pred_scan_length
      pred_dims[:, 1] = pred_scan_width
      pred_dims[:, 2] = pred_scan_height
    - has_label_dims (in base_names) is 1.0 if label_length/width/height were
      present in the source data, 0.0 otherwise. label_volume and label_girth
      are 0 when has_label_dims=0.
    """
    idx = {name: i for i, name in enumerate(base_names)}
    pred_l, pred_w, pred_h = pred_dims[:, 0], pred_dims[:, 1], pred_dims[:, 2]

    pred_volume  = (pred_l * pred_w * pred_h).astype("float32")
    pred_girth   = (pred_l + pred_w + pred_h).astype("float32")
    pred_max_dim = np.maximum(np.maximum(pred_l, pred_w), pred_h).astype("float32")

    # Dimensional weight (carrier billing proxy): volume / 139 in³/lb
    pred_dim_wt = (pred_volume / 139).astype("float32")

    # Correction signals: how much does M1 think seller dims are off?
    correction_max_dim   = (pred_max_dim - X_base[:, idx["seller_max_dim"]]).astype("float32")
    correction_vol_ratio = (pred_volume / (X_base[:, idx["seller_volume"]] + 1e-3)).astype("float32")

    new_cols = np.column_stack([
        pred_l,
        pred_w,
        pred_h,
        pred_volume,
        pred_girth,
        pred_max_dim,
        pred_dim_wt,
        correction_max_dim,
        correction_vol_ratio,
    ]).astype("float32")

    return np.hstack([X_base, new_cols])


approach.extra_features = extra_features

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                           END EXPERIMENT                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


if __name__ == "__main__":
    mean_f1 = approach.run_cv()
    # CONTRACT: this line must stay exactly as-is — eval.py and the runner parse it
    print(f"val_metric: {mean_f1:.6f}")
