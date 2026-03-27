"""
approach_control.py — Control: pure deterministic SOYO threshold check on seller dims.

No ML. Applies SOYO thresholds directly to seller-reported dimensions.
Acts as the experiment baseline — any learned model must beat this floor.

Pipeline:
  X_base → apply SOYO_THRESHOLDS to seller_max_dim, seller_volume, label_weight_lb
         → binary label: 0 = SOYO, 1 = fits Mercari
  No M1, no M2, no fitting. Fully deterministic.

Active attributes (read by run_cv):
  SOYO_THRESHOLDS — dict with keys: volume_in3, max_dim_in, weight_oz
                    Tighten (lower) to catch more SOYO at cost of false positives.
                    Loosen (raise) to reduce false positives at cost of recall.

All other attributes are defined for interface compatibility only.

Experiment block template for train.py
---------------------------------------
approach.SOYO_THRESHOLDS = dict(
    volume_in3 = 12376,   # cubic inches — lower to catch more near-threshold packages
    max_dim_in = 45,      # inches — lower to add a safety margin
    weight_oz  = 1600,    # ounces — rarely triggered (7 of 2740 SOYO cases)
)
"""
import numpy as np
from sklearn.metrics import f1_score

from prepare import get_cv_folds


class Approach:
    """Control — deterministic SOYO threshold check on seller-reported dims."""

    PREPARED_DATA = "prepared_data.pkl"
    RANDOM_STATE  = 42

    # ── Interface attributes (defined for compatibility; all ignored by run_cv) ──
    M1_PARAMS         = {}
    M2_PARAMS         = {}
    CLASSIFIER_PARAMS = {}
    M1_TARGET         = "absolute"  # ignored — no M1

    SOYO_THRESHOLDS = dict(
        volume_in3 = 12376,   # cubic inches: seller_input_l × seller_input_w × seller_input_h
        max_dim_in = 45,      # inches:        max(seller_input_l, seller_input_w, seller_input_h)
        weight_oz  = 1600,    # ounces:        label_weight_lb × 16
    )

    @staticmethod
    def build_sample_weights(y_cl_tr):
        """Ignored — no classifier. Defined for interface compatibility."""
        return None

    @staticmethod
    def extra_features(X_base, pred_dims, base_names):
        """Ignored — no M1 predictions. Defined for interface compatibility."""
        return X_base

    @staticmethod
    def resample_training(X_tr, y_cl_tr):
        """Ignored — no classifier training. Defined for interface compatibility."""
        return X_tr, y_cl_tr

    def run_cv(self) -> float:
        """Run 5-fold CV and return mean oversized-F1. Called by train.py."""
        data = get_cv_folds(self.PREPARED_DATA)

        X_base     = data["X_base"]
        y_class    = data["y_class"]
        folds      = data["folds"]
        base_names = data["base_feature_names"]

        idx = {name: i for i, name in enumerate(base_names)}

        thr_vol = self.SOYO_THRESHOLDS["volume_in3"]
        thr_dim = self.SOYO_THRESHOLDS["max_dim_in"]
        thr_wt  = self.SOYO_THRESHOLDS["weight_oz"]

        fold_f1s = []

        for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
            # train_idx and val_idx are unused — no model is trained or tuned.
            # The rule is deterministic: apply SOYO thresholds directly to test split.
            X_base_te = X_base[test_idx]
            y_cl_te   = y_class[test_idx]

            seller_max_dim = X_base_te[:, idx["seller_max_dim"]]
            seller_volume  = X_base_te[:, idx["seller_volume"]]
            weight_oz      = X_base_te[:, idx["label_weight_lb"]] * 16  # convert lb → oz

            # A package is SOYO (oversized) if it exceeds any threshold.
            # y_pred = 0 (SOYO / oversized), 1 (fits Mercari) — same encoding as y_class.
            soyo   = (seller_volume > thr_vol) | (seller_max_dim > thr_dim) | (weight_oz > thr_wt)
            y_pred = (~soyo).astype(int)   # 0 = SOYO, 1 = fits

            fold_f1 = f1_score(y_cl_te, y_pred, pos_label=0, zero_division=0)
            fold_f1s.append(fold_f1)
            print(f"  fold {fold_i+1}/5  oversized-F1={fold_f1:.4f}  (seller-dims rule-based)")

        mean_f1 = float(np.mean(fold_f1s))
        std_f1  = float(np.std(fold_f1s))
        print(f"\n  CV oversized-F1: {mean_f1:.4f} ± {std_f1:.4f}")
        return mean_f1


approach = Approach()
