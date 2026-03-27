"""
approach_b.py — Approach B: M1 regression → deterministic SOYO threshold check.

Pipeline:
  X_m1 → M1 (regression, predicts scan dims or correction deltas)
       → apply SOYO_THRESHOLDS to (pred_dims + known weight_oz)
       → binary label: 0 = SOYO, 1 = fits Mercari
  No M2 classifier. No threshold sweep (fully deterministic after M1).

Active attributes (read by run_cv):
  M1_PARAMS       — model hyperparameters; must include "architecture" key
  M1_TARGET       — "absolute" (default) or "delta"
                    "absolute": M1 predicts scan_length, scan_width, scan_height directly
                    "delta":    M1 predicts (scan_dim − seller_dim) correction; predictions
                                are added back to seller dims to recover absolute scan dims
  SOYO_THRESHOLDS — dict with keys: volume_in3, max_dim_in, weight_oz

Ignored attributes (defined for interface compatibility):
  M2_PARAMS, CLASSIFIER_PARAMS, build_sample_weights, extra_features, resample_training

Supported architectures for M1 (set via "architecture" key in M1_PARAMS):
  "xgb"      — XGBoost  (default)
  "lgbm"     — LightGBM
  "rf"       — sklearn RandomForest
  "lr"       — Ridge regression
  "svm"      — LinearSVR
  "mlp"      — sklearn MLPRegressor
  "catboost" — CatBoost via _catboost_compat wrappers

Experiment block template for train.py
---------------------------------------
approach.M1_PARAMS = dict(
    architecture="xgb", n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, verbosity=0, device="cpu",
)
approach.M1_TARGET = "absolute"   # try "delta" to predict correction instead
approach.SOYO_THRESHOLDS = dict(
    volume_in3 = 12376,   # loosen (raise) to reduce false positives
    max_dim_in = 45,
    weight_oz  = 1600,
)
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

from prepare import get_cv_folds


class Approach:
    """Approach B — M1 regression + deterministic SOYO threshold check."""

    PREPARED_DATA = "prepared_data.pkl"
    RANDOM_STATE  = 42

    # ── Interface attributes (all defined; run_cv uses only those marked "active") ──
    CLASSIFIER_PARAMS = {}    # ignored
    M2_PARAMS         = {}    # ignored

    M1_PARAMS = dict(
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

    M1_TARGET = "absolute"   # "absolute" | "delta"

    SOYO_THRESHOLDS = dict(
        volume_in3 = 12376,
        max_dim_in = 45,
        weight_oz  = 1600,
    )

    @staticmethod
    def build_sample_weights(y_cl_tr):
        """Ignored — no classifier. Defined for interface compatibility."""
        return None

    @staticmethod
    def extra_features(X_base, pred_dims, base_names):
        """Ignored — no M2. Defined for interface compatibility."""
        return X_base

    @staticmethod
    def resample_training(X_tr, y_cl_tr):
        """Ignored — no classifier training. Defined for interface compatibility."""
        return X_tr, y_cl_tr

    # ── Model factory ─────────────────────────────────────────────────────────
    @staticmethod
    def _build_model(params: dict, mode: str):
        """Instantiate a model from a params dict containing an "architecture" key."""
        p    = dict(params)
        arch = p.pop("architecture", "xgb")

        if arch == "xgb":
            cls = xgb.XGBRegressor if mode == "regressor" else xgb.XGBClassifier

        elif arch == "lgbm":
            import lightgbm as lgb
            cls = lgb.LGBMRegressor if mode == "regressor" else lgb.LGBMClassifier

        elif arch == "rf":
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
            cls = RandomForestRegressor if mode == "regressor" else RandomForestClassifier

        elif arch == "lr":
            from sklearn.linear_model import Ridge, LogisticRegression
            cls = Ridge if mode == "regressor" else LogisticRegression

        elif arch == "svm":
            from sklearn.svm import LinearSVC, LinearSVR
            if mode == "regressor":
                return LinearSVR(**p)
            else:
                from sklearn.calibration import CalibratedClassifierCV
                cv = p.pop("calibration_cv", 3)
                return CalibratedClassifierCV(LinearSVC(**p), cv=cv)

        elif arch == "mlp":
            from sklearn.neural_network import MLPRegressor, MLPClassifier
            cls = MLPRegressor if mode == "regressor" else MLPClassifier

        elif arch == "catboost":
            from _catboost_compat import CatBoostRegressorCompat, CatBoostClassifierCompat
            cls = CatBoostRegressorCompat if mode == "regressor" else CatBoostClassifierCompat

        else:
            raise ValueError(
                f"Unknown architecture: {arch!r}. "
                "Valid values: 'xgb', 'lgbm', 'rf', 'lr', 'svm', 'mlp', 'catboost'."
            )

        return cls(**p)

    def run_cv(self) -> float:
        """Run 5-fold CV and return mean oversized-F1. Called by train.py."""
        data = get_cv_folds(self.PREPARED_DATA)

        X_m1    = data["X_m1"]
        X_base  = data["X_base"]
        y_dims  = data["y_dims"]
        y_class = data["y_class"]
        folds   = data["folds"]
        base_names = data["base_feature_names"]

        cat_raw        = data["cat_raw"]
        m1_cat_indices = data["m1_cat_indices"]

        # Column index for label_weight_lb in X_base — needed for weight threshold check
        weight_idx = base_names.index("label_weight_lb")

        # M1_TARGET: "absolute" predicts scan dims directly;
        # "delta" predicts (scan_dim − seller_dim) and adds back seller dims at inference.
        # Seller dims are at X_m1[:, 0:3] (seller_input_length/width/height — numeric, not encoded).
        m1_target = getattr(self, "M1_TARGET", "absolute")

        thr_vol = self.SOYO_THRESHOLDS["volume_in3"]
        thr_dim = self.SOYO_THRESHOLDS["max_dim_in"]
        thr_wt  = self.SOYO_THRESHOLDS["weight_oz"]

        fold_f1s = []

        for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
            X_m1_tr,   X_m1_val,   X_m1_te  = X_m1[train_idx],   X_m1[val_idx],   X_m1[test_idx]
            X_base_te                         = X_base[test_idx]
            y_dims_tr                         = y_dims[train_idx]
            y_cl_tr,   y_cl_val,   y_cl_te   = y_class[train_idx], y_class[val_idx], y_class[test_idx]

            # Per-fold OrdinalEncoder — fit on train only, no test-category leakage
            fold_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            fold_enc.fit(cat_raw[train_idx])
            enc_tr  = fold_enc.transform(cat_raw[train_idx]).astype("float32")
            enc_val = fold_enc.transform(cat_raw[val_idx]).astype("float32")
            enc_te  = fold_enc.transform(cat_raw[test_idx]).astype("float32")
            for j, col_pos in enumerate(m1_cat_indices):
                X_m1_tr[:, col_pos]  = enc_tr[:, j]
                X_m1_val[:, col_pos] = enc_val[:, j]
                X_m1_te[:, col_pos]  = enc_te[:, j]

            # Model 1: predict scan dims (absolute) or correction deltas
            pred_val = np.zeros((len(val_idx),  3), dtype="float32")
            pred_te  = np.zeros((len(test_idx), 3), dtype="float32")

            for i in range(3):
                # i=0 → length, i=1 → width, i=2 → height
                # Seller dim i is at X_m1[:, i] (numeric — not touched by OrdinalEncoder)
                if m1_target == "delta":
                    y_target = (y_dims_tr[:, i] - X_m1_tr[:, i]).astype("float32")
                else:
                    y_target = y_dims_tr[:, i]

                m1 = self._build_model(self.M1_PARAMS, mode="regressor")
                m1.fit(X_m1_tr, y_target)

                if m1_target == "delta":
                    pred_val[:, i] = m1.predict(X_m1_val).astype("float32") + X_m1_val[:, i]
                    pred_te[:, i]  = m1.predict(X_m1_te).astype("float32")  + X_m1_te[:, i]
                else:
                    pred_val[:, i] = m1.predict(X_m1_val).astype("float32")
                    pred_te[:, i]  = m1.predict(X_m1_te).astype("float32")

            # Deterministic SOYO threshold check
            def apply_thresholds(pred_dims, X_base_split):
                pred_l, pred_w, pred_h = pred_dims[:, 0], pred_dims[:, 1], pred_dims[:, 2]
                pred_volume  = pred_l * pred_w * pred_h
                pred_max_dim = np.maximum(np.maximum(pred_l, pred_w), pred_h)
                weight_oz    = X_base_split[:, weight_idx] * 16
                soyo = (pred_volume > thr_vol) | (pred_max_dim > thr_dim) | (weight_oz > thr_wt)
                return (~soyo).astype(int)

            y_pred_val = apply_thresholds(pred_val, X_base[val_idx])
            y_pred_te  = apply_thresholds(pred_te,  X_base_te)

            val_f1  = f1_score(y_cl_val, y_pred_val, pos_label=0, zero_division=0)
            fold_f1 = f1_score(y_cl_te,  y_pred_te,  pos_label=0, zero_division=0)
            fold_f1s.append(fold_f1)
            print(f"  fold {fold_i+1}/5  oversized-F1={fold_f1:.4f}  "
                  f"val-F1={val_f1:.4f}  target={m1_target}  (deterministic)")

        mean_f1 = float(np.mean(fold_f1s))
        std_f1  = float(np.std(fold_f1s))
        print(f"\n  CV oversized-F1: {mean_f1:.4f} ± {std_f1:.4f}")
        return mean_f1


approach = Approach()
