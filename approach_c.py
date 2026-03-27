"""
approach_c.py — Approach C: M1 regression → M2 learned classifier.

Pipeline:
  X_m1 → M1 (regression, predicts scan dims or correction deltas)
       → extra_features(X_base + pred_dims) = X_aug
       → resample_training (optional)
       → M2 (classifier, predicts eligibility)
       → threshold sweep on val → F1 on test

Active attributes (read by run_cv):
  M1_PARAMS            — model hyperparameters; must include "architecture" key
  M2_PARAMS            — model hyperparameters; must include "architecture" key
  M1_TARGET            — "absolute" (default) or "delta"
                         "absolute": M1 predicts scan dims directly
                         "delta":    M1 predicts (scan_dim − seller_dim); added back at inference
  build_sample_weights — fn(y_cl_tr) -> float32 array | None
  extra_features       — fn(X_base, pred_dims, base_names) -> X_aug
  resample_training    — fn(X_tr, y_cl_tr) -> (X_rs, y_rs); default: no-op

Ignored attributes (defined for interface compatibility):
  CLASSIFIER_PARAMS, SOYO_THRESHOLDS

Supported architectures (set via "architecture" key in params):
  "xgb"      — XGBoost  (default)
  "lgbm"     — LightGBM
  "rf"       — sklearn RandomForest (no eval_set — runs full n_estimators)
  "lr"       — Ridge (M1) + LogisticRegression (M2)
  "svm"      — LinearSVR (M1) + LinearSVC+calibration (M2)
  "mlp"      — sklearn MLPRegressor/MLPClassifier (no sample_weight — use resample_training)
  "catboost" — CatBoost via _catboost_compat wrappers

Experiment block template for train.py
---------------------------------------
approach.M1_PARAMS = dict(
    architecture="xgb", n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, verbosity=0, device="cpu",
)
approach.M2_PARAMS = dict(
    architecture="xgb", n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
    random_state=42, n_jobs=-1, verbosity=0, device="cpu",
)
approach.M1_TARGET = "absolute"  # try "delta" to predict correction instead

def build_sample_weights(y_cl_tr):
    n_minority, n_majority = np.bincount(y_cl_tr)
    return np.where(y_cl_tr == 0, n_majority / n_minority, 1.0).astype("float32")
approach.build_sample_weights = build_sample_weights

def extra_features(X_base, pred_dims, base_names):
    idx = {name: i for i, name in enumerate(base_names)}
    pred_l, pred_w, pred_h = pred_dims[:, 0], pred_dims[:, 1], pred_dims[:, 2]
    pred_volume  = (pred_l * pred_w * pred_h).astype("float32")
    pred_girth   = (pred_l + pred_w + pred_h).astype("float32")
    pred_max_dim = np.maximum(np.maximum(pred_l, pred_w), pred_h).astype("float32")
    pred_dim_wt          = (pred_volume / 139).astype("float32")
    correction_max_dim   = (pred_max_dim - X_base[:, idx["seller_max_dim"]]).astype("float32")
    correction_vol_ratio = (pred_volume / (X_base[:, idx["seller_volume"]] + 1e-3)).astype("float32")
    new_cols = np.column_stack([
        pred_l, pred_w, pred_h, pred_volume, pred_girth,
        pred_max_dim, pred_dim_wt, correction_max_dim, correction_vol_ratio,
    ]).astype("float32")
    return np.hstack([X_base, new_cols])
approach.extra_features = extra_features

# Optional resampling:
# from resample_strategies import undersample_majority
# approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

from prepare import get_cv_folds


class Approach:
    """Approach C — M1 regression + M2 learned classifier."""

    PREPARED_DATA = "prepared_data.pkl"
    RANDOM_STATE  = 42

    # ── Interface attributes (all defined; run_cv uses only those marked "active") ──
    CLASSIFIER_PARAMS = {}    # ignored
    SOYO_THRESHOLDS   = {}    # ignored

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

    M2_PARAMS = dict(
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

    M1_TARGET = "absolute"   # "absolute" | "delta"

    @staticmethod
    def build_sample_weights(y_cl_tr: np.ndarray) -> np.ndarray:
        """
        Compute per-sample weights for M2 training.

        Return a float32 array of the same length as y_cl_tr, or None for uniform weights.

        Notes for the agent
        -------------------
        - Default: upweight oversized (class 0) by inverse class frequency.
        - To use the model's native imbalance handling: return None here and set
          the appropriate key in M2_PARAMS (scale_pos_weight for XGBoost,
          is_unbalance for LightGBM, class_weight for sklearn).
          Do NOT combine both or imbalance correction is applied twice.
        - For "svm" and "mlp" architectures, sample_weight may not be supported;
          use resample_training() instead.
        - class 0 = oversized (minority), class 1 = fits Mercari (majority)
        """
        n_minority, n_majority = np.bincount(y_cl_tr)
        return np.where(y_cl_tr == 0, n_majority / n_minority, 1.0).astype("float32")

    @staticmethod
    def extra_features(X_base: np.ndarray, pred_dims: np.ndarray,
                       base_names: list) -> np.ndarray:
        """
        Engineer additional M2 features from base features + M1 predictions.

        Parameters
        ----------
        X_base      : float32 array (n, p)
        pred_dims   : float32 array (n, 3) — [pred_scan_length, pred_scan_width, pred_scan_height]
        base_names  : list[str] — column names for X_base

        Returns
        -------
        X_aug : float32 array (n, p + 9)
            Appended columns: pred_l, pred_w, pred_h, pred_volume, pred_girth,
            pred_max_dim, pred_dim_wt, correction_max_dim, correction_vol_ratio

        Notes for the agent
        -------------------
        - Keep new arrays as float32 to stay within 16 GB unified memory.
        - idx = {name: i for i, name in enumerate(base_names)} for column lookups.
        - pred_dims[:, 0/1/2] = pred_scan_length / width / height (always absolute).
        - correction_max_dim > 0 means M1 corrected the dominant dim upward (under-reported).
        - correction_vol_ratio > 1 means M1 predicts larger volume than seller reported.
        - has_label_dims in base_names is 1.0 if label dims were present, 0.0 otherwise.
        """
        idx = {name: i for i, name in enumerate(base_names)}

        pred_l, pred_w, pred_h = pred_dims[:, 0], pred_dims[:, 1], pred_dims[:, 2]

        pred_volume  = (pred_l * pred_w * pred_h).astype("float32")
        pred_girth   = (pred_l + pred_w + pred_h).astype("float32")
        pred_max_dim = np.maximum(np.maximum(pred_l, pred_w), pred_h).astype("float32")

        # M1-correction ratio features
        pred_dim_wt          = (pred_volume / 139).astype("float32")
        correction_max_dim   = (pred_max_dim - X_base[:, idx["seller_max_dim"]]).astype("float32")
        correction_vol_ratio = (pred_volume / (X_base[:, idx["seller_volume"]] + 1e-3)).astype("float32")

        new_cols = np.column_stack([
            pred_l, pred_w, pred_h, pred_volume, pred_girth,
            pred_max_dim, pred_dim_wt, correction_max_dim, correction_vol_ratio,
        ]).astype("float32")

        return np.hstack([X_base, new_cols])

    @staticmethod
    def resample_training(X_tr: np.ndarray, y_cl_tr: np.ndarray) -> tuple:
        """
        Resample (X_tr, y_cl_tr) before M2 fit. Default: no-op.

        Override to apply undersampling or oversampling:
            from resample_strategies import undersample_majority, smote_oversample
            approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)

        Notes for the agent
        -------------------
        - Applied after extra_features(), before M2 fit.
        - build_sample_weights() runs on the resampled y — if resampling already
          balances the classes, return None from build_sample_weights() to avoid
          double-counting the imbalance correction.
        """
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

    # ── Threshold sweep — maximise F1 for oversized class (pos_label=0) ───────
    @staticmethod
    def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        best_t, best_f1 = 0.10, 0.0
        for t in np.arange(0.10, 0.90, 0.01):
            y_pred = (y_prob >= t).astype(int)
            f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        return best_t

    def run_cv(self) -> float:
        """Run 5-fold CV and return mean oversized-F1. Called by train.py."""
        data = get_cv_folds(self.PREPARED_DATA)

        X_m1       = data["X_m1"]
        X_base     = data["X_base"]
        y_dims     = data["y_dims"]
        y_class    = data["y_class"]
        folds      = data["folds"]
        base_names = data["base_feature_names"]

        cat_raw          = data["cat_raw"]
        m1_cat_indices   = data["m1_cat_indices"]
        base_cat_indices = data["base_cat_indices"]

        # M1_TARGET: "absolute" predicts scan dims directly;
        # "delta" predicts (scan_dim − seller_dim) and adds back seller dims at inference.
        # Seller dims are at X_m1[:, 0:3] (numeric — not modified by OrdinalEncoder).
        m1_target = getattr(self, "M1_TARGET", "absolute")

        fold_f1s = []

        for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
            X_m1_tr,   X_m1_val,   X_m1_te   = X_m1[train_idx],   X_m1[val_idx],   X_m1[test_idx]
            X_base_tr, X_base_val, X_base_te  = X_base[train_idx], X_base[val_idx], X_base[test_idx]
            y_dims_tr                          = y_dims[train_idx]
            y_cl_tr,   y_cl_val,   y_cl_te    = y_class[train_idx], y_class[val_idx], y_class[test_idx]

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
            for j, col_pos in enumerate(base_cat_indices):
                X_base_tr[:, col_pos]  = enc_tr[:, j]
                X_base_val[:, col_pos] = enc_val[:, j]
                X_base_te[:, col_pos]  = enc_te[:, j]

            # Model 1: predict scan dims (OOF on train to prevent M2 training leakage)
            pred_tr  = np.zeros((len(train_idx), 3), dtype="float32")
            pred_val = np.zeros((len(val_idx),   3), dtype="float32")
            pred_te  = np.zeros((len(test_idx),  3), dtype="float32")

            for i in range(3):
                # i=0 → length, i=1 → width, i=2 → height
                # Seller dim i is at X_m1[:, i] (numeric — not touched by OrdinalEncoder)
                if m1_target == "delta":
                    y_target = (y_dims_tr[:, i] - X_m1_tr[:, i]).astype("float32")
                else:
                    y_target = y_dims_tr[:, i]

                m1_oof = self._build_model(self.M1_PARAMS, mode="regressor")
                oof_preds = cross_val_predict(
                    m1_oof, X_m1_tr, y_target, cv=3
                ).astype("float32")

                if m1_target == "delta":
                    pred_tr[:, i] = oof_preds + X_m1_tr[:, i]
                else:
                    pred_tr[:, i] = oof_preds

                m1 = self._build_model(self.M1_PARAMS, mode="regressor")
                m1.fit(X_m1_tr, y_target)

                if m1_target == "delta":
                    pred_val[:, i] = m1.predict(X_m1_val).astype("float32") + X_m1_val[:, i]
                    pred_te[:, i]  = m1.predict(X_m1_te).astype("float32")  + X_m1_te[:, i]
                else:
                    pred_val[:, i] = m1.predict(X_m1_val).astype("float32")
                    pred_te[:, i]  = m1.predict(X_m1_te).astype("float32")

            # Feature engineering (always receives absolute predicted dims)
            X_tr  = self.extra_features(X_base_tr,  pred_tr,  base_names)
            X_val = self.extra_features(X_base_val, pred_val, base_names)
            X_te  = self.extra_features(X_base_te,  pred_te,  base_names)

            # Optional resampling before M2 fit
            X_tr_rs, y_cl_tr_rs = self.resample_training(X_tr, y_cl_tr)

            # Class weighting (on resampled labels)
            sample_weights = self.build_sample_weights(y_cl_tr_rs)

            # Model 2: classify eligibility
            m2 = self._build_model(self.M2_PARAMS, mode="classifier")
            try:
                m2.fit(X_tr_rs, y_cl_tr_rs, sample_weight=sample_weights,
                       eval_set=[(X_val, y_cl_val)], verbose=False)
            except TypeError:
                try:
                    m2.fit(X_tr_rs, y_cl_tr_rs, sample_weight=sample_weights)
                except TypeError:
                    # model does not support sample_weight (e.g. MLPClassifier)
                    # use resample_training() to handle imbalance instead
                    m2.fit(X_tr_rs, y_cl_tr_rs)

            # Threshold tuning on val, evaluation on test
            y_prob_val = m2.predict_proba(X_val)[:, 1]
            t          = self._best_threshold(y_cl_val, y_prob_val)
            y_prob     = m2.predict_proba(X_te)[:, 1]
            y_pred     = (y_prob >= t).astype(int)

            fold_f1 = f1_score(y_cl_te, y_pred, pos_label=0, zero_division=0)
            fold_f1s.append(fold_f1)
            print(f"  fold {fold_i+1}/5  oversized-F1={fold_f1:.4f}  threshold={t:.2f}  "
                  f"target={m1_target}")

        mean_f1 = float(np.mean(fold_f1s))
        std_f1  = float(np.std(fold_f1s))
        print(f"\n  CV oversized-F1: {mean_f1:.4f} ± {std_f1:.4f}")
        return mean_f1


approach = Approach()
