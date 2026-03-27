"""
approach_a.py — Approach A: seller-reported dims → direct classifier (no M1).

Pipeline:
  X_base → resample_training (optional)
          → classifier (CLASSIFIER_PARAMS)
          → threshold sweep on val → F1 on test
  No M1 regression. Relies solely on listing-time features in X_base,
  including threshold proximity features and DIM weight computed in prepare.py.

Active attributes (read by run_cv):
  CLASSIFIER_PARAMS    — model hyperparameters; must include "architecture" key
  build_sample_weights — fn(y_cl_tr) -> float32 array | None
  resample_training    — fn(X_tr, y_cl_tr) -> (X_rs, y_rs); default: no-op

Ignored attributes (defined for interface compatibility):
  M1_PARAMS, M2_PARAMS, SOYO_THRESHOLDS, M1_TARGET, extra_features

Supported architectures (set via "architecture" key in CLASSIFIER_PARAMS):
  "xgb"      — XGBoost  (default)
  "lgbm"     — LightGBM
  "rf"       — sklearn RandomForest (no eval_set — runs full n_estimators)
  "lr"       — LogisticRegression
  "svm"      — LinearSVC + CalibratedClassifierCV (no eval_set, may not support sample_weight)
  "mlp"      — sklearn MLPClassifier (no eval_set, no sample_weight — use resample_training)
  "catboost" — CatBoost via _catboost_compat wrappers

Experiment block template for train.py
---------------------------------------
approach.CLASSIFIER_PARAMS = dict(
    architecture="xgb", n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
    random_state=42, n_jobs=-1, verbosity=0, device="cpu",
)

def build_sample_weights(y_cl_tr):
    n_minority, n_majority = np.bincount(y_cl_tr)
    return np.where(y_cl_tr == 0, n_majority / n_minority, 1.0).astype("float32")
approach.build_sample_weights = build_sample_weights

# Optional: add resampling before classifier fit
# from resample_strategies import undersample_majority
# approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

from prepare import get_cv_folds


class Approach:
    """Approach A — direct classifier on X_base, no M1 regression."""

    PREPARED_DATA = "prepared_data.pkl"
    RANDOM_STATE  = 42

    # ── Interface attributes (all defined; run_cv uses only those marked "active") ──
    M1_PARAMS       = {}    # ignored
    M2_PARAMS       = {}    # ignored
    SOYO_THRESHOLDS = {}    # ignored
    M1_TARGET       = "absolute"  # ignored (no M1)

    CLASSIFIER_PARAMS = dict(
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

    @staticmethod
    def build_sample_weights(y_cl_tr: np.ndarray) -> np.ndarray:
        """
        Compute per-sample weights for classifier training.

        Return a float32 array of the same length as y_cl_tr, or None for uniform weights.

        Notes for the agent
        -------------------
        - Default: upweight oversized (class 0) by inverse class frequency.
        - To use the model's native imbalance handling: return None here and set
          the appropriate key in CLASSIFIER_PARAMS (scale_pos_weight for XGBoost,
          is_unbalance for LightGBM, class_weight for sklearn).
          Do NOT combine both or imbalance correction is applied twice.
        - For "svm" and "mlp" architectures, sample_weight may not be supported;
          use resample_training() instead.
        - class 0 = oversized (minority), class 1 = fits Mercari (majority)
        """
        n_minority, n_majority = np.bincount(y_cl_tr)
        return np.where(y_cl_tr == 0, n_majority / n_minority, 1.0).astype("float32")

    @staticmethod
    def extra_features(X_base, pred_dims, base_names):
        """Ignored — no M1 predictions. Defined for interface compatibility."""
        return X_base

    @staticmethod
    def resample_training(X_tr: np.ndarray, y_cl_tr: np.ndarray) -> tuple:
        """
        Resample (X_tr, y_cl_tr) before classifier fit. Default: no-op.

        Override to apply undersampling or oversampling:
            from resample_strategies import undersample_majority, smote_oversample
            approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)

        Notes for the agent
        -------------------
        - Applied after encoding, before model fit.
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

        X_base     = data["X_base"]
        y_class    = data["y_class"]
        folds      = data["folds"]

        cat_raw          = data["cat_raw"]
        base_cat_indices = data["base_cat_indices"]

        fold_f1s = []

        for fold_i, (train_idx, val_idx, test_idx) in enumerate(folds):
            X_base_tr, X_base_val, X_base_te = X_base[train_idx], X_base[val_idx], X_base[test_idx]
            y_cl_tr,   y_cl_val,   y_cl_te   = y_class[train_idx], y_class[val_idx], y_class[test_idx]

            # Per-fold OrdinalEncoder — fit on train only, no test-category leakage
            fold_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            fold_enc.fit(cat_raw[train_idx])
            enc_tr  = fold_enc.transform(cat_raw[train_idx]).astype("float32")
            enc_val = fold_enc.transform(cat_raw[val_idx]).astype("float32")
            enc_te  = fold_enc.transform(cat_raw[test_idx]).astype("float32")
            for j, col_pos in enumerate(base_cat_indices):
                X_base_tr[:, col_pos]  = enc_tr[:, j]
                X_base_val[:, col_pos] = enc_val[:, j]
                X_base_te[:, col_pos]  = enc_te[:, j]

            # Optional resampling before fit
            X_tr_rs, y_cl_tr_rs = self.resample_training(X_base_tr, y_cl_tr)

            # Class weighting (on resampled labels)
            sample_weights = self.build_sample_weights(y_cl_tr_rs)

            # Classifier: trained directly on X_base
            clf = self._build_model(self.CLASSIFIER_PARAMS, mode="classifier")
            try:
                clf.fit(X_tr_rs, y_cl_tr_rs, sample_weight=sample_weights,
                        eval_set=[(X_base_val, y_cl_val)], verbose=False)
            except TypeError:
                try:
                    clf.fit(X_tr_rs, y_cl_tr_rs, sample_weight=sample_weights)
                except TypeError:
                    # model does not support sample_weight (e.g. MLPClassifier)
                    # use resample_training() to handle imbalance instead
                    clf.fit(X_tr_rs, y_cl_tr_rs)

            # Threshold tuning on val, evaluation on test
            y_prob_val = clf.predict_proba(X_base_val)[:, 1]
            t          = self._best_threshold(y_cl_val, y_prob_val)
            y_prob     = clf.predict_proba(X_base_te)[:, 1]
            y_pred     = (y_prob >= t).astype(int)

            fold_f1 = f1_score(y_cl_te, y_pred, pos_label=0, zero_division=0)
            fold_f1s.append(fold_f1)
            print(f"  fold {fold_i+1}/5  oversized-F1={fold_f1:.4f}  threshold={t:.2f}")

        mean_f1 = float(np.mean(fold_f1s))
        std_f1  = float(np.std(fold_f1s))
        print(f"\n  CV oversized-F1: {mean_f1:.4f} ± {std_f1:.4f}")
        return mean_f1


approach = Approach()
