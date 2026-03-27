"""
_catboost_compat.py — Thin wrappers that give CatBoost the same fit/predict_proba
API used by XGBoost and LightGBM in the approach run_cv() loops.

Internal module — not imported directly in train.py. Used by approach files via
_build_model() when architecture="catboost".

CatBoost requires Pool objects for sample_weight and eval_set; these wrappers
build them transparently so run_cv() can call a uniform API.

Keys stripped by both wrappers (XGBoost-specific — will error in CatBoost):
  "verbosity"   — XGBoost log level; CatBoost uses "verbose" (default 0)
  "n_jobs"      — thread control; CatBoost uses "thread_count" (auto by default)
  "device"      — device selection; CatBoost auto-detects CPU/GPU
  "eval_metric" — XGBoost metric name; CatBoost uses "loss_function" / "eval_metric"
                  with different string values — safer to let CatBoost use its default

All other keys in M1_PARAMS / M2_PARAMS are forwarded verbatim to the underlying
CatBoostRegressor or CatBoostClassifier constructor.
"""
import numpy as np

try:
    from catboost import CatBoostRegressor, CatBoostClassifier, Pool
    _CATBOOST_AVAILABLE = True
except ImportError:
    _CATBOOST_AVAILABLE = False


def _require_catboost():
    if not _CATBOOST_AVAILABLE:
        raise ImportError(
            "catboost is not installed in .venv. "
            "Run: .venv/bin/pip install catboost"
        )


class CatBoostRegressorCompat:
    """
    CatBoostRegressor with XGBoost-compatible fit/predict API.

    Accepted params (subset of CatBoost params; others passed through):
        iterations, depth, learning_rate, random_seed, verbose, ...
    """
    def __init__(self, **params):
        _require_catboost()
        # CatBoost uses "verbose" not "verbosity"; map if needed
        params.setdefault("verbose", 0)
        params.pop("verbosity", None)
        params.pop("n_jobs", None)          # CatBoost uses thread_count
        params.pop("device", None)          # CatBoost auto-detects
        params.pop("eval_metric", None)     # use CatBoost default for regression
        self._model = CatBoostRegressor(**params)

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=False):
        train_pool = Pool(X, label=y, weight=sample_weight)
        eval_pool  = Pool(eval_set[0][0], label=eval_set[0][1]) if eval_set else None
        self._model.fit(train_pool, eval_set=eval_pool)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def __getattr__(self, name):
        return getattr(self._model, name)


class CatBoostClassifierCompat:
    """
    CatBoostClassifier with XGBoost-compatible fit/predict_proba API.

    Accepted params (subset of CatBoost params; others passed through):
        iterations, depth, learning_rate, random_seed, verbose,
        auto_class_weights ("Balanced" | "SqrtBalanced" | None), ...
    """
    def __init__(self, **params):
        _require_catboost()
        params.setdefault("verbose", 0)
        params.pop("verbosity", None)
        params.pop("n_jobs", None)
        params.pop("device", None)
        params.pop("eval_metric", None)     # CatBoost uses loss_function instead
        self._model = CatBoostClassifier(**params)

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=False):
        train_pool = Pool(X, label=y, weight=sample_weight)
        eval_pool  = Pool(eval_set[0][0], label=eval_set[0][1]) if eval_set else None
        self._model.fit(train_pool, eval_set=eval_pool)
        return self

    def predict_proba(self, X):
        return self._model.predict_proba(X)

    def predict(self, X):
        return self._model.predict(X)

    def __getattr__(self, name):
        return getattr(self._model, name)
