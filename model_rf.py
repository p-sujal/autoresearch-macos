"""
model_rf.py — Random Forest model configuration.

Usage in train.py HUMAN section:
    from model_rf import configure
    configure(approach)

Random Forest notes for the agent
-----------------------------------
- class_weight="balanced_subsample" applies balanced weighting per tree
  (resampled per bootstrap). Preferable to "balanced" for bagging models.
- No learning_rate or eval_metric — RF does not use gradient boosting.
- No device or verbosity keys — sklearn does not accept these.
- eval_set is not supported; run_cv() falls back to plain fit() automatically.
- n_estimators=200 is usually sufficient; RF performance plateaus early.
- max_features="sqrt" (default for classifiers) is a good starting point.
  Try max_features=0.3–0.5 for high-dimensional feature sets.
- Increase min_samples_leaf (e.g. 2–5) to reduce overfitting on the tiny
  minority class (498 positive examples).
"""


def configure(approach) -> None:
    """Set M1 and M2 to Random Forest with sensible tabular defaults."""
    approach.M1_PARAMS = dict(
        architecture    = "rf",
        n_estimators    = 200,
        max_depth       = None,     # fully grown trees by default
        max_features    = "sqrt",
        min_samples_leaf= 1,
        random_state    = 42,
        n_jobs          = -1,
    )
    approach.M2_PARAMS = dict(
        architecture    = "rf",
        n_estimators    = 200,
        max_depth       = None,
        max_features    = "sqrt",
        min_samples_leaf= 2,        # slight regularisation for tiny minority class
        class_weight    = "balanced_subsample",
        random_state    = 42,
        n_jobs          = -1,
    )
