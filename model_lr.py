"""
model_lr.py — Linear model configuration (Ridge for M1, Logistic Regression for M2).

Usage in train.py HUMAN section:
    from model_lr import configure
    configure(approach)

Linear model notes for the agent
-----------------------------------
- M1: Ridge regression. alpha is the regularisation strength (higher = more
  regularised). Try alpha in [0.01, 0.1, 1.0, 10.0].
- M2: LogisticRegression. C = 1/regularisation (higher C = less regularised).
  class_weight="balanced" adjusts for the 601:1 imbalance automatically.
- solver="lbfgs" supports multinomial loss and is efficient for medium datasets.
  For large datasets (>100k), try solver="saga" with max_iter=500.
- No device, verbosity, n_estimators, or eval_metric — linear models don't use these.
- eval_set is not supported; run_cv() falls back to plain fit() automatically.
- Linear models are fast (~seconds per fold) — useful as a baseline to confirm
  that tree models are genuinely adding value.
- feature_names_in_ warnings can appear; safe to ignore (data is numpy arrays).
"""


def configure(approach) -> None:
    """Set M1 to Ridge and M2 to LogisticRegression with sensible defaults."""
    approach.M1_PARAMS = dict(
        architecture = "lr",
        alpha        = 1.0,         # Ridge regularisation strength
    )
    approach.M2_PARAMS = dict(
        architecture = "lr",
        C            = 1.0,         # inverse regularisation (higher = less regularised)
        class_weight = "balanced",  # handles 601:1 imbalance
        solver       = "lbfgs",
        max_iter     = 300,
        random_state = 42,
        n_jobs       = -1,
    )
