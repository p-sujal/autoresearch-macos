"""
model_catboost.py — CatBoost model configuration.

Usage in train.py HUMAN section:
    from model_catboost import configure
    configure(approach)

CatBoost notes for the agent
-------------------------------
- CatBoost is often competitive out-of-the-box for imbalanced tabular data.
- auto_class_weights="Balanced" is CatBoost's native minority upweighting.
  "SqrtBalanced" is a softer alternative. Set to None to use sample_weight instead.
- depth (not max_depth) controls tree depth; typical range 4–10.
- iterations (not n_estimators) is the number of trees.
- Do NOT include XGBoost-specific keys: device, verbosity, eval_metric, n_jobs.
  The compat wrapper strips these automatically, but clean params are preferred.
- eval_set is handled via Pool objects internally by _catboost_compat.py.
- CatBoost is installed in .venv. If missing: .venv/bin/pip install catboost
"""


def configure(approach) -> None:
    """Set M1 and M2 to CatBoost via the compat wrapper with sensible defaults."""
    approach.M1_PARAMS = dict(
        architecture    = "catboost",
        iterations      = 200,
        depth           = 6,
        learning_rate   = 0.05,
        random_seed     = 42,
        verbose         = 0,
    )
    approach.M2_PARAMS = dict(
        architecture        = "catboost",
        iterations          = 200,
        depth               = 6,
        learning_rate       = 0.05,
        auto_class_weights  = "Balanced",   # native imbalance handling
        random_seed         = 42,
        verbose             = 0,
    )
