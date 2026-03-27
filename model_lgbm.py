"""
model_lgbm.py — LightGBM model configuration.

Usage in train.py HUMAN section:
    from model_lgbm import configure
    configure(approach)

LightGBM-specific notes for the agent
--------------------------------------
- Use num_leaves (not max_depth) as the primary complexity control.
  Typical range: 15–127. Start at 31; raise for more capacity.
- is_unbalance=True is LightGBM's native minority-class upweighting.
  Do NOT combine with sample_weight inverse-frequency — pick one.
- verbose=-1 suppresses all output (LightGBM is chatty by default).
- Do NOT include XGBoost-specific keys: device, verbosity, eval_metric.
- early_stopping_rounds goes in fit(), not in params. To enable, add
  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)] in the
  eval_set try block inside run_cv() — or just raise n_estimators and
  let it run to completion (simpler for research).
"""


def configure(approach) -> None:
    """Set M1 and M2 to LightGBM with sensible tabular defaults."""
    approach.M1_PARAMS = dict(
        architecture    = "lgbm",
        n_estimators    = 300,
        num_leaves      = 31,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        random_state    = 42,
        n_jobs          = -1,
        verbose         = -1,
    )
    approach.M2_PARAMS = dict(
        architecture    = "lgbm",
        n_estimators    = 300,
        num_leaves      = 31,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        is_unbalance    = True,     # native minority upweighting
        random_state    = 42,
        n_jobs          = -1,
        verbose         = -1,
    )
