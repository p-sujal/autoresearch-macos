"""
model_xgb.py — XGBoost model configuration (default architecture).

Usage in train.py HUMAN section:
    from model_xgb import configure
    configure(approach)

Then tune M1_PARAMS / M2_PARAMS in the BEGIN EXPERIMENT block.

XGBoost notes for the agent
------------------------------
- n_estimators: number of trees. Default 200. Go higher (400–1000) with
  early_stopping_rounds to find the optimal stopping point automatically.
- max_depth: tree depth. Default 6. Shallower (3–4) with more trees often
  reduces overfitting on the minority class.
- learning_rate: step size per tree. Lower (0.02–0.03) requires more trees but
  generalizes better. Always pair with higher n_estimators when lowering.
- subsample / colsample_bytree: row / column sampling per tree. Range 0.6–1.0.
  Subsampling adds regularisation and speeds training.
- eval_metric: M2 only. "logloss" is the default. "aucpr" (area under
  precision-recall) weights the minority class more heavily and tends to give a
  better F1 operating point — try it with early_stopping_rounds.
- early_stopping_rounds: add to M2_PARAMS to stop when eval_metric on the
  val set plateaus. The CV loop already passes eval_set — no code changes needed.
  Set n_estimators to a high ceiling (1000+) so stopping has room to work.
- scale_pos_weight: XGBoost's native minority upweighting. Set to
  n_majority / n_minority ≈ 9 to match the default sample-weight behaviour.
  If using scale_pos_weight, return None from build_sample_weights() to avoid
  applying imbalance correction twice.
- device="cpu": M2 runs on CPU. Do not change to "cuda" or "mps" — they are
  not available or not stable on Apple Silicon for XGBoost.
- verbosity=0 suppresses all XGBoost output. Keep it 0 to avoid flooding logs.
"""


def configure(approach) -> None:
    """Set M1 and M2 to XGBoost with sensible tabular defaults."""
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
