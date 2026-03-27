"""
model_mlp.py — Multi-Layer Perceptron (sklearn).

Usage in train.py HUMAN section:
    from model_mlp import configure
    configure(approach)

MLP notes for the agent
-----------------------------------
- hidden_layer_sizes: tuple of layer widths, e.g. (128, 64) = two hidden layers.
  More layers / larger layers increase capacity but risk overfitting on 498 positives.
  Start small (64, 32) and grow only if underfitting.
- activation: "relu" works well for tabular data. "tanh" can help if features
  have negative values (threshold margins can be negative — tanh may be preferable).
- alpha: L2 regularisation weight. With only ~320 minority training examples per fold,
  alpha >= 0.01 is important to prevent overfitting on the minority class.
- early_stopping=True uses an internal 10% validation split to stop training
  when val loss stops improving. Effectively gives early stopping without eval_set.
- MLPClassifier does NOT support sample_weight — run_cv() will fall back to
  fitting without weights. Use resample_training() (e.g. undersample_majority)
  to handle imbalance instead of build_sample_weights.
  Example in experiment block:
    from resample_strategies import undersample_majority
    approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)
- Feature scaling: MLP is sensitive to feature magnitude. X_base features span
  different scales (dims in inches, weights in lbs, binary flags). Consider adding
  StandardScaler in the resample_training hook:
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    def resample_training(X_tr, y_cl_tr):
        return scaler.fit_transform(X_tr), y_cl_tr
    approach.resample_training = resample_training
  (The scaler is then NOT fitted on val/test — a known limitation; use with caution.)
"""


def configure(approach) -> None:
    """Set M1 and M2 to sklearn MLP with small, regularised defaults."""
    approach.M1_PARAMS = dict(
        architecture        = "mlp",
        hidden_layer_sizes  = (64, 32),
        activation          = "relu",
        alpha               = 0.01,        # L2 regularisation
        learning_rate_init  = 0.001,
        max_iter            = 500,
        early_stopping      = True,        # built-in early stopping on internal val split
        validation_fraction = 0.1,
        random_state        = 42,
    )
    approach.M2_PARAMS = dict(
        architecture        = "mlp",
        hidden_layer_sizes  = (128, 64),
        activation          = "relu",
        alpha               = 0.01,
        learning_rate_init  = 0.001,
        max_iter            = 500,
        early_stopping      = True,
        validation_fraction = 0.1,
        random_state        = 42,
    )
