"""
model_svm.py — Linear SVM (fast equivalent of RBF SVM).

Usage in train.py HUMAN section:
    from model_svm import configure
    configure(approach)

Why LinearSVC instead of SVC(kernel='rbf')
-------------------------------------------
SVC with RBF kernel is O(n²)–O(n³) in training — prohibitively slow at 300k rows.
LinearSVC is O(n·p) and trains in seconds. For near-boundary discrimination (packages
close to the SOYO thresholds), a linear boundary on well-engineered threshold-proximity
and DIM-weight features captures most of the signal. If better boundary shaping is needed,
a Nystroem kernel approximation + SGDClassifier is the next step up.

For M2: LinearSVC wrapped in CalibratedClassifierCV to expose predict_proba() for
threshold sweeping. The calibration uses 3-fold internal CV on the training set.
For M1: LinearSVR (support vector regression, same speed benefit).

Linear SVM notes for the agent
-----------------------------------
- C controls regularisation (inverse penalty strength). Lower C = more regularised.
  Try C in [0.01, 0.1, 1.0, 10.0]. Default 1.0 is a neutral starting point.
- dual=False is faster when n_samples > n_features (always true here — ~23 features,
  300k rows). Do not set dual=True.
- dual="auto" (used in M1_PARAMS) requires scikit-learn >= 1.2. On older versions,
  replace with dual=False explicitly.
- max_iter: increase to 5000 if ConvergenceWarning appears.
- class_weight="balanced" handles the 601:1 imbalance natively.
  Set build_sample_weights to return None when using class_weight="balanced" —
  CalibratedClassifierCV will pass sample_weight through to LinearSVC if provided,
  so combining both causes double-counting.
- eval_set is not supported — run_cv() falls back to plain fit() automatically.
- LinearSVC does NOT support sample_weight in all sklearn versions.
  If you see a TypeError, set build_sample_weights to return None and rely on
  class_weight="balanced" instead.
"""


def configure(approach) -> None:
    """Set M1 to LinearSVR and M2 to LinearSVC (calibrated) with sensible defaults."""
    approach.M1_PARAMS = dict(
        architecture = "svm",
        C            = 1.0,
        epsilon      = 0.1,        # SVR epsilon-tube width
        max_iter     = 2000,
        dual         = "auto",
    )
    approach.M2_PARAMS = dict(
        architecture    = "svm",
        C               = 1.0,
        class_weight    = "balanced",   # handles 601:1 imbalance
        max_iter        = 2000,
        dual            = False,        # faster when n_samples >> n_features
        calibration_cv  = 3,            # internal CV folds for predict_proba calibration
    )
