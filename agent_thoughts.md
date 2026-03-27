# Agent Thoughts — mar27-1557

## Setup
- Approach: approach_a (seller dims → direct SVM classifier, no M1)
- Architecture: SVM (LinearSVC + CalibratedClassifierCV)
- Control baseline: 0.007882
- approach_a + SVM baseline: 0.255442
- best_val_metric = 0.255442

---

## Experiment 1 — Aggressive Resampling (undersample_majority)

**Hypothesis**: SVM does not support sample_weight in M2 fit (per program.md). The default build_sample_weights is ignored. The 9:1 class imbalance is therefore uncorrected. Undersampling the majority class to a ratio like 5:1 should give SVM a balanced training set and likely improve minority-class recall substantially.

**Implementation**: Use `resample_strategies.undersample_majority` with ratio=5. Return None from build_sample_weights since resampling will handle imbalance.

**Pre-run expectation**: F1 should improve meaningfully — SVM is blind to sample weights so this is the primary lever for imbalance.

**Result**: 0.218241 — DISCARD (worse than baseline 0.255442). Undersampling to 5:1 discards too much majority data, hurting the decision boundary. The SVM baseline without any resampling already learns something useful from the full imbalanced dataset (likely because LinearSVC handles separability well). Throwing away 80% of majority samples degrades the boundary quality more than the imbalance correction helps.

**Next Steps**: Try the SVM-native imbalance approach — `class_weight="balanced"` in SVM params (via M2_PARAMS if supported). Check model_svm.py for available params. Alternatively, try a much softer undersample ratio (e.g. ratio=30 to keep more majority) or SMOTE oversampling instead.

---

## Experiment 2 — SVM with class_weight="balanced"

**Hypothesis**: The baseline SVM has no imbalance correction (sample weights ignored, no resampling). LinearSVC supports `class_weight` natively. Setting `class_weight="balanced"` gives the model's internal cost function the same effect as inverse-frequency weighting without discarding data. This should improve recall on the minority class without losing the boundary quality that comes from the full dataset.

**Implementation**: Read model_svm.py first to confirm class_weight param is available, then add `class_weight="balanced"` to M2_PARAMS. Keep build_sample_weights returning None (or remove it — SVM ignores it anyway) and keep resampling disabled.

**Pre-run expectation**: Should beat 0.255442. The full dataset + native cost weighting is the cleanest approach for LinearSVC.
