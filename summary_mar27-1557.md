# Session Summary — mar27-1557
**Date**: 2026-03-27
**Branch**: `autoresearch/mar27-1557`
**Approach**: approach_a (seller dims → direct classifier, no M1 regression)
**Objective**: Maximize F1 of the "Oversized" class (is_shipped_with_Mercari = False)

---

## Result

| Metric | Value |
|--------|-------|
| Best val_metric | **0.377883** |
| Starting baseline (approach_a + SVM default) | 0.255442 |
| Control baseline (deterministic SOYO rule) | 0.007882 |
| Absolute improvement over approach_a baseline | +0.122441 |
| Relative improvement | +47.9% |
| Total experiments run | 57 |

**Best config**: CatBoost, commit `8ed3f1f`
```python
approach.CLASSIFIER_PARAMS = dict(
    architecture    = "catboost",
    iterations      = 500,
    depth           = 6,
    learning_rate   = 0.04,
    rsm             = 0.8,
    subsample       = 0.8,
    bootstrap_type  = "Bernoulli",
    random_seed     = 42,
    verbose         = 0,
)
# build_sample_weights: return np.where(y_cl_tr == 0, 2.0, 1.0)
```

---

## Key Breakthroughs (in order of impact)

1. **aucpr eval metric + XGB early stopping** (+0.054): Switching from logloss to aucpr as the early stopping metric was the single biggest gain. aucpr (area under precision-recall curve) is inherently minority-class aware — it stops when precision-recall performance plateaus rather than when log-loss plateaus. This gave the model the right signal.

2. **Regularization stack** (+0.026 combined): Three improvements together:
   - `colsample_bytree=0.7` (feature sampling per tree)
   - `subsample=0.7→0.75` (row sampling)
   - `min_child_weight=3→4` (leaf protection)

3. **Sample weight tuning** (+0.016): Inverse-frequency weights (~9x) overshoot. sqrt (~3x) is better. Fixed weight=2.0 is the sweet spot — a sharp boundary where 1.5x collapses and 2.5x collapses in XGB.

4. **lr=0.04** (+0.004): Learning rate sweep found 0.04 as the optimal. 0.03 and 0.05 both worse.

5. **CatBoost pivot** (+0.010 over best XGB): After XGB exhausted, CatBoost with rsm=0.8 (column sampling) and subsample=0.8 (row sampling) beat XGB. CatBoost's symmetric trees with Bernoulli bootstrap are a better fit for this problem.

---

## Algorithm Landscape

| Algorithm | Best F1 | Notes |
|-----------|---------|-------|
| **CatBoost** | **0.377883** | Best. rsm=0.8, subsample=0.8, symmetric trees |
| XGBoost | 0.367800 | Exhausted. aucpr early stopping critical |
| LightGBM | 0.346632 | Weaker probability calibration; aucpr early stopping workaround didn't help enough |
| Random Forest | 0.220335 | Bagging fundamentally weaker than boosting here |
| Linear SVM | 0.211937 | Linear boundary insufficient |

---

## What Was Tried and Didn't Work

- **Aggressive resampling** (SMOTE, undersample): Hurt performance. Synthetic minority points confuse the threshold-proximity features.
- **XGB lossguide grow_policy**: Identical to depth-wise (model converged).
- **CatBoost Lossguide**: Loses the symmetric tree regularization advantage.
- **High sample weights** (4x, 2.5x): Collapse — sharp boundary at 2.0x for XGB.
- **Deeper trees** (depth=7): Overfits regardless of algorithm.
- **l2_leaf_reg tuning**: CatBoost default (3) is optimal.
- **LGBM is_unbalance=True**: Destroys probability calibration.

---

## Bottleneck Analysis

The approach_a ceiling appears to be ~0.38 F1 for the Oversized class. This is likely a **feature ceiling**: seller-reported dimensions are noisy approximations of actual scan dimensions. Without M1 regression to correct seller reporting errors (available in approach_b and approach_c), the classifier must discriminate from noisy inputs.

**Recommended next step**: Switch to approach_c (M1 regression → M2 learned classifier). The M1 regression can correct seller-reported dimensions before the classifier sees them, potentially unlocking a significantly better decision boundary.

---

## CatBoost Hyperparameter Map

Confirmed sweet spots for CatBoost on this problem:

| Parameter | Optimal | Notes |
|-----------|---------|-------|
| `iterations` | 500 | Converged; 1000 gives same result |
| `depth` | 6 | 5 worse, 7 overfits |
| `learning_rate` | 0.04 | 0.03→0.369, 0.04→0.378, 0.05→0.357 |
| `rsm` | 0.8 | 0.7→0.731, 0.8→0.733, 0.9→0.367 |
| `subsample` | 0.8 | 0.75→0.373, 0.8→0.378, 0.85→0.367 |
| `l2_leaf_reg` | 3.0 (default) | 1.0 worse |
| `bootstrap_type` | Bernoulli | Required for subsample |
| `sample_weight` | 2.0 | 3.0 worse (higher variance) |
| `grow_policy` | SymmetricTree (default) | Lossguide worse |
| `score_function` | Cosine (default) | L2 worse |
