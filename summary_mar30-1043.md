# Experiment Summary — autoresearch/mar30-1043

**Approach**: approach_b (M1 regression → deterministic SOYO threshold check, no M2 classifier)
**Branch**: autoresearch/mar30-1043
**Date**: 2026-03-30

---

## 1. Final Result

| Metric | Value |
|---|---|
| Control baseline (seller-dims rule) | 0.007882 |
| approach_b ML baseline | 0.074227 |
| **Best val_metric** | **0.377996** |
| Absolute improvement vs ML baseline | +0.303769 |
| Relative improvement vs ML baseline | +409% |
| Total experiments run | 20 |
| Kept | 8 (excluding baselines) |
| Discarded | 12 |

---

## 2. Final Model Config

```python
approach.M1_TARGET = "delta"   # predicts scan_dim − seller_dim correction

approach.SOYO_THRESHOLDS = dict(
    volume_in3 = 9500,   # real SOYO threshold: 12376
    max_dim_in = 38,     # real SOYO threshold: 45
    weight_oz  = 1600,   # unchanged
)

approach.M1_PARAMS = dict(
    architecture    = "lgbm",
    n_estimators    = 1200,
    max_depth       = 8,
    learning_rate   = 0.01,
    subsample       = 0.8,     # NOTE: subsample is inactive in LGBM unless subsample_freq>0
    colsample_bytree= 0.8,     # feature sampling IS active (no freq required)
    random_state    = 42,
    n_jobs          = -1,
    verbosity       = -1,
)
```

No M2 classifier. No extra_features. No resampling. approach_b is fully deterministic after M1.

---

## 3. Improvement History (Kept Commits)

| Commit | val_metric | Delta | Description |
|---|---|---|---|
| a4cd3e2 | 0.074227 | — | approach_b baseline (XGB, absolute, real thresholds) |
| 9d88dc8 | 0.249499 | +0.175272 | Threshold calibration: volume=10000, dim=40 |
| f3faa58 | 0.291167 | +0.041668 | Threshold calibration: volume=8000, dim=35 |
| 37b781e | 0.316191 | +0.025024 | M1_TARGET="delta" (correction mode) |
| 8424c86 | 0.327119 | +0.010928 | Deeper XGB M1 (n=400, depth=8, lr=0.03) |
| dd131e6 | 0.351690 | +0.024571 | Threshold recalibration for improved M1: 9500/38 |
| d45845b | 0.372159 | +0.020469 | Switch M1 to LightGBM (n=400, depth=8, lr=0.03) |
| 2ebc354 | 0.375497 | +0.003338 | LGBM M1 capacity: 800 trees |
| d346db1 | 0.377996 | +0.002499 | LGBM M1 slower convergence: lr=0.01, n=1200 |

---

## 4. Contribution Breakdown

| Category | Delta |
|---|---|
| Threshold calibration (initial + recalibration) | +0.277510 (73.6% of total gain) |
| M1 target mode: delta | +0.025024 (6.6%) |
| M1 architecture: XGB → LGBM | +0.020469 (5.4%) |
| M1 capacity: depth=8, 400→800→1200 trees | +0.016765 (4.4%) |
| **Total gain** | **+0.303769** |

Threshold calibration dominates. The approach_b ceiling is fundamentally the accuracy of M1's scan dim predictions applied against calibrated thresholds.

---

## 5. What Did Not Work

### Threshold over-tuning
- **volume=6000, dim=30** (0.245743): Too aggressive — precision collapsed, too many non-SOYO false positives
- **volume=7000, dim=32** (0.271278): Worse than 8000/35; optimal already reached
- **volume=11000, dim=42** (0.331028): Too close to real thresholds; M1 residual errors cause false negatives
- **volume=10000, dim=40 with LGBM** (0.359608): LGBM M1 optimal threshold stays at 9500/38

### XGB M1 over-capacity
- **XGB n=800, lr=0.02** (0.318745): Overfitting or diminishing returns; 400 trees was the XGB sweet spot

### LGBM over-capacity / wrong parameterization
- **LGBM n=1500, lr=0.03** (0.356998): Overfits at high trees with high lr
- **LGBM n=2000, lr=0.01** (0.373843): Slightly worse than 1200; 1200 is the capacity optimum
- **LGBM num_leaves=63** (0.362121): max_depth=8 regularization (level-wise constraint) was better than leaf count alone
- **LGBM min_child_samples=50** (0.370614): Too aggressive — default 20 is better

### CatBoost M1
- **CatBoost 500 iter, depth=6** (0.375976): Very close but below LGBM; symmetric trees less suited to delta regression
- **CatBoost 1000 iter, depth=8** (0.362389): Worse; CatBoost at depth=8 constraints hurt

### LGBM subsample experiment
- **LGBM subsample=0.9/0.9** (0.377996 exact tie): Revealed that `subsample` in LightGBM is inactive by default (requires `subsample_freq > 0`). No change in behavior — exact same fold outputs as best run.

---

## 6. Pivot History

**Pivot 1** (after exp 4): Threshold search saturated at 8000/35. Pivoted to M1 target mode ("delta").

**Pivot 2** (after exps 7): M1 XGB capacity saturated at 400 trees. Pivoted to threshold recalibration for improved M1.

**Pivot 3** (after exp 9): Threshold search complete at 9500/38. Pivoted to M1 architecture (LGBM).

**Pivot 4** (after exp 13): LGBM threshold confirmed same optimum. Pivoted to LGBM capacity and hyperparameter tuning.

**Convergence trigger** (after exp 20): 5 consecutive discards — approach_b fully exhausted.

---

## 7. Convergence Assessment

approach_b's architecture places a hard ceiling on performance: the classifier is purely deterministic after M1. There is no learned M2 that can adapt the decision boundary per fold or per feature interaction. Every improvement achieved in this run came from making M1's scan dim predictions more accurate (delta mode, LightGBM, more trees) and calibrating the threshold to account for M1's residual bias.

**Why it stopped improving:**
- M1 capacity is saturated at 1200 trees (more = overfitting, fewer = underfitting)
- The threshold 9500/38 is the optimal precision/recall balance given M1's residual error distribution
- LightGBM is the best available architecture; CatBoost is a close second
- No additional features can be added (feature set is fixed in X_m1 by prepare.py)
- No learned classifier to tune

**What would be needed to go further:**
- Switch to **approach_c** (M1 → M2 learned classifier): M2 can learn non-linear decision boundaries, handle fold-specific patterns, use sample weights, and benefit from feature engineering — all unavailable in approach_b
- The expected ceiling for approach_c is substantially higher, as it can directly optimize the F1 objective via threshold sweeping and sample reweighting
