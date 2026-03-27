# Experiment Summary — autoresearch/mar27

**Date**: 2026-03-27
**Branch**: `autoresearch/mar27`
**Objective**: Maximize Oversized class F1-Score (CV mean across 5 locked folds)

---

## 1. Final Result

| Metric | Value |
|---|---|
| Baseline val_metric | 0.565381 |
| Best val_metric | **0.569818** |
| Absolute improvement | **+0.004437** |
| Relative improvement | **+0.78%** |
| Total experiments run | 32 |
| Kept | 7 |
| Discarded | 24 (including 1 class-encoding crash) |

Best fold breakdown (Exp 22, val_metric=0.569818):
```
fold 1/5  oversized-F1=0.5748  threshold=0.44
fold 2/5  oversized-F1=0.5665  threshold=0.42
fold 3/5  oversized-F1=0.5730  threshold=0.47
fold 4/5  oversized-F1=0.5627  threshold=0.45
fold 5/5  oversized-F1=0.5728  threshold=0.43
CV oversized-F1: 0.5698 ± 0.0047
```

---

## 2. Final Model Config

### M1_PARAMS
```python
M1_PARAMS = dict(
    n_estimators    = 400,
    max_depth       = 8,
    learning_rate   = 0.03,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = 42,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)
```

### M2_PARAMS
```python
M2_PARAMS = dict(
    n_estimators    = 2000,
    max_depth       = 3,
    learning_rate   = 0.01,
    min_child_weight= 5,
    subsample       = 0.6,
    colsample_bytree= 0.7,
    eval_metric     = "logloss",
    random_state    = 42,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)
```

### build_sample_weights
```python
n_minority, n_majority = np.bincount(y_cl_tr)
return np.where(y_cl_tr == 0, np.sqrt(n_majority / n_minority), 1.0).astype("float32")
# sqrt weighting ≈ 3x upweight for minority (oversized) class
```

### Engineered features (extra_features)
```python
# Volumetric dimensional weight features
seller_dim_wt = seller_l * seller_w * seller_h / 139      # carrier billing DIM weight
pred_dim_wt   = pred_volume / 139                          # M1-predicted DIM weight
dim_wt_ratio  = seller_dim_wt / (label_weight_lb + 1e-3)  # DIM weight vs actual weight

# Plus standard features: pred_l, pred_w, pred_h, pred_volume, pred_girth
```

---

## 3. Improvement History (Kept Commits)

| Commit | val_metric | Delta | Cumulative | Description |
|---|---|---|---|---|
| 0a77b99 | 0.565381 | — | 0.000000 | baseline |
| 116e7d9 | 0.567812 | +0.002431 | +0.002431 | dim-weight features (seller_dim_wt, pred_dim_wt, dim_wt_ratio) |
| 7e4e6a1 | 0.568400 | +0.000588 | +0.003019 | deeper M1 (n_est=400, depth=8, lr=0.03) |
| 68835f6 | 0.568531 | +0.000131 | +0.003150 | sqrt sample weighting (~3x minority upweight) |
| 6943c36 | 0.568907 | +0.000376 | +0.003526 | sqrt weighting + M2 shallower (depth=4, n_est=600) |
| d6ea341 | 0.569002 | +0.000095 | +0.003621 | M2 depth=3, n_est=800, lr=0.03 |
| c25db73 | 0.569311 | +0.000309 | +0.003930 | M2 depth=3, lr=0.02, n_est=1200 |
| e872ec8 | 0.569391 | +0.000080 | +0.004010 | M2 depth=3, lr=0.01, n_est=2000 |
| fcfd668 | 0.569818 | +0.000427 | +0.004437 | M2 subsample=0.6 |

---

## 4. Contribution Breakdown

| Category | Total Delta |
|---|---|
| Feature engineering (dim-weight features) | +0.002431 |
| M1 hyperparameters (deeper M1) | +0.000588 |
| M2 class weighting (sqrt ~3x) | +0.000131 |
| M2 architecture (depth 6→3, n_est 200→2000, lr 0.05→0.01) | +0.000860 |
| M2 stochasticity (subsample 0.8→0.6) | +0.000427 |
| **Total** | **+0.004437** |

**Key insight**: Feature engineering (dim-weight) was the largest single contribution (+55% of total gain). The M2 architecture overhaul (shallower + more trees + lower lr + less subsample) contributed +29% collectively. Deeper M1 and softer weighting each contributed ~10-13%.

---

## 5. What Did Not Work

### Feature Engineering (discarded)
- **Carrier correction ratios** (ratio_l/w/h, max_ratio): pred_l/w/h already encode M1's correction directly; ratio form adds division noise. Tried twice (Exp 2, Exp 25). Both discarded.
- **Threshold proximity features** (vol_margin, girth_margin, vol_ratio, girth_ratio): Tree models find optimal split thresholds implicitly — linear transforms of existing features add no information (Exp 3).
- **Weight density** (density, pred_density): label_weight_lb and seller_volume are already in X_base; XGBoost computes the ratio implicitly via splits (Exp 4).
- **Seller vs label dimension discrepancy** (diff_l/w/h, max_diff): Most rows have has_label_dims=0, filling diffs with 0. The diluted signal didn't help (Exp 8).
- **Log-transforms** (log_seller_vol, log_pred_vol, log_label_wt): XGBoost splits are invariant to monotonic single-feature transforms (Exp 9).

### Hyperparameter Tuning (discarded)
- **M2 aucpr early stopping** (n_est=1000, early_stopping_rounds=30): logloss-stopped 200-tree config happened to be better-calibrated than aucpr stopping (Exp 5, 7).
- **M2 logloss early stopping**: Also worse than fixed 200/2000-tree configs (Exp 12).
- **M2 more trees at original lr** (n_est=400, lr=0.05): Overfits vs 200 trees (Exp 13).
- **M2 depth=2** (n_est=1000): Underfitting — inflection point confirmed at depth=3 (Exp 17).
- **M2 lr=0.008, n_est=2500**: lr sweep converged at 0.01/2000 (Exp 20).
- **M2 reg_alpha=0.1**: L1 not needed given existing regularization (Exp 21).
- **M2 subsample=0.5 + colsample_bytree=0.6**: Too much stochasticity (Exp 23).
- **M2 min_child_weight=10**: Too restrictive; min_child_weight=5 is optimal (Exp 24).
- **M2 colsample_bytree=0.6**: Optimal at 0.7 (Exp 27).
- **M2 max_delta_step=1**: Conservative updates not beneficial here (Exp 28).
- **M1 subsample/colsample=0.7**: OOF predictions noisier with reduced sampling (Exp 26).
- **M1 depth=10, n_est=600**: Overfits on 3-fold OOF predictions (Exp 31).
- **M1 min_child_weight=3**: No improvement to OOF quality (Exp 32).

### Class Weighting (discarded/invalid)
- **scale_pos_weight=9**: Class encoding incompatibility — XGBoost's scale_pos_weight upweights class 1 (fits Mercari = majority). Our minority is class 0 (oversized). Resulted in model collapse (threshold=0.89, F1=0.519). **Do not retry** (Exp 10).
- **2x aggressive weighting** (18x upweight): Not tried but inferred harmful from scale_pos_weight disaster and the fact that sqrt (~3x) beat the default ~9x.

---

## 6. Pivot History

**First pivot (after Exp 11)** — 5 consecutive discards: Pivoted from feature engineering to M2 hyperparameter tuning. Found sqrt weighting (Exp 14) and shallower M2 architecture (Exp 15–19) which produced most of the remaining gains.

**Second pivot (after Exp 27)** — 5 consecutive discards: Tried max_delta_step, n_est sweep variations, M1 depth/regularization. None improved on the converged config.

---

## 7. Convergence Assessment

The model is converged at 0.569818 for this architecture. Evidence:

- **n_est sweep** (lr=0.01, subsample=0.6): 2000 is optimal; 1200, 2500, 3000 all worse.
- **depth sweep** (lr=0.03): 3 is optimal; 2 underfits, 4 overfits.
- **lr sweep** (depth=3): 0.01 is optimal; 0.008 and 0.02 worse.
- **subsample sweep**: 0.6 is optimal; 0.5 underfits, 0.8 overfits.
- **colsample_bytree sweep**: 0.7 is optimal; 0.6 worse.
- **Feature engineering**: Only dim-weight features improved; 5 other feature families all discarded.
- **Fold 4** remains the weakest fold (0.5627 at best vs ~0.574 for fold 1). This fold likely contains a structurally different carrier/class distribution that the current feature set cannot resolve.

**What would be needed to go further:**
1. New features with genuinely different signal — e.g., carrier-specific calibration tables, time-of-day/season effects, seller history features.
2. A third model or meta-learner stacking M2 outputs with another algorithm (LightGBM, Random Forest).
3. Addressing fold 4's structural weakness via fold-specific analysis.
4. More data — the locked folds are fixed, limiting what regularization can accomplish.
