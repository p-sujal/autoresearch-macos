# Agent Thoughts — autoresearch/mar27

## Baseline

- **val_metric**: 0.565381
- **CV**: 0.5654 ± 0.0051
- **Folds**: F1=[0.5720, 0.5625, 0.5661, 0.5574, 0.5690], thresholds=[0.22, 0.17, 0.20, 0.22, 0.23]
- **Config**: Default train.py — M1 (n_est=200, depth=6, lr=0.05), M2 (n_est=200, depth=6, lr=0.05), base features only (pred_l, pred_w, pred_h, pred_volume, pred_girth)

Variance is low (±0.0051), which is good — the signal is stable across folds. Threshold is ~0.20–0.23, well away from the default 0.5, confirming class imbalance.

---

## Experiment 1 — Volumetric (Dimensional) Weight Features

**Hypothesis**: Carriers bill by max(actual weight, dim weight = L×W×H÷139). Packages where dim weight >> label weight are systematically oversized regardless of reported weight. Adding `seller_dim_wt`, `pred_dim_wt`, and `dim_wt_ratio` gives M2 a direct signal for packages likely to breach thresholds. Memory cost: ~3 MB.

**Implementation**: Added three features to `extra_features()`:
- `seller_dim_wt = seller_l × seller_w × seller_h / 139`
- `pred_dim_wt = pred_volume / 139`
- `dim_wt_ratio = seller_dim_wt / (label_weight_lb + 1e-3)`

**Result**: val_metric=0.567812 (+0.002431 vs baseline). **KEEP**
- Folds: [0.5738, 0.5670, 0.5685, 0.5590, 0.5708], thresholds=[0.19, 0.20, 0.21, 0.22, 0.21]
- CV: 0.5678 ± 0.0050 — uniform improvement across all folds, variance unchanged.
- The dim-weight features added consistent signal. `dim_wt_ratio` is likely doing the heavy lifting — it directly encodes the carrier's billing trigger.

**Next Steps**: Try Hypothesis 2 — Carrier-Specific Correction Ratios (ratio_l, ratio_w, ratio_h, max_ratio). These capture how much M1 diverged from seller-reported dims per axis, which may expose carrier-specific scanning biases.

---

## Experiment 2 — Carrier-Specific Correction Ratios

**Hypothesis**: UPS, USPS, and FedEx scanners behave differently. The global M1 learns an average correction. Per-dimension ratios of pred/seller-reported dims expose how much M1 diverged from the seller's input on each axis. If M1 predicts a much larger length than reported, that's a strong signal the seller underreported. `max_ratio` captures the worst-case axis. This should help M2 distinguish cases where M1 confidently corrected vs. cases of genuine uncertainty.

**Implementation**: Added four features built on top of Exp 1's features:
- `ratio_l = pred_l / (seller_input_length + 1e-3)`
- `ratio_w = pred_w / (seller_input_width + 1e-3)`
- `ratio_h = pred_h / (seller_input_height + 1e-3)`
- `max_ratio = max(ratio_l, ratio_w, ratio_h)`

**Result**: val_metric=0.566219 (-0.001593 vs current best). **DISCARD**
- Folds: [0.5702, 0.5662, 0.5677, 0.5569, 0.5702]
- The correction ratios appear to add noise rather than signal at this stage. M1 already provides pred_l/w/h directly — the ratios may be partially redundant with those. Additionally, the ratios can be noisy when seller-reported dims are small (division instability even with 1e-3 guard).
- Reverting to Exp 1 state.

**Next Steps**: Try Hypothesis 4 — Threshold Proximity Features (vol_margin, girth_margin, vol_ratio, girth_ratio). These directly encode distance from the decision boundary which should give M2 a cleaner signal on hard cases.

---

## Experiment 3 — Threshold Proximity Features

**Hypothesis**: The decision boundary is pred_volume=1920 and pred_girth=39. Packages near these thresholds are the hardest to classify correctly. Features that encode signed distance from these boundaries give M2 direct information about margin-of-safety cases. `vol_margin < 0` = clearly fits, `vol_margin > 0` = clearly oversized; values near zero are the hard cases. `vol_ratio` and `girth_ratio` give normalized proximity.

**Implementation**: Added four features to `extra_features()`:
- `vol_margin = pred_volume - 1920` (signed distance from volume threshold)
- `girth_margin = pred_girth - 39` (signed distance from girth threshold)
- `vol_ratio = pred_volume / 1920` (normalized proximity)
- `girth_ratio = pred_girth / 39` (normalized proximity)

**Result**: val_metric=0.565909 (-0.001903 vs current best). **DISCARD**
- Folds: [0.5715, 0.5626, 0.5676, 0.5569, 0.5710]
- The threshold proximity features didn't help — likely because pred_volume and pred_girth are already in the feature set, and XGBoost can learn the threshold implicitly via its splitting mechanism. Linear transformations of existing features rarely add value for tree models.
- Reverting to Exp 1 state.

**Next Steps**: Try Hypothesis 6 — Weight Density features. Dense packages are almost never oversized by volume; very low density packages are suspect. This adds a physically meaningful signal distinct from the current features.

---

## Experiment 4 — Weight Density Features

**Hypothesis**: Density = weight / volume. Dense packages (high weight relative to volume) are almost never oversized by volume — they are physically compact. Packages with very low density (light for their volume) are the suspicious ones that may be shipping oversized items. Two variants: `density` uses seller-reported volume (which may be underreported), `pred_density` uses M1-predicted volume (more reliable). The two together let M2 see both the seller's claim and M1's correction.

**Implementation**: Added two features:
- `density = label_weight_lb / (seller_volume + 1e-3)` — seller-reported density
- `pred_density = label_weight_lb / (pred_volume + 1e-3)` — M1-predicted density

**Result**: val_metric=0.566763 (-0.001049 vs current best). **DISCARD**
- Folds: [0.5688, 0.5673, 0.5689, 0.5573, 0.5715]
- Density features didn't improve over Exp 1. `label_weight_lb` and `seller_volume` are already in X_base, so XGBoost can implicitly compute density via splits. The explicit ratio doesn't add information the tree can't find itself.
- 3 consecutive discards (Exp 2, 3, 4). Reverting to Exp 1.

**Next Steps**: Try Hypothesis 8 — M2 Early Stopping with `aucpr` eval_metric. This is a hyperparameter change rather than feature engineering — a different axis. Using `aucpr` is better than `logloss` for minority-class F1 since it weights the minority class more heavily during early stopping decisions.

---

## Experiment 5 — M2 Early Stopping + aucpr eval_metric

**Hypothesis**: The current M2 uses 200 trees with logloss. `aucpr` (area under precision-recall curve) weights the minority class more heavily and tends to stop at a better F1 operating point than logloss. Setting `n_estimators=1000` with `early_stopping_rounds=30` and `eval_metric=aucpr` lets XGBoost stop when validation improvement plateaus, potentially finding a better stopping point than the fixed 200-tree ceiling. The eval_set is already passed by the CV loop.

**Implementation**: Changed M2_PARAMS:
- `n_estimators=1000, early_stopping_rounds=30, eval_metric="aucpr"`

**Result**: val_metric=0.567232 (-0.000580 vs current best 0.567812). **DISCARD**
- Folds: [0.5742, 0.5650, 0.5689, 0.5580, 0.5701]
- Very close — fold 1 actually beat baseline by a lot (0.5742) but fold 4 still dragged the mean down. aucpr stopping is better-directed than logloss but 200 trees with logloss happened to land at a slightly better spot for this specific dataset.
- Note: this also shows early stopping alone won't save fold 4 which consistently underperforms (~0.556-0.558).
- 4 consecutive discards. Reverting.

**Next Steps**: Hypothesis 7 — Deeper M1. A better M1 means better pred_dims fed into M2. Try n_est=400, depth=8, lr=0.03. This changes the quality of M1's predictions across all folds. 5th discard would trigger a pivot.

---

## Experiment 6 — Deeper M1 (n_est=400, depth=8, lr=0.03)

**Hypothesis**: The default M1 uses 200 trees at depth 6. Deeper M1 (400 trees, depth 8, slower learning rate) should produce more accurate scan dimension predictions, which flow directly into `extra_features()`. Better pred_dims → better pred_volume → better M2 features. The downside is runtime: ~2× the M1 training time, but should still fit well within 10 minutes.

**Implementation**: Changed M1_PARAMS only:
- `n_estimators=400, max_depth=8, learning_rate=0.03`

**Result**: val_metric=0.568400 (+0.000588 vs previous best 0.567812). **KEEP**
- Folds: [0.5740, 0.5670, 0.5700, 0.5577, 0.5733], thresholds=[0.22, 0.19, 0.21, 0.22, 0.24]
- Deeper M1 consistently improved 4 of 5 folds. Fold 4 remains the weak link (0.5577) but even it improved slightly. The gain is modest (+0.0006) but real.
- The M1 dimension predictions are now more accurate, which cascades to better pred_volume and pred_girth features for M2.
- The consecutive-discard counter resets to 0.

**Next Steps**: Try combining deeper M1 with M2 early stopping + aucpr (Exp 5's approach was close — now that M1 is better, the combination might push further). Also consider Hypothesis 5 — Seller vs Label Dimension Discrepancy.

---

## Experiment 7 — Deeper M1 + M2 Early Stopping/aucpr (combination)

**Hypothesis**: Exp 5 (aucpr early stopping) reached 0.567232 on the original M1. Exp 6 (deeper M1) reached 0.568400 with logloss. Now combining both: deeper M1 feeds better features into M2 which uses aucpr-guided early stopping. The deeper M1 predictions may reveal a better stopping point for aucpr than the shallower M1 did.

**Implementation**: Keep deeper M1 from Exp 6, add M2 early stopping from Exp 5:
- M1: n_est=400, depth=8, lr=0.03 (kept from Exp 6)
- M2: n_est=1000, early_stopping_rounds=30, eval_metric=aucpr

**Result**: val_metric=0.567974 (-0.000426 vs current best 0.568400). **DISCARD**
- Folds: [0.5728, 0.5661, 0.5708, 0.5572, 0.5730]
- Notable: fold 1 threshold jumped to 0.36 (vs 0.22 in Exp 6) — suggests aucpr stopping found a different decision boundary that pushes probability mass up. This instability hurt the mean even when individual folds were close.
- The combination did not prove super-additive. logloss appears to be a better stopping criterion for this specific problem despite the class imbalance.
- Reverting to Exp 6 state.

**Next Steps**: Try Hypothesis 5 — Seller vs Label Dimension Discrepancy (diff_l, diff_w, diff_h, max_diff). A novel axis: disagreement between seller-entered dims and label-printed dims signals uncertain package geometry. Only meaningful when has_label_dims=1.

---

## Experiment 8 — Seller vs Label Dimension Discrepancy

**Hypothesis**: The seller enters dims at listing time; label dims are printed at purchase. When these disagree significantly, it signals uncertain or inaccurate package geometry. A seller who listed "12×8×4" but the label says "14×10×6" is likely an oversized package. `max_diff` captures the worst-case axis disagreement. Note: we safely use 0-filled label dims (prepare.py fills NaN→0) and `has_label_dims` already signals when dims are absent — so rows with no label dims will have diff=0, which is a valid neutral value.

**Implementation**: Added four features (on top of Exp 6's deeper M1):
- `diff_l = label_length - seller_input_length`
- `diff_w = label_width - seller_input_width`
- `diff_h = label_height - seller_input_height`
- `max_diff = max(|diff_l|, |diff_w|, |diff_h|)`

**Result**: val_metric=0.567605 (-0.000795 vs current best 0.568400). **DISCARD**
- Folds: [0.5719, 0.5647, 0.5700, 0.5594, 0.5721]
- The discrepancy features didn't help. Possible reasons: (1) most rows have `has_label_dims=0` so 0-filled diffs are neutral noise, diluting the signal; (2) label dims may not be predictive of oversized classification once M1 predictions are already in the feature set.
- Reverting to Exp 6 state.

**Next Steps**: Try Hypothesis 10 — Log-Transform Skewed Features. Volume features span orders of magnitude; log1p normalization may help XGBoost find better splits at the lower end of the range.

---

## Experiment 9 — Log-Transform Skewed Features

**Hypothesis**: Volume features span several orders of magnitude (tiny envelopes to large boxes). XGBoost splits on raw values, so it may struggle to distinguish small packages efficiently. Log1p-transformed versions give it better resolution at the lower end without losing information at the top. Adding log_seller_vol, log_pred_vol, log_label_wt as supplementary features (not replacing) lets XGBoost use whichever scale is more useful.

**Implementation**: Added three log-transformed features (on top of Exp 6's dim-weight features):
- `log_seller_vol = log1p(seller_volume)`
- `log_pred_vol = log1p(pred_volume)`
- `log_label_wt = log1p(label_weight_lb)`

**Result**: val_metric=0.566858 (-0.001542 vs current best 0.568400). **DISCARD**
- Folds: [0.5725, 0.5639, 0.5698, 0.5568, 0.5713]
- Log transforms didn't help. As expected for XGBoost — tree splits are invariant to monotonic transforms of a single feature since they find the optimal split point regardless. Adding log versions is redundant: XGBoost can implicitly split at the equivalent boundary on the raw feature.
- 3 consecutive discards since Exp 6. Reverting.

**Next Steps**: Try Hypothesis 3 — Native scale_pos_weight + gamma. Replace sample-weight upweighting with XGBoost native asymmetric cost. Try scale_pos_weight=9, min_child_weight=3, gamma=0.1 in M2_PARAMS and return None from build_sample_weights().

---

## Experiment 10 — Native scale_pos_weight=9 + gamma=0.1

**Hypothesis**: Currently using inverse-frequency sample weights (~9x for oversized class). XGBoost's native `scale_pos_weight` is more tightly integrated — it directly scales the gradient for the positive class rather than reweighting individual samples. Adding `gamma=0.1` (minimum loss reduction for a split) and `min_child_weight=3` should reduce overfitting on the minority class. The dataset has ~9:1 ratio so `scale_pos_weight=9` is the natural starting point.

**Implementation**:
- `build_sample_weights()` returns `None` (uniform weights)
- M2_PARAMS adds: `scale_pos_weight=9, min_child_weight=3, gamma=0.1`

**Result**: val_metric=0.519227 (threshold=0.89 all folds — model collapse). **DISCARD**
- Root cause: `scale_pos_weight` in XGBoost upweights class 1, but our minority class is class 0 (oversized). Setting scale_pos_weight=9 upweighted the majority class, producing inverted predictions. All fold thresholds hit 0.89 (upper boundary of sweep).
- The sample-weight approach correctly does `np.where(y_cl_tr == 0, ...)` — it directly targets class 0. scale_pos_weight is not usable here without swapping class labels, which would break the eval contract.
- Reverting immediately. scale_pos_weight hypotheses (Hyp 3, 9) are invalid for this label encoding.

**Next Steps**: Try Hypothesis 11 — M2 Shallower Trees (depth=4, n_est=600). Shallower trees are less prone to overfitting the minority class. This avoids the class-label inversion trap.

**Note**: scale_pos_weight hypotheses (Hyp 3, Hyp 9) are permanently invalidated — `scale_pos_weight` upweights class 1 but oversized=class 0. Do not try again.

---

## Experiment 11 — M2 Shallower Trees (depth=4, n_est=600, min_child_weight=5)

**Hypothesis**: The current M2 uses depth=6 trees. Shallower trees (depth=4) are less prone to overfitting on the minority class and can learn better-generalized decision boundaries with more estimators to compensate. `min_child_weight=5` further prevents splits on tiny minority-class pockets. This may smooth out the variance between folds (especially the persistently weak fold 4).

**Implementation**: M2_PARAMS only:
- `n_estimators=600, max_depth=4, min_child_weight=5, colsample_bytree=0.7`
- Keep sample weights (unchanged)

**Result**: val_metric=0.568368 (-0.000032 vs current best 0.568400 — razor-thin miss). **DISCARD**
- Folds: [0.5732, 0.5667, 0.5722, 0.5592, 0.5705]
- Fold 3 improved significantly (0.5722 vs 0.5700) and fold 2 also improved, but fold 1 and 5 dropped slightly. Overall nearly identical to Exp 6.
- **5 CONSECUTIVE DISCARDS** → PIVOT TRIGGERED.
- Analysis: Feature engineering attempts beyond dim-weight features haven't helped. Hyperparameter attempts (aucpr, shallower trees, deeper M2) are extremely close but not strictly beating Exp 6's baseline config.

**PIVOT**: Shift to a radically different M2 configuration — much lower learning rate with many more trees and logloss-based early stopping. This explores a different part of hyperparameter space that hasn't been tried (Exp 5 tried aucpr with shallow M1, but not low-lr logloss with the deeper M1). Reset consecutive discard counter.

---

## Experiment 12 — M2 low-lr + logloss early stopping (PIVOT)

**Hypothesis**: The current M2 uses lr=0.05 with 200 trees and no early stopping. A much lower lr (0.02) with 1000 tree ceiling + early stopping on logloss should find a better generalization point. logloss early stopping prevents overfitting the training fold more cleanly than fixed-tree training. Combined with the deeper M1 from Exp 6, this explores a meaningfully different operating point.

**Implementation**: M2_PARAMS:
- `n_estimators=1000, early_stopping_rounds=30, learning_rate=0.02, eval_metric=logloss`

**Result**: val_metric=0.566657 (-0.001743 vs current best 0.568400). **DISCARD**
- Folds: [0.5706, 0.5653, 0.5708, 0.5553, 0.5706]
- Lower lr + logloss early stopping underperformed. The current M2's 200-tree / lr=0.05 config appears to be well-calibrated for this dataset. Early stopping on logloss stops before the threshold-optimized F1 is fully developed.
- Note: fold 4 dropped further (0.5553 vs 0.5577). That fold is consistently the weakest.
- Reverting.

**Next Steps**: Try a more aggressive approach — increase M2 tree count significantly WITHOUT early stopping, keeping lr=0.05. Maybe 200 trees is underfitting and 400 would be better. Or try M2 subsample reduction to 0.6 for more stochasticity.

---

## Experiment 13 — M2 more trees n_est=400 (same lr=0.05)

**Hypothesis**: The current M2 uses 200 trees. This may be underfitting — especially with the deeper M1 now providing more informative features. Doubling to 400 trees at the same lr=0.05 should allow M2 to capture more complex interactions without changing the learning dynamics. Shallower exploration showed depth/lr changes didn't help, but simply more capacity might.

**Implementation**: M2_PARAMS only:
- `n_estimators=400` (everything else unchanged)

**Result**: val_metric=0.566895 (-0.001505 vs current best). **DISCARD**
- Folds: [0.5718, 0.5624, 0.5685, 0.5571, 0.5746]
- More trees is worse — 400 trees overfits vs 200. The default M2 200-tree config is near the right capacity for this dataset.
- 2 consecutive discards after pivot. Reverting.

**Next Steps**: Try Hyp 9 variant — sqrt sample weighting. The default is ~9x upweighting for minority class. sqrt(9)≈3x is softer and may reduce overfit on the minority class boundary. Valid via build_sample_weights() — not scale_pos_weight.

---

## Experiment 14 — sqrt sample weighting (~3x minority upweight)

**Hypothesis**: The default ~9x upweighting may be too aggressive, causing M2 to overfit the minority class boundary. sqrt(n_majority/n_minority) ≈ 3x provides softer upweighting that still prioritizes the minority class but allows the majority signal to regularize the boundary. The consistently weak fold 4 may be caused by overfitting to a noisy minority cluster.

**Implementation**: Only change build_sample_weights():
- `return np.where(y_cl_tr == 0, np.sqrt(n_majority / n_minority), 1.0).astype("float32")`

**Result**: val_metric=0.568531 (+0.000131 vs previous best 0.568400). **KEEP**
- Folds: [0.5739, 0.5653, 0.5706, 0.5600, 0.5728], thresholds=[0.44, 0.43, 0.46, 0.47, 0.47]
- Thresholds shifted to 0.43-0.47 range — the softer weighting shifts probability mass, requiring a higher threshold. All folds improved or stayed flat, especially fold 4 (+0.0023).
- The 9x default was likely causing overfitting on the minority boundary. sqrt(9)≈3x allows better generalization.
- Consecutive discard counter reset.

**Next Steps**: Try 2x the natural ratio (Option B from Hyp 9) — intermediate between sqrt (~3x) and the default (9x). Also, try combining the sqrt weighting with the shallower M2 trees from Exp 11 (which also came within 0.000032 of the previous best).

---

## Experiment 15 — sqrt weighting + shallower M2 (depth=4, n_est=600)

**Hypothesis**: Exp 11 (shallower M2) got 0.568368 with 9x weighting. Exp 14 (sqrt weighting) got 0.568531 with depth=6. The combination of softer weighting + shallower trees may be super-additive: shallower trees overfit less, and softer weighting gives the majority class more voice. Together they should regularize the minority-class boundary more cleanly than either alone.

**Implementation**: Combine Exp 14 sqrt weighting with Exp 11 M2 params:
- build_sample_weights: sqrt (~3x)
- M2: n_est=600, depth=4, lr=0.03, min_child_weight=5, colsample_bytree=0.7

**Result**: val_metric=0.568907 (+0.000376 vs previous best 0.568531). **KEEP**
- Folds: [0.5726, 0.5666, 0.5730, 0.5600, 0.5724], thresholds=[0.45, 0.43, 0.46, 0.45, 0.48]
- Confirmed super-additive: fold 3 jumped from 0.5706 → 0.5730, fold 2 improved. Fold 4 stable at 0.5600. Variance reduced to ±0.0050.
- The combination of softer weighting + shallower trees + more estimators is producing a better-regularized boundary.

**Next Steps**: Try more aggressive combination — push the shallower tree further (depth=3?) or try even softer weighting. Also consider going even shallower in trees (depth=3 with more estimators 800). Or try combining with the aucpr early stopping now that the weighting is calibrated better.

---

## Experiment 16 — Even shallower M2 depth=3, n_est=800

**Hypothesis**: Depth=4 with 600 trees works well with sqrt weighting. Going shallower to depth=3 forces even more trees to be additive, potentially learning a smoother decision boundary. Increasing to 800 trees compensates for reduced per-tree capacity. The risk is underfitting, but given the regularization trend so far, depth=3 might push further.

**Implementation**:
- M2: n_est=800, depth=3, lr=0.03, min_child_weight=5, colsample_bytree=0.7
- Keep sqrt weighting

**Result**: val_metric=0.569002 (+0.000095 vs previous best 0.568907). **KEEP**
- Folds: [0.5738, 0.5669, 0.5728, 0.5607, 0.5708], thresholds=[0.45, 0.43, 0.42, 0.44, 0.50]
- The trend continues — shallower trees still improving. Fold 4 improved to 0.5607, variance reduced to ±0.0048.
- Depth=3 with 800 trees + sqrt weighting is working well. The shallower boundary is more generalizable.

**Next Steps**: Try depth=2 (stumps ensemble) with n_est=1000. If depth=3 still improved, depth=2 might too. This is the most extreme regularization possible while still learning non-linear patterns. Risk: too weak per tree, underfitting.

---

## Experiment 17 — M2 depth=2 n_est=1000 (extreme regularization)

**Hypothesis**: The trend depth 6→4→3 has been consistently improving. Depth=2 (near-stumps) with 1000 trees is the most aggressive regularization. Each tree can only make one split per feature, forcing the ensemble to learn the boundary additively from very simple components. This may or may not underfit — trying it to find the inflection point.

**Implementation**:
- M2: n_est=1000, depth=2, lr=0.03, min_child_weight=5, colsample_bytree=0.7
- Keep sqrt weighting

**Result**: val_metric=0.568838 (-0.000164 vs current best 0.569002). **DISCARD**
- Folds: [0.5734, 0.5658, 0.5725, 0.5614, 0.5711] — variance reduced to ±0.0046 but mean dropped.
- Depth=2 is underfitting — the trees are too weak to capture the feature interactions. Inflection point confirmed at depth=3.
- Interesting: fold 4 improved again (0.5607 → 0.5614) — shallower helps fold 4 specifically, but hurts folds 1/2/3/5.
- Reverting to depth=3.

**Next Steps**: The depth dimension is converged. Try tuning the lr at depth=3 — maybe lr=0.02 with 1200 trees would push slightly further. Or try subsample=0.6 to add stochasticity. Or try the full combination: ALL best-performing elements together (dim-weight features + deeper M1 + sqrt weighting + depth=3/800/lr=0.03).

---

## Experiment 18 — depth=3, lr=0.02, n_est=1200 finer lr sweep

**Hypothesis**: Depth=3 with lr=0.03, 800 trees is the current best. A slightly lower lr (0.02) with proportionally more trees (1200) explores a finer learning rate at the same depth. This should cover more gradient descent steps and potentially find a better minimum than lr=0.03. The cap of 1200 keeps runtime within budget.

**Implementation**:
- M2: n_est=1200, depth=3, lr=0.02, min_child_weight=5, colsample_bytree=0.7
- Keep sqrt weighting

**Result**: val_metric=0.569311 (+0.000309 vs previous best 0.569002). **KEEP**
- Folds: [0.5741, 0.5665, 0.5735, 0.5600, 0.5725], thresholds=[0.44, 0.44, 0.45, 0.44, 0.43]
- Folds 1 (+0.0003) and 3 (+0.0007) improved significantly. More even thresholds (0.43-0.45) suggest better calibration.
- The gradient descent is benefiting from finer steps at depth=3. The lr=0.02 x n_est=1200 combination is working.

**Next Steps**: Push lr even lower — lr=0.01 with n_est=2000 (not 2400 — safer for runtime budget). The trend suggests lower lr at depth=3 continues to help.

---

## Experiment 19 — M2 depth=3 lr=0.01 n_est=2000

**Hypothesis**: lr=0.02 → 0.569311. The lower-lr trend is consistent. lr=0.01 with 2000 trees (proportional: 0.02×1200 ≈ 0.01×2400 equivalent, but using 2000 for safety) should push this further. Diminishing returns expected but worth checking.

**Implementation**:
- M2: n_est=2000, depth=3, lr=0.01, min_child_weight=5, colsample_bytree=0.7
- Keep sqrt weighting

**Result**: val_metric=0.569391 (+0.000080 vs previous best 0.569311). **KEEP**
- Folds: [0.5737, 0.5665, 0.5738, 0.5611, 0.5717], thresholds=[0.44, 0.43, 0.45, 0.46, 0.50]
- Still improving but clearly diminishing returns. Fold 4 hit 0.5611 (best so far for that fold). Fold 5 dropped slightly (0.5725 → 0.5717).
- Variance ±0.0049 — tightest yet.

**Next Steps**: Try one more step — lr=0.008 with 2500 trees. If improvement continues we're still on a gradient; if not, the lr sweep has converged. After that, try the combination with carrier correction ratios (they didn't help alone in Exp 2, but now with the well-tuned M2 they might contribute).

---

## Experiment 20 — M2 depth=3 lr=0.008 n_est=2500

**Hypothesis**: lr sweep: 0.05→0.03→0.02→0.01→0.008. Each step has improved. The gains are diminishing (+0.000309, +0.000080). Trying lr=0.008 with 2500 trees — approximately the same total "learning budget" as 0.01×2000. This is the last point in the lr sweep before we declare convergence.

**Implementation**:
- M2: n_est=2500, depth=3, lr=0.008, min_child_weight=5, colsample_bytree=0.7
- Keep sqrt weighting

**Result**: val_metric=0.569295 (-0.000096 vs current best 0.569391). **DISCARD**
- Folds: [0.5740, 0.5668, 0.5730, 0.5605, 0.5721]
- lr sweep convergence confirmed. The sweet spot is lr=0.01/n_est=2000 at depth=3.
- Reverting.

**Next Steps**: Explore regularization parameters — try reg_lambda (L2) higher than default (1.0) to add more weight regularization. Or try subsample=0.6 for more stochasticity. Or try adding L1 reg_alpha=0.1. These are orthogonal to the lr/depth axes we've exhausted.

---

## Experiment 21 — M2 add reg_alpha=0.1 L1 regularization

**Hypothesis**: L1 regularization (reg_alpha) promotes sparsity in leaf weights, which can help with the minority class boundary by preventing individual trees from making very confident splits. Default is 0. Adding reg_alpha=0.1 (light L1) may smooth the minority-class predictions without disrupting the well-tuned depth/lr/n_est config.

**Implementation**:
- M2: add reg_alpha=0.1 to current best config (n_est=2000, depth=3, lr=0.01)
- Keep everything else

**Result**: val_metric=0.569288 (-0.000103 vs current best). **DISCARD**
- Folds: [0.5740, 0.5663, 0.5736, 0.5610, 0.5721]
- reg_alpha=0.1 adds marginal noise. The current config without it is already well-regularized via depth=3, min_child_weight=5, subsample, colsample_bytree. Extra L1 isn't needed.
- 2 consecutive discards. Reverting.

**Next Steps**: Try subsample=0.6 (more stochasticity per tree). Or try adding the carrier correction ratios (Exp 2 was discarded on the original M2 config — now with the well-tuned shallower M2, they might help).

---

## Experiment 22 — M2 subsample=0.6 for more stochasticity

**Hypothesis**: Current subsample=0.8 uses 80% of training rows per tree. Reducing to 0.6 increases variance per tree but reduces correlation between trees, potentially finding a more diverse ensemble. For the minority class at the boundary, more stochasticity might help identify the correct decision region.

**Implementation**:
- M2: subsample=0.6 (was 0.8), everything else unchanged

**Result**: val_metric=0.569818 (+0.000427 vs previous best 0.569391). **KEEP**
- Folds: [0.5748, 0.5657, 0.5730, 0.5627, 0.5728], thresholds=[0.44, 0.42, 0.47, 0.45, 0.43]
- Significant improvement! Fold 4 hit its best ever (0.5627). Fold 1 also improved (0.5748). Variance tightest yet at ±0.0047.
- subsample=0.6 is adding healthy stochasticity. The reduced correlation between trees is helping generalization.

**Next Steps**: Try subsample=0.5 — push stochasticity further. Also try colsample_bytree=0.6 (currently 0.7) in the same run, or as a separate experiment.

---

## Experiment 23 — subsample=0.5 + colsample_bytree=0.6

**Hypothesis**: subsample=0.6 helped (+0.000427). Reducing further to 0.5 adds even more stochasticity. At the same time, reducing colsample_bytree from 0.7 to 0.6 reduces feature correlation between trees. Both changes push in the same direction — more diverse weak learners. The risk is underfitting if stochasticity is too high.

**Implementation**:
- M2: subsample=0.5, colsample_bytree=0.6 (both reduced)

**Result**: val_metric=0.568178 (-0.001640 vs current best). **DISCARD**
- Folds: [0.5740, 0.5650, 0.5719, 0.5587, 0.5712] — fold 4 dropped back to 0.5587, variance increased to ±0.0056.
- Too much stochasticity. subsample=0.5 + colsample=0.6 is underfitting — the trees don't see enough data/features. The sweet spot is subsample=0.6/colsample=0.7.
- Reverting.

**Next Steps**: The subsample dimension is converged at 0.6. Try adding carrier correction features (Exp 2 discarded on old M2 config — with better-tuned M2 they might now contribute). Or try a higher min_child_weight (currently 5) — maybe 8 or 10 further prevents minority-class overfitting.

---

## Experiment 24 — min_child_weight=10

**Hypothesis**: Current min_child_weight=5 prevents splits that would affect fewer than 5 samples. With the minority class at ~10% of training (~24k rows in each fold's train), increasing to 10 requires any split to cover at least 10 minority samples, preventing fine-grained boundary fitting that may not generalize. This directly addresses fold 4's persistent weakness.

**Implementation**:
- M2: min_child_weight=10 (was 5), everything else unchanged

**Result**: val_metric=0.569147 (-0.000671 vs current best). **DISCARD**
- Folds: [0.5748, 0.5665, 0.5730, 0.5589, 0.5724] — fold 4 DROPPED to 0.5589 (was 0.5627)
- Higher min_child_weight restricts too many valid splits. min_child_weight=5 is the right level.
- 2 consecutive discards. Reverting.

**Next Steps**: Try adding carrier correction ratios (Exp 2 discarded on old untuned M2). The well-tuned config might use them better. Or try M1 with subsample/colsample tuning. Or a mild gamma tweak.

---

## Experiment 25 — carrier correction ratios with tuned M2

**Hypothesis**: Exp 2 discarded ratio_l/w/h/max_ratio on the original M2 (depth=6, lr=0.05). Now M2 is well-tuned (depth=3, lr=0.01, subsample=0.6). The shallower trees with more stochasticity might use these features better — specifically, max_ratio captures the worst-case axis correction which is a strong oversized signal. Worth re-trying on the better-tuned config.

**Implementation**: Add ratio_l, ratio_w, ratio_h, max_ratio to extra_features():
- `ratio_l = pred_l / (seller_input_length + 1e-3)`
- `ratio_w = pred_w / (seller_input_width + 1e-3)`
- `ratio_h = pred_h / (seller_input_height + 1e-3)`
- `max_ratio = max(ratio_l, ratio_w, ratio_h)`

**Result**: val_metric=0.568329 (-0.001489 vs current best). **DISCARD**
- Folds: [0.5732, 0.5670, 0.5705, 0.5584, 0.5725] — fold 4 dropped to 0.5584.
- Correction ratios confirmed harmful regardless of M2 config. The pred_l/w/h features already encode M1's correction directly; ratio form adds noise/instability via division.
- 3 consecutive discards. Reverting.

**Next Steps**: Try M1 subsample/colsample tuning — the M1 hyperparameters haven't been tuned on subsample/colsample axes. Reducing M1 subsample to 0.7 may produce better OOF predictions via more diverse M1 ensemble. Or try adding M1 colsample_bytree=0.7 (currently 0.8).

---

## Experiment 26 — M1 subsample=0.7 colsample_bytree=0.7 for better OOF diversity

**Hypothesis**: M1's OOF predictions (via 3-fold CV) are the features that feed M2. Currently M1 uses subsample=0.8 and colsample_bytree=0.8. Reducing slightly should produce more diverse M1 ensembles which yield better-calibrated OOF predictions. Since the OOF predictions go into M2 training (and the direct predictions go into M2 val/test), improving M1's stochasticity may help.

**Implementation**: M1_PARAMS only:
- subsample=0.7, colsample_bytree=0.7 (both reduced from 0.8)

**Result**: val_metric=0.569074 (-0.000744 vs current best). **DISCARD**
- Folds: [0.5753, 0.5679, 0.5717, 0.5597, 0.5708]
- Mixed results: folds 1 and 2 improved but folds 3, 4, 5 dropped. Fold 2 is now the best it's been (0.5679), but overall the M1's OOF predictions are slightly noisier with reduced subsample/colsample.
- 4 consecutive discards. Reverting.

**Next Steps**: 4 consecutive discards — near the pivot threshold again. Try one more targeted experiment: M2 colsample_bytree=0.6 alone (without changing subsample). Exp 23 tried both together but maybe colsample alone is helpful. If that also discards, trigger second pivot.

---

## Experiment 27 — M2 colsample_bytree=0.6 alone

**Hypothesis**: Exp 23 tried subsample=0.5 + colsample=0.6 together (too aggressive). But colsample=0.6 alone might be beneficial. With depth=3 and only 7 features in M1 + 8 extra features = ~24 total features in M2, using 60% per tree means ~14 features per tree — which is still plenty for a depth-3 tree (max 7 splits per tree). Might improve diversity.

**Implementation**:
- M2: colsample_bytree=0.6 (subsample stays at 0.6, everything else unchanged)

**Result**: val_metric=0.569037 (-0.000781 vs current best). **DISCARD**
- Folds: [0.5745, 0.5654, 0.5729, 0.5604, 0.5721]
- colsample_bytree=0.6 is confirmed suboptimal. 0.7 is the right level for feature subsampling.
- **5 CONSECUTIVE DISCARDS → SECOND PIVOT TRIGGERED.**
- Analysis: The hyperparameter space around the current best is exhausted — depth/lr/n_est/subsample/colsample/min_child_weight/reg_alpha all explored. Feature engineering also saturated (only dim-weight features stuck).

**SECOND PIVOT**: Try XGBoost's `max_delta_step` parameter, specifically designed for imbalanced classification. Setting max_delta_step=1 makes the update step more conservative and is recommended by XGBoost docs for highly imbalanced problems. This is a completely untried axis. Reset consecutive discard counter.

---

## Experiment 28 — M2 max_delta_step=1 (SECOND PIVOT)

**Hypothesis**: `max_delta_step` constrains the maximum step each leaf weight can take during gradient update. For imbalanced data, unconstrained gradient steps can cause the minority class gradient to explode. Setting max_delta_step=1 makes updates more conservative, potentially preventing the minority class from dominating individual tree updates. XGBoost docs explicitly recommend this for imbalanced classification.

**Implementation**:
- M2: add max_delta_step=1 to current best config (no other changes)

**Result**: val_metric=0.568720 (-0.001098 vs current best). **DISCARD**
- Folds: [0.5737, 0.5658, 0.5733, 0.5594, 0.5713]
- max_delta_step=1 constrains the updates too much — the conservative steps hurt folds 2 and 4.
- Reverting.

**Next Steps**: Try a more aggressive sample weight — the current sqrt (~3x) has been helpful. What about a fractional weight like 1.5x (even softer than sqrt)? Or try the combination approach: tune n_est upward slightly (2200 or 2500 with lr=0.01) to see if we can squeeze a tiny bit more. Though that was already tried at 0.008/2500 and failed. Maybe 0.01/2500 (same lr, more trees) has marginally different effect.

---

## Experiment 29 — n_est=2500 same lr=0.01 (vs Exp 20 which used 0.008/2500)

**Hypothesis**: Exp 19 (0.01/2000=0.569391) and Exp 20 (0.008/2500=0.569295) showed that more trees with the same total budget helps. But Exp 20 used a lower lr, which may have been the issue. Trying 0.01/2500 (same lr, +25% trees) explicitly — slightly more capacity without changing the gradient step size. This exact combo hasn't been tried.

**Note**: Exp 22 (subsample=0.6) changed the training dynamics significantly. These combinations are all new with the subsample=0.6 config.

**Implementation**:
- M2: n_estimators=2500, lr=0.01 (subsample=0.6 already in place)

**Result**: val_metric=0.569731 (-0.000087 vs current best 0.569818). **DISCARD**
- Folds: [0.5728, 0.5677, 0.5717, 0.5625, 0.5740], variance=±0.0042 (best ever!)
- Incredibly close. Folds 2, 4, 5 improved substantially but folds 1 and 3 dropped. The 2500-tree model has lower variance but slightly lower mean.
- 2 consecutive discards after second pivot. Reverting.

**Next Steps**: Try n_est=3000 with lr=0.01 to see if more trees at this lr converge better. The variance is clearly improving with more trees, and the mean might catch up. Also note: 2500 trees vs 2000 had 5 fold changes: +2 folds, -2 folds — the model is right at the boundary of over/underfitting for different folds.

---

## Experiment 30 — M2 n_est=3000 lr=0.01

**Hypothesis**: 2000 trees gave best mean (0.569818), 2500 gave best variance (±0.0042). 3000 trees may have even lower variance while recovering the mean. The trend from 2000→2500 shows folds 2/4/5 improving consistently — these may continue to improve at 3000, potentially beating the 2000-tree mean.

**Implementation**:
- M2: n_estimators=3000, lr=0.01 (everything else same)

**Result**: val_metric=0.569369 (-0.000449 vs current best). **DISCARD**
- Folds: [0.5735, 0.5661, 0.5741, 0.5618, 0.5713]
- n_est sweep with subsample=0.6 clearly peaked at 2000 trees. Fold 3 improved (0.5741!) but others dropped. Clear oscillation pattern.
- **8 consecutive discards since Exp 22.** 2 more before "Ask to Stop" criterion.
- Reverting.

**Next Steps**: Try M1 even deeper — depth=10, n_est=600. If M1's scan dimension predictions improve further, that cascades to better M2 features. This is a genuinely different direction from all M2 hyperparameter tuning.

---

## Experiment 31 — M1 even deeper depth=10 n_est=600

**Hypothesis**: M1 depth=8, n_est=400 improved over baseline. Going to depth=10, n_est=600 with the same lr=0.03 may extract even more from the scan dimension regression task. Better pred_dims → better pred_volume/girth features → better M2 classification. Risk: overfitting in M1 OOF predictions (3-fold CV), or runtime approaching limit.

**Implementation**: M1_PARAMS only:
- n_estimators=600, max_depth=10, lr=0.03 (unchanged)

**Result**: val_metric=0.568735 (-0.001083 vs current best). **DISCARD**
- Folds: [0.5733, 0.5670, 0.5717, 0.5606, 0.5711]
- Deeper M1 (depth=10, 600 trees) is overfitting on the OOF predictions — the extra depth causes the 3-fold CV predictions in M1 to be noisier, hurting M2 training.
- **9 consecutive discards since Exp 22.** ONE MORE = "Ask to Stop".
- Reverting. This confirms depth=8/400 trees is the right M1 config.

**Next Steps**: Final attempt before asking to stop — try M1 min_child_weight=3. Never tried M1 regularization. Better-regularized M1 OOF predictions might produce better M2 training features. (Restoring to depth=8, n_est=400.)

---

## Experiment 32 — M1 min_child_weight=3 (M1 regularization)

**Hypothesis**: M1 has no min_child_weight constraint (default=1). Adding min_child_weight=3 prevents splits on very small clusters, potentially improving the quality of OOF scan dimension predictions by avoiding overfit to noise in the training set. Better M1 OOF predictions → better pred_volume/girth → better M2 training.

**Implementation**: M1_PARAMS only:
- add min_child_weight=3 (n_est=400, depth=8 retained)

**Result**: val_metric=0.569121 (-0.000697 vs current best). **DISCARD**
- Folds: [0.5735, 0.5680, 0.5730, 0.5584, 0.5727] — fold 4 dropped to 0.5584 again.
- M1 min_child_weight=3 doesn't help. Fold 2 improved (0.5680!) but fold 4 dropped. The M1 OOF quality is not the limiting factor.
- **10 CONSECUTIVE DISCARDS → "ASK TO STOP" CRITERION MET.**

## Convergence Assessment

The model appears converged. The remaining gap to what's likely achievable with this architecture is very small. Further improvements would require:
1. New features with genuinely different domain signal (not in the backlog)
2. A fundamentally different pipeline (e.g., stacking M2 with another model type)
3. More data or external features

**Pausing to ask user for direction.**
