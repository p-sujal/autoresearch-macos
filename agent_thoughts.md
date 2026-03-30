# Agent Thoughts — autoresearch/mar30-1043

## Setup

- **Approach**: approach_b (M1 regression → deterministic SOYO threshold check, no M2 classifier)
- **Architecture**: XGBoost for M1
- **Control baseline**: 0.007882 (seller-dims only, deterministic)
- **approach_b baseline**: 0.074227 ± 0.0683 (M1 xgb default, deterministic thresholds)
- **Best so far**: 0.074227

### Baseline fold analysis

```
fold 1/5  oversized-F1=0.0196  val-F1=0.0235
fold 2/5  oversized-F1=0.1552  val-F1=0.1591
fold 3/5  oversized-F1=0.0385  val-F1=0.0000
fold 4/5  oversized-F1=0.1579  val-F1=0.1290
fold 5/5  oversized-F1=0.0000  val-F1=0.0244
```

Extreme variance. Folds 2 and 4 get ~0.16; folds 3 and 5 get near 0. The deterministic
threshold applied to M1-predicted dims is highly inconsistent. M1 likely underestimates
scan dims for packages near the boundary, causing many false negatives for the oversized class.

### Available levers for approach_b

Unlike approach_c, there is NO M2 classifier — no sample weights, no extra_features, no M2 params.
Levers are:
1. `M1_PARAMS` — model quality for scan dim regression
2. `M1_TARGET` — "absolute" or "delta"
3. `SOYO_THRESHOLDS` — volume_in3, max_dim_in, weight_oz

---

## Experiment 1: Threshold Calibration — Lower vol/dim thresholds

**Hypothesis**: The default SOYO thresholds (volume_in3=12376, max_dim_in=45) are the actual
business thresholds. But M1's scan-dim predictions have a systematic underestimation bias —
packages that are truly SOYO may be predicted at dims slightly below the threshold. Lowering
the thresholds in the deterministic check would catch these borderline cases earlier,
increasing recall for the oversized class. The cost is lower precision (flagging some
non-SOYO packages), but since the baseline F1 is very low, recall improvement should dominate.

**Trying**: volume_in3=10000 (~19% below real threshold), max_dim_in=40 (~11% below).
weight_oz unchanged at 1600.

**Implementation**: Add `approach.SOYO_THRESHOLDS = dict(volume_in3=10000, max_dim_in=40, weight_oz=1600)` in experiment block.

**Result**: 0.249499 ± 0.0451 — KEEP. Massive jump from 0.074227. Variance also dropped from ±0.0683 to ±0.0451. All folds improved significantly (none near 0 anymore). The M1 underestimation hypothesis was correct.

**Next Steps**: Push threshold calibration further. Try volume_in3=8000, max_dim_in=35 to see if even lower thresholds help. Also: M1 "delta" mode, deeper M1.

---

## Experiment 2: More Aggressive Threshold Lowering

**Hypothesis**: Experiment 1 proved threshold lowering works. Pushing even lower (volume_in3=8000, max_dim_in=35) might catch even more borderline cases. Risk: lower precision as more non-SOYO packages get flagged. The optimal threshold balances precision and recall for F1.

**Informed by**: Exp 1 showed all folds improved after lowering. The direction is right, now find the optimum.

**Implementation**: volume_in3=8000, max_dim_in=35, weight_oz=1600.

**Result**: 0.291167 ± 0.0356 — KEEP. Still improving. Direction is correct. Variance continues to drop.

**Next Steps**: Keep pushing lower. Try volume_in3=6000, max_dim_in=30.

---

## Experiment 3: Even Lower Thresholds

**Hypothesis**: Trend is still improving (0.074 → 0.249 → 0.291). Lower thresholds continue to improve F1. Try volume_in3=6000, max_dim_in=30. At some point precision will collapse; check when F1 stops improving.

**Implementation**: volume_in3=6000, max_dim_in=30, weight_oz=1600.

**Result**: 0.245743 ± 0.0206 — DISCARD. Went below 0.291167. Precision collapsed — too many non-SOYO packages flagged as SOYO. The optimum is somewhere between 8000/35 (0.291167) and 6000/30 (0.245743).

**Next Steps**: Fine-tune near 8000/35. Try 7000/32 as midpoint between best (8000/35) and too-aggressive (6000/30). Also consider trying M1_TARGET="delta" with best thresholds.

---

## Experiment 4: Fine-tune Thresholds Near Best (7000/32)

**Hypothesis**: 8000/35 is best so far, 6000/30 overshot. Try 7000/32 as a midpoint to search the optimum more precisely.

**Implementation**: volume_in3=7000, max_dim_in=32, weight_oz=1600.

**Result**: 0.271278 — DISCARD. Worse than 8000/35. Optimal threshold is 8000/35. Pattern: 10000/40→0.249, 8000/35→0.291 (best), 7000/32→0.271, 6000/30→0.246. The 8000/35 is the sweet spot.

**Key insight**: Threshold search is exhausted — 8000/35 is the optimum. Now pivot to M1 quality improvements.

---

## Experiment 5: M1_TARGET="delta" with best thresholds (8000/35)

**Hypothesis**: "delta" mode predicts the scan-minus-seller correction rather than absolute scan dims. If seller dims are already a reasonable proxy for scan dims (small corrections), the delta signal is smaller and easier to regress precisely. Better M1 predictions should translate directly to more accurate threshold decisions, improving F1. Using best known thresholds (8000/35).

**Informed by**: Threshold search confirmed 8000/35 is optimal. Now improve M1 quality to get better predictions at the boundary.

**Implementation**: M1_TARGET="delta", SOYO_THRESHOLDS=8000/35.

**Result**: 0.316191 ± 0.0226 — KEEP. Better than absolute mode (0.291167). Delta mode predicts corrections more accurately. All folds improved consistently. Variance also low (±0.0226).

**Next Steps**: Now try deeper M1 (400 trees, depth 8, lr 0.03) with delta mode + 8000/35. Better M1 = better scan dim estimates = better threshold decisions.

---

## Experiment 6: Deeper M1 (400 trees, depth 8) with delta + 8000/35

**Hypothesis**: Default M1 is 200 trees, depth 6. A deeper M1 with more trees and lower learning rate should produce better scan dim corrections (delta mode), further reducing M1 prediction error and catching more borderline SOYO packages.

**Informed by**: Both M1_TARGET=delta and threshold calibration helped. More accurate M1 is the remaining lever.

**Implementation**: M1_PARAMS: n_estimators=400, max_depth=8, learning_rate=0.03. Keep delta mode + 8000/35.

**Result**: 0.327119 ± 0.0275 — KEEP. New best. Deeper M1 continues to pay off.

**Next Steps**: Push M1 further (800 trees, lr=0.02). The deeper M1 is still likely underfitting at 400 trees with lr=0.03 — there's likely more to gain from a fuller convergence.

---

## Experiment 7: Even Deeper M1 (800 trees, lr=0.02) + delta + 8000/35

**Hypothesis**: 400 trees at lr=0.03 gave gains over 200 at 0.05. More capacity (800 trees, lr=0.02) may further reduce M1 residuals. Risk: runtime. At 3 regressors × 400 trees already training fast, 800 should still be < 10 min.

**Implementation**: n_estimators=800, max_depth=8, learning_rate=0.02.

**Result**: 0.318745 — DISCARD. Below 0.327119. 400 trees is the sweet spot. 800 trees at lr=0.02 is not better — likely overfitting on the delta targets.

**Key insight**: M1 capacity is saturated at 400 trees depth 8. Do not add more trees or lower lr further.

**Next Steps**: The threshold (8000/35) was optimized against the old M1 (absolute, 200 trees). With the improved M1 (delta, 400 trees depth 8), predictions are more accurate — the threshold might need to be recalibrated upward (closer to the real SOYO thresholds). Try 9500/38 to test if better M1 allows less aggressive threshold lowering.

---

## Experiment 8: Re-tune threshold with improved M1 — try 9500/38

**Hypothesis**: The 8000/35 threshold was tuned against the weaker M1 (absolute, 200 trees). The improved M1 (delta, 400/depth-8) is more accurate, so packages near the real threshold (12376/45) may now be predicted more correctly. Try 9500/38 — less aggressive than 8000/35 — to test if more accurate M1 allows a more lenient threshold.

**Implementation**: volume_in3=9500, max_dim_in=38. Keep delta + 400/depth-8 M1.

**Result**: 0.351690 ± 0.0208 — KEEP. New best. Confirms that with better M1, we don't need to lower thresholds as aggressively. The M1 improvement + threshold recalibration compound nicely.

**Next Steps**: Keep pushing threshold toward real values. Try 11000/42 — the further we recalibrate upward, the better the precision/recall balance as M1 becomes more accurate.

---

## Experiment 9: Push threshold further — 11000/42

**Hypothesis**: With improved M1 (delta, 400/depth-8), the optimal threshold keeps moving toward the real SOYO values (12376/45) as the M1 gets closer to the real scan dims. Try 11000/42 — still below real thresholds but higher than 9500/38.

**Implementation**: volume_in3=11000, max_dim_in=42. Keep delta + 400/depth-8.

**Result**: 0.331028 — DISCARD. Worse than 9500/38. 11000/42 is too close to real values; M1 residual errors still cause false negatives near boundary. Threshold optimal is 9500/38.

**Key insight**: Threshold search is now fully mapped. Optimal: 9500/38 (0.351690). Do not retry threshold variations unless M1 quality changes fundamentally.

**Next Steps**: Pivot to M1 architecture. Try LightGBM for M1 — different tree structure and leaf-wise growth may handle the delta regression better than XGBoost's level-wise approach.

---

## Experiment 10: LightGBM for M1 + delta + 9500/38

**Hypothesis**: XGBoost M1 (depth-8, 400 trees) is at capacity (800 trees didn't help). Try LightGBM with leaf-wise growth and more leaves — LightGBM's greedy leaf splitting sometimes extracts more signal from regression tasks with moderate dimensionality. Using same best config (delta, 9500/38).

**Implementation**: architecture="lgbm", n_estimators=400, max_depth=8, learning_rate=0.03. Keep delta + 9500/38.

**Result**: 0.372159 ± 0.0241 — KEEP. New best. LightGBM's leaf-wise growth extracts more signal from the delta regression task. Solid improvement over XGBoost M1 (0.351690).

**Next Steps**: Try more LightGBM trees (800) — LGBM is faster so the runtime is acceptable. Also try recalibrating thresholds again with LGBM M1 (the new M1 may shift the optimal threshold).

---

## Experiment 11: LightGBM M1 with 800 trees + delta + 9500/38

**Hypothesis**: LGBM is fast, so 800 trees at lr=0.03 should still be within budget. More trees may continue to improve the delta regression. Unlike XGBoost (which plateaued at 400), LGBM's leaf-wise growth may continue to improve at higher capacities.

**Implementation**: n_estimators=800, architecture="lgbm". Keep delta + 9500/38.

**Result**: 0.375497 — KEEP. Still improving at 800 trees. LGBM didn't plateau like XGBoost did. Worth pushing further.

**Next Steps**: Try 1500 trees. LGBM trains faster than XGBoost per tree.

---

## Experiment 12: LightGBM M1 1500 trees + delta + 9500/38

**Hypothesis**: LGBM at 800 trees is still improving over 400. Push to 1500 to test further convergence. lr=0.03 at 1500 trees = effective boosting rounds. LGBM's fast training should keep runtime < 10 min.

**Implementation**: n_estimators=1500, architecture="lgbm".

**Result**: 0.356998 — DISCARD. Worse than 800 (0.375497). 800 is the LGBM sweet spot.

**Key insight**: M1 capacity: LGBM 800/depth-8/lr=0.03 is optimal. Do not push further.

**Next Steps**: Recalibrate thresholds for LGBM 800 M1. Try 10000/40 (slightly less aggressive) to see if LGBM's better predictions allow a higher threshold.

---

## Experiment 13: Threshold recalibration for LGBM M1 — try 10000/40

**Hypothesis**: Threshold was optimized for XGBoost M1 then kept through LGBM experiments. LGBM may have different prediction bias. Try 10000/40 (less aggressive than 9500/38) to see if LGBM's better predictions allow a less aggressive threshold.

**Implementation**: volume_in3=10000, max_dim_in=40. LGBM 800 trees + delta.

**Result**: 0.359608 — DISCARD. 9500/38 is the optimal threshold even for LGBM M1.

**Key insight**: Threshold search complete — 9500/38 is optimal for all M1 configurations tried. Do not retry threshold variations.

**Next Steps**: Use num_leaves instead of max_depth for LGBM (the model_lgbm.py template confirms num_leaves is the primary LGBM complexity control). Try num_leaves=63 with 800 trees — this should give more expressive trees without the max_depth constraint.

---

## Experiment 14: LGBM M1 with num_leaves=63 + delta + 9500/38

**Hypothesis**: I've been using max_depth=8 for LGBM, which is an XGBoost-style constraint. LGBM's proper complexity control is num_leaves. Switching to num_leaves=63 (more leaf-wise capacity) without a depth limit should let LGBM find better splits for the delta regression targets.

**Implementation**: Remove max_depth, add num_leaves=63. n_estimators=800, lr=0.03. Keep delta + 9500/38.

**Result**: 0.362121 — DISCARD. Worse than max_depth=8 version (0.375497). max_depth=8 provides effective regularization that num_leaves=63 doesn't replicate.

**Key insight**: LGBM M1 config optimal: max_depth=8, n_estimators=800, lr=0.03. Do not change num_leaves or depth further.

**Next Steps**: Try LGBM lr=0.01 with 1200 trees. Slower learning may generalize better on the delta regression. Last M1 hyperparameter variation to try.

---

## Experiment 15: LGBM M1 lr=0.01, n_estimators=1200 + delta + 9500/38

**Hypothesis**: lr=0.03 at 800 trees may be converging too fast. Trying lr=0.01 with 1200 trees (same total "learning budget" roughly) might find a better minimum in the loss landscape. This is the last M1 hyperparameter variant before concluding the approach_b search.

**Implementation**: lr=0.01, n_estimators=1200, max_depth=8. Keep delta + 9500/38.

**Result**: 0.377996 — KEEP. New best. Slower lr=0.01 with 1200 trees is better than lr=0.03 with 800. The model benefits from more careful optimization.

**Next Steps**: Push to 2000 trees at lr=0.01 — if the model is still converging, more rounds should help.

---

## Experiment 16: LGBM M1 lr=0.01 n=2000 + delta + 9500/38

**Hypothesis**: 1200 trees at lr=0.01 improved over 800 at lr=0.03 — the model may not be fully converged. Try 2000 trees at same lr=0.01 to see if more rounds help. LGBM is fast so runtime should be manageable.

**Implementation**: n_estimators=2000, lr=0.01, max_depth=8.

**Result**: 0.373843 — DISCARD. 2000 trees slightly worse than 1200. LGBM capacity is converged at 1200/lr=0.01/depth-8. Do not retry higher tree counts.

**Key insight**: Full M1 capacity map: XGB(400/depth8/0.03)=0.327, LGBM(800/depth8/0.03)=0.375, LGBM(1200/depth8/0.01)=0.378, LGBM(2000/depth8/0.01)=0.374. Optimal: 1200 trees, lr=0.01.

**Next Steps**: Try CatBoost M1 — completely different inductive bias, native categorical handling might extract better signal from the OrdinalEncoder-encoded carrier/service features.

---

## Experiment 17: CatBoost M1 + delta + 9500/38

**Hypothesis**: CatBoost handles categoricals differently (symmetric trees, ordered boosting). The carrier/shipping_class/service features are OrdinalEncoded — CatBoost may find better splits on these than LGBM/XGB. A qualitatively different model with a fundamentally different bias.

**Implementation**: architecture="catboost", 500 iterations, depth=6, lr=0.05. Keep delta + 9500/38.

**Result**: 0.375976 — DISCARD. Very close to LGBM best (0.377996) but below SIGMA. CatBoost is competitive. Try 1000 iterations — it may not have converged yet with 500.

---

## Experiment 18: CatBoost M1 1000 iter, depth=8 + delta + 9500/38

**Hypothesis**: CatBoost at 500 iterations was close. Try 1000 iterations with depth=8 — more capacity might push it over LGBM.

**Implementation**: iterations=1000, depth=8, lr=0.05. Keep delta + 9500/38.

**Result**: 0.362389 — DISCARD. Worse than CatBoost-500 and LGBM. CatBoost's symmetric-tree structure doesn't generalize as well here.

**Architecture ranking**: LGBM (0.378) > CatBoost~500/depth6 (0.376) > XGB (0.327).

**Next Steps**: Back to LGBM. Try min_child_samples=50 — unexplored regularization lever. More data required per leaf might reduce overfitting at the boundary.

---

## Experiment 19: LGBM M1 min_child_samples=50 + best config

**Hypothesis**: Default min_child_samples=20 allows leaves with few samples. Setting 50 forces each leaf to represent more data — more robust splits, less overfitting on noisy near-boundary packages in the delta regression.

**Implementation**: Add min_child_samples=50 to LGBM best config (1200 trees, depth=8, lr=0.01).

**Result**: 0.370614 — DISCARD. 4 consecutive discards. min_child_samples=50 is too aggressive — default 20 is better.

**Next Steps**: Final attempt before accepting convergence — try subsample=0.9, colsample_bytree=0.9 (more data, more features per split). If this fails, approach_b has converged.

---

## Experiment 20: LGBM M1 subsample=0.9, colsample=0.9 + best config

**Hypothesis**: Current sampling (0.8/0.8) may exclude useful training signal. Higher sampling ratios give each tree more data and features. 5th consecutive attempt — if this fails, pivot/stop.

**Implementation**: subsample=0.9, colsample_bytree=0.9. Keep all other best params.

**Result**: 0.377996 — EXACT TIE with exp 15 (fold-level outputs are identical). DISCARD (below best + SIGMA).

**Key finding**: In LightGBM, `subsample` is only active if `subsample_freq > 0` (default=0 means no bagging). All LGBM experiments ran WITHOUT row bagging. colsample_bytree WAS active. This means the best LGBM config has been running with feature sampling only — full row usage.

**Pivot triggered**: 5 consecutive discards (exp 16–20). approach_b levers fully exhausted.

---

## CONVERGENCE ASSESSMENT

approach_b is fundamentally deterministic after M1. The levers are exhausted:
- M1 architecture: LGBM >> CatBoost ~ XGB
- M1 target: delta >> absolute
- M1 capacity: 1200 trees, depth=8, lr=0.01 is optimal
- SOYO thresholds: 9500/38 is optimal (explored 6000–12376 range)
- Regularization: default min_child_samples=20, no bagging
- No learned classifier to tune further

**Final best**: 0.377996 ± 0.0268 (LGBM M1, delta, 9500/38)
**vs baseline**: 0.074227 → +0.303769 improvement (+409%)

Asking human whether to continue in a different direction.
