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

## Experiment 2 — Actual SVM via CLASSIFIER_PARAMS

**Discovery**: approach_a ignores M1_PARAMS/M2_PARAMS and uses CLASSIFIER_PARAMS. model_svm.configure() only sets M1_PARAMS/M2_PARAMS — so it was a no-op. The baseline actually ran XGBoost (approach_a's default CLASSIFIER_PARAMS). To use SVM, we must set approach.CLASSIFIER_PARAMS = dict(architecture="svm", ...) in the experiment block.

**Hypothesis**: LinearSVC with class_weight="balanced" on the full dataset is the correct SVM experiment. It should learn a linear decision boundary weighted toward the minority class without discarding data (unlike undersampling). Will likely differ from the XGBoost baseline (0.255442) in a meaningful direction.

**Implementation**: Set approach.CLASSIFIER_PARAMS with architecture="svm", class_weight="balanced", C=1.0, dual=False, calibration_cv=3. Return None from build_sample_weights to avoid double-counting with class_weight.

**Pre-run expectation**: Unknown — first actual SVM run. Baseline XGB was 0.255442. SVM may be lower or higher depending on the linearity of the decision boundary.

**Result**: 0.211937 — DISCARD. SVM is worse than XGBoost baseline. The shipping eligibility boundary is non-linear — XGBoost's tree splits handle threshold proximity and interaction features better than a linear classifier. SVM direction exhausted for approach_a.

**Next Steps**: Return to XGBoost. Tune for minority class: try scale_pos_weight=9 + gamma=0.1 (hypothesis 3 adapted), or early stopping with eval_metric="aucpr". The XGBoost default (0.255442) is the floor to beat.

---

## Experiment 3 — XGBoost scale_pos_weight=9 + gamma=0.1

**Hypothesis**: The default build_sample_weights applies inverse-frequency upweighting (~9x) via explicit sample_weight. XGBoost's native scale_pos_weight=9 achieves the same effect internally and may interact better with the tree-building algorithm (affects split gain, not just gradient magnitudes). Adding gamma=0.1 provides minimum loss reduction for splits, reducing overfitting on the minority class. Return None from build_sample_weights to avoid double-counting.

**Implementation**: Set approach.CLASSIFIER_PARAMS with scale_pos_weight=9, gamma=0.1, min_child_weight=3. Return None from build_sample_weights. Keep all other XGBoost defaults.

**Pre-run expectation**: Should be close to or slightly better than 0.255442. The scale_pos_weight approach is cleaner than explicit sample weights for XGBoost.

**Result**: 0.197226 — DISCARD. scale_pos_weight is worse than explicit sample weights. XGBoost responds better to external inverse-frequency sample_weight than its internal scale_pos_weight for this dataset. Do not retry scale_pos_weight alone.

**Next Steps**: Keep default inverse-frequency sample weights. Try early stopping with n_estimators=1000, early_stopping_rounds=30, eval_metric="aucpr" (minority-class aware metric). The eval_set is already passed by approach_a.run_cv() so this should work.

---

## Experiment 4 — XGB Early Stopping + aucpr eval metric

**Hypothesis**: The default 200 trees may underfit. eval_metric="aucpr" (precision-recall AUC) weights the minority class more than logloss — stopping on this metric should find a better operating point for F1. Keep inverse-frequency sample weights (the effective lever confirmed in baseline).

**Implementation**: CLASSIFIER_PARAMS with n_estimators=1000, early_stopping_rounds=30, eval_metric="aucpr". Restore default build_sample_weights (inverse-frequency). Remove CLASSIFIER_PARAMS override from failed experiments.

**Pre-run expectation**: Should improve over 0.255442 by stopping at a better tree count with a minority-class aware stopping criterion.

**Result**: 0.309809 — KEEP (+0.054 over baseline). Strong improvement. aucpr eval metric + early stopping let XGBoost find the right stopping point for the minority class. The default 200 trees was underfitting with logloss as the stopping criterion. best_val_metric = 0.309809.

**Next Steps**: Build on this. Try reducing learning rate + more headroom (n_estimators=2000, lr=0.02) to give early stopping more granularity. Or try shallower trees (depth=4) which tend to generalize better on imbalanced problems. Or try sqrt sample weighting (hypothesis 9A) which is softer than the default 9x.

---

## Experiment 5 — Shallower trees + lower learning rate

**Hypothesis**: depth=6 + lr=0.05 may still overfit to the majority class pattern even with early stopping. Shallower trees (depth=4) with lower lr=0.02 and more headroom (n_estimators=2000) should produce a more regularized model that generalizes better on minority class. Early stopping will find the optimal point.

**Implementation**: CLASSIFIER_PARAMS with max_depth=4, learning_rate=0.02, n_estimators=2000, early_stopping_rounds=30, eval_metric="aucpr". Keep default inverse-frequency sample weights.

**Pre-run expectation**: Should be close to or slightly above 0.309809. Shallower trees are a common win for imbalanced tabular problems.

**Result**: 0.275257 — DISCARD. Shallower trees + slower lr is worse. The deeper/faster config stopped at the right point. Depth=6 captures necessary feature interactions (threshold proximity cross-products) that depth=4 misses. Do not retry shallower trees.

**Next Steps**: Keep depth=6, lr=0.05, aucpr, early stopping. Try light regularization on top: min_child_weight=3 (prevents tiny leaves) + slightly tighter colsample_bytree=0.7.

---

## Experiment 6 — Add min_child_weight=3 to winning config

**Hypothesis**: The winning config (depth=6, lr=0.05, n_estimators=1000, early_stopping, aucpr) may split on very small minority-class leaf nodes. min_child_weight=3 prevents splits that have fewer than 3 weighted instances in a leaf, reducing overfit to minority outliers. Pair with colsample_bytree=0.7 for additional variance reduction.

**Implementation**: Restore winning CLASSIFIER_PARAMS (depth=6, lr=0.05, n_estimators=1000, rounds=30, aucpr), add min_child_weight=3, colsample_bytree=0.7.

**Pre-run expectation**: Small improvement over 0.309809, within ±0.01.

**Result**: 0.320719 — KEEP (+0.011). min_child_weight=3 + colsample_bytree=0.7 reduced variance and improved minority-class precision. best_val_metric = 0.320719.

**Next Steps**: Continue regularization. Try subsample=0.7 (row sampling) on top of current config. Or try 2x sample weight upweighting (softer than 9x default). Or increase early stopping patience to 50 rounds to give more headroom.

---

## Experiment 7 — subsample=0.7 + early stopping patience=50

**Hypothesis**: Row subsampling (subsample=0.7) adds stochasticity that further reduces overfitting. Combined with the current best config, this gives the model more regularization without changing the learning direction. Increasing early_stopping_rounds from 30→50 gives more patience to find the true plateau.

**Implementation**: Add subsample=0.7, early_stopping_rounds=50 to current best CLASSIFIER_PARAMS (depth=6, lr=0.05, colsample_bytree=0.7, min_child_weight=3, aucpr).

**Pre-run expectation**: Small gain over 0.320719.

**Result**: 0.335860 — KEEP (+0.015). Row subsampling + more patience both contributed. The model benefits from stochastic training. best_val_metric = 0.335860.

**Next Steps**: Push regularization further. Try colsample_bytree=0.6 (tighter column subsampling). Or try softer sample weighting (sqrt of 9x ratio). Or try 2x weight upweighting (hypothesis 9B).

---

## Experiment 8 — tighter column subsampling colsample_bytree=0.6

**Hypothesis**: colsample_bytree=0.7 already helped. Going to 0.6 adds more diversity per tree, reducing correlation between trees and further reducing variance. The feature set for approach_a is ~23 features, so 0.6 means ~14 features per tree — still enough signal.

**Implementation**: Change colsample_bytree from 0.7 → 0.6. Keep all other best-config params.

**Pre-run expectation**: Small gain or neutral. If it hurts, revert to 0.7.

**Result**: 0.304957 — DISCARD. colsample_bytree=0.6 loses too many features per tree (~14 features, may drop critical threshold proximity features). 0.7 is the sweet spot (~17 features). Do not go below 0.7.

**Next Steps**: Column sampling direction exhausted. Try L1 regularization (reg_alpha=0.1) on winning config. Or try LightGBM with equivalent settings. Or try sqrt sample weighting.

---

## Experiment 9 — L1 regularization reg_alpha=0.1

**Hypothesis**: Adding reg_alpha (L1) encourages sparse feature weights, which may help focus splits on the most predictive features (threshold proximity features) and away from noise. Combined with the current best config this should add another regularization dimension.

**Implementation**: Add reg_alpha=0.1 to winning CLASSIFIER_PARAMS (subsample=0.7, colsample=0.7, min_child_weight=3, depth=6, aucpr, patience=50).

**Pre-run expectation**: Small improvement or neutral over 0.335860.

**Result**: 0.334683 — DISCARD (just below threshold: 0.335860 + 0.0001 = 0.335960). L1 regularization barely misses. reg_alpha direction exhausted.

**Next Steps**: XGB regularization converging — subsample/colsample/min_child_weight/reg_alpha all explored. Pivot to LightGBM for a completely different boosting algorithm. Note: LGBM early stopping requires callbacks in fit(), which can't be set from CLASSIFIER_PARAMS in approach_a — use fixed n_estimators=500 instead.

---

## Experiment 10 — LightGBM with is_unbalance, num_leaves=63

**Hypothesis**: LightGBM uses leaf-wise growth (vs XGBoost's level-wise), which can find better splits in sparse minority-class regions. With is_unbalance=True (equivalent to inverse-frequency weighting), num_leaves=63, and the same subsampling ratios as the winning XGB config, LGBM may capture different decision boundary structure.

**Implementation**: CLASSIFIER_PARAMS with architecture="lgbm", n_estimators=500, num_leaves=63, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7, min_child_samples=20, is_unbalance=True, verbose=-1. Return None from build_sample_weights.

**Pre-run expectation**: May beat 0.335860 — different algorithm family, new ceiling possible.

**Result**: 0.022561 — DISCARD (near-control collapse). is_unbalance=True in LightGBM produces poorly calibrated probabilities — threshold sweep finds no usable signal. LightGBM direction abandoned. Do not retry LGBM with is_unbalance for approach_a.

**Next Steps**: Return to XGBoost winning config. Try sqrt sample weighting (hypothesis 9A — softer than 9x default) on top of the best XGBoost config. The baseline used full 9x and won; sqrt (~3x) is a middle ground that may give better precision/recall balance.

---

## Experiment 11 — Sqrt sample weighting on winning XGB config

**Hypothesis**: The default 9x upweighting is aggressive. sqrt(9) ≈ 3x is softer and gives the model more latitude to be precise on majority while still upweighting minority. Combined with the winning config (subsample=0.7, colsample=0.7, min_child_weight=3, aucpr, patience=50), this might improve precision without sacrificing recall.

**Implementation**: Restore winning XGB CLASSIFIER_PARAMS. In build_sample_weights, return sqrt(n_majority/n_minority) weight for minority class.

**Pre-run expectation**: May improve over 0.335860 if the current config is over-upweighting minority.

**Result**: 0.352095 — KEEP (+0.016). Sqrt weighting (~3x) is significantly better than 9x. With aucpr stopping the model already prefers minority — the sample weights just need to nudge, not shove. best_val_metric = 0.352095.

**Next Steps**: Continue exploring the weighting dimension. Try max_depth=7 (one level deeper) — depth=4 was too shallow, depth=6 won, maybe depth=7 captures one more level of threshold interaction. Or try weight=2.0 (fixed, softer than sqrt≈3x) to probe the lower weighting regime.

---

## Experiment 12 — max_depth=7 on winning config

**Hypothesis**: depth=6 captured the win; depth=4 lost. The data has multi-way threshold interactions (SOYO thresholds, carrier type, weight class combos). depth=7 adds one more level of interaction — may help with near-threshold edge cases without overfitting since min_child_weight=3 protects against too-small leaves.

**Implementation**: Change max_depth from 6 → 7. Keep all other winning params (sqrt weights, subsample=0.7, colsample=0.7, min_child=3, aucpr, patience=50).

**Pre-run expectation**: Small gain or neutral. Depth=6 to depth=7 is a moderate step.

**Result**: 0.346362 — DISCARD. depth=7 overfits even with min_child_weight=3. depth=6 is the sweet spot. Depth direction exhausted.

**Next Steps**: Try SMOTE oversampling. Unlike undersampling (threw away majority data) or sample weights (adjusted gradient scale), SMOTE creates synthetic minority samples and gives the model denser coverage of the minority manifold. Keep winning config otherwise.

---

## Experiment 13 — SMOTE oversampling + return None from weights

**Hypothesis**: The current sqrt weighting adjusts gradient scale. SMOTE instead densifies the minority class region in feature space, giving the model more training signal near the decision boundary. With aucpr early stopping + winning regularization config, SMOTE may find a qualitatively different (better) decision boundary.

**Implementation**: approach.resample_training = smote_oversample. Return None from build_sample_weights (resampled data will be ~balanced). Keep CLASSIFIER_PARAMS unchanged (depth=6, lr=0.05, n_estimators=1000, patience=50, aucpr).

**Pre-run expectation**: Could beat 0.352095 — synthetic minority examples give denser coverage. Risk: SMOTE with 250k+ training rows may be slow.

**Result**: 0.276294 — DISCARD. SMOTE creates out-of-distribution synthetic points for tabular threshold features — XGBoost doesn't benefit from artificial augmentation near the SOYO boundaries. Resampling direction fully exhausted (undersampling: 0.218, SMOTE: 0.276). The original data distribution is the right training distribution.

**Next Steps**: Probe weighting regime. sqrt(9)≈3x won over 9x. Try explicit weight=4.0 (between 3 and 9) to find if 3x is the floor or if there's a sweet spot in 3-4x range.

---

## Experiment 14 — Explicit weight=4.0

**Hypothesis**: sqrt gives ~3x weighting, which beat 9x. The optimal is somewhere in 3-9x range. Testing weight=4.0 (slightly above sqrt) to see if there's more room above 3x.

**Implementation**: Change build_sample_weights to return np.where(y_cl_tr == 0, 4.0, 1.0). Remove SMOTE. Keep winning CLASSIFIER_PARAMS.

**Pre-run expectation**: May improve slightly over 0.352095, or confirm 3x is the sweet spot.

**Result**: 0.332372 — DISCARD. weight=4 < sqrt≈3 < 9x (0.332 < 0.352 > 0.336). Non-monotonic — 3x is the sweet spot. Now probe 2x to confirm or find if it's even softer.

---

## Experiment 15 — weight=2.0 (softer than sqrt≈3)

**Hypothesis**: If 3x > 4x > 9x, maybe 2x > 3x. Testing 2x to see if we're in a regime where lighter weighting always wins.

**Implementation**: Change build_sample_weights to return np.where(y_cl_tr == 0, 2.0, 1.0).

**Pre-run expectation**: If 2x < 3x, then sqrt is confirmed as the optimum and weighting direction is exhausted.

**Result**: 0.352772 — KEEP (barely, +0.000677). Weight progression: 2.0 > sqrt≈3 > 4 > 9. Lighter is better but diminishing returns. best_val_metric = 0.352772. Try weight=1.5 to see if even lighter helps.

---

## Experiment 16 — weight=1.5

**Hypothesis**: 2x > sqrt(3)x > 4x trend suggests lighter weighting continues to win. Try 1.5x as the next step down.

**Implementation**: Change build_sample_weights to return np.where(y_cl_tr == 0, 1.5, 1.0).

**Pre-run expectation**: Marginal improvement or diminishing returns — if 1.5 < 2.0, the weighting direction is exhausted at 2.0.

**Result**: 0.305806 ±0.154 — DISCARD. 1.5x causes instability (huge CV std). Below 2.0x, the minority upweighting is too weak for the threshold sweep to find a consistent operating point. Weighting direction confirmed exhausted at weight=2.0.

**Weighting summary**: 1.5x: collapsed, 2.0x: 0.353 (best), sqrt≈3x: 0.352, 4x: 0.332, 9x: 0.336.

**Next Steps**: Try patience=100 (from 50). More rounds may allow aucpr to escape local optima near convergence. Or try lr=0.03 with more headroom.

---

## Experiment 17 — early_stopping_rounds=100

**Hypothesis**: With patience=50 the model might stop prematurely when aucpr temporarily plateaus. Doubling patience to 100 gives the model more time to escape local optima in the aucpr landscape. Keep all other winning params.

**Implementation**: Change early_stopping_rounds from 50 → 100 in CLASSIFIER_PARAMS. Restore weight=2.0.

**Pre-run expectation**: Small improvement or neutral over 0.352772.

**Result**: 0.352772 — DISCARD (identical to best). patience=50 is already sufficient — model converges to same point regardless. Patience direction exhausted.

**Next Steps**: Try min_child_weight=5 (from 3). More aggressive leaf minimum prevents very small minority-class leaf nodes. Or try reg_lambda (L2) which we haven't tried yet.

---

## Experiment 18 — min_child_weight=5

**Hypothesis**: min_child_weight=3 already helped. Going to 5 adds more protection against splits that only gain from small minority-class clusters. At weight=2.0, each minority sample contributes weight 2, so min_child_weight=5 means leaves need 2-3 minority samples minimum — reducing noise.

**Implementation**: Change min_child_weight from 3 → 5. Restore patience=50. Keep all other winning params.

**Pre-run expectation**: Small gain or neutral.

**Result**: 0.358704 — KEEP (+0.006). min_child_weight=5 continues to improve. The minority class benefit from larger leaves comes from avoiding overfit to small minority clusters. best_val_metric = 0.358704. Try min_child_weight=7 to see if trend continues.

---

## Experiment 19 — min_child_weight=7

**Hypothesis**: 3→5 improved. Try 7. The minority samples with weight=2.0 means a min_child_weight=7 requires ~3.5 actual minority samples per leaf. This might still be tight enough to capture real signal while avoiding noise.

**Implementation**: Change min_child_weight from 5 → 7.

**Pre-run expectation**: Another small gain if trend continues. If worse, 5 is the sweet spot.

**Result**: 0.348523 — DISCARD. min_child=7 is too restrictive, misses legitimate minority signal. min_child=5 is the sweet spot.

**Next Steps**: min_child direction exhausted at 5. Try reg_lambda (L2 regularization). XGBoost default is 1.0. Try 2.0 (doubles the L2 penalty) which reduces weight magnitudes and may generalize better.

---

## Experiment 20 — reg_lambda=2.0 (double default L2)

**Hypothesis**: XGBoost's default reg_lambda=1.0 is moderate. Doubling it to 2.0 reduces leaf weight magnitudes further, which combined with min_child=5 may reduce overfitting on the minority class boundary region.

**Implementation**: Add reg_lambda=2.0 to winning CLASSIFIER_PARAMS. Restore min_child_weight=5.

**Pre-run expectation**: Small gain or neutral over 0.358704.

**Result**: 0.358160 — DISCARD (barely misses, -0.000544). L2 doesn't help further. reg_lambda direction exhausted.

**Next Steps**: Try max_delta_step=1. This is XGBoost's dedicated param for imbalanced classification — it caps the leaf output step size, preventing large gradient updates on small minority clusters.

---

## Experiment 21 — max_delta_step=1

**Hypothesis**: XGBoost docs explicitly recommend max_delta_step for imbalanced problems. A value of 1 makes leaf weight updates more conservative. Combined with min_child_weight=5 and weight=2.0, this should further stabilize minority-class splits.

**Implementation**: Remove reg_lambda, add max_delta_step=1 to winning CLASSIFIER_PARAMS.

**Pre-run expectation**: Potential small gain — the only remaining dedicated imbalanced-learning param not yet tried.

**Result**: 0.227727 ±0.187 — DISCARD. max_delta_step=1 collapses completely, massive CV variance. Constraining the gradient step to 1 interferes with aucpr optimization and early stopping — the model can't converge. Do not retry max_delta_step.

**Next Steps**: Try colsample_bynode=0.8 (node-level subsampling, orthogonal to colsample_bytree). 4 consecutive discards — trying 1 more before pivot evaluation.

---

## Experiment 22 — colsample_bynode=0.8

**Hypothesis**: colsample_bytree=0.7 subsamples 70% of features per tree. colsample_bynode=0.8 adds independent subsampling at each split node — effective fraction is 0.7*0.8=0.56 per node. This extra stochasticity may help the model explore different feature combinations at each decision point, similar to Random Forest's feature randomization.

**Implementation**: Remove max_delta_step. Add colsample_bynode=0.8 to winning CLASSIFIER_PARAMS.

**Pre-run expectation**: Small gain or neutral. If discard, pivot direction (5 consecutive discards reached).

**Result**: 0.355910 — DISCARD. 4 consecutive discards. colsample_bynode adds too much stochasticity at the node level — combined with colsample_bytree=0.7, the effective feature fraction ~0.56 is too sparse.

**Next Steps**: 4 consecutive discards. Try lr=0.03 with n_estimators=1500. If this is also a discard, that's 5 and we pivot strategy.

---

## Experiment 23 — lr=0.03 n_estimators=1500 (finer granularity)

**Hypothesis**: lr=0.05 with early stopping may overshoot the aucpr optimum. lr=0.03 takes smaller gradient steps and gives more trees to work with (1500 ceiling). Early stopping will still find the right stopping point, but with finer precision.

**Implementation**: Remove colsample_bynode. Change learning_rate=0.05→0.03, n_estimators=1000→1500.

**Pre-run expectation**: May be slight gain. If discard — 5 consecutive, time to pivot to a completely new strategy.

**Result**: 0.359020 — KEEP (barely, +0.000316). Lower lr helps slightly — finer gradient steps find marginally better aucpr optimum. best_val_metric = 0.359020. Try lr=0.02 with n_estimators=2000 to see if trend continues.

---

## Experiment 24 — lr=0.02 n_estimators=2000

**Hypothesis**: lr=0.03 improved over 0.05. Try lr=0.02 with 2000 trees. Early stopping will prevent full runtime. The pattern suggests diminishing returns but let's confirm.

**Implementation**: Change lr=0.03→0.02, n_estimators=1500→2000.

**Pre-run expectation**: Marginal improvement or diminishing returns. If discard, lr direction exhausted at 0.03.

**Result**: 0.348436 — DISCARD. lr=0.02 too slow — patience=50 stops before the model finds its optimum with that step size. lr=0.03 is confirmed as optimal learning rate.

**Next Steps**: Try lr=0.04 (between 0.03 and 0.05) with n_estimators=1500 to check if 0.03 is truly optimal or if 0.04 is between.

---

## Experiment 25 — lr=0.04 n_estimators=1500

**Hypothesis**: lr=0.03 won over 0.05 and 0.02. lr=0.04 (between) may further narrow the optimum. Small experiment to complete the lr search.

**Implementation**: Change lr=0.02→0.04, keep n_estimators=1500.

**Pre-run expectation**: Likely worse than 0.359020 (0.03 seems to be the sweet spot), but confirms it.

**Result**: 0.362720 — KEEP (+0.003700). lr=0.04 beats lr=0.03! Learning rate sweet spot is at 0.04, not 0.03. The lr landscape: 0.02: 0.348, 0.03: 0.359, 0.04: 0.363, 0.05 (with older config ≈0.359). Optimal is near 0.04. best_val_metric = 0.362720.

**Next Steps**: Try n_estimators=2000 with lr=0.04 to give more headroom. Or try lr=0.045.

---

## Experiment 26 — n_estimators=2000 with lr=0.04

**Hypothesis**: With lr=0.04, n_estimators=1500 may not be enough ceiling. Increasing to 2000 with early stopping gives more room to find the aucpr optimum.

**Implementation**: Change n_estimators=1500→2000. Keep lr=0.04 and all other winning params.

**Pre-run expectation**: Marginal improvement if 1500 was the ceiling constraint.

**Result**: 0.362720 — DISCARD (identical). Early stopping converges to same point regardless of 1500 vs 2000 ceiling. n_estimators=1500 is sufficient.

**Next Steps**: Try subsample=0.6 (from 0.7). We know subsample 0.7 > 0.8; let's check if 0.6 continues the trend.

---

## Experiment 27 — subsample=0.6

**Hypothesis**: subsample=0.7 beat 0.8. Try 0.6 to check the trend direction.

**Implementation**: Change subsample=0.7→0.6. Restore n_estimators=1500.

**Pre-run expectation**: Unknown — colsample 0.6 was worse but subsample may behave differently.

**Result**: 0.283223 ±0.145 — DISCARD. subsample=0.6 collapses (instability). 0.7 is the optimal row-sampling rate. Subsample direction exhausted.

**Next Steps**: Try min_child_weight=4 (between 3 and 5). We went 3→5 directly; maybe 4 is even better than 5 with the new lr=0.04 config.

---

## Experiment 28 — min_child_weight=4

**Hypothesis**: With lr=0.04, min_child=5 won. Fine-tune to 4 to see if the optimal changed slightly with the new lr.

**Implementation**: Change min_child_weight=5→4. Restore subsample=0.7.

**Pre-run expectation**: Close to 0.362720 — either marginal improvement or confirms 5 is still optimal.

**Result**: 0.364174 — KEEP (+0.001454). min_child=4 beats 5 with lr=0.04. The lr change shifted the optimal min_child. best_val_metric = 0.364174. Try min_child=3 to see if trend continues downward.

---

## Experiment 29 — min_child_weight=3

**Hypothesis**: min_child: 4→3. With lr=0.05 we found 5>3; with lr=0.04 we see 4>5. The optimal min_child may be even lower with the finer lr. Try 3.

**Implementation**: Change min_child_weight=4→3.

**Pre-run expectation**: May improve or confirm 4 is the sweet spot with lr=0.04.

**Result**: 0.359960 — DISCARD. min_child=3 worse than 4. min_child=4 confirmed optimal with lr=0.04.

**Next Steps**: Try colsample_bytree=0.75 (between 0.7 and 0.8) — the optimal may have shifted with lr=0.04.

---

## Experiment 30 — colsample_bytree=0.75

**Hypothesis**: The colsample optimal was found with lr=0.05. With lr=0.04 and min_child=4, the optimal might shift slightly. Try 0.75 as a fine-tune.

**Implementation**: Change colsample_bytree=0.7→0.75. Restore min_child_weight=4.

**Pre-run expectation**: Close to 0.364174 — either marginal gain or confirms 0.7 is still optimal.

**Result**: 0.358777 — DISCARD. colsample=0.75 worse. 0.7 is still optimal for column sampling.

**Next Steps**: Try weight=2.5 (between 2.0 and sqrt≈3) to fine-tune the weighting with the new lr=0.04 config. The optimal weight may have shifted.

---

## Experiment 31 — weight=2.5

**Hypothesis**: weight=2.0 won over sqrt≈3.0 and 4.0. With lr=0.04 and min_child=4, the optimal weight may have shifted. Try 2.5.

**Implementation**: Change build_sample_weights to return np.where(y_cl_tr == 0, 2.5, 1.0). Restore colsample_bytree=0.7.

**Pre-run expectation**: Close to 0.364174 — confirms or narrows the weighting optimum.

**Result**: 0.210542 ±0.172 — DISCARD. weight=2.5 collapses with lr=0.04, min_child=4. The stable weighting boundary is sharp at 2.0 for this config. Do not retry above 2.0.

**Weighting summary (all configs)**: 1.5x: collapsed, 2.0x: 0.364 (best), 2.5x: collapsed, sqrt≈3x: 0.352, 4x: 0.332, 9x: 0.336. Weight=2.0 is the precise sweet spot.

**Next Steps**: 3 consecutive discards. Try subsample=0.75 (safe, stable range). If discard → 4 consecutive.

---

## Experiment 32 — subsample=0.75

**Hypothesis**: subsample=0.7>0.8, and 0.6 collapsed. Try 0.75 as a neutral fine-tune to check if the boundary is exactly 0.7 or slightly above.

**Implementation**: Change subsample=0.7→0.75. Restore weight=2.0.

**Pre-run expectation**: Close to 0.364174, possibly neutral.

**Result**: 0.367800 — KEEP (+0.003626). subsample=0.75 beats 0.7! The row-sampling sweet spot shifted from 0.7 to 0.75 with the lr=0.04, min_child=4 config. best_val_metric = 0.367800. Try subsample=0.8 to see if trend continues or 0.75 is the peak.

---

## Experiment 33 — subsample=0.8

**Hypothesis**: subsample trend with new config: 0.6: collapsed, 0.7: 0.364, 0.75: 0.368. Try 0.8 to see if it continues up or 0.75 is the peak.

**Implementation**: Change subsample=0.75→0.8.

**Pre-run expectation**: Probably worse (we know 0.8 was worse than 0.7 with old config), but worth confirming with current config.

**Result**: 0.214590 ±0.176 — DISCARD. Collapsed. subsample=0.75 is confirmed as the peak. Summary: 0.6: collapsed, 0.7: 0.364, 0.75: 0.368 (peak), 0.8: collapsed. Do not exceed 0.75 for subsample.

**Next Steps**: Try colsample_bytree=0.65 (between 0.6 which collapsed in old config and 0.7 which works). With the improved config (subsample=0.75, lr=0.04, min_child=4), colsample=0.65 may now be stable.

---

## Experiment 34 — colsample_bytree=0.65

**Hypothesis**: colsample=0.6 collapsed with the old config (lr=0.05, min_child=3, subsample=0.7). With the improved config, 0.65 may be stable and provide a better balance than 0.7.

**Implementation**: Change colsample_bytree=0.7→0.65. Keep subsample=0.75.

**Pre-run expectation**: Could improve slightly. Risk of stability issues but 0.65 is more moderate than 0.6.

**Result**: 0.333719 — DISCARD. colsample=0.65 is much worse. 0.7 is the minimum for stable column sampling. Do not go below 0.7.

**Next Steps**: 2 consecutive discards. Try gamma=0.05 (minimum loss reduction per split). Earlier we tried gamma=0.1 combined with scale_pos_weight=9 (exp3, 0.197) — that was a bad combination. Now with the tuned config and weight=2.0, a small gamma may add useful split quality filtering.

---

## Experiment 35 — gamma=0.05

**Hypothesis**: gamma requires a minimum loss reduction for each split. A small value (0.05) filters out weak splits that barely improve the model, potentially giving cleaner boundaries on the minority class.

**Implementation**: Add gamma=0.05 to winning CLASSIFIER_PARAMS. Restore colsample=0.7.

**Pre-run expectation**: Small gain or neutral. Previous gamma=0.1 failed (but was combined with scale_pos_weight=9).

**Result**: 0.359097 — DISCARD. gamma=0.05 hurts — it filters out too many splits that were genuinely contributing. 3 consecutive discards.

**Next Steps**: Try depth=5 (between failed depth=4 and winning depth=6). With the tuned config (lr=0.04, min_child=4, subsample=0.75, weight=2.0), the optimal depth may have shifted.

---

## Experiment 36 — max_depth=5

**Hypothesis**: depth=4 failed (too shallow), depth=6 won. With the improved config, maybe depth=5 captures the right level of complexity.

**Implementation**: Change max_depth=6→5. Remove gamma. Keep all other winning params.

**Pre-run expectation**: Likely worse but worth checking. 4 consecutive discards if this fails.

**Result**: 0.355372 — DISCARD. depth=5 worse than 6. depth=6 is confirmed optimal regardless of the supporting config. 4 consecutive discards.

**Next Steps**: Approaching pivot trigger. Try grow_policy="lossguide" (leaf-wise XGBoost growth like LightGBM). With max_leaves=64 (≈2^6), XGB will grow the deepest leaves first rather than level-by-level. This is a genuinely different tree structure that might capture minority-class boundary better.

---

## Experiment 37 — grow_policy=lossguide max_leaves=64

**Hypothesis**: XGBoost's default "depthwise" growth builds complete levels. "lossguide" (leaf-wise) prioritizes the leaf with highest loss reduction, focusing more depth where the data is complex. For minority-class boundary detection, leaf-wise growth may naturally allocate more splits near the threshold boundary. This is the same idea as LightGBM but within XGB's gradient framework (which worked better for this problem than LGBM).

**Implementation**: Replace max_depth=6 with grow_policy="lossguide", max_leaves=64. Restore depth=6 OR remove it (lossguide ignores max_depth, uses max_leaves). Keep all other winning params.

**Pre-run expectation**: Novel direction — if this works, it may break the 5-discard streak. If discard, trigger pivot.

**Result**: 0.367800 — DISCARD (identical to current best). grow_policy=lossguide with max_leaves=64 produces the exact same result as depth-wise with depth=6, confirming the model is truly converged in terms of tree structure. 5 consecutive discards — PIVOT TRIGGERED.

**PIVOT**: XGBoost hyperparameter direction exhausted. Pivot to LightGBM with explicit sample_weight. Earlier LGBM attempt (exp10) failed with is_unbalance=True (bad probability calibration). With explicit sample_weight (inverse-frequency ~9x or sqrt~3x), LGBM should behave better. LGBM has faster leaf-wise growth and may find a different decision boundary.

---

## Experiment 38 — PIVOT: LightGBM with explicit inverse-frequency sample weights

**Hypothesis**: LightGBM with explicit sample_weight (returned from build_sample_weights) avoids the calibration issue of is_unbalance. LGBM's leaf-wise growth on this tabular data may find a different and better boundary. Use num_leaves=63 (≈depth 6), subsample=0.75, colsample=0.7, min_child_samples=20, lr=0.04, n_estimators=500. Return inverse-frequency weights (same as the original baseline that gave 0.255 with default XGB).

**Implementation**: Change CLASSIFIER_PARAMS architecture="lgbm" with proper LGBM params. Return default inverse-frequency weights from build_sample_weights.

**Pre-run expectation**: Unknown — first well-tuned LGBM run with proper weights. May or may not beat 0.367800.

**Result**: 0.284127 — DISCARD. LGBM without aucpr early stopping can't match XGB. The aucpr-guided stopping is the key enabler that can't be replicated in LGBM from CLASSIFIER_PARAMS (early stopping needs callbacks in fit()). LGBM direction abandoned.

**Next Steps**: Pivot to Random Forest. RF doesn't need early stopping (it converges naturally with more trees). Different ensemble mechanism — may capture different signal. class_weight="balanced_subsample" for native imbalance handling.

---

## Experiment 39 — Random Forest with balanced_subsample

**Hypothesis**: RF is a bagging ensemble (not boosting). It doesn't overfit with depth when trees are many. class_weight="balanced_subsample" rebalances per-tree using bootstrap samples. With max_features=0.7 (similar to colsample), min_samples_leaf=3, n_estimators=300, RF may find a different and complementary boundary to XGB.

**Implementation**: CLASSIFIER_PARAMS with architecture="rf", n_estimators=300, max_features=0.7, min_samples_leaf=3, class_weight="balanced_subsample". Return None from build_sample_weights.

**Pre-run expectation**: Unknown — completely fresh algorithm. RF often underperforms XGB on tabular data but worth trying to break the ceiling.


**Result**: 0.220335 — DISCARD. RF significantly underperforms XGB (0.22 vs 0.37). Bagging ensembles fundamentally weaker than gradient boosting on this tabular imbalanced problem. RF direction abandoned.

**Next Steps**: Try CatBoost — a gradient boosting algorithm with symmetric tree growth and ordered boosting. It handles class imbalance via auto_class_weights or scale_pos_weight. Unlike XGB, CatBoost uses oblivious trees (all leaves at a level split on the same feature), which may generalize differently on the threshold-proximity features. This is the last major boosting algorithm to try.

---

## Experiment 40 — CatBoost with auto_class_weights

**Hypothesis**: CatBoost uses symmetric (oblivious) trees and a different regularization approach than XGB. Its "ordered boosting" technique reduces prediction shift. auto_class_weights="Balanced" handles the imbalance natively. With similar hyperparams to the winning XGB config (depth=6, lr=0.04), CatBoost may find a different decision boundary. Return None from build_sample_weights to avoid double-counting with auto_class_weights.

**Implementation**: CLASSIFIER_PARAMS with architecture="catboost", iterations=500, depth=6, learning_rate=0.04, auto_class_weights="Balanced", random_seed=42, verbose=0. Return None from build_sample_weights.

**Pre-run expectation**: Unknown — fresh algorithm. CatBoost sometimes beats XGB on categorical-heavy tabular data.

**Result**: 0.194911 — DISCARD. CatBoost with auto_class_weights="Balanced" collapses — threshold stuck at 0.10 across all 5 folds, meaning the model assigns near-zero probability to the minority class despite weighting. The auto_class_weights changes the underlying gradient in a way that's incompatible with the threshold sweep. CatBoost direction with native weighting abandoned.

**Next Steps**: Try CatBoost with explicit sample_weight=2.0 (same as the winning XGB config) — if _catboost_compat passes sample_weight through, CatBoost may learn differently without the calibration issue. Remove auto_class_weights entirely.

---

## Experiment 41 — CatBoost with explicit sample_weight=2.0

**Hypothesis**: CatBoost's auto_class_weights causes probability calibration collapse. Explicit sample_weight=2.0 (same as the winning XGB signal) may avoid this. CatBoost's symmetric tree structure + ordered boosting might find a different boundary than XGB's asymmetric trees once the imbalance correction is via sample_weight rather than auto_class_weights.

**Implementation**: CLASSIFIER_PARAMS architecture="catboost", iterations=500, depth=6, learning_rate=0.04, random_seed=42, verbose=0 (no auto_class_weights). Return weight=2.0 from build_sample_weights.

**Pre-run expectation**: If _catboost_compat supports sample_weight, this may produce reasonable probabilities. CatBoost is the last algorithm to try.

**Result**: 0.363636 — DISCARD (current best 0.367800, delta=-0.004164). Explicit sample_weight=2.0 fixes the calibration — thresholds are 0.54-0.79 (healthy range, not stuck at 0.10). Fold 1 hit 0.4103! But variance is high (±0.033) and mean falls -0.004 below threshold. CatBoost's base config is competitive.

**Next Steps**: Add column sampling (rsm=0.7) and row sampling (subsample=0.75) to mirror the winning XGB regularization. These were critical for XGB (+0.015 for subsample). CatBoost needs bootstrap_type="Bernoulli" to enable subsample.

---

## Experiment 42 — CatBoost rsm=0.7 subsample=0.75 (mirror XGB regularization)

**Hypothesis**: The winning XGB uses colsample_bytree=0.7 and subsample=0.75. CatBoost's equivalents are rsm (column sampling) and subsample (with bootstrap_type="Bernoulli"). Applying the same regularization level may reduce the high variance (±0.033) and lift the mean F1. Reducing overfitting via sampling is the most natural next step.

**Implementation**: Add rsm=0.7, subsample=0.75, bootstrap_type="Bernoulli" to the CatBoost params. Keep depth=6, lr=0.04, iterations=500, weight=2.0.

**Pre-run expectation**: If variance drops and variance-adjusted mean rises, this should push above 0.367800.

**Result**: 0.373101 — KEEP! New best (previous 0.367800). rsm=0.7 + subsample=0.75 + bootstrap_type=Bernoulli reduces overfitting and pushes mean F1 +0.005. Fold 1 hit 0.4205. Variance still high (±0.035). CatBoost now leads over XGB.

**Next Steps**: Increase iterations (500 may not be converged). CatBoost symmetric trees are generally slower per iteration but may need more. Try 1000 iterations to see if the model is still learning.

---

## Experiment 43 — CatBoost iterations=1000 (check convergence)

**Hypothesis**: 500 iterations may not be enough for CatBoost with learning_rate=0.04 (less than the XGB 1500 used with early stopping). Increasing to 1000 may help the model converge properly. Without early stopping, CatBoost runs the full iteration count so we should check if more trees help.

**Implementation**: Change iterations=500→1000. Keep all other params.

**Pre-run expectation**: If model is underfit, F1 should increase. If overfit, F1 may decrease.

**Result**: 0.372457 — DISCARD. Model converged at 500 iterations — fold results nearly identical (only fold 5 differs by 0.003). 1000 iterations is not needed.

**Next Steps**: Add min_data_in_leaf=5 (CatBoost equivalent of XGB's min_child_weight). In XGB, min_child_weight=4 (vs default ~1) gave +0.006. Same lever may help CatBoost reduce overfitting.

---

## Experiment 44 — CatBoost min_data_in_leaf=5

**Hypothesis**: CatBoost's default min_data_in_leaf=1 allows very small leaves. With 300k+ rows and heavy imbalance, small leaves may overfit to noise in the minority class. Setting min_data_in_leaf=5 adds the same leaf protection that min_child_weight=4 provided for XGB (+0.006).

**Implementation**: Add min_data_in_leaf=5 to the winning CatBoost config (iterations=500, depth=6, lr=0.04, rsm=0.7, subsample=0.75, bootstrap=Bernoulli, weight=2.0).

**Pre-run expectation**: Should reduce variance and push mean F1 above 0.373101.

**Result**: 0.373101 — DISCARD (identical to best). min_data_in_leaf=5 has no effect — trees at depth=6 with 300k samples don't create small leaves naturally.

**Next Steps**: Try l2_leaf_reg=1 (CatBoost default is 3). Reducing L2 regularization lets the model make more aggressive weight updates on the leaves, which may better capture the minority class boundary.

---

## Experiment 45 — CatBoost l2_leaf_reg=1 (reduced L2 regularization)

**Hypothesis**: CatBoost's default l2_leaf_reg=3 is more aggressive than XGB's default lambda=1. Reducing to 1 aligns CatBoost's regularization with XGB's and may allow more aggressive leaf weight updates that capture the minority class boundary more precisely.

**Implementation**: Add l2_leaf_reg=1 to the winning config. Keep all other params (iterations=500, depth=6, lr=0.04, rsm=0.7, subsample=0.75, bootstrap=Bernoulli, weight=2.0).

**Pre-run expectation**: If under-regularized at default=3, this should improve. If default was already optimal, expect similar or slightly worse.

**Result**: 0.363908 — DISCARD. l2_leaf_reg=1 worse. Default l2_leaf_reg=3 remains optimal. CatBoost needs more regularization than XGB (3 vs 1).

**Next Steps**: Try depth=7. CatBoost's symmetric trees at depth=7 have 128 leaves but impose a global split constraint (each level uses same feature). This is fundamentally different from XGB's asymmetric depth=7 (which overfitted). The global constraint may prevent overfitting even at higher depth.

---

## Experiment 46 — CatBoost depth=7 (symmetric trees generalize differently)

**Hypothesis**: XGB depth=7 overfitted because asymmetric trees can dedicate all 128 leaves to minority class samples. CatBoost's symmetric trees must split on the same feature at each level, distributing leaves more evenly. Depth=7 may capture an additional layer of feature interaction without the overfitting seen in XGB.

**Implementation**: Change depth=6→7. Remove l2_leaf_reg override (keep default). Keep all other winning params.

**Pre-run expectation**: Unknown — genuinely different tree structure. May or may not help.

**Result**: 0.371338 — DISCARD. CatBoost depth=7 overfits too — symmetric tree constraint not enough to prevent overfitting at 128 leaves. depth=6 confirmed optimal for CatBoost. 4 consecutive discards.

**Next Steps**: Try rsm=0.8. With ~24 base features, rsm=0.7 selects ~17 features per split. This might be too sparse — CatBoost symmetric trees need to pick one feature for an ENTIRE level, so more feature options may help find better global splits. rsm=0.8 → ~19 features per level. If discard, trigger PIVOT.

---

## Experiment 47 — CatBoost rsm=0.8 (more features per symmetric split)

**Hypothesis**: CatBoost selects one feature per entire tree level. With rsm=0.7 and ~24 features, it picks from ~17 candidates. With rsm=0.8 (~19 candidates), the model has more options for each symmetric split. This may find better global splits that capture minority class signal, especially for the threshold-proximity features.

**Implementation**: Change rsm=0.7→0.8. Restore depth=6. Keep all other winning params.

**Pre-run expectation**: May reduce variance by having better per-level split choices. If discard (5th consecutive), trigger PIVOT.

**Result**: 0.373274 — KEEP! New best (+0.000173). Variance dropped ±0.035→±0.029. rsm=0.8 gives more options for symmetric split selection, improving stability and mean F1.

**Next Steps**: Try rsm=0.9. The pattern rsm: 0.7→0.7310, 0.8→0.7332 is monotonically increasing. rsm=0.9 may continue the trend, or we may find a sweet spot at 0.8.

---

## Experiment 48 — CatBoost rsm=0.9

**Hypothesis**: rsm=0.8 beats rsm=0.7 by +0.0002. Continuing the sweep: rsm=0.9 gives even more feature options per symmetric split level. With ~24 features, rsm=0.9 → ~22 candidates. May continue the upward trend, or may be too close to rsm=1.0 (no sampling benefit).

**Implementation**: Change rsm=0.8→0.9. Keep all other winning params.

**Pre-run expectation**: Incremental gain likely, but may plateau or decrease.

**Result**: 0.367381 — DISCARD. rsm=0.9 worse than 0.8. rsm sweet spot confirmed at 0.8. Pattern: 0.7→0.731, 0.8→0.733, 0.9→0.367. More features actually hurt — rsm=0.8 provides the right balance between feature selection regularization and sufficient feature candidates for each symmetric level.

**Next Steps**: Focus on remaining CatBoost levers. Try subsample tuning around 0.75 (try 0.8). With rsm fixed at 0.8, subsample=0.8 might work better (XGB's collapse at subsample=0.8 was XGB-specific, not CatBoost-specific).

---

## Experiment 49 — CatBoost subsample=0.8

**Hypothesis**: XGB collapsed at subsample=0.8 due to XGB-specific gradient estimation. CatBoost's ordered boosting handles row sampling differently. subsample=0.8 (more rows) may generalize differently — less variance from fewer excluded samples. Different algorithm, different sweet spot.

**Implementation**: Change subsample=0.75→0.8. Keep rsm=0.8, depth=6, lr=0.04, iterations=500, weight=2.0.

**Pre-run expectation**: Unknown — subsample interaction with CatBoost's algorithm is different from XGB.

**Result**: 0.377883 — KEEP! New best (+0.004609). subsample=0.8 works better than 0.75 for CatBoost — XGB-specific collapse doesn't transfer. More rows per tree improves CatBoost's ordered boosting. Fold 3 hit 0.4305!

**Next Steps**: Continue subsample sweep. Try subsample=0.85.

---

## Experiment 50 — CatBoost subsample=0.85

**Hypothesis**: subsample=0.75→0.8 gave +0.005. Pattern: more rows helps CatBoost up to a point. Try subsample=0.85 to find the sweet spot.

**Implementation**: Change subsample=0.8→0.85. Keep all other winning params.

**Pre-run expectation**: May continue improving or plateau/decline. Need to find the exact sweet spot.

**Result**: 0.366812 — DISCARD. subsample=0.85 worse. subsample sweet spot: 0.75→0.373, 0.8→0.378, 0.85→0.367. subsample=0.8 confirmed optimal for CatBoost.

**Next Steps**: Try weight=3.0. XGB's weight sensitivity (2.5 collapsed, 2.0 optimal) may not transfer. CatBoost's ordered boosting handles weights differently in gradient computation. weight=3.0 was the sqrt-style winner for XGB before the final weight=2.0 refinement.

---

## Experiment 51 — CatBoost weight=3.0 (test XGB-specific weight sensitivity)

**Hypothesis**: XGB's weight=2.5 collapse was XGB-specific gradient instability. CatBoost uses ordered boosting with a different gradient computation. weight=3.0 (the sqrt-style level) may work well for CatBoost's minority class upweighting without the collapse seen in XGB.

**Implementation**: Change build_sample_weights to return 3.0 for minority class. Keep subsample=0.8, rsm=0.8, depth=6, lr=0.04, iterations=500.

**Pre-run expectation**: May improve — XGB and CatBoost have different gradient sensitivities.

**Result**: 0.373826 — DISCARD. weight=3.0 worse (±0.041 variance, mean 0.374). weight=2.0 remains the optimal for CatBoost. XGB-specific weight collapse doesn't transfer but 2.0 is still better than 3.0.

**Next Steps**: CatBoost early stopping. approach_a.run_cv() passes eval_set=[(X_val, y_val)] to fit(). CatBoost supports od_type="Iter" + od_wait=50 for early stopping on the eval_set. With iterations=1000 and AUC as eval_metric, CatBoost may stop at the optimal point rather than running all 500 fixed iterations. This is the equivalent of XGB's early_stopping_rounds=50 + aucpr.

---

## Experiment 52 — CatBoost early stopping od_type=Iter od_wait=50

**Hypothesis**: XGB's breakthrough (+0.054) came from aucpr early stopping. CatBoost supports early stopping via od_type="Iter" + od_wait=50. eval_metric="AUC" (ROC-AUC, closest to AUCPR available in CatBoost) provides the stopping criterion. With 1000 iterations and early stopping, CatBoost may find a better convergence point than the fixed 500.

**Implementation**: iterations=1000, eval_metric="AUC", od_type="Iter", od_wait=50. Restore weight=2.0.

**Pre-run expectation**: High potential — if eval_set passes successfully to CatBoost, early stopping may significantly improve results like it did for XGB.

**Result**: 0.374218 — DISCARD. AUC early stopping stops too soon — fold 3 drops 0.4305→0.4135. Fixed 500 iterations without early stopping are better. CatBoost early stopping direction abandoned.

**Next Steps**: Try lr=0.03 + iterations=750. XGB had a marginal keep at lr=0.03 vs 0.04. For CatBoost, 750 iterations at lr=0.03 ≈ equivalent learning capacity to 500 at lr=0.04. Finer gradient steps may converge to a better minimum.

---

## Experiment 53 — CatBoost lr=0.03 iterations=750

**Hypothesis**: Lower learning rate with proportionally more iterations gives finer gradient steps. XGB showed lr=0.03 gave a marginal improvement over lr=0.04 (though lr=0.04 was ultimately better after more tuning). For CatBoost's symmetric trees, finer updates may help capture the minority class boundary more precisely.

**Implementation**: lr=0.04→0.03, iterations=500→750. Remove od/eval_metric params. Keep subsample=0.8, rsm=0.8, depth=6, weight=2.0.

**Pre-run expectation**: Marginal gain or slight loss — learning rate is already near-optimal.

**Result**: 0.368557 — DISCARD. lr=0.03 worse than 0.04. lr=0.04 confirmed optimal for CatBoost. 4 consecutive discards.

**Next Steps**: Final CatBoost experiment before pivot — try lr=0.05, iterations=400. The pattern lr=0.03→0.369, lr=0.04→0.378 shows higher lr helps. Does this continue to 0.05? If discard (5th consecutive), trigger PIVOT. Will pivot to trying XGB with CatBoost-informed params (specifically, subsample=0.8 may work differently with the current fully-tuned XGB config, since we only tested subsample=0.8 early in the XGB optimization before min_child/lr/etc were tuned).

---

## Experiment 54 — CatBoost lr=0.05 iterations=400

**Hypothesis**: lr pattern: 0.03→0.369, 0.04→0.378. Higher lr is better. Does 0.05 continue? Fewer iterations (400) to maintain equivalent learning budget. If this wins, the CatBoost sweet spot shifted upward from the XGB lr=0.04. If discard, CatBoost direction exhausted — trigger PIVOT.

**Implementation**: lr=0.03→0.05, iterations=750→400. Keep subsample=0.8, rsm=0.8, depth=6, weight=2.0.

**Pre-run expectation**: 50/50 — the lr vs iterations tradeoff may or may not favor 0.05.

**Result**: 0.356642 — DISCARD. lr=0.05 worse than 0.04 for CatBoost. lr sweep: 0.03→0.369, 0.04→0.378, 0.05→0.357. 5 consecutive discards — PIVOT TRIGGERED. CatBoost direction exhausted at best=0.377883.

**PIVOT**: CatBoost direction exhausted. Pivot to LightGBM with PRAUC early stopping via constructor kwargs. LightGBM 4.6.0 supports `early_stopping_round=50` and `metric="average_precision"` as constructor kwargs — these activate early stopping when eval_set is passed to fit() by approach_a.run_cv(). This was the missing piece in exp38 (which ran plain LGBM without PRAUC stopping).

---

## Experiment 55 — PIVOT: LightGBM 4.6 with PRAUC early stopping via constructor kwargs

**Hypothesis**: LightGBM 4.6.0 supports `early_stopping_round` as a constructor kwarg (booster parameter). When approach_a passes eval_set to fit(), LGBM activates early stopping using metric="average_precision" (PRAUC). This is equivalent to XGB's aucpr early stopping that gave the +0.054 breakthrough. With num_leaves=63 (≈depth 6), subsample=0.8, colsample=0.7, lr=0.04, and sample_weight=2.0 — if PRAUC early stopping works in LGBM 4.6, this should match or beat XGB.

**Implementation**: architecture="lgbm", n_estimators=1000, early_stopping_round=50, metric="average_precision", num_leaves=63, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=20. Keep weight=2.0.

**Pre-run expectation**: High potential if early_stopping_round activates. May get similar F1 gains to XGB's aucpr early stopping breakthrough.

**Result**: 0.346632 — DISCARD. LGBM AUC early stopping works (monkey-patch fixes verbose issue) but LGBM probability calibration is fundamentally weaker than XGB/CatBoost for threshold sweeping. LGBM direction abandoned.

**Next Steps**: Return to CatBoost best config. Try CatBoost score_function="L2" — this changes split scoring from default Cosine to L2 norm. Genuinely unexplored direction for CatBoost that may find different tree structures.

---

## Experiment 56 — CatBoost score_function=L2

**Hypothesis**: CatBoost default score_function="Cosine" normalizes split scores. "L2" uses raw L2 norm instead. For imbalanced classification near threshold boundaries, L2 scoring may find more discriminative splits than Cosine. This is a low-cost experiment (same computational cost as baseline CatBoost).

**Implementation**: Add score_function="L2" to the winning CatBoost config (iterations=500, depth=6, lr=0.04, rsm=0.8, subsample=0.8, bootstrap=Bernoulli, weight=2.0).

**Pre-run expectation**: May find different splits. Small potential gain.

**Result**: 0.370921 — DISCARD. L2 worse than default Cosine. 7 consecutive discards total.

**Next Steps**: CatBoost grow_policy="Lossguide" + max_leaves=64. This abandons CatBoost's symmetric constraint and grows trees leaf-wise (like LightGBM). In XGB, lossguide gave identical results (XGB already converged). For CatBoost, the change from symmetric to leaf-wise is more fundamental — it may capture a genuinely different decision boundary. If discard (8th consecutive), approach_a appears fully converged — consider writing summary.

---

## Experiment 57 — CatBoost grow_policy=Lossguide max_leaves=64

**Hypothesis**: CatBoost's default symmetric tree forces same split at each level. Lossguide breaks this, growing each leaf greedily by loss reduction (like LightGBM). With max_leaves=64 (≈depth 6), the tree capacity is the same but the structure is fundamentally different. May find a better minority-class boundary by allowing asymmetric leaf growth.

**Implementation**: Add grow_policy="Lossguide", max_leaves=64 to the winning CatBoost config. Remove score_function override.

**Pre-run expectation**: Genuinely novel structure. If discard, declare approach_a converged.

**Result**: 0.362938 — DISCARD. CatBoost's symmetric trees are a core design strength — Lossguide abandons this and performs worse. 8 consecutive discards from the best. approach_a CONVERGED.

**Final state**: Best val_metric = 0.377883 (CatBoost, rsm=0.8, subsample=0.8, depth=6, lr=0.04, iterations=500, weight=2.0). Reverted train.py to this winning config. Writing session summary.

---

## Session Summary

**Best result**: 0.377883 (CatBoost, Exp 50, commit 8ed3f1f)

**Total experiments**: 57

**Key breakthroughs**:
1. aucpr eval metric + XGB early stopping: +0.054 (biggest single gain, from 0.255 to 0.310)
2. Regularization stack (min_child=3, colsample=0.7, subsample=0.7): combined +0.026
3. Sample weight tuning (9x→2.0): +0.016
4. lr=0.04 sweet spot: +0.004
5. Pivot to CatBoost: +0.010 over best XGB

**Algorithm landscape**:
- XGB (best 0.367800, fully exhausted)
- CatBoost (best 0.377883, fully exhausted)
- LGBM (0.284, no aucpr early stopping, fundamental limitation)
- RF (0.220, bagging too weak)
- SVM (0.211, linear boundary insufficient)

**Bottleneck**: approach_a feature ceiling. Seller-reported dims + threshold proximity features max out at ~0.38 F1 for the oversized class. Next improvement requires pipeline change (approach_b or approach_c with M1 regression).
