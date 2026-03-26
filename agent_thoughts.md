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
