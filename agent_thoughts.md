# Agent Thoughts — autoresearch/mar27

## Baseline

- **val_metric**: 0.565381
- **CV**: 0.5654 ± 0.0051
- **Folds**: F1=[0.5720, 0.5625, 0.5661, 0.5574, 0.5690], thresholds=[0.22, 0.17, 0.20, 0.22, 0.23]
- **Config**: Default train.py — M1 (n_est=200, depth=6, lr=0.05), M2 (n_est=200, depth=6, lr=0.05), base features only (pred_l, pred_w, pred_h, pred_volume, pred_girth)

Variance is low (±0.0051), which is good — the signal is stable across folds. Threshold is ~0.20–0.23, well away from the default 0.5, confirming class imbalance.
