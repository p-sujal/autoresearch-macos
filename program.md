# autoresearch — Mercari Shipping Eligibility (XGBoost / M2)

Karpathy-style autonomous research loop for maximizing the F1-Score of the **Oversized** shipping class on a MacBook Air M2. All training runs on XGBoost CPU via the local venv. No PyTorch or CUDA required.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar25`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from `autoresearch_demo` (always branch from `autoresearch_demo`, not master).
3. **Read the in-scope files**: Read these files for full context before touching anything:
   - `prepare.py` — fixed constants, data loading, target derivation, fold generation. Do not modify.
   - `train.py` — the only file you modify. M1/M2 hyperparameters, `extra_features()`, CV loop.
   - `eval.py` — immutable judge. Runs `train.py` as subprocess, parses `val_metric:`. Do not modify.
4. **Verify data exists**: Check that `prepared_data.pkl` is present. If not, tell the human to run `.venv/bin/python prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with the header row shown below, then run `.venv/bin/python train.py > run.log 2>&1` once to establish YOUR baseline on this hardware. Do NOT use numbers from previous sessions.
6. **Confirm and go**: Confirm setup looks good, then begin the experiment loop immediately.

## Experimentation

Each experiment runs on Apple Silicon M2 CPU via XGBoost. The training script completes one full **Stratified 5-Fold CV** — target runtime is **< 10 minutes** per run.

**Keep threshold (SIGMA)**:

```
SIGMA = 0.0001
```

An experiment is **kept** if `new_val_metric >= best_val_metric + SIGMA`. This enforces a minimum meaningful improvement — gains smaller than SIGMA are treated as noise and discarded. The 5-fold CV std is typically ±0.004–0.005, so SIGMA should be well below that (to not throw away real gains) but above pure floating-point noise. Adjust this value here if you want to be stricter (higher) or more permissive (lower).

**What you CAN do:**
- Modify `train.py` — it is the only file you edit. Everything inside the `BEGIN EXPERIMENT … END EXPERIMENT` block is fair game: `M1_PARAMS`, `M2_PARAMS`, and the `extra_features()` function body.

**What you CANNOT do:**
- Modify `prepare.py` or `eval.py`. They are read-only. `prepare.py` owns the fixed fold indices, the raw feature matrices, and the saved categorical strings. `eval.py` owns the evaluation contract.
- Install new packages. Use only what is already in `.venv/`.
- Re-read raw parquet files in `train.py`. The only data source is `prepared_data.pkl` loaded via `from prepare import get_cv_folds`.
- Change the final print line. `train.py` must always end with `val_metric: <float>`.

**The goal is simple: get the highest val_metric.** This is the mean F1-Score of the "Oversized" class (`is_shipped_with_Mercari = False`) across 5 locked folds. The folds are frozen — you never re-split.

**Memory** is a hard constraint. The M2 has 16 GB of unified memory shared between CPU and everything else. OS + browser typically consume 4–6 GB, leaving ~10 GB for your experiment.

- **Safe**: new float32 scalar features via `np.column_stack`. Each new feature costs ~1 MB at 250k rows — negligible.
- **Unsafe**: one-hot encoding high-cardinality columns, dense pairwise interaction matrices (`n × n` at 250k rows = 250 GB), loading extra data files.
- Always cast new arrays to `float32`. float64 doubles memory usage with no benefit for XGBoost.

**Simplicity criterion**: All else being equal, simpler is better. A 0.002 F1 gain that adds 30 lines of hacky code is not worth it. A 0.002 gain from adding 3 clean lines? Keep it. Deleting something and getting equal or better results is a great outcome — that is a simplification win.

**The first run**: Always run the script as-is first to establish the baseline. Never assume what the number will be.

## Output format

When the script finishes it prints fold-level logs followed by a summary line:

```
  fold 1/5  oversized-F1=0.5624  threshold=0.20
  fold 2/5  oversized-F1=0.5686  threshold=0.18
  fold 3/5  oversized-F1=0.5416  threshold=0.21
  fold 4/5  oversized-F1=0.5468  threshold=0.19
  fold 5/5  oversized-F1=0.5000  threshold=0.21

  CV oversized-F1: 0.5439 ± 0.0241
val_metric: 0.543880
```

The line `eval.py` and the runner parse is always the last line:

```
val_metric: <float>
```

To extract it from a log file:

```bash
grep "^val_metric:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 4 columns:

```
commit	val_metric	status	description
```

1. git commit hash (short, 7 chars)
2. val_metric achieved (e.g. `0.543880`) — use `0.000000` for crashes
3. status: `keep`, `discard`, or `crash`
4. short text description of what this experiment tried

Example:

```
commit	val_metric	status	description
a1b2c3d	0.543880	keep	baseline
e4f5g6h	0.557200	keep	add pred_dim_weight + dim_wt_ratio features
i7j8k9l	0.551000	discard	scale_pos_weight=9 alone, no improvement
```

### Tracking Thoughts (`agent_thoughts.md`)

You must maintain a detailed log of your reasoning in `agent_thoughts.md`. This file serves as your "long-term memory" and helps human reviewers understand your strategy.

For each experiment, record:
- **Hypothesis**: What are you trying to improve and why? (e.g., "I suspect dimension ratios will help M2 identify cases where M1 over-corrected.")
- **Implementation Detail**: Brief note on what you changed in `train.py`.
- **Observations**: After the run, what did you see? (e.g., "F1 improved in folds 2 and 4 but dropped in 1. This suggests the feature is sensitive to specific carrier types.")
- **Next Steps**: Based on this result, what will you try next?

Update this file *before* you run the experiment (to state the hypothesis) and *after* the run (to record the conclusion).

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar25`), always created from `autoresearch_demo`.

LOOP FOREVER:

1. Look at the git state: confirm the current branch and last kept commit.
2. **Formulate Hypothesis**: Before proposing anything, do a structured memory review:
   a. Read the **full** `agent_thoughts.md`. Identify every experiment that was discarded and the stated reason. Build a mental blocklist: "Feature X failed because Y — do not retry unless the setup has materially changed."
   b. Read `results.tsv`. Note which hypotheses from the backlog below have already been attempted (keep or discard).
   c. Scan the hypothesis backlog and **skip any entry that was already tried or is ruled out by a discard reason in `agent_thoughts.md`**. For example, if Hypothesis 2 failed because "ratio features add division noise on top of pred_dims which are already in X_base", do not retry ratio features under a different name without a concrete reason the issue no longer applies.
   d. From the remaining candidates, pick the one most likely to succeed given what `agent_thoughts.md` reveals about which signal families have traction. Prefer directions that are novel relative to past attempts, not variations on a family already exhausted.
   e. If the backlog is fully exhausted, use `agent_thoughts.md` insights to generate a **new** hypothesis: look for signal families mentioned in "Next Steps" notes, interactions between kept features, or architectural changes not yet tried.
   f. Write your next hypothesis and plan into `agent_thoughts.md`, explicitly noting which past experiments informed your choice and why you expect this direction to succeed where others did not.
3. Tune `train.py` with an experimental idea — directly hack the code inside the `BEGIN EXPERIMENT` block.
4. `git add train.py agent_thoughts.md && git commit -m "experiment: <description>"` (never `git add -A`).
5. Run the experiment: `.venv/bin/python train.py > run.log 2>&1` (redirect everything).
6. Read out the results: `grep "^val_metric:\|^  CV" run.log`
7. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace.
8. Record the result in `results.tsv` and update `agent_thoughts.md` with your analysis of the outcome.
9. If `new_val_metric >= best_val_metric + SIGMA` (**keep threshold met**): record status `keep` in `results.tsv`, set `best_val_metric = new_val_metric`, then `git add results.tsv agent_thoughts.md && git commit --amend --no-edit` to fold the updates into the experiment commit.
10. If `new_val_metric < best_val_metric + SIGMA` (**below keep threshold — includes ties, tiny gains, and regressions**):
   a. Record the result in `results.tsv` with status `discard` or `crash`.
   b. `git add results.tsv agent_thoughts.md && git commit --amend --no-edit` to include the result/thoughts in the experiment commit.
   c. Revert `train.py` to the state of the previous kept commit: `git checkout HEAD~1 -- train.py`.
   d. `git add train.py && git commit -m "revert: discard experiment (val_metric: <value>)"`.

The branch always points to the latest *kept* state. The `results.tsv` captures the full history including discards.

### Pivoting & Stopping Criteria

To maintain efficiency and avoid getting stuck:

- **Pivot Strategy**: If you have **5 consecutive discard/crash runs** OR **5 consecutive kept runs with improvement < SIGMA** (gains are real but negligible — the direction is exhausted), pivot your strategy. If you were focused on feature engineering, switch to hyperparameter tuning, or try a radically different feature set.
- **Ask to Stop**: If you reach **10 consecutive runs** that are a combination of discards or minimal improvements, stop and ask the human if they want you to continue with a new direction.
- **Full Stop**: If you have **10 consecutive discard runs** OR if the `val_metric` suggests the model has converged (no significant improvement over multiple kept runs), stop the experiment loop.

**Timeout**: Each experiment should take < 12 minutes total (< 10 min training + startup overhead). If a run is still alive after 20 minutes, kill it with `Ctrl-C` and treat it as a crash.

**Crashes**: If a run crashes (OOM, import error, shape mismatch, etc.) use your judgment:
- If it is a trivial fix (typo, wrong index, forgot to cast to float32) — fix it and re-run with an amended commit.
- If the idea itself is fundamentally broken or likely to OOM — log `crash`, `git add results.tsv && git commit --amend --no-edit`, `git checkout HEAD~1 -- train.py`, `git add train.py && git commit -m "revert: crash experiment"`, and move on.

**NEVER STOP UNTIL TRIGGERED**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue UNLESS one of the "Ask to Stop" or "Full Stop" criteria above is met. The human expects you to work autonomously. If you run out of the hypothesis backlog, think harder — combine previously kept changes, try more aggressive hyperparameter ranges, read the in-scope files again for new angles.

### Wrap-Up: Experiment Summary

When the experiment loop ends (either by "Ask to Stop", "Full Stop", or human instruction), create a summary file named `summary_<tag>.md` (e.g. `summary_mar26.md`) in the repo root. The file must contain:

1. **Final Result** — baseline val_metric, best val_metric, absolute and relative improvement, total experiments run (kept / discarded).
2. **Final Model Config** — the exact `M1_PARAMS`, `M2_PARAMS`, and engineered features in the best `train.py`.
3. **Improvement History** — a table of every *kept* commit: commit hash, val_metric, delta, and a one-line description.
4. **Contribution Breakdown** — total delta attributed to each category (feature engineering, M2 hyperparameters, M1 improvements, etc.).
5. **What Did Not Work** — a grouped list of discarded ideas, so future runs don't repeat them.
6. **Pivot History** — when pivots were triggered and what direction was tried.
7. **Convergence Assessment** — why the model stopped improving and what would likely be needed to go further.

Commit the summary file: `git add summary_<tag>.md && git commit -m "docs: add experiment summary for <tag> run"`.

As an example use case, a user might leave you running while they sleep. At ~10 minutes per experiment you can run roughly 6 experiments per hour, or ~48 over a typical sleep. The user wakes up to a populated `results.tsv` and a stronger model.

## Hypothesis backlog — start here

Work through these in order after establishing the baseline. A change is only *kept* if `val_metric` strictly increases.

### 1 — Volumetric (Dimensional) Weight Features

Carriers bill by the greater of actual weight vs. *dimensional weight* (L×W×H ÷ 139 for UPS/FedEx). Packages where DIM weight >> label weight are systematically larger than reported. Add to `extra_features()`:

```python
# Always use idx[] for column lookups — never hardcode column positions
seller_dim_wt = (X_base[:, idx["seller_input_length"]] *
                 X_base[:, idx["seller_input_width"]]  *
                 X_base[:, idx["seller_input_height"]] / 139).astype("float32")
pred_dim_wt   = (pred_volume / 139).astype("float32")
dim_wt_ratio  = (seller_dim_wt / (X_base[:, idx["label_weight_lb"]] + 1e-3)).astype("float32")
# include seller_dim_wt, pred_dim_wt, dim_wt_ratio in np.hstack
```

Memory cost: 3 vectors × ~1 MB ≈ 3 MB. Safe.

### 2 — Carrier-Specific Correction Ratios

UPS, USPS, and FedEx scanners behave differently. The global M1 learns an average correction. Add predicted-vs-seller ratios per dimension so M2 sees how much M1 diverged from the seller report:

```python
ratio_l   = (pred_dims[:, 0] / (X_base[:, idx["seller_input_length"]] + 1e-3)).astype("float32")
ratio_w   = (pred_dims[:, 1] / (X_base[:, idx["seller_input_width"]]  + 1e-3)).astype("float32")
ratio_h   = (pred_dims[:, 2] / (X_base[:, idx["seller_input_height"]] + 1e-3)).astype("float32")
max_ratio = np.maximum(np.maximum(ratio_l, ratio_w), ratio_h).astype("float32")
# include ratio_l, ratio_w, ratio_h, max_ratio in np.hstack
```

### 3 — Native `scale_pos_weight` + `gamma` instead of sample weights

Replace sample-weight upweighting with XGBoost's native asymmetric cost. Edit `build_sample_weights()` to return `None`, then set `scale_pos_weight=9`, `min_child_weight=3`, `gamma=0.1` in `M2_PARAMS`. The dataset has ~9:1 majority:minority ratio so `scale_pos_weight=9` is the natural starting point. When `build_sample_weights()` returns `None`, XGBoost receives `sample_weight=None` which means **uniform sample weights** — `scale_pos_weight` in `M2_PARAMS` then provides the imbalance correction. Do NOT return inverse-frequency weights while also setting `scale_pos_weight` or the imbalance correction is applied twice.

### 4 — Threshold Proximity Features

The decision boundary is exactly `pred_volume = 1920` and `pred_girth = 39`. Features that encode how far each sample is from the boundary give M2 a direct signal for the hard cases:

```python
VOLUME_THR = 1920.0
GIRTH_THR  = 39.0
vol_margin   = (pred_volume - VOLUME_THR).astype("float32")    # negative = safe, positive = oversized
girth_margin = (pred_girth  - GIRTH_THR).astype("float32")
vol_ratio    = (pred_volume / VOLUME_THR).astype("float32")    # normalized proximity
girth_ratio  = (pred_girth  / GIRTH_THR).astype("float32")
# include vol_margin, girth_margin, vol_ratio, girth_ratio in np.hstack
```

### 5 — Seller vs. Label Dimension Discrepancy

The seller enters dims at listing time; the label dims are printed at purchase time and may differ. Large disagreements signal uncertain package geometry:

```python
# Only compute when label dims are present (has_label_dims=1 rows)
# Use idx[] for all column lookups — never hardcode positions
if "label_length" in idx:
    diff_l = (X_base[:, idx["label_length"]]  - X_base[:, idx["seller_input_length"]]).astype("float32")
    diff_w = (X_base[:, idx["label_width"]]   - X_base[:, idx["seller_input_width"]]).astype("float32")
    diff_h = (X_base[:, idx["label_height"]]  - X_base[:, idx["seller_input_height"]]).astype("float32")
    max_diff = np.maximum(np.maximum(np.abs(diff_l), np.abs(diff_w)), np.abs(diff_h)).astype("float32")
    # include diff_l, diff_w, diff_h, max_diff in np.hstack
```

### 6 — Weight Density

Dense packages (high weight relative to volume) are almost never oversized by volume. Packages with very low density are suspect:

```python
seller_vol   = X_base[:, idx["seller_volume"]]
density      = (X_base[:, idx["label_weight_lb"]] / (seller_vol + 1e-3)).astype("float32")
pred_density = (X_base[:, idx["label_weight_lb"]] / (pred_volume + 1e-3)).astype("float32")
# include density, pred_density in np.hstack
```

### 7 — M1 Deeper / More Trees

The default M1 uses depth=6, 200 trees. For scan-dimension prediction, a deeper, slower M1 produces better features for M2. Try:

```python
M1_PARAMS = dict(
    n_estimators    = 400,
    max_depth       = 8,
    learning_rate   = 0.03,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = RANDOM_STATE,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)
```

### 8 — M2 Early Stopping via Validation Set

The immutable CV loop always passes `eval_set=[(X_val, y_cl_val)]` to `m2.fit()`. This means you can enable early stopping simply by adding `early_stopping_rounds` to `M2_PARAMS` — no loop changes needed. Set a large `n_estimators` as the ceiling and let XGBoost stop when val metric plateaus.

**Tip on eval_metric**: The default `logloss` treats both classes equally. For an imbalanced problem where we care about the minority class, consider `aucpr` (area under precision-recall curve) — it weights the minority class more heavily and tends to stop at a better F1 operating point than logloss:

```python
M2_PARAMS = dict(
    n_estimators         = 1000,
    early_stopping_rounds= 30,
    max_depth            = 6,
    learning_rate        = 0.02,
    subsample            = 0.8,
    colsample_bytree     = 0.8,
    eval_metric          = "aucpr",   # better than logloss for minority-class F1
    random_state         = RANDOM_STATE,
    n_jobs               = -1,
    verbosity            = 0,
    device               = "cpu",
)
```

### 9 — Aggressive Class Weighting in `build_sample_weights`

The default weight is `n_majority / n_minority ≈ 9`. Try calibrated variants in `build_sample_weights()`:

```python
# Option A: sqrt weighting — softer upweighting (less aggressive than 9x)
n_minority, n_majority = np.bincount(y_cl_tr)
return np.where(y_cl_tr == 0, np.sqrt(n_majority / n_minority), 1.0).astype("float32")

# Option B: 2x the natural ratio — more aggressive than the default
n_minority, n_majority = np.bincount(y_cl_tr)
return np.where(y_cl_tr == 0, 2 * n_majority / n_minority, 1.0).astype("float32")
```

### 10 — Log-Transform Skewed Features

Volume features span several orders of magnitude (tiny envelopes to large boxes). Log-transforming them may help XGBoost find better splits:

```python
# Add log-transformed versions of the key volumetric features
log_seller_vol = np.log1p(X_base[:, idx["seller_volume"]]).astype("float32")
log_pred_vol   = np.log1p(pred_volume).astype("float32")
log_label_wt   = np.log1p(X_base[:, idx["label_weight_lb"]]).astype("float32")
# include log_seller_vol, log_pred_vol, log_label_wt in np.hstack
```

### 11 — M2 Shallower Trees with More Estimators

Shallow trees (depth 3–4) are less prone to overfitting on the minority class and often work better with aggressive class weighting:

```python
M2_PARAMS = dict(
    n_estimators    = 600,
    max_depth       = 4,
    learning_rate   = 0.03,
    min_child_weight= 5,
    subsample       = 0.8,
    colsample_bytree= 0.7,
    eval_metric     = "logloss",
    random_state    = RANDOM_STATE,
    n_jobs          = -1,
    verbosity       = 0,
    device          = "cpu",
)
```

### 12 — Combinations

After logging individual results, combine all *kept* hypotheses into a single run. Feature engineering and hyperparameter changes are often super-additive. Build up from the best single-change result.
