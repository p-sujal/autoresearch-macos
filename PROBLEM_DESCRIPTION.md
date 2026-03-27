# Mercari Shipping Eligibility Prediction

## What this repo demos

This is a toy example of the **autoresearch** concept applied to a tabular ML problem instead of LLM training. The idea: give an AI agent a real training loop and let it experiment autonomously. It edits code, trains for a few minutes, checks if the metric improved, keeps or discards, and repeats.

Key files:

| File | Role | Editable? |
|---|---|---|
| `prepare.py` | One-time data prep, feature engineering, locked fold generation | No — fixed |
| `train.py` | Experiment sandbox — the agent iterates on this | Yes — agent edits experiment block only |
| `eval.py` | Immutable judge — runs `train.py` as subprocess, parses `val_metric:` | No — fixed |
| `approach_control.py` | Deterministic rule check on seller dims — absolute baseline | No — fixed reference |
| `approach_a.py` | Seller dims → direct classifier (no M1) | No — human selects, agent tunes via train.py |
| `approach_b.py` | M1 regression → deterministic SOYO threshold check | No — human selects, agent tunes via train.py |
| `approach_c.py` | M1 regression → M2 learned classifier | No — human selects, agent tunes via train.py |
| `model_xgb/lgbm/rf/lr/catboost/svm/mlp.py` | Library-appropriate param templates | No — reference only |
| `resample_strategies.py` | `undersample_majority`, `smote_oversample` helpers | No — import in experiment block |
| `_catboost_compat.py` | Internal Pool wrappers for CatBoost API compatibility | No — internal |

The agent's instructions live in `program.md`. Human selects the approach module (`from approach_c import approach`) and optionally the model template (`from model_xgb import configure`), then points the agent at `program.md`.

---

## Business Problem

Mercari provides a shipping service where sellers use Mercari's carrier contracts (UPS, USPS, FedEx) to ship items to buyers. When a package exceeds the service thresholds it triggers **SOYO** (Ship On Your Own) — the seller must arrange their own carrier, losing access to Mercari's discounted rates. SOYO is currently detected **after** the carrier scans the package, once it is already in the pipeline.

**Goal**: predict at **listing time** — before the seller prints a label — whether a package will trigger SOYO, using only information the seller has entered. The prediction is consumed by downstream product surfaces (e.g. surfacing a warning or blocking label generation for clearly oversized items).

Ground truth is derived from historical transaction data: packages that triggered SOYO vs. packages that shipped successfully through Mercari's service. The data files in the `data/` folder are the source.

---

## Data

- **Original source**: `mercari-us-de.analytics_us.shipping_labels` (BigQuery project: `mercari-us-ml-dev`)
- **Local data**: Parquet files in `data/scan_data_*.parquet` — pre-downloaded, deduplicated random samples combined by `prepare.py` into one dataset

### How the Data Was Downloaded

The parquet files are produced by downloading all rows in a single deduplicated query, then splits the result into N files.

**Query**

```sql
SELECT * EXCEPT(_rn)
FROM (
  SELECT
    seller_input_length, seller_input_width, seller_input_height,
    label_length, label_width, label_height,
    label_weight_lb,
    scan_length, scan_width, scan_height,
    shipping_class_name, service_class, carrier,
    carrier_billing_account,
    ROW_NUMBER() OVER (PARTITION BY pk2_tracking_number ORDER BY RAND()) AS _rn
  FROM `mercari-us-de.analytics_us.shipping_labels`
  WHERE LEAST(
    scan_length, scan_height, scan_width,
    seller_input_length, seller_input_width, seller_input_height) > 0
    AND label_weight_lb      IS NOT NULL
    AND shipping_class_name  IS NOT NULL
    AND service_class        IS NOT NULL
    AND carrier              IS NOT NULL
)
WHERE _rn = 1
ORDER BY RAND()
LIMIT <total_rows>
```

Key design decisions:
- **Deduplication**: `ROW_NUMBER() OVER (PARTITION BY pk2_tracking_number ...)` keeps exactly one row per tracking number, eliminating cross-file duplicates
- **Quality filter**: `LEAST(...) > 0` ensures all six dimension columns are strictly positive — rows where sellers entered 0 for all dimensions are excluded at source
- **Column selection**: only the 14 columns the pipeline needs are downloaded — no PII, tracking numbers, or financial fields
- **No fixed seed**: `ORDER BY RAND()` produces a fresh random sample each run

The result is split into N equal Snappy-compressed Parquet files (`scan_data_01.parquet` … `scan_data_N.parquet`).

### Columns Downloaded

The pipeline uses two models: **M1** (dimension correction regressor) and **M2** (eligibility classifier) — described in detail under Pipeline Architecture. The Parquet files contain exactly the 14 columns they need:

| Role | Columns | Used by |
|---|---|---|
| Seller-reported dims | `seller_input_length`, `seller_input_width`, `seller_input_height` | M1 input, M2 base features |
| Label dims | `label_length`, `label_width`, `label_height` | M2 base features |
| Weight | `label_weight_lb` | M1 input, M2 base features |
| Shipping metadata | `shipping_class_name`, `service_class`, `carrier` | M1 input, M2 base features (ordinal-encoded) |
| Carrier-scanned dims | `scan_length`, `scan_width`, `scan_height` | Target derivation only — not available at inference |
| Billing account | `carrier_billing_account` | Target derivation only — `'SOYO'` value is the authoritative SOYO label |

### Key Column Groups

| Group | Columns | Available at label creation? |
|---|---|---|
| Seller-reported dims | `seller_input_length/width/height` | Yes |
| Label dims | `label_length/width/height` | Yes |
| Label weight | `label_weight_lb` | Yes |
| Shipping class | `shipping_class_name`, `service_class`, `carrier` | Yes |
| Scan dims | `scan_length/width/height` | No — carrier measures after the fact |

---

## Target Variable

### Forced vs. Voluntary SOYO

Not every `carrier_billing_account = 'SOYO'` row represents a package that *had* to ship on its own. Some verified sellers voluntarily use their own carrier even when their package is within Mercari's thresholds. This creates two distinct populations:

| Type | Dimensions | Billing account | Correct label |
|---|---|---|---|
| **Forced SOYO** | Exceeds at least one threshold | `'SOYO'` or otherwise | SOYO = 1 |
| **Voluntary SOYO** | Within all thresholds | `'SOYO'` | SOYO = 0 |
| **Shipped with Mercari** | Within all thresholds | Not `'SOYO'` | SOYO = 0 |

The model's goal is to predict **forced SOYO** — whether the package physically cannot go through Mercari's service. Voluntary SOYO is seller behavior the model cannot and should not try to predict. Training on voluntary SOYO rows as positives would add label noise and teach the model the wrong thing.

`carrier_billing_account` is therefore **not used** as a label signal. The label is derived exclusively from the three physical thresholds below.

### SOYO Thresholds

A package is SOYO if it exceeds **any** of the following (checked against carrier-scanned dimensions and label weight):

| Threshold | Column(s) | Value |
|---|---|---|
| Max volume | `scan_length × scan_width × scan_height` | > 12,376 in³ |
| Max single dimension | `max(scan_length, scan_width, scan_height)` | > 45 in |
| Max weight | `label_weight_lb × 16` | > 1,600 oz |

### Label Definition

```
is_shipped_with_Mercari = 0  (SOYO)   if  scan_length × scan_width × scan_height > 12,376
                                        OR  max(scan_length, scan_width, scan_height) > 45
                                        OR  label_weight_lb × 16 > 1,600
                         = 1  (fits)   otherwise
```

Encoding: **0 = SOYO** (minority, positive class for F1), **1 = fits Mercari** (majority). All conditions are defined and frozen in `prepare.py`.

**Class distribution — local sample** (300k rows, threshold-only labels):
- Fits Mercari / non-SOYO (label=1): **99.83%** (299,502)
- Forced SOYO (label=0): **0.17%** (498)
- Class ratio: ~601:1

**Class distribution — full BigQuery table** (1.67M rows, same logic):
- Fits Mercari / non-SOYO (label=1): **99.84%** (1,664,655)
- Forced SOYO (label=0): **0.16%** (2,740)
- Class ratio: ~608:1

**Threshold breakdown** (full table, forced SOYO only):

| Trigger | Count | Share of forced SOYO |
|---|---|---|
| Max single dimension > 45 in | 2,122 | 77% |
| Volume > 12,376 in³ | 772 | 28% |
| Weight > 1,600 oz | 7 | 0.3% |

(Rows can trigger multiple thresholds simultaneously; shares sum to > 100%.)

**Key findings from the full-table audit:**
- **Single dimension is the dominant trigger** (77%) — M1's max-dimension prediction is more important than volume for M2.
- **Weight threshold is almost never hit** (7 rows in 1.67M) — practically irrelevant for modeling, though retained in the label definition for correctness.
- **`carrier_billing_account = 'SOYO'` is 99.5% voluntary** — 407 of 409 billing-SOYO rows are within all thresholds. The old label was almost entirely noise from voluntary SOYO. Only 2 rows are both billing-SOYO and threshold-exceeding.
- **2,738 of 2,740 threshold-exceeding packages are not flagged as SOYO** — they have `is_soyo_label = false` and were billed through Mercari. The business-rule label (threshold-based derivation) is therefore the only reliable ground truth for training.

### Schema fields investigated and ruled out

| Field | Finding |
|---|---|
| `is_soyo_label` | Boolean alias of `carrier_billing_account = 'SOYO'` — identical distribution, captures voluntary SOYO only. Not a useful target or feature. |
| `dimensional_weight_lb` | Computed from carrier-scanned dimensions (`matches_scan_dims` ≈ 47k vs `matches_label_dims` ≈ 6). Not available at listing time — cannot be used as a feature. The manually engineered `seller_dim_wt = seller_l × seller_w × seller_h / 139` remains the correct listing-time proxy. |

> **Data volume note**: The local 300k sample contains 498 positive examples. Downloading the full 1.67M rows yields ~2,740 positives — 5.5× more signal. Given the extreme imbalance (601:1), expanding the dataset is the highest-leverage improvement available before any modeling changes.

---

## Optimization Objective

**Maximize the F1-Score of the SOYO class** (`pos_label=0`, i.e. `soyo=True`) averaged across 5 locked stratified folds. This is the `val_metric` printed by `train.py` and parsed by `eval.py`.

The class imbalance (~601:1 non-SOYO:SOYO) means default-threshold classifiers will almost never predict the positive class. The agent must find features and hyperparameters that improve minority-class (SOYO) discrimination.

---

## Features & Data Engineering

### Feature availability by prediction time

The model is invoked at **label creation time** (after a sale, when the seller prints the shipping label). The following columns are available at that point:

| Column | Source | Available at label creation? | Currently used? |
|---|---|---|---|
| `seller_input_length/width/height` | Seller entry at listing | Yes | Yes |
| `label_weight_lb` | Seller-chosen weight class | Yes | Yes |
| `shipping_class_name` | Seller-chosen class | Yes | Yes |
| `service_class` | Derived from class | Yes | Yes |
| `carrier` | Derived from class | Yes | Yes |
| `label_length/width/height` | Label print time | Yes (when present) | Yes (0-filled) |
| `label_min_weight_lb` | Shipping class lower bound | Yes | **No** |
| `max_suggested_weight_lb` | Suggested class ceiling | Yes | **No** |
| `min_suggested_weight_lb` | Suggested class floor | Yes | **No** |
| `zip_code_from` / `state_from` | Seller return address | Yes | **No** |
| `seller_id` | Seller account | Yes | **No** |
| `scan_length/width/height` | Carrier scan | No — post-shipping | Target derivation only |
| `dimensional_weight_lb` | Carrier invoice | No — from scan dims | Not usable |
| `actual_weight_lb` | Carrier measurement | No — post-shipping | Not usable |

---

### Base features (currently computed in `prepare.py`)

Derived from seller-reported dimensions:

| Feature | Formula | Rationale |
|---|---|---|
| `seller_volume` | `l × w × h` | Total volumetric size |
| `seller_girth` | `l + w + h` | Overall dimensional footprint |
| `seller_max_dim` | `max(l, w, h)` | **Most important** — single-dimension trigger is 77% of SOYO |
| `has_label_dims` | 1 if `label_length` is present, else 0 | Explicit missing-value indicator |
| `label_volume` | `label_l × label_w × label_h` (0 if absent) | Label-time volumetric size |
| `label_girth` | `label_l + label_w + label_h` (0 if absent) | Label-time footprint |

---

### Engineered features (candidates for `extra_features()` in `train.py`)

#### Threshold proximity — how close is the package to triggering?

| Feature | Formula | Rationale |
|---|---|---|
| `margin_to_max_dim` | `45 − seller_max_dim` | Negative = already exceeds single-dim threshold at listing |
| `margin_to_volume` | `12376 − seller_volume` | Negative = already exceeds volume threshold at listing |
| `margin_to_weight_oz` | `1600 − label_weight_lb × 16` | Distance from weight threshold |
| `seller_exceeds_max_dim` | `seller_max_dim > 45` (binary) | Hard flag — certain SOYO regardless of M1 correction |
| `seller_exceeds_volume` | `seller_volume > 12376` (binary) | Hard flag — certain SOYO regardless of M1 correction |

Packages with negative margins are deterministic SOYO; packages near zero are the hard cases M2 must learn.

#### DIM-weight features — carrier billing signal

| Feature | Formula | Rationale |
|---|---|---|
| `seller_dim_wt` | `seller_volume / 139` | Carrier DIM weight from seller dims |
| `pred_dim_wt` | `pred_volume / 139` | Carrier DIM weight from M1-corrected dims |
| `dim_wt_ratio` | `seller_dim_wt / (label_weight_lb + ε)` | DIM weight vs. actual weight; high ratio = light-for-size = suspect |

(From mar27 run: `dim_wt_ratio` was the single largest contributor, +55% of total gain.)

#### Shipping class features — weight class boundary signal

| Feature | Formula | Rationale |
|---|---|---|
| `weight_class_ratio` | `label_weight_lb / label_min_weight_lb` | How full is the chosen weight class? Near 1.0 = seller chose the minimum class |
| `weight_above_min` | `label_weight_lb − label_min_weight_lb` | Absolute overage above minimum class weight |

Sellers who choose a low-weight class for a physically large package are high-risk.

#### Seller history features — behavioral signal (requires historical join)

| Feature | Definition | Rationale |
|---|---|---|
| `seller_soyo_rate` | Fraction of seller's past shipments that triggered SOYO | Repeat offenders are strong predictors |
| `seller_avg_dim_correction` | Mean `(scan_max_dim − seller_max_dim)` across past shipments | How much does this seller habitually under-report? |
| `seller_shipment_count` | Total past shipments | Proxy for experience; new sellers under-report more |

These require a join against historical data and a time-based split to prevent leakage. High-value but not available from the current dataset alone.

#### Geographic features

| Feature | Formula | Rationale |
|---|---|---|
| `zip3_from` | First 3 digits of `zip_code_from` | USPS SCF zone — regional proxy for item category mix |
| `state_from` | `state_from` (ordinal-encoded) | Broader regional signal |

#### M1-correction ratio features (Approach C only)

| Feature | Formula | Rationale |
|---|---|---|
| `correction_max_dim` | `pred_max_dim − seller_max_dim` | How much did M1 correct the dominant dimension? |
| `correction_volume_ratio` | `pred_volume / seller_volume` | Relative volumetric correction factor |

---

### Data strategy

| Issue | Recommendation |
|---|---|
| **Too few positives** (498 in 300k) | Download full 1.67M rows → ~2,740 SOYO examples (5.5× more signal) |
| **601:1 class imbalance** | Use class weights (built into tree models) + threshold tuning. Also try SMOTE on training folds only. |
| **Seller history features** | Requires computing per-seller SOYO history on a time-ordered split to avoid leakage — treat as a future phase |
| **Temporal leakage risk** | If adding time-based features (seller history), switch from random stratified CV to a rolling-window or forward-chaining CV |

---

## Modeling Approaches

Sellers frequently misreport package dimensions. The central challenge is that the features available at listing time (seller-reported dims) are noisy proxies for the scan dimensions the SOYO thresholds are actually applied to. Three approaches address this differently:

---

### Approach Control — Deterministic Seller-Dim Rule Check (absolute baseline)

Apply SOYO threshold rules directly to seller-reported dimensions. No ML model of any kind.

**How it works**: Check whether `seller_volume > 12,376`, `seller_max_dim > 45`, or `label_weight_lb × 16 > 1,600`. Packages that exceed any threshold at listing time are flagged SOYO; all others are assumed safe.

**Strength**: Zero model complexity — fully deterministic and explainable. Establishes the performance floor any learned model must beat.

**Weakness**: Sellers systematically under-report dimensions. A package that barely fits seller-reported dims may still trigger SOYO once the carrier scans it. This approach will miss the majority of forced-SOYO cases.

**File**: `approach_control.py`. Human sets `from approach_control import approach` in `train.py` to use it. The agent does not tune this approach — it has no learnable parameters.

---

### Approach A — Seller Dims → Direct Classifier

Train a classifier directly on seller-reported dims and listing-time features, with no M1 dimension correction.

**How it works**: `X_base` (all listing-time features including threshold proximity and DIM-weight signals) → classifier → threshold sweep → SOYO probability.

**Strength**: Single model. Threshold proximity features (negative margin = already exceeds at listing) give the classifier a strong direct signal. Avoids M1 regression error as an input artifact.

**Weakness**: Classifier must implicitly learn the under-reporting correction without an explicit M1 correction step. Near-threshold packages where sellers under-report are the hard cases.

**File**: `approach_a.py`. Agent tunes `CLASSIFIER_PARAMS`, `build_sample_weights()`, and `resample_training()`.

---

### Approach B — M1 Correction + Threshold Rules

Train a dimension-correction model (M1) to predict what the carrier will scan, then apply the SOYO threshold rules deterministically to M1's output.

**How it works**:
1. M1 (regression): `seller_input_*` + metadata → predicted `scan_length`, `scan_width`, `scan_height`
2. SOYO flag: apply the three threshold rules to M1-predicted dims — no learned classifier

**Strength**: Accounts for seller under-reporting with a single model. Decision boundary is transparent (the physical thresholds), so the model is interpretable.

**Weakness**: M1 regression error maps directly to false positives/negatives at the threshold boundary. Packages near the threshold are most affected by M1 uncertainty.

---

### Approach C — M1 Correction + M2 Classifier (current implementation)

Same M1 correction step as Approach B, but replace the deterministic threshold check with a learned classifier (M2) that uses M1 predictions as features.

**How it works**:
1. M1 (regression): `seller_input_*` + metadata → predicted `scan_length`, `scan_width`, `scan_height`
2. M2 (classifier): predicted dims + all listing-time features → SOYO probability

**Strength**: M2 can learn a soft decision boundary that accounts for M1's uncertainty — a package predicted close to the threshold can be flagged with high probability even if M1's point estimate is slightly below. M2 can also incorporate features (e.g., DIM-weight ratio, seller history) that pure threshold rules cannot.

**Weakness**: Two models to maintain; M1 errors still affect M2's input quality; harder to explain individual predictions.

---

### Approach comparison

| | Control: Rules | A: Direct classifier | B: M1 + Rules | C: M1 + M2 (current) |
|---|---|---|---|---|
| File | `approach_control.py` | `approach_a.py` | `approach_b.py` | `approach_c.py` |
| Models | 0 | 1 (classifier) | 1 (M1) | 2 (M1 + M2) |
| Decision boundary | Hard threshold on seller dims | Learned boundary on seller dims | Hard threshold on M1-corrected dims | Learned soft boundary on M1-corrected dims |
| Handles seller under-reporting | No | Partially (via threshold proximity features) | Yes | Yes |
| Handles near-threshold uncertainty | No | Partially | No | Yes |
| Explainability | High | Medium | High | Medium |
| Agent levers | None | CLASSIFIER_PARAMS, build_sample_weights, resample_training | M1_PARAMS, M1_TARGET, SOYO_THRESHOLDS | M1_PARAMS, M2_PARAMS, M1_TARGET, build_sample_weights, extra_features, resample_training |

The current implementation uses Approach C. `approach_control` establishes the absolute performance floor. Approach A tests how much a learned classifier gains over pure rules on seller dims. Approach B isolates the gain from M1 correction alone.

---

### Model candidates

#### M1 — Dimension correction (regression)

Switch via `"architecture"` key in `M1_PARAMS`. See `program.md` for param templates.

| Model | `architecture` | Notes |
|---|---|---|
| **XGBoost Regressor** | `"xgb"` | Current default. Strong baseline for tabular regression. |
| **LightGBM Regressor** | `"lgbm"` | Faster on large datasets; good first swap when scaling to 1.67M rows. |
| **CatBoost Regressor** | `"catboost"` | Native categorical support — no ordinal encoding overhead. |
| **Random Forest Regressor** | `"rf"` | Produces implicit prediction intervals useful near thresholds. |
| **Ridge Regression** | `"lr"` | Linear baseline — tests whether the correction is linear in seller dims. |
| **LinearSVR** | `"svm"` | Linear SVM regressor. O(n·p) — fast at 300k rows. |
| **MLP Regressor** | `"mlp"` | Non-linear, feature-scaling sensitive. Use `resample_training()` for scaling. |

> **Alternative M1 target** (`M1_TARGET = "delta"`): predict `scan_dim − seller_dim` instead of absolute scan dims. Deltas have smaller scale and may be easier to regress accurately when seller dims are already close to scan dims.

#### M2 / Final classifier (Approaches A and C)

Switch via `"architecture"` key in `M2_PARAMS` (or `CLASSIFIER_PARAMS` for Approach A). Given the extreme 601:1 imbalance, model choice and imbalance handling are the dominant factors.

| Model | `architecture` | Imbalance handling | Notes |
|---|---|---|---|
| **XGBoost** | `"xgb"` | `scale_pos_weight`, `sample_weight` | Current default. Well-understood, fast to tune. |
| **LightGBM** | `"lgbm"` | `is_unbalance=True`, `class_weight` | Faster than XGBoost on large data; `dart` mode can help minority recall. |
| **CatBoost** | `"catboost"` | `class_weights`, native imbalance loss | Strong out-of-the-box on imbalanced tabular; handles categoricals natively. Best candidate to try next. |
| **Random Forest** | `"rf"` | `class_weight="balanced_subsample"` | Robust to overfitting on small positive sets. |
| **Logistic Regression** | `"lr"` | `class_weight="balanced"` | Linear baseline; fast, interpretable, strong regularization. |
| **LinearSVC** | `"svm"` | `class_weight="balanced"` | Linear SVM — fast O(n·p). No `sample_weight` support; use `resample_training()`. Add `calibration_cv` key for calibration folds (default 3). |
| **MLP** | `"mlp"` | Resampling only | No `sample_weight` support; use `resample_training()`. Requires feature scaling. |

#### Imbalance handling strategies (orthogonal to model)

| Strategy | How | Supported? |
|---|---|---|
| **Class weights** | Model-native flag or `build_sample_weights()` | Yes — always available |
| **Threshold tuning** | Sweep 0.05–0.95 on val, apply best to test | Yes — built into all approach CV loops |
| **Majority undersampling** | `from resample_strategies import undersample_majority` | Yes — pure numpy, no extra deps |
| **SMOTE** | `from resample_strategies import smote_oversample` | Yes — requires `imbalanced-learn` (in `.venv`) |
| **ADASYN** | Adaptive SMOTE, focuses on hard minority cases | **Not supported** — needs ≥500 minority per fold; local data has ~320. Use with full 1.67M dataset. |
| **BalancedBaggingClassifier** | sklearn ensemble wrapper | **Not supported** — changes model type. Use `imblearn` directly if needed. |

---

### Approach C — Model Detail

#### Model 1 — Dimension Correction (Regression)

**Input** (all available at listing time):
- `seller_input_length`, `seller_input_width`, `seller_input_height`
- `label_weight_lb`
- `shipping_class_name`, `service_class`, `carrier` (ordinal-encoded)

**Output**: Predicted `scan_length`, `scan_width`, `scan_height`

**Model**: XGBoost multi-output regressor (one `XGBRegressor` per dimension)

#### Model 2 — SOYO Classifier

**Input** — `X_base` (23 columns, all pre-computed in `prepare.py`) plus M1-predicted features appended per fold by `extra_features()` in `train.py`:

| Group | Columns | Notes |
|---|---|---|
| Seller-reported dims | `seller_input_length/width/height` | Raw listing-time inputs |
| Seller-derived volumetric | `seller_volume`, `seller_girth`, `seller_max_dim` | |
| DIM weight | `seller_dim_wt`, `seller_dim_wt_ratio` | Carrier billing signal; `dim_wt_ratio` was +55% of mar27 gains |
| Threshold proximity | `margin_to_max_dim`, `margin_to_volume`, `margin_to_weight_oz` | Signed distance from each SOYO rule; negative = already exceeds at listing |
| Hard SOYO flags | `seller_exceeds_max_dim`, `seller_exceeds_volume` | Binary; true = deterministic SOYO regardless of M1 |
| Label dims | `label_length/width/height`, `label_volume`, `label_girth`, `has_label_dims` | 0-filled when absent; `has_label_dims` is the explicit indicator |
| Weight + metadata | `label_weight_lb`, `shipping_class_name`, `service_class`, `carrier` | |
| M1 predictions (default) | `pred_l`, `pred_w`, `pred_h`, `pred_volume`, `pred_girth`, `pred_max_dim`, `pred_dim_wt`, `correction_max_dim`, `correction_vol_ratio` | 9 columns added in `extra_features()`. Agent may extend or replace this set. |

The 9 default M1-derived columns:
- `pred_l/w/h` — M1-predicted scan dims
- `pred_volume` — `pred_l × pred_w × pred_h`
- `pred_girth` — `pred_l + pred_w + pred_h`
- `pred_max_dim` — `max(pred_l, pred_w, pred_h)` — most important for SOYO (77% of triggers)
- `pred_dim_wt` — `pred_volume / 139` — carrier DIM-weight proxy from corrected dims
- `correction_max_dim` — `pred_max_dim − seller_max_dim` — how much M1 corrected the dominant dim
- `correction_vol_ratio` — `pred_volume / seller_volume` — relative volumetric correction factor

**Optional columns** (appended to X_base automatically when present in downloaded data):

| Column | Derived from | Requires in query |
|---|---|---|
| `weight_class_ratio`, `weight_above_min` | `label_min_weight_lb` | `label_min_weight_lb` |
| `max_suggested_weight_lb`, `min_suggested_weight_lb` | Direct | Same columns |
| `zip3_from` | First 3 digits of `zip_code_from` | `zip_code_from` |
| `state_from` | Direct | `state_from` |

**Output**: Binary SOYO prediction + probability score

**Model**: Configurable via `M2_PARAMS["architecture"]`; class weighting via `build_sample_weights()` (editable by agent)

---

### Threshold Tuning

The classification threshold is swept from 0.10 to 0.90 per fold to find the value that maximises F1 on the SOYO class. The sweep is performed on the **validation split**; the best threshold is then applied to the **held-out test split** to produce the fold's `val_metric`. Threshold and test evaluation never share the same data.

---

## Data Preparation

`prepare.py` runs once and outputs `prepared_data.pkl`. It:

1. Loads and concatenates all `data/scan_data_*.parquet` files
2. Casts numeric columns to `float32`
3. Derives the target variable using the three physical thresholds (volume, single dimension, weight) — `carrier_billing_account` is not used as a label signal; voluntary SOYO rows (within thresholds, billing=`'SOYO'`) are labeled 1 (fits)
4. Engineers base features (all listing-time, pre-computed for all three approaches):
   - **Seller volumetric**: `seller_volume`, `seller_girth`, `seller_max_dim`
   - **DIM weight**: `seller_dim_wt = seller_volume / 139`, `seller_dim_wt_ratio = seller_dim_wt / label_weight_lb`
   - **Threshold proximity** (signed distance from each SOYO rule — negative = already exceeds at listing time): `margin_to_max_dim`, `margin_to_volume`, `margin_to_weight_oz`
   - **Hard SOYO flags**: `seller_exceeds_max_dim`, `seller_exceeds_volume` (binary; package is deterministic SOYO regardless of M1 correction)
   - **Label dims**: `label_length/width/height` 0-filled when absent; `has_label_dims` indicator (1.0 / 0.0); `label_volume`, `label_girth`
   - **Optional** (activated when columns are present in the downloaded data): `weight_class_ratio`, `weight_above_min` (from `label_min_weight_lb`); `zip3_from` (from `zip_code_from`); `state_from`
5. Cleans rows — two filters applied sequentially:
   - **Null drop** (~1,200 rows): drops rows missing any required non-null column (`seller_input_*`, `scan_*`, `label_weight_lb`, categorical cols). Rows with null `label_length/width/height` are **kept** and handled via 0-fill + `has_label_dims`.
   - **Positive filter**: drops rows where any seller or scan dimension is zero or negative. The current download query uses `LEAST(...) > 0`, so 0 rows are dropped in practice. This filter remains as a safety net if the data is re-downloaded with a looser query.
6. Saves raw categorical strings separately for per-fold re-encoding; global `OrdinalEncoder` is saved in the artifact for inspection only — **actual encoding happens per fold inside `train.py`** to prevent leakage
7. Builds feature matrices:
   - `X_m1` (7 cols): M1 regression inputs — seller dims + weight + shipping metadata
   - `X_base` (23 cols on current data, more with optional cols): all listing-time features shared across all three approaches. Approach A uses it directly; Approach C appends M1 predictions per fold inside `train.py`. Includes `soyo_thresholds` dict in artifact for Approach B's deterministic threshold check.
8. Generates **locked Stratified 5-Fold indices** — each fold splits into train (~64%) / val (~16%) / test (~20%); indices are frozen for the entire experiment run
9. Saves everything to `prepared_data.pkl`

```bash
.venv/bin/python prepare.py
```

---

## Running an Experiment

```bash
# One-time data prep (if prepared_data.pkl doesn't exist yet)
.venv/bin/python prepare.py

# Run a single training experiment
.venv/bin/python train.py > run.log 2>&1

# Check results
grep "^val_metric:\|^  CV" run.log
```

`train.py` outputs fold-level logs then a summary:

```
  fold 1/5  oversized-F1=0.5624  threshold=0.20
  fold 2/5  oversized-F1=0.5686  threshold=0.18
  fold 3/5  oversized-F1=0.5416  threshold=0.21
  fold 4/5  oversized-F1=0.5468  threshold=0.19
  fold 5/5  oversized-F1=0.5000  threshold=0.21

  CV oversized-F1: 0.5439 ± 0.0241
val_metric: 0.543880
```

---

## What the Agent Can Change

Only the `BEGIN EXPERIMENT … END EXPERIMENT` block in `train.py`. Full list of levers (see `program.md` for param templates and detailed notes):

| Lever | Type | Effect |
|---|---|---|
| `M1_PARAMS` | dict | Hyperparameters for M1 regressor. Must include `"architecture"` key. |
| `M2_PARAMS` | dict | Hyperparameters for M2 classifier. Must include `"architecture"` key. |
| `"architecture"` key | string (inside M1/M2_PARAMS) | Switches model library: `"xgb"`, `"lgbm"`, `"rf"`, `"lr"`, `"svm"`, `"mlp"`, `"catboost"`. See `model_*.py` for library-appropriate param templates. When switching, replace ALL other keys — XGBoost-specific keys error in sklearn/LightGBM. |
| `M1_TARGET` | string | `"absolute"` (default): M1 predicts scan dims directly. `"delta"`: M1 predicts `(scan_dim − seller_dim)`; seller dims are added back post-prediction. Try delta when seller dims are already close to scan dims. |
| `build_sample_weights(y_cl_tr)` | function | Per-sample weights for M2 fit. Return `float32` array or `None` for uniform. Do NOT combine with model-native flags (`scale_pos_weight`, `is_unbalance`, `class_weight`) — imbalance correction would be applied twice. Not supported by `"svm"` and `"mlp"` architectures — use `resample_training()` instead. |
| `extra_features(X_base, pred_dims, base_names)` | function | Engineers additional M2 features from M1 predictions + listing-time features. Always use `idx = {name: i for i, name in enumerate(base_names)}` for column lookups. Return `np.hstack([X_base, new_cols])` with `new_cols` cast to `float32`. |
| `resample_training(X_tr, y_cl_tr)` | function | Resamples training data before M2 fit. Default: no-op. Use `undersample_majority` or `smote_oversample` from `resample_strategies.py`. Applied after `extra_features()`, before `build_sample_weights()`. If resampling balances classes, return `None` from `build_sample_weights()` to avoid double-counting. |

The folds, feature matrices, and target definitions are all frozen in `prepared_data.pkl` — the agent cannot change what it trains on, only how it trains.

---

## Experiment Tracking

| File | Purpose |
|---|---|
| `results.tsv` | Tab-separated log of every experiment (commit, val_metric, status, description) |
| `agent_thoughts.md` | Agent's hypothesis log — written before and after each run |
| `run.log` | Stdout/stderr from the most recent `train.py` run |

---

## Memory & Performance Constraints

- **Hardware**: MacBook Air M2, 16 GB unified memory; XGBoost runs on CPU
- **Time budget**: < 10 minutes per training run (< 12 minutes total including overhead)
- **Memory**: New `float32` scalar features cost ~1 MB each at 250k rows — safe. Avoid one-hot encoding high-cardinality columns or dense pairwise interaction matrices.
