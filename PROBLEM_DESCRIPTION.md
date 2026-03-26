# Mercari Shipping Eligibility Prediction

## What this repo demos

This is a toy example of the **autoresearch** concept applied to a tabular ML problem instead of LLM training. The idea: give an AI agent a real training loop and let it experiment autonomously. It edits code, trains for a few minutes, checks if the metric improved, keeps or discards, and repeats.

The three files that matter:

| File | Role | Editable? |
|---|---|---|
| `prepare.py` | One-time data prep, feature engineering, locked fold generation | No — fixed |
| `train.py` | XGBoost pipeline the agent iterates on | Yes — agent edits this |
| `eval.py` | Immutable judge — runs `train.py` as subprocess, parses `val_metric:` | No — fixed |

The agent's instructions live in `program.md`. Point your agent there and let it go.

---

## Business Problem

Mercari provides a shipping service where sellers use Mercari's carrier contracts (UPS, USPS, FedEx) to ship items to buyers. Eligibility is currently checked **after** the package is scanned by the carrier — oversized packages are only flagged once they are already in the pipeline.

The goal is to predict at **label creation time** whether a package will be eligible for Mercari's shipping service, using only information available before the carrier scans it.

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

The Parquet files contain exactly the 14 columns used by the pipeline:

| Role | Columns | Used by |
|---|---|---|
| Seller-reported dims | `seller_input_length`, `seller_input_width`, `seller_input_height` | M1 input, M2 base features |
| Label dims | `label_length`, `label_width`, `label_height` | M2 base features |
| Weight | `label_weight_lb` | M1 input, M2 base features |
| Shipping metadata | `shipping_class_name`, `service_class`, `carrier` | M1 input, M2 base features (ordinal-encoded) |
| Carrier-scanned dims | `scan_length`, `scan_width`, `scan_height` | Target derivation only — not available at inference |
| Billing account | `carrier_billing_account` | Target derivation only — SOYO rows classified as oversized |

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

```
is_shipped_with_Mercari = True   if  scan_volume ≤ 2,016 in³  AND  scan_girth ≤ 40 in
                                     AND carrier_billing_account ≠ 'SOYO'
                        = False  otherwise  (package is oversized or shipped independently)
```

Where:
- `scan_volume = scan_length × scan_width × scan_height`
- `scan_girth  = scan_length + scan_width + scan_height`
- `carrier_billing_account = 'SOYO'` means the seller shipped on their own, not through Mercari's carrier contract — regardless of package dimensions

Dimension thresholds are the **p92** of the scan dimension distribution. `carrier_billing_account` is normalised to uppercase before comparison. Both conditions are defined and frozen in `prepare.py`.

**Class distribution** (all 300k downloaded rows retained — see Data Preparation for why):
- Fits Mercari (`True`): **90.77%** (272,316)
- Oversized / SOYO (`False`): **9.23%** (27,684)
- Class ratio: ~9.8:1

---

## Optimization Objective

**Maximize the F1-Score of the Oversized class** (`pos_label=0`) averaged across 5 locked stratified folds. This is the `val_metric` printed by `train.py` and parsed by `eval.py`.

The class imbalance means default-threshold classifiers heavily bias toward the majority class. The agent must find features and hyperparameters that improve minority-class discrimination.

---

## Pipeline Architecture

### Model 1 — Dimension Correction (Regression)

Sellers frequently misreport package dimensions. M1 estimates what the carrier will actually scan.

**Input** (all available at label creation time):
- `seller_input_length`, `seller_input_width`, `seller_input_height`
- `label_weight_lb`
- `shipping_class_name`, `service_class`, `carrier` (ordinal-encoded)

**Output**: Predicted `scan_length`, `scan_width`, `scan_height`

**Model**: XGBoost multi-output regressor (one `XGBRegressor` per dimension)

---

### Model 2 — Eligibility Classifier

Given everything known at label creation time — including M1's predicted scan dimensions — predict whether the package fits Mercari's service.

**Input** (pre-computed base features from `prepare.py` + M1 predictions from within the fold):
- Seller dims + derived: `seller_volume`, `seller_girth`, `seller_max_dim`
- Label dims + derived: `label_volume`, `label_girth`, `has_label_dims`
  - `label_length/width/height` and their derivatives are 0-filled when absent in the source data
  - `has_label_dims` (1.0 / 0.0) is the explicit indicator of whether label dims were recorded
- M1 predicted scan dims (added in `extra_features()` inside `train.py`)
- `label_weight_lb`, `shipping_class_name`, `service_class`, `carrier`

**Output**: Binary prediction + probability score

**Model**: XGBoost classifier; class weighting via `build_sample_weights()` (editable by agent)

---

### Threshold Tuning

The classification threshold is swept from 0.10 to 0.90 per fold to find the value that maximises F1 on the oversized class. The sweep is performed on the **validation split**; the best threshold is then applied to the **held-out test split** to produce the fold's `val_metric`. Threshold and test evaluation never share the same data.

---

## Data Preparation

`prepare.py` runs once and outputs `prepared_data.pkl`. It:

1. Loads and concatenates all `data/scan_data_*.parquet` files
2. Casts numeric columns to `float32`
3. Derives the target variable — packages exceeding the p92 dimension thresholds **or** with `carrier_billing_account = 'SOYO'` (case-insensitive) are labelled oversized
4. Engineers base features: `seller_volume`, `seller_girth`, `seller_max_dim`; `has_label_dims` indicator (1.0 / 0.0); `label_length/width/height` filled with 0 when absent; `label_volume`, `label_girth`
5. Cleans rows — two filters applied sequentially:
   - **Null drop** (~1,200 rows): drops rows missing any required non-null column (`seller_input_*`, `scan_*`, `label_weight_lb`, categorical cols). Rows with null `label_length/width/height` are **kept** and handled via 0-fill + `has_label_dims`.
   - **Positive filter** (~166,000 rows): drops rows where any seller or scan dimension is zero or negative. The SQL download query only required `GREATEST(all six dims) > 0` — so rows where scan dims are valid but the seller entered 0 for all three dimensions pass the download filter but are dropped here. These rows are unusable for M1 (no seller input to correct).
   - **Net result**: 300k downloaded → 132k retained (44%). The dropped rows are not a data quality problem — they represent sellers who submitted labels without entering package dimensions.
6. Saves raw categorical strings separately for per-fold re-encoding; global `OrdinalEncoder` is saved in the artifact for inspection only — **actual encoding happens per fold inside `train.py`** to prevent leakage
7. Builds feature matrices `X_m1` (M1 inputs) and `X_base` (M2 base inputs, excluding M1-predicted columns)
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

Only the `BEGIN EXPERIMENT … END EXPERIMENT` block in `train.py`:

- `M1_PARAMS` — XGBoost hyperparameters for the dimension correction regressor
- `M2_PARAMS` — XGBoost hyperparameters for the eligibility classifier
- `build_sample_weights()` — per-sample class weighting strategy for M2 training (default: inverse-frequency upweighting of the oversized class)
- `extra_features()` — adds engineered features to M2's input beyond the base set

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
