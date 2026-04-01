# Porting Autoresearch to Your Problem

A guide for ML engineers, data scientists, QA analysts, BI analysts, and data engineers who want to run autonomous experimentation on their own problems.

---

## Table of Contents

1. [What Is Autoresearch?](#1-what-is-autoresearch)
2. [Core Concepts to Internalize First](#2-core-concepts-to-internalize-first)
3. [Anatomy of the Framework Files](#3-anatomy-of-the-framework-files)
4. [Step-by-Step Porting Guide](#4-step-by-step-porting-guide)
5. [Designing a Good Hypothesis Backlog](#5-designing-a-good-hypothesis-backlog)
6. [Branching Strategy and Running Experiments](#6-branching-strategy-and-running-experiments)
7. [Interpreting Results](#7-interpreting-results)
8. [Beyond Model Training — Autonomous Analysis and Reporting](#8-beyond-model-training--autonomous-analysis-and-reporting)
9. [How This Applies to Your Role](#9-how-this-applies-to-your-role)
10. [Adapting for Non-Tabular Problems](#10-adapting-for-non-tabular-problems)
11. [Common Pitfalls](#11-common-pitfalls)
12. [Checklist: Am I Ready to Run?](#12-checklist-am-i-ready-to-run)

---

## 1. What Is Autoresearch?

Autoresearch is an autonomous experimentation framework inspired by Andrej Karpathy's idea of giving an AI agent a real training loop and letting it iterate. The agent wakes up to a log of past experiments, formulates a hypothesis, tries it, measures whether the result improved, keeps the change if it did, reverts if it didn't, and repeats — all without human intervention.

This repo adapts that concept for tabular machine learning. The original formulation targeted LLM training on GPUs. This version targets structured data problems on a MacBook, but the loop is identical.

**The core loop in plain English:**

```
1. Read the history of what has been tried
2. Pick the next hypothesis that hasn't been tried and isn't on the blocklist
3. Modify the one mutable file
4. Commit the change
5. Run the experiment
6. Parse the single output metric
7. If it improved: log it as "keep"
8. If it didn't: revert the file, log it as "discard"
9. Repeat until a stopping condition is triggered
10. Write a summary report
```

The ML parts of this repo — the XGBoost models, the feature engineering, the resampling strategies — are just one way to fill in steps 3–6. Your domain has hypotheses, measurable outcomes, and things worth iterating on too.

---

## 2. Core Concepts to Internalize First

### The mutable/immutable boundary

The single most important design decision in this framework is that **only one file can be edited during a session**: `train.py`, specifically the block between `# BEGIN EXPERIMENT` and `# END EXPERIMENT`. Every other file is immutable during a run.

This constraint is what makes the loop safe to automate. The agent cannot accidentally break the data pipeline, corrupt the evaluation logic, or change how metrics are computed. If an experiment crashes, the blast radius is limited to the experiment block.

When you port this to your domain, you must decide: what is your equivalent of this mutable block?

### The keep/discard decision

An experiment is **kept** if and only if:

```
new_val_metric >= best_val_metric + SIGMA
```

where `SIGMA = 0.0001` (a small but non-zero threshold). This is deliberate. It means:
- Floating-point noise never registers as improvement
- A tie is treated as a discard
- The bar is low enough that small, genuine gains accumulate over time

When you port this, choose a SIGMA appropriate to your metric's natural variance.

### Git as the undo mechanism

Reverts are not failures — they are a first-class part of the protocol. Every experiment is committed before running. If it doesn't improve, the file is reverted with another commit. This means `git log` on any experiment branch is a complete, self-documenting history of everything that was tried, in order, with reasons.

The commit message convention:
- `experiment: <description>` — a new hypothesis being tested
- `revert: discard <description> (val_metric: X.XXXXXX)` — explicit rollback with the metric recorded
- `docs: <description>` — setup commits, summaries, non-experiment changes

### The `val_metric:` output contract

Whatever your experiment produces, the last line of stdout must always be:

```
val_metric: 0.574397
```

One number. One line. Always last. This is what `eval.py` scrapes. If your run crashes or this line is missing, the experiment is treated as a crash and logged accordingly. Design your training/analysis script around this contract from the start.

### `agent_thoughts.md` as working memory

This file is the agent's long-term memory across an experiment session. It contains:
- The current hypothesis being tested
- A running log of what has been tried and why it was kept or discarded
- A **blocklist** of ideas that failed, so the agent never retries them
- Notes on unexpected behavior or data quirks discovered during the run

The blocklist discipline is critical. Without it, agents will revisit failed ideas, especially after a pivot. When a hypothesis fails, the reason it failed must be written down in `agent_thoughts.md` before moving on.

---

## 3. Anatomy of the Framework Files

### What to keep as-is

These files are domain-agnostic. Port them to your project without modification:

| File | Purpose |
|---|---|
| `eval.py` | Subprocess runner — executes the training script, scrapes `val_metric:`, returns exit code |
| `resample_strategies.py` | SMOTE and undersampling helpers for imbalanced classification |
| `model_xgb.py`, `model_lgbm.py`, `model_rf.py`, `model_lr.py`, `model_svm.py`, `model_mlp.py`, `model_catboost.py` | Hyperparameter templates for 7 model architectures |

### What to adapt

These files have the right structure but contain Mercari-specific logic that needs to be replaced:

| File | What to replace |
|---|---|
| `prepare.py` | Data loading path, feature engineering logic, target derivation, CV strategy |
| `approach_a.py`, `approach_b.py`, `approach_c.py` | Modeling approaches specific to the SOYO prediction problem |
| `approach_control.py` | Your domain's deterministic baseline rule |
| `train.py` (BEGIN/END block) | Hyperparameters, feature engineering, resampling — the agent's workspace |
| `smoke_test.py` | Update to test your approaches × architectures |
| `PROBLEM_DESCRIPTION.md` | Rewrite with your domain context, data schema, target definition |
| `program.md` | Rewrite with your hypothesis backlog, setup instructions, stopping criteria |

### What is generated at runtime (do not commit to main)

| File | Generated by |
|---|---|
| `prepared_data.pkl` | `prepare.py` — locked CV folds, processed features |
| `results.tsv` | Agent — one row per experiment |
| `agent_thoughts.md` | Agent — working memory |
| `run.log` | Training run stdout/stderr |
| `summary_<tag>.md` | Agent — wrap-up report at end of session |

---

## 4. Step-by-Step Porting Guide

### Step 1: Define your problem

Before touching any code, answer these questions in writing (this becomes your `PROBLEM_DESCRIPTION.md`):

- What decision are you trying to make or automate?
- What data do you have? What columns are available at inference time vs. only at training time?
- How do you define a correct prediction? What is the cost of a false positive vs. a false negative?
- What is your single evaluation metric? (one number — not accuracy AND precision AND recall)
- What is your baseline? Can a simple rule, a naive forecast, or a lookup table solve part of the problem?

The baseline question is the most important. In this repo, the control baseline (applying SOYO thresholds deterministically to seller-reported dimensions) scored 0.378 F1. Every ML approach had to beat that to be worth deploying. You need the same anchor.

### Step 2: Write `prepare.py`

This script runs once and produces `prepared_data.pkl`. It must:

1. Load your raw data from wherever it lives (files, database, API)
2. Filter out invalid rows (nulls, out-of-range values, test data)
3. Derive your target column from ground truth — not from proxies
4. Engineer your base feature set — the features every approach will have access to
5. Generate and **freeze** your CV fold indices using a stratified or time-based split
6. Save everything to a single pickle

**The fold-locking rule**: once `prepared_data.pkl` is generated, never re-run `prepare.py` during an experiment session. All experiments must be evaluated on the same folds. If you change the folds mid-session, all prior results become incomparable and the history is worthless.

For time-series data, use time-based splits (no shuffling). For classification with rare events, use stratified k-fold. For regression, standard k-fold is fine.

### Step 3: Define your approaches

You need at minimum:
- **One deterministic baseline** (`approach_control`) — a rule, a lookup, or a naive forecast. This is your floor.
- **One ML approach** — the simplest model that could plausibly improve on the baseline.

Optionally add more approaches that represent different modeling philosophies (e.g., a two-stage pipeline vs. a single model, a regression framing vs. a classification framing).

Each approach must:
- Accept the same `prepared_data.pkl` as input
- Produce the same `val_metric:` output format
- Be runnable in under 20 minutes per full CV run

### Step 4: Scaffold `train.py`

The structure to preserve:

```python
# ── fixed: load data, import approach ──────────────────────────────────────

import pickle, numpy as np
data = pickle.load(open("prepared_data.pkl", "rb"))

# ── BEGIN EXPERIMENT ────────────────────────────────────────────────────────
# Agent edits ONLY between these markers

# ... hyperparameters, feature engineering, resampling go here ...

# ── END EXPERIMENT ──────────────────────────────────────────────────────────

# ── fixed: run CV, print results ───────────────────────────────────────────

# ... CV loop using approach.run_fold() ...

print(f"\nval_metric: {mean_metric:.6f}")   # MUST be the last line
```

The agent never touches anything outside the BEGIN/END markers. The CV loop and metric printing are immutable.

### Step 5: Write `program.md`

This is the agent's instruction manual. It must contain:

1. **Setup steps** — how to verify the environment is ready, how to run the baseline, what the first commit message should be
2. **The experiment loop** — step-by-step instructions matching section 2 above
3. **Your hypothesis backlog** — 8–12 specific, named hypotheses the agent should try in order (see section 5)
4. **Stopping criteria** — when to stop, when to pivot, when to ask a human
5. **The wrap-up protocol** — what the `summary_*.md` should contain and how to generate it

Be specific. Vague instructions produce vague experiments. "Try different hyperparameters" is not a hypothesis. "Increase M2 max_depth from 6 to 8 and reduce learning_rate from 0.05 to 0.025 to test whether a slower, deeper learner better captures minority-class patterns" is a hypothesis.

### Step 6: Run the smoke test

Before handing control to an agent, verify every approach × architecture combination runs without crashing:

```bash
.venv/bin/python smoke_test.py
```

Any crash here means the framework isn't ready. Fix it before the agent session starts. Time spent debugging during an automated session is wasted experiment budget.

### Step 7: Initialize the experiment branch

```bash
git checkout autoresearch_demo
git checkout -b autoresearch/$(date +%b%d-%H%M | tr '[:upper:]' '[:lower:]')
# e.g., autoresearch/apr01-1430

# Initialize tracking files
echo -e "run_id\tcommit\tapproach\tval_metric\tstatus\tdescription" > results.tsv
touch agent_thoughts.md

git add results.tsv agent_thoughts.md
git commit -m "docs: initialize experiment session $(date +%Y-%m-%d)"
```

---

## 5. Designing a Good Hypothesis Backlog

The hypothesis backlog in `program.md` is what separates an autonomous agent from a random search. Without it, the agent either stalls (no ideas) or thrashes (retrying variations of the same failed idea).

### What makes a good hypothesis

A good hypothesis is:
- **Specific**: names the exact change to make and the exact parameter or feature involved
- **Motivated**: explains why this change might help, based on known properties of the data or model
- **Bounded**: can be tested in a single experiment with a clear keep/discard outcome
- **Novel**: not a variation of something already on the blocklist

### Categories to cover

Aim for a backlog that spans at least three categories:

| Category | Examples |
|---|---|
| Feature engineering | Add a ratio feature, log-transform a skewed column, create a threshold proximity margin |
| Hyperparameter tuning | Increase tree depth, reduce learning rate, change regularization strength |
| Architecture swap | Switch from XGBoost to LightGBM, try a linear model as a sanity check |
| Resampling/weighting | Try SMOTE, adjust class weights, use inverse-frequency sample weights |
| Problem formulation | Change from absolute prediction to delta prediction, recalibrate decision thresholds |

The last category — problem formulation — is often the most powerful and the most overlooked. In the `autoresearch/mar30-1043` run, threshold calibration (a problem formulation change) accounted for 73% of the total improvement. No amount of hyperparameter tuning would have found that.

### Example backlog structure (from `program.md` in this repo)

```
Hypothesis 1: Add M1-corrected dimensional weight ratio as a feature
  - Compute: pred_volume / 139, compare to label_weight_lb
  - Motivation: DIM weight billing is the primary SOYO trigger, M1 predictions should improve it

Hypothesis 2: Carrier-specific correction ratios
  - Compute: pred_dim / seller_dim per axis, split by carrier
  - Motivation: UPS, USPS, FedEx measure differently; correction factor varies by carrier

Hypothesis 3: Scale_pos_weight + gamma tuning
  - Set scale_pos_weight = natural class ratio (~601), gamma = 0.1
  - Motivation: XGBoost's built-in asymmetric cost vs. manual sample weights

... (12 hypotheses total)
```

### The blocklist rule

After any discard, the agent must add an entry to `agent_thoughts.md`:

```
BLOCKED: M1 max_depth=8 — deeper M1 did not improve OOF predictions,
         likely overfitting to fold-specific noise. Do not retry depth > 7.
```

The blocklist is the agent's immune system. It prevents re-running experiments that have already been falsified.

---

## 6. Branching Strategy and Running Experiments

### One branch per session

Each autonomous experiment session gets its own branch created from `autoresearch_demo`:

```
master
  └── autoresearch_demo   (stable starting point, human-maintained)
        ├── autoresearch/mar26        (session 1)
        ├── autoresearch/mar27        (session 2)
        ├── autoresearch/mar27-1557   (session 3, same day different time)
        └── autoresearch/apr01-1430   (your new session)
```

`autoresearch_demo` is never committed to during a session. It stays clean. Sessions branch off it and accumulate their own commit history.

### Why this matters

- You can compare any two sessions by diffing their `results.tsv` files
- You can cherry-pick kept changes from one session into another
- Rolling back an entire failed session is `git branch -D autoresearch/<tag>` — no damage to anything else
- The commit log on each branch is a complete audit trail: every hypothesis, every metric, every revert

### Running an experiment

```bash
# Run the training script, capture all output
.venv/bin/python train.py > run.log 2>&1

# Parse the metric
grep "^val_metric:" run.log
```

Never run the training script without redirecting to `run.log`. stdout pollution (progress bars, debug prints) will break the metric parser.

### Reading across branches

To compare best results across all sessions:

```bash
for branch in $(git branch | grep autoresearch/); do
    tag=$(echo $branch | sed 's|autoresearch/||')
    best=$(git show $branch:results.tsv 2>/dev/null | \
           awk -F'\t' 'NR>1 && $4!="" {print $4}' | \
           sort -n | tail -1)
    echo "$tag: $best"
done
```

---

## 7. Interpreting Results

### The `results.tsv` log

Every experiment — kept or discarded — gets a row:

```
run_id  commit   approach    val_metric  status   description
1       73f0c5a  approach_c  0.570925    keep     baseline
2       cc53dca  approach_c  0.571055    keep     add seller_dim_wt, pred_dim_wt
3       39b0988  approach_c  0.568120    discard  M1 colsample_bytree=0.6
4       3c1378d  approach_c  0.571092    keep     carrier correction ratios
...
```

Key things to look for:
- **Discard streaks**: 5 consecutive discards is a signal to pivot strategy; 10 is a stopping signal
- **Delta per kept experiment**: are improvements accelerating or decelerating? Deceleration signals convergence.
- **Status distribution**: a healthy session keeps ~25–35% of experiments. Much lower means the hypothesis backlog needs rethinking.

### The `summary_*.md` report

At the end of each session the agent generates a summary. From `autoresearch/mar26`:

| Metric | Value |
|---|---|
| Baseline val_metric | 0.570925 |
| Best val_metric | 0.574397 |
| Absolute improvement | +0.003472 |
| Total experiments | 37 |
| Kept | 11 (30%) |
| Discarded | 26 (70%) |

The summary also contains the final model config (exact hyperparameters, feature list), a contribution breakdown (which changes drove the most improvement), and a full kept/discard log.

### What the numbers actually mean

From the `autoresearch/mar30-1043` session, the contribution breakdown was:

| Change | Contribution |
|---|---|
| Threshold calibration | +0.277510 (73.6% of gain) |
| M1 target: delta mode | +0.025024 (6.6%) |
| Architecture: XGB → LGBM | +0.020469 (5.4%) |
| M1 capacity increase | +0.016765 (4.4%) |

This is the most important output of the framework: not just "the model improved," but *why* and *by how much*. It tells you where to invest in the next session.

---

## 8. Beyond Model Training — Autonomous Analysis and Reporting

The experiment loop does not require a machine learning model. The minimal requirements are:

- A dataset or data stream
- A hypothesis about the data
- A way to produce one comparable number at the end
- Something to write down

For analysis tasks, "keep/discard" becomes "finding worth reporting / not significant enough." The agent still commits, measures, and logs — it just produces insights instead of model weights.

### Types of analysis the loop handles well

**Exploratory Data Analysis (EDA)**

The agent iterates through hypotheses about the data: distributions, correlations, outliers, missing value patterns, cardinality, skew. Each iteration produces a statistic. The agent logs it in `agent_thoughts.md` if it clears the significance threshold and discards it if not. The final output is an EDA report containing only the findings that cleared the bar — no boilerplate, no obvious observations.

The `val_metric` for EDA could be effect size (Cohen's d, Cramér's V), information gain, or a custom "surprisingness" score. The agent keeps a finding if it is both statistically significant and practically large enough to matter.

**Slice-and-Dice / Segmentation Analysis**

Hypothesis: "Does the target metric differ significantly across carrier, shipping class, or seller tier?"

The agent splits the data by each candidate dimension, computes the target metric per segment, and flags segments where the gap exceeds a threshold (e.g., 2× the global rate at minimum sample size). It keeps the finding if the segment is large enough to matter and the effect is real.

This is what BI analysts do manually in Looker or Tableau. Autoresearch automates the iteration across dozens of dimensions and produces a ranked table of the most meaningful segments.

**Statistical Hypothesis Testing**

The agent runs a battery of tests (chi-square, Mann-Whitney U, t-test, correlation tests) against candidate variables, applying multiple-testing correction (Bonferroni or Benjamini-Hochberg). The `val_metric` is the count of variables with a corrected p-value below threshold AND effect size above minimum.

The multiple-testing correction must be specified in `program.md` as a constraint. Without it, the agent will find spurious associations and keep them.

**Distribution Drift / Data Quality Monitoring**

Periodic analysis: compare today's data distribution to a reference window. The `val_metric` is a drift score — KL divergence, Population Stability Index (PSI), or percentage of records failing validation rules. The agent flags columns where drift exceeds the threshold and notes them in the report.

For data engineering teams, this maps directly onto dbt test runs and pipeline quality monitoring. The branching convention (`autoresearch/<date>`) naturally creates a time series of drift measurements you can track across branches.

**Feature Importance and Contribution Analysis**

After a model is trained, the agent iterates through SHAP-based or permutation-based importance analysis. Each iteration asks: "does removing this feature group hurt performance?" Output: a ranked feature contribution report showing which features actually drove the model's predictions, not just which ones correlated with the target.

### Auto-generated reports

Every session already produces a `summary_*.md`. For analysis-focused sessions, extend this format to include:

**Executive summary** (one paragraph, plain English)
> "After testing 23 segmentation hypotheses across 8 dimensions, we found that carrier type and package volume tier together explain 71% of the SOYO variance. Packages declared under 500 in³ by volume but flagged as large by carrier are 4× more likely to trigger SOYO. All other segments tested showed no statistically significant deviation from the global rate."

**Metric snapshot** — current state vs. reference period or baseline

**Key findings table** — each finding with: hypothesis tested, evidence, magnitude, status (kept/discarded)

**What did not pan out** — the discard log. This is equally important. Knowing that "seller height alone is not predictive after controlling for volume" prevents colleagues from re-investigating the same dead end.

**Data caveats** — sample size limitations, coverage gaps, known data quality issues discovered during the run

**Recommended next steps** — what hypotheses remain untested and why they might matter

### Scheduling continuous analysis

Once the loop works on demand, run it on a schedule:

- **Nightly**: EDA on yesterday's new data, flag distribution shifts, append to a rolling report
- **Weekly**: re-run the full experiment loop on the latest data snapshot, compare best `val_metric` to last week
- **Per-release**: analysis on the new data slice corresponding to the release, generate a before/after comparison

The branching convention handles this naturally. `autoresearch/apr01-0900` and `autoresearch/apr08-0900` are two weekly runs you can compare by diffing their `results.tsv` files directly.

---

## 9. How This Applies to Your Role

The experiment loop is domain-agnostic. The following translation table shows what each autoresearch concept means in your domain:

| Autoresearch concept | ML (this repo) | QA | Business Intelligence | Data Engineering |
|---|---|---|---|---|
| `val_metric` | F1 of minority class | defect detection rate at fixed budget | forecast MAPE or anomaly precision | pipeline latency or data quality score |
| Baseline | deterministic threshold rule | current manual test selection | naive last-period forecast | current production pipeline config |
| Experiment block | hyperparameters + features | test selection weights, defect predictors | aggregation logic, anomaly thresholds | batch sizes, partition keys, schema choices |
| `prepare.py` | Parquet → locked CV folds | test history + code change metadata | warehouse pull → train/eval time windows | pipeline logs → quality metrics |
| Keep/discard decision | F1 improved ≥ 0.0001 | detection rate improved at same budget | MAPE reduced or anomaly F1 improved | latency or cost improved |
| `agent_thoughts.md` | hypothesis log + blocklist | failed test strategies + reasons | failed segment hypotheses | failed config changes + side effects |
| `summary_*.md` | final model config + improvement history | test coverage report by risk tier | segment deviation report + anomaly log | pipeline optimization history + cost savings |

### QA

**What you would iterate on**: predicting which test cases are most likely to catch a defect given a specific code diff. Your experiment block tunes feature weights (file churn, module complexity, historical failure rate per module), model type, and the decision threshold for "flag this test."

**Your baseline**: your current test prioritization heuristic, or "run all tests" with the pass rate as the floor.

**Your `val_metric`**: defect detection rate at a fixed test budget — for example, "catch X% of bugs running only Y% of the test suite." This is a single number: the detection rate at a fixed coverage level.

**Key parallel to this repo**: the `autoresearch/mar30-1043` run showed that threshold calibration (a problem formulation change) was 73% of the total improvement — not the ML model itself. QA has the same dynamic: the cutoff for "flag this test as high-risk" often matters more than the predictor behind it. Start by calibrating your threshold before tuning your model.

**What stays the same**: all of it — `eval.py`, the git branching convention, `agent_thoughts.md`, `results.tsv`.

### Business Intelligence

**What you would iterate on**: forecasting models (demand, GMV, churn), anomaly detection sensitivity, or attribution model weights. BI hypotheses often look like "what if I seasonally adjust this metric differently" or "what if I weight recent data more heavily" — these are feature engineering hypotheses expressed in pandas or SQL rather than Python model parameters.

**Your baseline**: last-period naive forecast, or the current dashboard definition. Before any ML, your control must be a number a stakeholder recognizes.

**Your `val_metric`**: MAPE for forecasting, precision/recall of anomaly flags, lift over random for attribution. Pick one. Multi-metric optimization defeats the keep/discard mechanism.

**Your `prepare.py`**: a warehouse query (BigQuery, Snowflake, Redshift) that pulls historical data, creates train/eval time windows, and freezes them. The same fold-locking principle applies: your time windows must be fixed before the session starts.

**Critical constraint**: your eval windows must be strictly time-ordered with no leakage of future data into training. This is the BI equivalent of the fold-locking rule. A model trained on data that includes the eval period's outcome will show inflated metrics that never reproduce in production.

**What stays the same**: `eval.py`, branching convention, `results.tsv`, stopping criteria.

### Data Engineering

**What you would iterate on**: pipeline configuration (batch sizes, parallelism, partition keys, caching strategies), or data quality models that predict which records will fail validation downstream before they reach a consumer.

**Your baseline**: current production pipeline config as measured on a representative benchmark workload. Run it first, record the `val_metric` (latency in seconds, cost in dollars, or quality pass rate as a float), and treat it as your control.

**Your `val_metric`**: end-to-end pipeline latency, processing cost, or data quality pass rate — whichever your team cares most about. For cost, normalize to a per-record or per-GB number so it is comparable across data volume changes.

**Natural fit**: DE teams already use git branching and infrastructure-as-code. The autoresearch branching convention (`autoresearch/<date-time>`) maps directly to feature branches for pipeline configuration changes. The `results.tsv` experiment log is your A/B testing history for infrastructure.

**The agent's mutable file**: instead of `train.py`, the agent edits a configuration file, a dbt model, or an Airflow DAG parameter block — same constrained-mutable-file discipline, different domain.

**Critical warning**: pipeline experiments can have side effects — writing to shared tables, consuming quotas, triggering downstream jobs. Establish a sandbox environment or dry-run mode before running an automated session. The agent must never write to production systems during experimentation.

---

## 10. Adapting for Non-Tabular Problems

The original autoresearch repo (Karpathy-style, NVIDIA GPU) targeted LLM pre-training. This fork targets tabular ML on a MacBook. Both use the same loop. The loop does not care about the modality.

### What changes per domain

| Component | Tabular ML (this repo) | NLP / LLM | Computer Vision | Time-Series |
|---|---|---|---|---|
| `prepare.py` | Parquet → feature matrix, locked folds | tokenize corpus, split by document | image loading, train/val/test split | time-ordered windows, no shuffle |
| `approach_*.py` | XGBoost/LightGBM pipelines | fine-tuning loops, prompt templates | CNN/ViT training loops | ARIMA, Prophet, LSTM |
| Experiment block | hyperparameters, feature engineering | learning rate, context length, prompt structure | augmentation strategy, architecture depth | lag features, differencing, seasonality |
| `val_metric` | F1, AUC, RMSE | perplexity, BLEU, task accuracy | top-1 accuracy, mAP | MAPE, SMAPE, MAE |
| Runtime per fold | 2–10 minutes (M2, 250k rows) | 30–120 minutes (GPU, depends on model size) | 5–60 minutes (GPU, depends on dataset) | 1–5 minutes (usually fast) |

### What must stay the same regardless of domain

Two constraints are non-negotiable:

1. **The experiment produces exactly one comparable number at the end.** No dashboards, no multi-metric tables, no "it depends." One float on the last line of stdout.

2. **That number is computed on held-out data the experiment never touched during training or tuning.** For tabular data this is the CV fold. For NLP it is the held-out eval set. For time-series it is the out-of-sample forecast window. For CV it is the validation split. If the eval metric can see training data, the keep/discard logic is corrupt.

Everything else — the model, the features, the loss function, the architecture — is flexible.

### Scaling the time budget

The 20-minute timeout in `program.md` is calibrated for this repo's workload (~250k rows, 5-fold CV, XGBoost). For larger problems:

- For GPU-based training: set the timeout to 2× your typical training run
- For LLM fine-tuning: consider 1-fold eval during experimentation, full eval only on kept candidates
- For very fast experiments (< 1 minute): lower SIGMA to detect smaller real improvements

---

## 11. Common Pitfalls

**Re-splitting folds between experiments**
Generating new fold indices mid-session invalidates all prior results. Every metric becomes incomparable. Run `prepare.py` once, freeze `prepared_data.pkl`, and never touch it again during a session.

**SIGMA too high or too low**
Too high: nothing ever clears the bar, the agent discards everything including real improvements. Too low: noise registers as signal, the agent "improves" by 0.00001 repeatedly and converges nowhere useful. For most tabular problems, 0.0001 is the right order of magnitude. For metrics that naturally vary more (MAPE, RMSE on large-scale targets), scale SIGMA accordingly.

**Agent touching files outside the experiment block**
If the agent edits `prepare.py`, `eval.py`, or an `approach_*.py` file, the eval results become incomparable to prior sessions. Enforce the mutable-file boundary in `program.md` and in your Claude Code permissions (`settings.json`). Treat any edit outside the BEGIN/END markers as a session-terminating error.

**Not writing a blocklist**
Without an explicit blocklist in `agent_thoughts.md`, the agent will revisit failed hypotheses, especially after a pivot. This wastes experiment budget and produces a confusing `results.tsv` history. Every discard must be accompanied by a blocklist entry that states why it failed.

**No real baseline**
"The model scores 0.85 accuracy" is meaningless without knowing that the naive "predict always-majority" baseline scores 0.83. Establish your control baseline as experiment #0 and log it in `results.tsv` before the agent session starts.

**Optimizing the wrong metric**
The choice of `val_metric` encodes your actual objective. Optimizing F1 means you care equally about precision and recall. Optimizing AUC means you care about ranking. Optimizing accuracy on an imbalanced problem means you are measuring nothing useful. Be deliberate about this choice before the session starts — changing the metric mid-session invalidates all prior comparisons.

**Pipeline side effects in DE contexts**
For data engineering experiments: ensure the agent's experiment block only modifies configuration or logic that operates in a sandbox. Writing to shared tables, triggering downstream jobs, or consuming production quotas during experimentation will cause damage that is much harder to roll back than a git revert.

**Stopping too early or too late**
The stopping criteria in `program.md` exist for a reason. Don't override them based on gut feeling. If the agent hits 10 consecutive discards, it has likely exhausted the hypothesis backlog for this session. Starting a new session on a new branch with a fresh backlog is more productive than continuing to mine the same hypothesis space.

---

## 12. Checklist: Am I Ready to Run?

Complete this before starting an agent session:

**Data and environment**
- [ ] `prepared_data.pkl` exists with locked fold indices
- [ ] `prepared_data.pkl` was generated from the correct raw data (not a stale version)
- [ ] All dependencies installed in `.venv/` — `smoke_test.py` passes clean

**Baseline**
- [ ] Control / deterministic baseline runs and produces a `val_metric:` output
- [ ] Baseline metric is recorded — you know the floor you need to beat

**Framework**
- [ ] All approaches pass smoke test (`python smoke_test.py` exits 0)
- [ ] `train.py` BEGIN/END block is set to your starting configuration
- [ ] `eval.py` scrapes your `val_metric:` output correctly

**Instructions and tracking**
- [ ] `program.md` contains a specific hypothesis backlog (8–12 entries minimum)
- [ ] `program.md` contains setup steps, loop instructions, and stopping criteria
- [ ] `PROBLEM_DESCRIPTION.md` is written and accurate
- [ ] `results.tsv` header row exists
- [ ] `agent_thoughts.md` is initialized (empty is fine)

**Branch**
- [ ] Experiment branch created: `autoresearch/<date-time>` off `autoresearch_demo`
- [ ] Branch does not have uncommitted changes
- [ ] Initialization commit made (`results.tsv` + `agent_thoughts.md`)

**Constraints**
- [ ] Agent permissions in `.claude/settings.json` restrict file writes to `train.py`, `agent_thoughts.md`, `results.tsv`, `run.log`, `summary_*.md`
- [ ] No production systems accessible from the experiment environment
- [ ] 20-minute timeout (or your calibrated equivalent) set in `program.md`

If all boxes are checked: start the agent session, point it at `program.md`, and let it run.
