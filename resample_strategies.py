"""
resample_strategies.py — Resampling helpers for class imbalance.

Usage — override approach.resample_training in the experiment block:

    from resample_strategies import undersample_majority
    approach.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)

    from resample_strategies import smote_oversample
    approach.resample_training = smote_oversample   # requires imbalanced-learn

Resampling is applied to (X_tr, y_cl_tr) AFTER feature engineering, BEFORE model fit.
build_sample_weights() still runs on the resampled y — if the strategy already balances
the classes (SMOTE, undersampling to 1:1), consider returning None from
build_sample_weights() to avoid double-counting.

Strategy decision guide (local data: ~320 SOYO per fold out of ~192k training rows)
-------------------------------------------------------------------------------------
Strategy              | Works locally? | Notes
----------------------|----------------|--------------------------------------------
undersample_majority  | Yes ✓          | Pure numpy. Fast. Reduces training set size.
smote_oversample      | Yes ✓          | Requires imbalanced-learn. Adds synthetic
                      |                | minority samples; better with more positives.
adasyn_oversample     | NOT SUPPORTED  | Adaptive SMOTE needs denser minority clusters
                      |                | than available (~320 per fold). Out of scope
                      |                | until full 1.67M dataset is downloaded.
BalancedBagging       | NOT SUPPORTED  | Changes model type — use imblearn directly
                      |                | as the model class. Out of scope here.
"""
import numpy as np


# ── Supported strategies ──────────────────────────────────────────────────────

def undersample_majority(
    X: np.ndarray,
    y: np.ndarray,
    ratio: int = 10,
    random_state: int = 42,
) -> tuple:
    """
    Randomly undersample the majority class to achieve a target ratio.

    Parameters
    ----------
    X            : feature matrix (n, p)
    y            : labels — 0 = minority (SOYO), 1 = majority (fits)
    ratio        : target majority:minority ratio after undersampling (default 10)
    random_state : numpy random seed

    Returns
    -------
    X_rs, y_rs : resampled arrays (shuffled)

    Notes for the agent
    -------------------
    - ratio=10 → 10 majority rows per 1 minority row (601:1 → 10:1).
    - ratio=1  → perfectly balanced (may over-regularise the boundary).
    - No new information is created — the model sees fewer majority examples per epoch.
    - Does not require imbalanced-learn.
    """
    rng = np.random.RandomState(random_state)

    minority_idx = np.where(y == 0)[0]
    majority_idx = np.where(y == 1)[0]

    target_n = len(minority_idx) * ratio
    n_keep   = min(target_n, len(majority_idx))

    chosen_majority = rng.choice(majority_idx, size=n_keep, replace=False)
    all_idx = np.concatenate([minority_idx, chosen_majority])
    rng.shuffle(all_idx)

    return X[all_idx], y[all_idx]


def smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple:
    """
    SMOTE — Synthetic Minority Oversampling Technique.

    Creates synthetic minority-class examples by interpolating between existing ones.

    Parameters
    ----------
    X            : feature matrix (n, p)
    y            : labels — 0 = minority (SOYO), 1 = majority (fits)
    k_neighbors  : number of nearest neighbours used to generate synthetics (default 5)
    random_state : random seed

    Returns
    -------
    X_rs, y_rs : resampled arrays with synthetic minority examples added

    Requires
    --------
    imbalanced-learn: .venv/bin/pip install imbalanced-learn

    Notes for the agent
    -------------------
    - Works with the current ~320 minority examples per fold (k_neighbors=5 is safe).
    - Produces a perfectly balanced output by default (601k minority to match majority).
      Combine with undersample_majority for a moderate balance:
        X, y = undersample_majority(X, y, ratio=20)  # first reduce majority
        X, y = smote_oversample(X, y)                # then oversample minority
    - If combining with build_sample_weights, return None from it — SMOTE already
      balances the training set.
    - Avoid applying SMOTE to categorical features that were ordinal-encoded —
      interpolated values may land between integer codes and be meaningless.
      (All categorical features in X_base are ordinal-encoded; this is a known
      limitation of SMOTE on tabular data with mixed feature types.)
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError(
            "SMOTE requires imbalanced-learn.\n"
            "Install with: .venv/bin/pip install imbalanced-learn"
        )

    n_minority = int((y == 0).sum())
    if n_minority <= k_neighbors:
        raise ValueError(
            f"Not enough minority samples ({n_minority}) for k_neighbors={k_neighbors}. "
            f"Lower k_neighbors or use undersample_majority instead."
        )

    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    return smote.fit_resample(X, y)


# ── Out-of-scope strategies — documented but not implemented ──────────────────

def adasyn_oversample(*args, **kwargs):
    """
    ADASYN — Adaptive Synthetic Sampling.

    OUT OF SCOPE with current data (~320 minority per fold).

    ADASYN focuses synthetic generation on hard-to-classify minority examples by
    estimating local density. With only ~320 positives, the density estimates are
    unreliable and the strategy tends to over-generate near noisy boundary points,
    degrading rather than improving minority recall.

    Revisit when the full 1.67M dataset is downloaded (~870 SOYO per training fold).
    At that point, use:
        from imblearn.over_sampling import ADASYN
        adasyn = ADASYN(random_state=42)
        X_rs, y_rs = adasyn.fit_resample(X, y)
    """
    raise NotImplementedError(
        "ADASYN is out of scope for the current dataset (~320 minority per fold). "
        "Use smote_oversample() or undersample_majority() instead. "
        "Revisit after downloading the full 1.67M row dataset."
    )
