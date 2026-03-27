"""
smoke_test.py — End-to-end pipeline smoke tests.

Tests every approach × architecture combination using minimal model params
(n_estimators=5, etc.) to verify correctness without full CV runtime.
Skips architectures whose dependencies are not installed (catboost, imblearn).

Usage:
    .venv/bin/python smoke_test.py
    .venv/bin/python smoke_test.py 2>&1 | tee smoke_test.log

Sections
--------
1. Module imports
2. _build_model instantiation (all architectures × regressor/classifier)
3. approach_control (deterministic baseline)
4. approach_a × available architectures
5. approach_b × available architectures
6. approach_c × available architectures
7. approach_c + resample_training (undersample_majority)
8. eval.py subprocess (runs train.py once at full speed — slowest section)
"""
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")

# ── Result tracking ────────────────────────────────────────────────────────────
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
_results = []


def record(name, status, detail=""):
    icon = "✓" if status == PASS else ("·" if status == SKIP else "✗")
    line = f"  [{icon}] {name}"
    if detail:
        line += f"  —  {detail}"
    print(line, flush=True)
    _results.append((name, status, detail))


def run_cv(approach_obj, label):
    """Call approach_obj.run_cv(), record result."""
    try:
        f1 = approach_obj.run_cv()
        record(label, PASS, f"CV F1={f1:.4f}")
    except ImportError as e:
        record(label, SKIP, f"missing dep — {e}")
    except Exception:
        last = traceback.format_exc().strip().splitlines()[-1]
        record(label, FAIL, last)


# ── Minimal params per architecture (fast — for smoke testing only) ─────────
FAST = {
    "xgb": dict(
        architecture="xgb", n_estimators=5, max_depth=3,
        n_jobs=1, verbosity=0, device="cpu", random_state=42,
    ),
    "xgb_clf": dict(
        architecture="xgb", n_estimators=5, max_depth=3,
        eval_metric="logloss", n_jobs=1, verbosity=0, device="cpu", random_state=42,
    ),
    "lgbm": dict(
        architecture="lgbm", n_estimators=5, num_leaves=7,
        n_jobs=1, verbose=-1, random_state=42,
    ),
    "lgbm_clf": dict(
        architecture="lgbm", n_estimators=5, num_leaves=7,
        is_unbalance=True, n_jobs=1, verbose=-1, random_state=42,
    ),
    "rf": dict(
        architecture="rf", n_estimators=5, max_depth=3,
        n_jobs=1, random_state=42,
    ),
    "rf_clf": dict(
        architecture="rf", n_estimators=5, max_depth=3,
        class_weight="balanced_subsample", n_jobs=1, random_state=42,
    ),
    "lr": dict(architecture="lr"),
    "lr_clf": dict(architecture="lr", class_weight="balanced"),
    "svm": dict(architecture="svm", max_iter=200),
    "svm_clf": dict(architecture="svm", max_iter=200,
                    class_weight="balanced", dual=False, calibration_cv=2),
    "mlp": dict(
        architecture="mlp", hidden_layer_sizes=(8,),
        max_iter=20, early_stopping=False, random_state=42,
    ),
    "catboost": dict(architecture="catboost", iterations=5, verbose=0),
}

# Pairs of (arch_name, m1_params, m2/clf_params)
ARCH_PAIRS = [
    ("xgb",  FAST["xgb"],  FAST["xgb_clf"]),
    ("lgbm", FAST["lgbm"], FAST["lgbm_clf"]),
    ("rf",   FAST["rf"],   FAST["rf_clf"]),
    ("lr",   FAST["lr"],   FAST["lr_clf"]),
    ("svm",  FAST["svm"],  FAST["svm_clf"]),
    ("mlp",  FAST["mlp"],  FAST["mlp"]),
    ("catboost", FAST["catboost"], FAST["catboost"]),
]


# ══════════════════════════════════════════════════════════════════════════════
# 1. Module imports
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 1. Module imports ────────────────────────────────────────────────────")

_import_targets = [
    "prepare",
    "approach_control",
    "approach_a",
    "approach_b",
    "approach_c",
    "model_xgb",
    "model_lgbm",
    "model_rf",
    "model_lr",
    "model_svm",
    "model_mlp",
    "model_catboost",
    "resample_strategies",
    "_catboost_compat",
]

_mods = {}
for _name in _import_targets:
    try:
        _mods[_name] = __import__(_name)
        record(f"import {_name}", PASS)
    except ImportError as e:
        record(f"import {_name}", SKIP, str(e))
    except Exception as e:
        record(f"import {_name}", FAIL, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# 2. _build_model instantiation — all architectures × regressor / classifier
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 2. _build_model instantiation ────────────────────────────────────────")

from approach_c import Approach as _CA  # noqa: E402
_builder = _CA()

_build_cases = [
    ("xgb",      FAST["xgb"],      "regressor"),
    ("xgb",      FAST["xgb_clf"],  "classifier"),
    ("lgbm",     FAST["lgbm"],     "regressor"),
    ("lgbm",     FAST["lgbm_clf"], "classifier"),
    ("rf",       FAST["rf"],       "regressor"),
    ("rf",       FAST["rf_clf"],   "classifier"),
    ("lr",       FAST["lr"],       "regressor"),
    ("lr",       FAST["lr_clf"],   "classifier"),
    ("svm",      FAST["svm"],      "regressor"),
    ("svm",      FAST["svm_clf"],  "classifier"),
    ("mlp",      FAST["mlp"],      "regressor"),
    ("mlp",      FAST["mlp"],      "classifier"),
    ("catboost", FAST["catboost"], "regressor"),
    ("catboost", FAST["catboost"], "classifier"),
]

for _arch, _p, _mode in _build_cases:
    _label = f"_build_model({_arch!r}, {_mode!r})"
    try:
        _m = _builder._build_model(_p, mode=_mode)
        record(_label, PASS, type(_m).__name__)
    except ImportError as e:
        record(_label, SKIP, f"missing dep — {e}")
    except Exception as e:
        record(_label, FAIL, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# 3. approach_control
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 3. approach_control (deterministic baseline) ─────────────────────────")

from approach_control import approach as _ap_ctrl  # noqa: E402
run_cv(_ap_ctrl, "approach_control")


# ══════════════════════════════════════════════════════════════════════════════
# 4. approach_a × architectures
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 4. approach_a × architectures ────────────────────────────────────────")

from approach_a import Approach as _AA  # noqa: E402

for _arch, _m1p, _clf_p in ARCH_PAIRS:
    _ap = _AA()
    _ap.CLASSIFIER_PARAMS = _clf_p
    # MLP: no sample_weight — disable build_sample_weights to avoid double warning
    if _arch == "mlp":
        _ap.build_sample_weights = lambda y: None
    run_cv(_ap, f"approach_a  arch={_arch}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. approach_b × architectures
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 5. approach_b × architectures ────────────────────────────────────────")

from approach_b import Approach as _BA  # noqa: E402

for _arch, _m1p, _ in ARCH_PAIRS:
    _ap = _BA()
    _ap.M1_PARAMS = _m1p
    run_cv(_ap, f"approach_b  arch={_arch}")

# Also test M1_TARGET="delta" with xgb (the key delta-mode code path)
_ap = _BA()
_ap.M1_PARAMS = FAST["xgb"]
_ap.M1_TARGET = "delta"
run_cv(_ap, "approach_b  arch=xgb  M1_TARGET=delta")


# ══════════════════════════════════════════════════════════════════════════════
# 6. approach_c × architectures
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 6. approach_c × architectures ────────────────────────────────────────")

from approach_c import Approach as _CA2  # noqa: E402

for _arch, _m1p, _m2p in ARCH_PAIRS:
    _ap = _CA2()
    _ap.M1_PARAMS = _m1p
    _ap.M2_PARAMS = _m2p
    if _arch == "mlp":
        _ap.build_sample_weights = lambda y: None
    run_cv(_ap, f"approach_c  arch={_arch}")

# M1_TARGET="delta" with xgb
_ap = _CA2()
_ap.M1_PARAMS = FAST["xgb"]
_ap.M2_PARAMS = FAST["xgb_clf"]
_ap.M1_TARGET = "delta"
run_cv(_ap, "approach_c  arch=xgb  M1_TARGET=delta")

# Mixed M1=lgbm, M2=rf
_ap = _CA2()
_ap.M1_PARAMS = FAST["lgbm"]
_ap.M2_PARAMS = FAST["rf_clf"]
run_cv(_ap, "approach_c  M1=lgbm  M2=rf")

# Mixed M1=xgb, M2=lr
_ap = _CA2()
_ap.M1_PARAMS = FAST["xgb"]
_ap.M2_PARAMS = FAST["lr_clf"]
run_cv(_ap, "approach_c  M1=xgb  M2=lr")


# ══════════════════════════════════════════════════════════════════════════════
# 7. resample_training hook
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 7. resample_training hook ─────────────────────────────────────────────")

# undersample_majority (pure numpy — always available)
try:
    from resample_strategies import undersample_majority  # noqa: E402
    _ap = _CA2()
    _ap.M1_PARAMS = FAST["xgb"]
    _ap.M2_PARAMS = FAST["xgb_clf"]
    _ap.resample_training = lambda X, y: undersample_majority(X, y, ratio=10)
    _ap.build_sample_weights = lambda y: None   # resampling handles imbalance
    run_cv(_ap, "approach_c  resample=undersample_majority(ratio=10)")
except Exception:
    record("approach_c  resample=undersample_majority", FAIL,
           traceback.format_exc().strip().splitlines()[-1])

# smote_oversample — skip if imblearn not installed
try:
    from resample_strategies import smote_oversample  # noqa: E402
    _ap = _CA2()
    _ap.M1_PARAMS = FAST["xgb"]
    _ap.M2_PARAMS = FAST["xgb_clf"]
    _ap.resample_training = smote_oversample
    _ap.build_sample_weights = lambda y: None
    run_cv(_ap, "approach_c  resample=smote_oversample")
except ImportError as e:
    record("approach_c  resample=smote_oversample", SKIP, f"missing dep — {e}")
except Exception:
    record("approach_c  resample=smote_oversample", FAIL,
           traceback.format_exc().strip().splitlines()[-1])


# ══════════════════════════════════════════════════════════════════════════════
# 8. eval.py subprocess (full train.py at default settings)
# ══════════════════════════════════════════════════════════════════════════════
print("\n── 8. eval.py subprocess ─────────────────────────────────────────────────")
print("  (runs train.py at full speed — may take several minutes)")

import subprocess  # noqa: E402

try:
    _res = subprocess.run(
        [".venv/bin/python", "eval.py"],
        capture_output=True, text=True, timeout=720,
    )
    if _res.returncode == 0 and "EVAL_SCORE:" in _res.stdout:
        _score_line = next(l for l in _res.stdout.splitlines() if "EVAL_SCORE:" in l)
        record("eval.py", PASS, _score_line.strip())
    else:
        _last_err = (_res.stderr or "no output").strip().splitlines()[-1]
        record("eval.py", FAIL, _last_err)
except subprocess.TimeoutExpired:
    record("eval.py", FAIL, "timed out after 720s")
except Exception:
    record("eval.py", FAIL, traceback.format_exc().strip().splitlines()[-1])


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n── Summary ──────────────────────────────────────────────────────────────")
_passed  = sum(1 for _, s, _ in _results if s == PASS)
_failed  = sum(1 for _, s, _ in _results if s == FAIL)
_skipped = sum(1 for _, s, _ in _results if s == SKIP)
print(f"  PASS: {_passed}  FAIL: {_failed}  SKIP: {_skipped}  TOTAL: {len(_results)}")

if _failed:
    print("\n  Failures:")
    for _n, _s, _d in _results:
        if _s == FAIL:
            print(f"    ✗ {_n}")
            print(f"      {_d}")

sys.exit(0 if _failed == 0 else 1)
