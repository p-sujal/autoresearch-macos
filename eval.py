"""
eval.py — Immutable judge for Autoresearch-mlx.
DO NOT MODIFY THIS FILE.

Executes train.py as a subprocess, scrapes the val_metric line from stdout,
and surfaces the scalar score to the runner.

Exit codes:
  0 — success, score printed to stdout as: EVAL_SCORE: <float>
  1 — train.py crashed or val_metric line missing
"""
import re
import subprocess
import sys

PYTHON = ".venv/bin/python"


TIMEOUT_SECONDS = 720   # 12-minute hard cap (budget is 10 min + 2 min overhead)


def evaluate() -> float:
    try:
        result = subprocess.run(
            [PYTHON, "train.py"],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"train.py did not complete within {TIMEOUT_SECONDS}s — "
            "treat as crash and revert train.py"
        )

    # Always echo train.py stdout so the runner can read fold-level logs
    sys.stdout.write(result.stdout)
    sys.stdout.flush()

    if result.returncode != 0:
        sys.stderr.write("=== train.py STDERR ===\n")
        sys.stderr.write(result.stderr)
        sys.stderr.flush()
        raise RuntimeError(
            f"train.py exited with non-zero code {result.returncode}"
        )

    match = re.search(r"^val_metric:\s*([\d.]+)", result.stdout, re.MULTILINE)
    if not match:
        raise ValueError(
            "val_metric line not found in train.py output.\n"
            "train.py must end with exactly: val_metric: <float>"
        )

    return float(match.group(1))


if __name__ == "__main__":
    try:
        score = evaluate()
        print(f"EVAL_SCORE: {score:.6f}")
        sys.exit(0)
    except Exception as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        sys.exit(1)
