"""Reading eval curves, the instability rule, and the base training cell.

- read_curve: {step: row} of a run's eval_curve.jsonl for one eval set.
- pick_s: the step budget S from a set of seeds' eval curves.
- stability: the instability diagnostic (final ratio >= 1.2 x the median of the five curve
  points before it).
- K1_GATE: the K = 1 training cell every design starts from, and its two reference sets.
"""

import json
import math
from pathlib import Path

import numpy as np

# The K = 1 base cell (8 layers, width 128, lr 1e-3) and the sets it was checked on.
K1_GATE = {
    "cell": "configs/run0/k1_strong_L8.json",
    "seeds": [0, 1, 2],
    "judge_set": "conf_s00.1_strong",
    "select_set": "conf_s00.5_strong",
    "alpha": 1.0,
    "n_tasks": 20000,
    "gpu": "L40S",
}

RISK_RATIO_MAX = 1.05  # a curve point counts as converged at R(net) <= 1.05 R(Bayes)
S_FACTOR = 1.25  # S = 1.25 x the first converged step
S_EXTEND_TO = 200_000

DELTA_B_MIN = 0.1  # a Bayes gain is measurable at Delta_B >= 0.1 R_Q(f_Q) (and its CI above zero)
UNSTABLE_FACTOR = 1.2  # final ratio >= 1.2 x the median of the previous curve points
UNSTABLE_WINDOW = 5  # how many curve points before the final one


def run_dirs(runs_dir):
    """The seed<k>/ directories of a run folder, in seed order."""
    out = sorted(Path(runs_dir).glob("seed*"), key=lambda p: int(p.name[4:]))
    if not out:
        raise FileNotFoundError(f"no seed*/ run directories in {runs_dir}")
    return out


def read_curve(run_dir, evalset):
    """{step: row} of eval_curve.jsonl for one set; a step logged twice keeps its last row."""
    rows = {}
    for line in (Path(run_dir) / "eval_curve.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["evalset"] == evalset:
            rows[r["step"]] = r
    return rows


_curve = read_curve


def stability(final_ratio, earlier_ratios):
    """The instability diagnostic for one run on one eval set: earlier_ratios are its curve
    ratios before the final point, in step order. None with fewer than UNSTABLE_WINDOW."""
    previous = list(earlier_ratios)[-UNSTABLE_WINDOW:]
    if len(previous) < UNSTABLE_WINDOW:
        return None
    median = float(np.median(previous))
    return {
        "final": float(final_ratio),
        "median_previous": median,
        "unstable": bool(final_ratio >= UNSTABLE_FACTOR * median),
    }


def pick_s(runs_dir, evalset):
    """The step budget S from the runs' eval curves.

    At each step logged by every seed, the pooled ratio is the mean over seeds of R(net)
    divided by the mean of R(Bayes). S = ceil(1.25 x the first step with pooled ratio <= 1.05);
    judge_step is the first eval-curve step at or after S.
    """
    curves = {int(rd.name[4:]): read_curve(rd, evalset) for rd in run_dirs(runs_dir)}
    hashes = {r["evalset_sha256"] for c in curves.values() for r in c.values()}
    if len(hashes) > 1:
        raise ValueError(f"the runs scored different versions of {evalset}: {sorted(hashes)}")
    steps = sorted(set.intersection(*(set(c) for c in curves.values())))
    if not steps:
        raise ValueError(f"no eval-curve step shared by all seeds for {evalset}")
    pooled = {
        k: float(np.mean([c[k]["R_net"] for c in curves.values()]))
        / float(np.mean([c[k]["R_bayes"] for c in curves.values()]))
        for k in steps
    }
    first = next((k for k in steps if pooled[k] <= RISK_RATIO_MAX), None)
    per_seed_first = {
        s: next((k for k in sorted(c) if c[k]["ratio"] <= RISK_RATIO_MAX), None)
        for s, c in curves.items()
    }
    out = {
        "evalset": evalset,
        "evalset_sha256": hashes.pop() if hashes else None,
        "seeds": sorted(curves),
        "steps": steps,
        "pooled_ratio": [pooled[k] for k in steps],
        "first_step_at_or_below": first,
        "first_step_per_seed": per_seed_first,
        "S": math.ceil(S_FACTOR * first) if first is not None else None,
    }
    S = out["S"]
    out["judge_step"] = next((k for k in steps if k >= S), None) if S is not None else None
    if S is not None and out["judge_step"] is None:
        out["recommendation"] = (
            f"S = {S} is past the last eval-curve step {steps[-1]}: raise train_steps and resume"
        )
    if first is None and steps[-1] < S_EXTEND_TO:
        out["recommendation"] = (
            f"not reached by step {steps[-1]}: raise train_steps to {S_EXTEND_TO} and resume"
        )
    elif first is None:
        out["recommendation"] = f"not reached by step {steps[-1]} (>= {S_EXTEND_TO})"
    return out
