"""Shared helpers for the B2 to B4 exploratory scripts.

- t_test: the t-based primary inference (seed-t, replicate slopes).
- sign_flip: exact sign-flip randomization across pairs.
- bh and by: false-discovery adjustment within a family.
- strength: the strength labels (strong, weak, no evidence).
- result: the per-id JSON layout.
- file_rec and fmt: manifest and CSV helpers.
"""

import csv
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats as sps

from cpfn.utils import run_meta

LABEL = "[descriptive, exploratory]"
LEVEL = 0.95
MIN_R = 0.05  # strong needs |effect| >= 0.05 R for an effect in R units


def _git(*args):
    r = subprocess.run(["git", "-C", str(run_meta.REPO), *args], capture_output=True, text=True,
                       check=False)  # fmt: skip
    return r.stdout.strip() if r.returncode == 0 else None


def t_test(values, null=0.0, level=LEVEL, extra_var=0.0):
    """The mean of the cluster values against `null`: a t interval and a two-sided t p-value on
    n - 1 df. None for p and the interval when n < 2. effect = mean - null. extra_var is added to
    the squared standard error (the H4 device: the task-only bootstrap variance)."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    n = v.size
    out = {"n": int(n), "values": [float(x) for x in v], "null": float(null),
           "estimate": float(v.mean()) if n else None,
           "effect": float(v.mean() - null) if n else None,
           "median": float(np.median(v)) if n else None, "df": n - 1 if n >= 2 else None,
           "interval": {"lo": None, "hi": None, "kind": "t", "level": level}, "p": None}  # fmt: skip
    if n < 2:
        return out
    if extra_var:
        se = math.sqrt(v.var(ddof=1) / n + float(extra_var))
    else:
        se = v.std(ddof=1) / math.sqrt(n)
    if extra_var:
        out["task_only_var"] = float(extra_var)
    tq = sps.t.ppf(0.5 + level / 2, n - 1)
    out["interval"].update(lo=float(v.mean() - tq * se), hi=float(v.mean() + tq * se))
    out["se"] = float(se)
    if se == 0:
        out["p"] = 0.0 if v.mean() != null else 1.0
    else:
        out["t"] = float((v.mean() - null) / se)
        out["p"] = float(2 * sps.t.sf(abs(out["t"]), n - 1))
    return out


def sign_flip(values, null=0.0):
    """Exact sign-flip randomization of the mean (B2, across pairs): all 2^n sign
    patterns of the centred values; two-sided p = the share of patterns with |mean| >= |observed|.
    With n = 6 the smallest p is 2/64 = 0.031. Also the min-max and leave-one-out ranges."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    n = v.size
    out = {"n": int(n), "values": [float(x) for x in v], "null": float(null),
           "estimate": float(v.mean()) if n else None,
           "effect": float(v.mean() - null) if n else None,
           "median": float(np.median(v)) if n else None, "df": None,
           "interval": {"lo": None, "hi": None, "kind": "none (exact sign-flip p)",
                        "level": None}, "p": None}  # fmt: skip
    if n < 2:
        return out
    c = v - null
    signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).reshape(n, -1).T
    means = np.abs((signs * c).mean(axis=1))
    out["p"] = float(np.mean(means >= abs(c.mean()) - 1e-12))
    out["p_floor"] = 2 / 2**n
    out["range"] = [float(v.min()), float(v.max())]
    loo = [float(np.delete(v, i).mean()) for i in range(n)]
    out["leave_one_out_range"] = [min(loo), max(loo)]
    return out


def bh(p):
    """Benjamini-Hochberg q-values (None stays None; m counts the non-None p)."""
    idx = [i for i, x in enumerate(p) if x is not None]
    q = [None] * len(p)
    m = len(idx)
    if not m:
        return q
    order = sorted(idx, key=lambda i: p[i])
    run = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        run = min(run, p[i] * m / rank)
        q[i] = min(1.0, run)
    return q


def by(p):
    """Benjamini-Yekutieli q-values: BH times sum_{i<=m} 1/i."""
    m = sum(x is not None for x in p)
    c = sum(1 / i for i in range(1, m + 1)) if m else 1.0
    return [None if x is None else min(1.0, x * c) for x in bh(p)]


def adjust(results, version):
    """Adds q (BH) and q_BY to results[k][version] within the family the list holds."""
    p = [r[version]["p"] if r.get(version) else None for r in results]
    for r, q1, q2 in zip(results, bh(p), by(p), strict=True):
        if r.get(version):
            r[version]["q"], r[version]["q_BY"] = q1, q2
    return results


def strength(main, b, r_units, minimum=MIN_R):
    """The strength label. strong: BH q < 0.05 and, for an effect in R units, |effect| >= minimum.
    weak: not strong, and q < 0.2, or a nominal p < 0.05 with the same sign in main and (b).
    no evidence: otherwise. Effects are estimate - null."""
    if not main or main.get("p") is None:
        return "not computed"
    eff = main["effect"]
    big = abs(eff) >= minimum if r_units else True
    if main["q"] is not None and main["q"] < 0.05 and big:
        return "strong"
    same = (b and b.get("p") is not None and b["effect"] is not None
            and np.sign(b["effect"]) == np.sign(eff))  # fmt: skip
    if (main["q"] is not None and main["q"] < 0.2) or (main["p"] < 0.05 and same and b["p"] < 0.05):
        return "weak"
    return "no evidence"


def checks(main, b, min_clusters=4):
    """Consistency checks, reported beside the label; they do not change it."""
    if not main or main.get("p") is None:
        return {}
    eff = main["effect"]
    vals = [x - main["null"] for x in main["values"]]
    out = {
        "n_clusters": main["n"],
        "cap_fewer_than_4": main["n"] < min_clusters,
        "all_clusters_same_sign": bool(vals) and all(np.sign(x) == np.sign(eff) for x in vals),
    }
    if b and b.get("p") is not None:
        out.update(b_same_sign=bool(np.sign(b["effect"]) == np.sign(eff)),
                   b_interval_excludes_null=None if b["interval"]["lo"] is None
                   else not (b["interval"]["lo"] <= b["null"] <= b["interval"]["hi"]),
                   b_q_below_0_05=b.get("q") is not None and b["q"] < 0.05)  # fmt: skip
        if b["n"] < 4 <= main["n"]:
            out["b_fewer_than_4"] = True
    return out


def result(aid, question, family, estimand, main, b, excluded, r_units, seen=True, late=False,
           note=None):  # fmt: skip
    """The per-id record; strength and checks are filled by finish()."""
    diff = None
    if main and b and main.get("estimate") is not None and b.get("estimate") is not None:
        diff = b["estimate"] - main["estimate"]
    return {"id": aid, "question": question, "family": family, "estimand": estimand,
            "r_units": r_units, "main": main, "b": b, "diff": diff, "strength": None,
            "checks": None, "excluded_runs": excluded, "added_after_results": late,
            "seen_before_plan": seen, "label": LABEL, "note": note}  # fmt: skip


def finish(results):
    """BH/BY within the family the list holds (main and (b) separately), then labels and checks."""
    for v in ("main", "b"):
        adjust(results, v)
    for r in results:
        r["strength"] = strength(r["main"], r["b"], r["r_units"])
        r["checks"] = checks(r["main"], r["b"])
    return results


def descriptive(aid, question, rows, excluded, seen=True, late=False, note=None):
    return {"id": aid, "question": question, "family": "F-late" if late else None,
            "estimand": None, "strength": "descriptive (no test)", "rows": rows,
            "excluded_runs": excluded, "added_after_results": late, "seen_before_plan": seen,
            "label": LABEL, "note": note}  # fmt: skip


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (list, tuple)):
        return ";".join(str(fmt(x)) for x in v)
    return v


def write_csv(path, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({c: fmt(r.get(c)) for c in cols})
    Path(path).write_text(buf.getvalue())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float) + "\n")


def file_rec(path, role="exploratory"):
    p = Path(path)
    return {"file": p.name, "bytes": p.stat().st_size, "sha256": run_meta.sha256_file(p),
            "role": role}  # fmt: skip


def input_rec(path):
    p = Path(path)
    try:
        rel = str(p.resolve().relative_to(run_meta.REPO))
    except ValueError:
        rel = p.name
    return {"path": rel, "sha256": run_meta.sha256_file(p)}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
