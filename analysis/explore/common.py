"""Shared machinery of Study 1's exploratory analyses.

Everything here is exploratory: nothing changes a registered result, and every caption starts
with "[descriptive, exploratory]".

Multiple testing
- bh, by: Benjamini-Hochberg and Benjamini-Yekutieli q-values (missing p left out of m).
- label_rows: BH within each FDR family, main and (b) corrected separately with the same
  membership, BY beside BH, and the strength label of each row.

Strength (the confirmed rule; `strength`)
- strong: main's BH q < 0.05 and, for an effect in R units, |effect| >= 0.05 R (q alone for
  effects in other units);
- weak: not strong, and either main's q < 0.2, or a nominal p < 0.05 in both main and the check
  ((b), or the replication check where (b) is undefined) with the same direction;
- no evidence: otherwise.
Reading recorded here: "a nominal p < 0.05 with the same direction in both main and (b)" means
p < 0.05 in each of the two versions and equal signs of their estimates; with no check given that
route is closed. Strong is decided on main; the check is reported beside it (sign_unstable).

Bootstraps (2,000 resamples, the ANALYSIS_TAG stream, seed 0, 95% percentile intervals)
- two_way: B1's pair-level deciding interval: the j clusters (the registered
  stats.cluster_weights draws, vectorised) crossed with an independent draw of the S seed numbers,
  shared by every pair; combined as point + sqrt(S/(S - 1)) (seed-only - point) + (cluster-only -
  point). Beside it: the j-only cluster bootstrap on seed means, the seed-t (t on S - 1 df) and a
  Satterthwaite-combined t. A NaN in per_seed is an excluded run: a pair's value is the mean of
  its kept seeds (the registered (b) mechanics), and main and (b) use the same draws.
- cluster_bootstrap / prior_cluster_bootstrap: whole clusters (priors with their seeds)
  resampled with replacement.
- family_multiplier_bootstrap: an Exp(1) weight per bank family; an item's weight is the mean of
  its families' weights.
- two_sided_p: min(1, 2 min(P(draw <= null), P(draw >= null))) (it can be 0, meaning below
  1/B).

The statistic contract: stat(V, W) takes values V and weights W, both (n, b) arrays (b resamples
as columns; a zero weight drops an item), and returns (b,) or (b, p). weighted_mean_stat and
wls_stat(X) are vectorised examples.

Outputs and guards
- write_table: NAME.csv (full precision), NAME.json and NAME.tex (booktabs), the caption
  prefixed with "[descriptive, exploratory]".
- write_manifest: the ids, git record, inputs and outputs with SHA-256, params.
- git_record (a dirty tree refused unless allow_dirty, recorded), check_out_dir (inside the
  checkout only results/explore/ and outputs/).
"""

import csv
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats as sps

from cpfn.eval import stats as reg_stats
from cpfn.utils import paths
from cpfn.utils import rng as rng_streams

REPO = Path(__file__).resolve().parents[2]
CAPTION_PREFIX = "[descriptive, exploratory]"
N_BOOT = 2000
LEVEL = 0.95
STRONG_Q = 0.05
WEAK_Q = 0.2
NOMINAL_P = 0.05
MIN_R_EFFECT = 0.05  # R units (the confirmed rule)
LABELS = ("strong", "weak", "no evidence")

# second words of the ANALYSIS_TAG stream, so the cluster draws ([tag, seed], the registered
# cluster_weights stream) and these never coincide
SEED_WORD = 0x5345  # "SE": the seed-number draw of the two-way bootstrap
FAMILY_WORD = 0x464D  # "FM": the family multiplier weights

ALLOWED_REPO_OUT = ("results/explore", "outputs")


# ---------------------------------------------------------------------------------------------
# Small helpers


def sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nan(x):
    return float("nan") if x is None else float(x)


def jsonable(x):
    """x with numpy types as Python ones and NaN or inf as None (JSON null)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, Path):
        return str(x)
    return x


# ---------------------------------------------------------------------------------------------
# Multiple testing


def _q_values(p, by_factor):
    keys = list(p) if isinstance(p, dict) else None
    arr = np.asarray(list(p.values()) if keys is not None else p, dtype=float).ravel()
    ok = np.isfinite(arr)
    if np.any((arr[ok] < 0) | (arr[ok] > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    q = np.full(arr.shape, np.nan)
    m = int(ok.sum())
    if m:
        pv = arr[ok]
        order = np.argsort(pv, kind="stable")
        c = float(np.sum(1.0 / np.arange(1, m + 1))) if by_factor else 1.0
        scaled = pv[order] * m * c / np.arange(1, m + 1)
        mono = np.minimum.accumulate(scaled[::-1])[::-1]
        out = np.empty(m)
        out[order] = np.minimum(mono, 1.0)
        q[ok] = out
    if keys is not None:
        return {k: float(v) for k, v in zip(keys, q, strict=True)}
    return q


def bh(p):
    """Benjamini-Hochberg q-values of a sequence (array returned) or {name: p} (dict returned).
    A missing (NaN or None) p is left out of m and gets q NaN."""
    if isinstance(p, dict):
        p = {k: _nan(v) for k, v in p.items()}
    else:
        p = [_nan(v) for v in np.asarray(p, dtype=object).ravel()] if len(p) else []
    return _q_values(p, by_factor=False)


def by(p):
    """Benjamini-Yekutieli q-values (BH times sum_{i<=m} 1/i, capped at 1), as bh."""
    if isinstance(p, dict):
        p = {k: _nan(v) for k, v in p.items()}
    else:
        p = [_nan(v) for v in np.asarray(p, dtype=object).ravel()] if len(p) else []
    return _q_values(p, by_factor=True)


def two_sided_p(draws, null=0.0):
    """min(1, 2 min(P(draw <= null), P(draw >= null))) over axis 0."""
    d = np.asarray(draws, dtype=float)
    lo = np.mean(d <= null, axis=0)
    hi = np.mean(d >= null, axis=0)
    p = np.minimum(1.0, 2 * np.minimum(lo, hi))
    return float(p) if np.ndim(p) == 0 else p


def percentile_ci(draws, level=LEVEL):
    return reg_stats.percentile_ci(np.asarray(draws, dtype=float), level)


# ---------------------------------------------------------------------------------------------
# Strength labels


def _sign(x):
    return 0 if not math.isfinite(x) or x == 0 else (1 if x > 0 else -1)


def strength(main, check=None, *, r_units, effect=None, min_effect=MIN_R_EFFECT):
    """The confirmed strength label of one estimand.

    main, check: {"estimate", "p", "q"} of main and of its check ((b), or the replication check
    where (b) is undefined; None if there is none). r_units: whether the effect is in R units;
    effect: the effect size compared with min_effect if it is not main's estimate (for example a
    coefficient times the K range). Returns {"label", "reason", "sign_unstable", "check_agrees"}."""
    est, p, q = (_nan(main.get(k)) for k in ("estimate", "p", "q"))
    size = abs(_nan(effect if effect is not None else est))
    big = (not r_units) or (math.isfinite(size) and size >= min_effect)
    c_est = c_p = float("nan")
    if check is not None:
        c_est, c_p = _nan(check.get("estimate")), _nan(check.get("p"))
    same = check is not None and _sign(est) != 0 and _sign(est) == _sign(c_est)
    unstable = check is not None and _sign(est) * _sign(c_est) == -1
    if math.isfinite(q) and q < STRONG_Q and big:
        label, reason = (
            "strong",
            f"q {q:.3g} < {STRONG_Q}"
            + (f", |effect| {size:.3g} >= {min_effect} R" if r_units else ""),
        )
    elif math.isfinite(q) and q < WEAK_Q:
        label = "weak"
        reason = f"q {q:.3g} < {WEAK_Q}" + (
            f" (q < {STRONG_Q} but |effect| {size:.3g} < {min_effect} R)" if q < STRONG_Q else ""
        )
    elif same and p < NOMINAL_P and c_p < NOMINAL_P:
        label, reason = "weak", f"p {p:.3g} and check p {c_p:.3g} < {NOMINAL_P}, same direction"
    else:
        label, reason = "no evidence", "neither q < 0.2 nor p < 0.05 in both with one direction"
    return {"label": label, "reason": reason, "sign_unstable": bool(unstable),
            "check_agrees": bool(same)}  # fmt: skip


def label_rows(rows, *, r_units=None):
    """BH within each FDR family (main and (b) separately, the same membership), BY beside it,
    and the strength label. rows: dicts with "family", "main" {"estimate", "p"} and optionally
    "b" (or "check") {"estimate", "p"}, "r_units" and "effect". A row with family None (a
    descriptive row) is passed through with strength "descriptive (no test)". Returns copies with
    main["q"], b["q"], "by_q", "b_by_q", "strength", "strength_reason", "sign_unstable"."""
    out = [{**r, "main": dict(r["main"])} for r in rows]
    for r in out:
        for k in ("b", "check"):
            if r.get(k) is not None:
                r[k] = dict(r[k])
    fams = {}
    for i, r in enumerate(out):
        if r.get("family") is not None:
            fams.setdefault(r["family"], []).append(i)
    for idx in fams.values():
        for ver in ("main", "b", "check"):
            have = [i for i in idx if out[i].get(ver) is not None]
            if not have:
                continue
            ps = [_nan(out[i][ver].get("p")) for i in have]
            for i, q, qy in zip(have, bh(ps), by(ps), strict=True):
                out[i][ver]["q"] = float(q)
                out[i][ver]["by_q"] = float(qy)
    for r in out:
        if r.get("family") is None:
            r.update(strength="descriptive (no test)", strength_reason="", sign_unstable=False)
            continue
        ru = r.get("r_units", r_units)
        if ru is None:
            raise ValueError(f"row {r.get('id')}: say whether the effect is in R units")
        chk = r.get("b") if r.get("b") is not None else r.get("check")
        s = strength(r["main"], chk, r_units=ru, effect=r.get("effect"))
        r["by_q"] = r["main"].get("by_q")
        r["b_by_q"] = chk.get("by_q") if chk is not None else None
        r.update(strength=s["label"], strength_reason=s["reason"],
                 sign_unstable=s["sign_unstable"])  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------
# Statistics in the (V, W) contract


def weighted_mean_stat(V, W):
    """sum(W V)/sum(W) per column."""
    V, W = np.asarray(V, float), np.asarray(W, float)
    return (W * V).sum(0) / W.sum(0)


def wls_stat(X):
    """The weighted least-squares coefficients of V on X per column of W, (b, p): the
    min-norm solution, as lstsq on sqrt(W)-scaled rows (prior_exp.cluster_regression)."""
    X = np.asarray(X, float)

    def stat(V, W):
        V, W = np.asarray(V, float), np.asarray(W, float)
        xtwx = np.einsum("ni,nb,nj->bij", X, W, X)
        xtwy = np.einsum("ni,nb,nb->bi", X, W, V)
        return np.einsum("bij,bj->bi", np.linalg.pinv(xtwx, hermitian=True), xtwy)

    return stat


def _as_2d(x, b):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != b:
        raise ValueError(f"the statistic returned {x.shape[0]} rows for {b} resamples")
    return x


def _names(names, p):
    if names is None:
        return ["stat"] if p == 1 else [f"c{i}" for i in range(p)]
    if len(names) != p:
        raise ValueError(f"{len(names)} names for a statistic of length {p}")
    return list(names)


def cluster_weight_matrix(clusters, n_boot=N_BOOT, seed=0):
    """(n, n_boot) weights: column b is how often each item's cluster was drawn in resample b.
    The same numbers as stats.cluster_weights(clusters, n_boot, seed) (the registered j-only
    draws), drawn in one call."""
    names = list(dict.fromkeys(clusters))
    index = np.array([names.index(c) for c in clusters])
    g = len(names)
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed)
    d = rng.integers(g, size=(n_boot, g))
    counts = np.bincount((d + g * np.arange(n_boot)[:, None]).ravel(), minlength=n_boot * g)
    return counts.reshape(n_boot, g)[:, index].T.astype(float)


def seed_count_matrix(n_seeds, n_boot=N_BOOT, seed=0):
    """(n_boot, S) counts of the seed numbers drawn with replacement in each resample, from the
    stream [ANALYSIS_TAG, seed, SEED_WORD] (independent of the cluster draws)."""
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed, SEED_WORD)
    d = rng.integers(n_seeds, size=(n_boot, n_seeds))
    counts = np.bincount((d + n_seeds * np.arange(n_boot)[:, None]).ravel(),
                         minlength=n_boot * n_seeds)  # fmt: skip
    return counts.reshape(n_boot, n_seeds)


def _t_summary(est, se, df, level):
    if not (math.isfinite(se) and se > 0 and df > 0):
        return {"estimate": est, "se": se, "df": df, "ci": [float("nan")] * 2, "p": float("nan")}
    tq = float(sps.t.ppf(0.5 + level / 2, df))
    p = float(2 * sps.t.sf(abs(est) / se, df))
    return {"estimate": est, "se": se, "df": df, "ci": [est - tq * se, est + tq * se], "p": p}


def two_way(per_seed, clusters, stat, *, names=None, n_boot=N_BOOT, seed=0, level=LEVEL):
    """B1's pair-level two-way bootstrap (the deciding interval).

    per_seed: (n_pairs, S) values of each pair at each seed number (NaN: an excluded run, as in
    (b)). clusters: the cluster (added family j) of each pair. stat: the (V, W) contract.
    Returns {"names", "point" (p,), "draws" (B, p) combined, "cluster_only", "seed_only",
    "per_seed_stat" (S, p), "weights_cluster" (n, B), "seed_counts" (B, S), "n_pairs",
    "n_clusters", "n_seeds", "n_boot", "level", "est": {name: {"estimate", "ci", "p", "j_only":
    {"ci", "p"}, "seed_t": {...}, "satterthwaite": {...}}}}."""
    v = np.asarray(per_seed, float)
    if v.ndim != 2:
        raise ValueError("per_seed must be (n_pairs, n_seeds)")
    n, S = v.shape
    if S < 2:
        raise ValueError("the two-way bootstrap needs at least two seeds")
    if len(clusters) != n:
        raise ValueError(f"{len(clusters)} cluster labels for {n} pairs")
    kept = np.isfinite(v)
    vals = np.where(kept, v, 0.0)
    nk = kept.sum(1)
    active = nk > 0
    point_v = vals.sum(1) / np.maximum(nk, 1)
    w0 = active.astype(float)
    point = _as_2d(stat(point_v[:, None], w0[:, None]), 1)[0]
    p = point.size
    labels = _names(names, p)

    wc_raw = cluster_weight_matrix(list(clusters), n_boot, seed)
    wc = wc_raw * w0[:, None]
    cluster_only = _as_2d(stat(np.repeat(point_v[:, None], n_boot, axis=1), wc), n_boot)

    C = seed_count_matrix(S, n_boot, seed)
    num = vals @ C.T
    den = kept.astype(float) @ C.T
    ws = (den > 0).astype(float)
    vs = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    seed_only = _as_2d(stat(vs, ws), n_boot)

    c = math.sqrt(S / (S - 1))
    draws = point + c * (seed_only - point) + (cluster_only - point)

    per = np.full((S, p), np.nan)
    for s in range(S):
        if kept[:, s].any():
            per[s] = _as_2d(stat(vals[:, s : s + 1], kept[:, s : s + 1].astype(float)), 1)[0]
    s_ok = np.all(np.isfinite(per), axis=1)
    n_s = int(s_ok.sum())
    g_act = len({cl for cl, a in zip(clusters, active, strict=True) if a})

    est = {}
    for i, name in enumerate(labels):
        ps = per[s_ok, i]
        st_est = float(ps.mean()) if n_s else float("nan")
        st_se = float(ps.std(ddof=1) / math.sqrt(n_s)) if n_s > 1 else float("nan")
        st = _t_summary(st_est, st_se, n_s - 1, level)
        st["per_seed"] = [float(x) for x in per[:, i]]
        v_s = st_se**2
        v_c = float(np.var(cluster_only[:, i], ddof=1))
        se = math.sqrt(v_s + v_c) if math.isfinite(v_s) else float("nan")
        den_df = (v_s**2 / (n_s - 1) if n_s > 1 else 0.0) + (
            v_c**2 / (g_act - 1) if g_act > 1 else 0.0
        )
        df = (v_s + v_c) ** 2 / den_df if den_df > 0 else float("nan")
        sa = _t_summary(float(point[i]), se, df, level)
        est[name] = {
            "estimate": float(point[i]),
            "ci": percentile_ci(draws[:, i], level),
            "p": two_sided_p(draws[:, i]),
            "j_only": {"ci": percentile_ci(cluster_only[:, i], level),
                       "p": two_sided_p(cluster_only[:, i])},
            "seed_t": st,
            "satterthwaite": sa,
        }  # fmt: skip
    return {
        "names": labels, "point": point, "draws": draws, "cluster_only": cluster_only,
        "seed_only": seed_only, "per_seed_stat": per, "weights_cluster": wc_raw,
        "seed_counts": C, "n_pairs": int(active.sum()), "n_clusters": g_act, "n_seeds": S,
        "n_seeds_used": n_s, "n_boot": n_boot, "level": level, "est": est,
    }  # fmt: skip


def _summaries(labels, point, draws, level):
    return {
        name: {"estimate": float(point[i]), "ci": percentile_ci(draws[:, i], level),
               "p": two_sided_p(draws[:, i])}
        for i, name in enumerate(labels)
    }  # fmt: skip


def cluster_bootstrap(values, clusters, stat, *, names=None, n_boot=N_BOOT, seed=0, level=LEVEL):
    """Whole clusters resampled with replacement (stats.cluster_weights' draws). values: (n,)
    per item (NaN: left out). Returns {"names", "point", "draws" (B, p), "weights" (n, B),
    "n", "n_clusters", "n_boot", "level", "est": {name: {"estimate", "ci", "p"}}}."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    vz = np.where(ok, v, 0.0)
    w0 = ok.astype(float)
    point = _as_2d(stat(vz[:, None], w0[:, None]), 1)[0]
    labels = _names(names, point.size)
    w = cluster_weight_matrix(list(clusters), n_boot, seed)
    draws = _as_2d(stat(np.repeat(vz[:, None], n_boot, axis=1), w * w0[:, None]), n_boot)
    return {"names": labels, "point": point, "draws": draws, "weights": w, "n": int(ok.sum()),
            "n_clusters": len({c for c, o in zip(clusters, ok, strict=True) if o}),
            "n_boot": n_boot, "level": level,
            "est": _summaries(labels, point, draws, level)}  # fmt: skip


def prior_cluster_bootstrap(values, priors, stat, **kw):
    """The run-level primary interval: the priors resampled, each with its seeds.
    values: one per run; priors: each run's prior. As cluster_bootstrap."""
    return cluster_bootstrap(values, priors, stat, **kw)


def family_multiplier_bootstrap(values, item_families, stat, *, names=None, n_boot=N_BOOT, seed=0,
                                level=LEVEL):  # fmt: skip
    """The family multiplier bootstrap (reported beside the prior-cluster interval): an Exp(1)
    weight per bank family per resample ([ANALYSIS_TAG, seed, FAMILY_WORD]; families in sorted
    order), an item's weight the mean of its families' weights. item_families: each item's
    families (a prior's S and j). Returns cluster_bootstrap's keys plus "family_weights"
    {family: (B,)}."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    vz = np.where(ok, v, 0.0)
    fams = sorted({f for fs in item_families for f in fs})
    col = {f: i for i, f in enumerate(fams)}
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed, FAMILY_WORD)
    g = rng.standard_exponential((n_boot, len(fams)))
    member = np.zeros((len(v), len(fams)))
    for i, fs in enumerate(item_families):
        for f in fs:
            member[i, col[f]] = 1.0 / len(fs)
    w = member @ g.T  # (n, B)
    point = _as_2d(stat(vz[:, None], ok.astype(float)[:, None]), 1)[0]
    labels = _names(names, point.size)
    draws = _as_2d(stat(np.repeat(vz[:, None], n_boot, axis=1), w * ok[:, None]), n_boot)
    return {"names": labels, "point": point, "draws": draws, "weights": w,
            "family_weights": {f: g[:, col[f]] for f in fams}, "n": int(ok.sum()),
            "n_families": len(fams), "n_boot": n_boot, "level": level,
            "est": _summaries(labels, point, draws, level)}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Git record, output folders


def _git(*args):
    try:
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                             check=True)  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def git_record(allow_dirty):
    """{commit, dirty, allow_dirty} of this checkout; a dirty tree (untracked files included)
    is refused unless allow_dirty."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    dirty = bool(status)
    if dirty and not allow_dirty:
        raise SystemExit("the checkout has uncommitted changes; commit them or pass --allow-dirty "
                         "(recorded in the manifest)")  # fmt: skip
    return {"commit": commit, "dirty": dirty, "allow_dirty": bool(allow_dirty)}


def check_out_dir(path):
    """Inside the checkout, only results/explore/ and outputs/ may be written; outside it, anything."""
    p = Path(path).expanduser().resolve()
    try:
        rel = p.relative_to(REPO.resolve())
    except ValueError:
        return p
    if not any((rel.as_posix() + "/").startswith(d + "/") for d in ALLOWED_REPO_OUT):
        raise SystemExit(f"{p}: exploratory outputs go under results/explore/, outputs/ or outside "
                         "the checkout")  # fmt: skip
    return p


def out_dirs(group):
    """(full outputs outside git: $CPFN_DATA/explore/out/<group>, small committed tables:
    results/explore/<group>)."""
    return paths.data_root() / "explore" / "out" / group, REPO / ALLOWED_REPO_OUT[0] / group


def excluded_runs_b():
    """The 48 runs (b) removes: prior_summary.json's
    sensitivity_excluding_unstable_or_collapsed.excluded_runs, as "prior/seed<k>"."""
    d = json.loads((REPO / "results/b1/summary/prior_summary.json").read_text())
    return set(d["sensitivity_excluding_unstable_or_collapsed"]["excluded_runs"])


# ---------------------------------------------------------------------------------------------
# Writers


def _report_tables():
    key = "_explore_report_tables"
    import sys

    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "analysis/report/tables.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
    return sys.modules[key]


def _caption(c):
    return c if c.startswith(CAPTION_PREFIX) else f"{CAPTION_PREFIX} {c}"


def _csv_cell(x):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)) and not math.isfinite(x):
        return ""
    if isinstance(x, (list, tuple, np.ndarray)):
        return "; ".join(_csv_cell(v) for v in x)
    return str(jsonable(x))


def _tex_cell(x, digits):
    t = _report_tables()
    x = jsonable(x)
    if isinstance(x, list):
        return "[" + ", ".join(t.fmt(v, digits) for v in x) + "]"
    return t.fmt(x, digits)


def write_table(out_dir, name, rows, cols=None, *, caption, notes=(), digits=4):
    """NAME.csv (every column, full precision), NAME.json ({caption, columns, notes, rows};
    NaN as null) and NAME.tex (booktabs, numbers at `digits` significant digits). cols: keys or
    (key, LaTeX header) pairs; default every key in order of first appearance. The caption gets
    the "[descriptive, exploratory]" prefix. Returns the three paths."""
    out = check_out_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = list(dict.fromkeys(k for r in rows for k in r))
    cols = [(c, None) if isinstance(c, str) else tuple(c) for c in cols]
    keys = [k for k, _ in cols]
    caption = _caption(caption)
    p_csv, p_json, p_tex = (out / f"{name}.{s}" for s in ("csv", "json", "tex"))
    with open(p_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys)
        for r in rows:
            w.writerow([_csv_cell(r.get(k)) for k in keys])
    p_json.write_text(json.dumps(jsonable({"caption": caption, "columns": keys,
                                           "notes": list(notes), "rows": rows}), indent=1)
                      + "\n")  # fmt: skip
    t = _report_tables()
    lines = [
        f"% Generated by analysis/explore ({name}); do not edit.",
        "\\begin{table}[ht]",
        "\\centering",
        "\\footnotesize",
        f"\\caption{{{t.tex_escape(caption)}}}",
        f"\\label{{tab:explore_{name}}}",
        f"\\begin{{tabular}}{{{'l' * len(cols)}}}",
        "\\toprule",
        " & ".join(h if h is not None else t.tex_escape(k) for k, h in cols) + r" \\",
        "\\midrule",
    ]
    lines += [" & ".join(_tex_cell(r.get(k), digits) for k in keys) + r" \\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append("\\par\\smallskip")
        lines += [f"{{\\scriptsize {t.tex_escape(n)}}}\\par" for n in notes]
    lines.append("\\end{table}")
    p_tex.write_text("\n".join(lines) + "\n")
    return [p_csv, p_json, p_tex]


def write_json(out_dir, name, obj):
    """NAME.json (NaN as null) in out_dir; returns its path."""
    out = check_out_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.json"
    p.write_text(json.dumps(jsonable(obj), indent=1) + "\n")
    return p


def write_manifest(out_dir, *, ids, inputs=None, params=None, allow_dirty=False,
                   added_after_results=None, notes=None, extra=None):  # fmt: skip
    """out_dir/manifest.json: the ids, the git record, every input {path, size, sha256},
    n_boot, stream and seed (params), every other file in out_dir {path, size, sha256}.
    Refuses a dirty tree (unless allow_dirty). Returns the manifest as written."""
    out = check_out_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = dict(params or {})
    man = {
        "ids": list(ids),
        "git": git_record(allow_dirty),
        "added_after_results": added_after_results,
        "stream": "ANALYSIS_TAG",
        "seed": params.get("seed", 0),
        "n_boot": params.get("n_boot"),
        "params": params,
        "caption_prefix": CAPTION_PREFIX,
        "inputs": {k: {"path": str(Path(v)), "size": Path(v).stat().st_size,
                       "sha256": sha256(v)} for k, v in (inputs or {}).items()},
        "outputs": [{"path": p.name, "size": p.stat().st_size, "sha256": sha256(p)}
                    for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"],
        "notes": notes,
        **(extra or {}),
    }  # fmt: skip
    man = json.loads(json.dumps(jsonable(man)))
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man
