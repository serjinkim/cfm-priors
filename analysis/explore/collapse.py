"""Collapse analyses of B1 (CL1 to CL10), exploratory.

[descriptive, exploratory] Nothing here changes a registered result: the registered collapse
set (results/collapse/b1.json) stays as reported; this module asks what kinds of event it holds
and when they start.

Definitions fixed before results:
- u = R_net / R0 on a set, R0 = mean(tau^2) of the set (results/b1/collapse_ref.json); u_strat
  = the stratified row's R_net over the prior-weighted R0. Learned: u_strat <= 0.5 (0.2 and 0.8
  as sensitivities).
- Types of a collapsed run (first collapsed curve point t_c): P (no curve point before t_c is
  learned), C-R (learned before t_c and learned again at a later curve point), C-U (learned
  before t_c, never learned again by the final step: recovery censored at S; also called "C-N").
  "partial" marks a collapse with u_strat still learned at t_c
  (one own set at R0, the others learned).
- Onset: the first train_log window (a row at step s averages steps s - 99 .. s) after the last
  learned curve point before t_c, up to t_c, with loss >= 3 x the median of the previous 20
  windows and >= 2.0 (2x and 5x as sensitivities).
- Phase: phi = ((s - 1) mod 2000) // 100 + 1, so phi = 1 is the window right after a curriculum
  transition (n_points = min(10 + 2 floor((s - 1)/2000), 101); transitions at 2,001 .. 92,001).
- Recovery: the first window after onset with loss <= 1.5 x the median of the 20 windows
  before onset; censored at the last step.
- Collapse outcomes have no (b) (it would remove the events): the check is the
  event-definition variants (type C only; band 2%; the registered 39 is main).

FDR families: F-coll-timing (CL2, CL7; CL9 waiting), F-coll-risk (CL3),
F-coll-recovery (CL4), F-coll-precursors (CL5; CL6's snapshot part when the snapshot job's table
is present; CL6's task part and CL10 not run here).

Usage: python analysis/explore/collapse.py [--runs DIR] [--gate DIR] [--results DIR]
[--allow-dirty]
"""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps
from scipy.special import gammaln

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explore import b1_data
from explore import common as cm

REPO = Path(__file__).resolve().parents[2]
GROUP = "collapse"
IDS = ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7", "CL8", "CL9", "CL10")
COLLAPSE_REF = REPO / "results" / "b1" / "collapse_ref.json"
PAIR_SEED = REPO / "results" / "explore" / "b1_data" / "pair_seed_values.csv"

# the registered collapse scan
BAND = 0.01
FIRST_STEP = 27500
# fixed before results
THETA = 0.5
THETAS = (0.2, 0.5, 0.8)
MULT = 3.0
MULTS = (2.0, 3.0, 5.0)
FLOOR = 2.0
LOOKBACK = 20
RECOVERY = 1.5
MINOR = 1.5
WINDOW = 100
CYCLE = 2000
N_BINS = CYCLE // WINDOW
CAP_STEP = 92001
LAST_STEP = 109375
BANDS = (0.005, 0.01, 0.02, 0.05)
PRE_WINDOWS = (2000, 10000)

FAM_TIMING, FAM_RISK, FAM_REC, FAM_PRE = (
    "F-coll-timing", "F-coll-risk", "F-coll-recovery", "F-coll-precursors")  # fmt: skip


# ---------------------------------------------------------------------------------------------
# The curriculum


def n_points(step, start=10, inc=2, interval=CYCLE, end=101):
    """Context length used at 1-indexed training step `step`."""
    return min(start + inc * ((int(step) - 1) // interval), end)


def transitions(last=LAST_STEP):
    """1-indexed steps at which n_points changes."""
    return [s for s in range(2, last + 1) if n_points(s) != n_points(s - 1)]


def phase(step):
    """phi in 1..20 of a train_log row (or any step) within the 2,000-step curriculum cycle."""
    return ((int(step) - 1) % CYCLE) // WINDOW + 1


def curriculum_check(ctx, n_examples=10):
    """Data check of the timeline: every train_log row's logged n_points against n_points(step),
    and every row's step but the last on the 100-step grid (so windows start at 2000 m + 1)."""
    n_rows = n_missing = n_bad = 0
    off_grid = 0
    examples = []
    for key, run in sorted(ctx["runs"].items()):
        rows, _ = run.train_log()
        last = max((int(r["step"]) for r in rows), default=0)
        if any(int(r["step"]) % WINDOW for r in rows if int(r["step"]) != last):
            off_grid += 1  # the last row may be a partial window (109,375)
        for r in rows:
            n_rows += 1
            if "n_points" not in r:
                n_missing += 1
                continue
            f = n_points(r["step"])
            if int(r["n_points"]) != f:
                n_bad += 1
                if len(examples) < n_examples:
                    examples.append({"run": f"{key[0]}/seed{key[1]}", "step": int(r["step"]),
                                     "logged": int(r["n_points"]), "formula": f})  # fmt: skip
    return {"n_runs": len(ctx["runs"]), "n_rows": n_rows, "n_rows_without_n_points": n_missing,
            "n_mismatch": n_bad, "mismatch_examples": examples,
            "n_runs_with_window_boundary_off_grid": off_grid}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Spikes, onsets, recovery


def _local_median(loss, i, lookback=LOOKBACK):
    return float(np.median(loss[i - lookback : i]))


def spike_flags(steps, loss, mult=MULT, floor=FLOOR, lookback=LOOKBACK):
    """Boolean per window: loss >= mult x median(previous lookback windows) and >= floor."""
    loss = np.asarray(loss, float)
    out = np.zeros(len(loss), bool)
    for i in range(lookback, len(loss)):
        if loss[i] >= floor and loss[i] >= mult * _local_median(loss, i, lookback):
            out[i] = True
    return out


def spike_events(steps, loss, mult=MULT, floor=FLOOR, lookback=LOOKBACK, after=0):
    """Steps of the first window of each run of consecutive flagged windows (step > after)."""
    f = spike_flags(steps, loss, mult, floor, lookback)
    steps = np.asarray(steps)
    return [int(steps[i]) for i in range(len(f))
            if f[i] and (i == 0 or not f[i - 1]) and steps[i] > after]  # fmt: skip


def find_onset(steps, loss, after, until, mult=MULT, floor=FLOOR, lookback=LOOKBACK):
    """The first window with after < step <= until that is a spike, or None."""
    steps = np.asarray(steps)
    loss = np.asarray(loss, float)
    for i in range(lookback, len(loss)):
        if steps[i] <= after:
            continue
        if steps[i] > until:
            break
        if loss[i] >= floor and loss[i] >= mult * _local_median(loss, i, lookback):
            return int(steps[i])
    return None


def pre_level(steps, loss, onset, lookback=LOOKBACK):
    i = int(np.searchsorted(steps, onset))
    return float(np.median(np.asarray(loss)[max(0, i - lookback) : i]))


def recovery_step(steps, loss, onset, factor=RECOVERY, lookback=LOOKBACK):
    """(first window after onset with loss <= factor x the pre-onset median, or None)."""
    steps = np.asarray(steps)
    loss = np.asarray(loss, float)
    lvl = pre_level(steps, loss, onset, lookback)
    for i in range(int(np.searchsorted(steps, onset)) + 1, len(steps)):
        if loss[i] <= factor * lvl:
            return int(steps[i])
    return None


def resume_restarts(dups):
    """First re-run training step of each resume, from a train_log's repeated rows."""
    st = sorted({int(d["key"][0]) for d in dups})
    out, prev = [], None
    for s in st:
        if prev is None or s - prev > WINDOW:
            out.append(s - WINDOW + 1)
        prev = s
    return out


# ---------------------------------------------------------------------------------------------
# The scan and the event types


def scan(run, R0, band=BAND, first_step=FIRST_STEP, one_sided=False):
    """Collapsed points of one run on its own family sets (the registered rule; one_sided flags
    R_net >= (1 - band) R0, i.e. at or above the trivial level)."""
    own = [f"fam_{k}" for k in run.prior]
    out = []
    for (st, nm), row in run.curve.items():
        if nm not in own or st < first_step:
            continue
        rn, r0 = float(row["R_net"]), float(R0[nm])
        hit = rn >= (1 - band) * r0 if one_sided else abs(rn - r0) <= band * r0
        if hit:
            out.append({"step": st, "set": nm, "R_net": rn, "R0": r0, "rel": rn / r0 - 1})
    return sorted(out, key=lambda p: (p["step"], p["set"]))


def u_strat(run, R0):
    """(curve steps, u_strat per step) from the stratified rows."""
    st = sorted(s for (s, nm) in run.curve if nm == "stratified")
    u = []
    for s in st:
        row = run.curve[(s, "stratified")]
        r0 = sum(w * R0[f"fam_{f}"] for f, w in zip(row["families"], row["weights"], strict=True))
        u.append(float(row["R_net"]) / r0)
    return st, u


def strat_ratio(run):
    st = sorted(s for (s, nm) in run.curve if nm == "stratified")
    return st, [float(run.curve[(s, "stratified")]["ratio"]) for s in st]


def classify(steps, u, coll_steps, theta=THETA):
    """Type of a collapsed run from its u_strat curve and its collapsed steps."""
    tc, tl = min(coll_steps), max(coll_steps)
    before = [s for s, v in zip(steps, u, strict=True) if s < tc and v <= theta]
    after = [s for s, v in zip(steps, u, strict=True) if s > tc and v <= theta and
             s not in coll_steps]  # fmt: skip
    at = dict(zip(steps, u, strict=True)).get(tc)
    if not before:
        typ = "P"
    elif after:
        typ = "C-R"
    else:
        typ = "C-U"
    return {"type": typ, "first_collapsed": tc, "last_collapsed": tl,
            "first_learned": next((s for s, v in zip(steps, u, strict=True) if v <= theta), None),
            "last_learned_before": max(before) if before else None,
            "relearned": min(after) if after else None,
            "partial": at is not None and at <= theta,
            "final_only": tc == tl == steps[-1],
            "censored": typ == "C-U"}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Tests


def wilson(k, n, level=0.95):
    if n == 0:
        return (float("nan"), float("nan"))
    z = sps.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def phase_binomial(phases, target=(1,), n_bins=N_BINS):
    """Exact one-sided binomial test of the share of phases in target vs len(target)/n_bins."""
    ph = list(phases)
    n, k = len(ph), sum(1 for p in ph if p in target)
    p0 = len(target) / n_bins
    p = sps.binomtest(k, n, p0, alternative="greater").pvalue if n else float("nan")
    return {"k": k, "n": n, "share": k / n if n else float("nan"), "p0": p0,
            "enrichment": (k / n) / p0 if n else float("nan"), "p": float(p),
            "wilson": wilson(k, n)}  # fmt: skip


def _kuiper_v(counts):
    n = counts.sum(-1, keepdims=True)
    cdf = np.cumsum(counts, -1) / n
    u = np.arange(1, counts.shape[-1] + 1) / counts.shape[-1]
    return (cdf - u).max(-1) + (u - cdf).max(-1)


def kuiper_discrete(phases, n_bins=N_BINS, n_sim=20000, seed=0):
    """Kuiper's V on the 20 phase bins (circular, invariant to the bin origin), p by Monte
    Carlo from the uniform multinomial."""
    ph = np.asarray(list(phases), int)
    counts = np.bincount(ph - 1, minlength=n_bins).astype(float)
    v = float(_kuiper_v(counts[None])[0])
    rng = np.random.default_rng([0x434C, seed])
    sims = rng.multinomial(len(ph), np.full(n_bins, 1 / n_bins), size=n_sim).astype(float)
    vs = _kuiper_v(sims)
    return {"V": v, "n": len(ph), "p": float((1 + np.sum(vs >= v - 1e-12)) / (n_sim + 1))}


def rate_ratio(n_pre, e_pre, n_post, e_post):
    """Post/pre Poisson rate ratio, exact conditional test (binomial on the post count)."""
    n = n_pre + n_post
    ratio = (n_post / e_post) / (n_pre / e_pre) if n_pre > 0 and e_post > 0 else float("inf")
    p0 = e_post / (e_pre + e_post)
    p = sps.binomtest(int(n_post), int(n), p0).pvalue if n else float("nan")
    return {"n_pre": int(n_pre), "exposure_pre": float(e_pre), "n_post": int(n_post),
            "exposure_post": float(e_post), "ratio": float(ratio), "p": float(p)}  # fmt: skip


def freeman_halton(table):
    """Exact (Freeman-Halton) p of an r x 2 table: the probability of tables as or less likely
    than the observed one, with both margins fixed."""
    t = np.asarray(table, int)
    rows = t.sum(1)
    c1 = int(t[:, 0].sum())
    N = int(rows.sum())

    def logp(a):
        return (sum(gammaln(r + 1) - gammaln(x + 1) - gammaln(r - x + 1) for r, x in
                    zip(rows, a, strict=True))
                - (gammaln(N + 1) - gammaln(c1 + 1) - gammaln(N - c1 + 1)))  # fmt: skip

    obs = logp(t[:, 0])
    tot = 0.0

    def rec(i, left, acc):
        nonlocal tot
        if i == len(rows) - 1:
            if 0 <= left <= rows[i]:
                lp = logp([*acc, left])
                if lp <= obs + 1e-9:
                    tot += math.exp(lp)
            return
        for x in range(min(rows[i], left) + 1):
            rec(i + 1, left - x, [*acc, x])

    rec(0, c1, [])
    return min(1.0, tot)


def sign_flip(d, clusters, n_perm=10000, seed=0):
    """Paired differences d (one per collapsed run), sign flips of whole clusters (priors).
    Two-sided p on the mean; standardized paired difference mean/sd."""
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    d, cl_ = d[ok], [c for c, o in zip(clusters, ok, strict=True) if o]
    if len(d) < 2:
        return {"n": len(d), "mean": float("nan"), "std_diff": float("nan"),
                "p": float("nan"), "n_clusters": len(set(cl_))}  # fmt: skip
    keys = sorted(set(cl_))
    idx = np.array([keys.index(c) for c in cl_])
    sums = np.bincount(idx, weights=d, minlength=len(keys))
    obs = sums.sum() / len(d)
    if len(keys) <= 14:
        signs = np.array(list(itertools.product((1, -1), repeat=len(keys))), float)
    else:
        rng = np.random.default_rng([0x5346, seed])
        signs = rng.choice((-1.0, 1.0), size=(n_perm, len(keys)))
    null = signs @ sums / len(d)
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {"n": len(d), "n_clusters": len(keys), "mean": float(obs),
            "std_diff": float(obs / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan"),
            "p": p}  # fmt: skip


def within_prior_clustering(y, priors, seeds, n_perm=10000, seed=0):
    """Sum over priors of C(events, 2) vs a permutation of the event labels within seed (the
    by-seed counts kept). One-sided p."""
    y = np.asarray(y, int)
    keys = sorted(set(priors))
    idx = np.array([keys.index(p) for p in priors])
    seeds = np.asarray(seeds)

    def stat(yy):
        c = np.bincount(idx, weights=yy, minlength=len(keys))
        return float((c * (c - 1) / 2).sum())

    obs = stat(y)
    rng = np.random.default_rng([0x5750, seed])
    null = np.empty(n_perm)
    for b in range(n_perm):
        yy = y.copy()
        for s in np.unique(seeds):
            m = seeds == s
            yy[m] = rng.permutation(y[m])
        null[b] = stat(yy)
    return {"observed": obs, "expected": float(null.mean()),
            "ratio": obs / null.mean() if null.mean() > 0 else float("nan"),
            "p": float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))}  # fmt: skip


def _coinc_pairs(steps, priors, tol):
    order = np.argsort(steps, kind="stable")
    pairs = []
    for a in range(len(order)):
        i = order[a]
        for b in range(a + 1, len(order)):
            j = order[b]
            if steps[j] - steps[i] > tol:
                break
            if priors[i] != priors[j]:
                pairs.append((i, j))
    return np.array(pairs, int).reshape(-1, 2)


def coincidence(events, tol=WINDOW, n_perm=10000, seed=0, null="prior"):
    """Same-seed event pairs of different priors within +-tol steps. Null: the seed numbers
    permuted within prior (one random permutation of the 4 seeds per prior, applied to its
    runs' events; "prior", used for the test), or the seed labels permuted among events in the
    same phase bin ("phase", the pre-specified null; degenerate when coincident events share a bin,
    which they nearly always do)."""
    steps = np.array([e["step"] for e in events])
    seeds = np.array([e["seed"] for e in events])
    priors = [e["prior"] for e in events]
    pairs = _coinc_pairs(steps, priors, tol)
    obs = int(np.sum(seeds[pairs[:, 0]] == seeds[pairs[:, 1]])) if len(pairs) else 0
    rng = np.random.default_rng([0x434F, seed])
    keys = sorted(set(priors))
    pidx = np.array([keys.index(p) for p in priors])
    groups = {}
    for i, s in enumerate(steps):
        groups.setdefault(phase(s), []).append(i)
    sims = np.empty(n_perm)
    for b in range(n_perm):
        if null == "prior":
            perm = np.argsort(rng.random((len(keys), 4)), axis=1)
            ss = perm[pidx, seeds]
        else:
            ss = seeds.copy()
            for g in groups.values():
                ss[g] = rng.permutation(seeds[g])
        sims[b] = np.sum(ss[pairs[:, 0]] == ss[pairs[:, 1]]) if len(pairs) else 0
    return {"observed": obs, "expected": float(sims.mean()),
            "ratio": obs / sims.mean() if sims.mean() > 0 else float("inf"),
            "p": float((1 + np.sum(sims >= obs)) / (n_perm + 1)), "n_events": len(events),
            "n_close_pairs": len(pairs), "null": null}  # fmt: skip


def km_median(t, e, w=None):
    """Kaplan-Meier median (inf if S never reaches 0.5); w: case weights."""
    t, e = np.asarray(t, float), np.asarray(e, int)
    w = np.ones_like(t) if w is None else np.asarray(w, float)
    s = 1.0
    for u in np.unique(t[(e == 1) & (w > 0)]):
        at = w[t >= u].sum()
        d = w[(t == u) & (e == 1)].sum()
        if at > 0:
            s *= 1 - d / at
        if s <= 0.5 + 1e-12:
            return float(u)
    return float("inf")


def km_median_stat(t, e):
    def stat(V, W):
        W = np.asarray(W, float)
        return np.array([km_median(t, e, W[:, b]) for b in range(W.shape[1])])

    return stat


# ---------------------------------------------------------------------------------------------
# Firth logistic regression (vectorised over case-weight columns)


def _firth_core(X, y, W, fixed=None, n_iter=100, tol=1e-10, max_step=5.0):
    X, y, W = np.asarray(X, float), np.asarray(y, float), np.asarray(W, float)
    _n, p = X.shape
    B = W.shape[1]
    free = np.ones(p, bool)
    if fixed is not None:
        free[fixed] = False
    beta = np.zeros((B, p))
    for _ in range(n_iter):
        eta = beta @ X.T  # (B, n)
        mu = 1 / (1 + np.exp(-eta))
        v = mu * (1 - mu) * W.T
        info = np.einsum("bn,ni,nj->bij", v, X, X)
        inv = np.linalg.pinv(info, hermitian=True)
        h = v * np.einsum("ni,bij,nj->bn", X, inv, X)
        U = np.einsum("bn,ni->bi", W.T * (y[None] - mu) + h * (0.5 - mu), X)
        Uf = U[:, free]
        step = np.zeros_like(beta)
        step[:, free] = np.einsum(
            "bij,bj->bi", np.linalg.pinv(info[:, free][:, :, free], hermitian=True), Uf
        )
        nrm = np.abs(step).max(1, keepdims=True)
        step = np.where(nrm > max_step, step * max_step / np.maximum(nrm, 1e-300), step)
        beta = beta + step
        if np.abs(Uf).max() < tol:
            break
    eta = beta @ X.T
    mu = 1 / (1 + np.exp(-eta))
    ll = (W.T * (y[None] * np.log(np.clip(mu, 1e-300, 1)) +
                 (1 - y[None]) * np.log(np.clip(1 - mu, 1e-300, 1)))).sum(1)  # fmt: skip
    v = mu * (1 - mu) * W.T
    info = np.einsum("bn,ni,nj->bij", v, X, X)
    sign, logdet = np.linalg.slogdet(info)
    return beta, ll + 0.5 * np.where(sign > 0, logdet, -np.inf)


def firth(X, y, w=None):
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    beta, pll = _firth_core(X, y, w[:, None])
    return {"beta": beta[0], "pll": float(pll[0])}


def firth_batch(X, y, W):
    beta, pll = _firth_core(X, y, W)
    return {"beta": beta, "pll": pll}


def firth_plr_p(X, y, j, w=None):
    """Penalized likelihood-ratio p of beta_j = 0 (logistf: the penalty with the full design)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    _, full = _firth_core(X, y, w[:, None])
    _, red = _firth_core(X, y, w[:, None], fixed=[j])
    return float(sps.chi2.sf(max(0.0, 2 * (full[0] - red[0])), 1))


# ---------------------------------------------------------------------------------------------
# Data


def load_context(runs_root=None):
    """runs, registered flags, R0 per set, the design's pair features, the pair x seed table."""
    runs = b1_data.load_runs(runs_root)
    ref = json.loads(COLLAPSE_REF.read_text())
    R0 = {k: float(v["R0"]) for k, v in ref["sets"].items()}
    flags = b1_data.run_flags()
    design = json.loads(b1_data.DESIGN.read_text())
    return {"runs": runs, "R0": R0, "flags": flags, "design": design}


class RunData:
    """One run's arrays: train_log steps and loss (last row of a repeated step), the u_strat
    and stratified-ratio curves, own-set u, and resume restarts."""

    def __init__(self, run, R0):
        self.run = run
        self.key = (run.name, run.seed)
        self.name, self.seed, self.K = run.name, run.seed, run.K
        rows, dups = run.train_log()
        self.steps = np.array([r["step"] for r in rows])
        self.loss = np.array([r["loss"] for r in rows], float)
        self.unequal = sum(1 for d in dups if not d["equal"])
        self.restarts = resume_restarts(dups)
        self.cst, self.u = u_strat(run, R0)
        _, self.ratio = strat_ratio(run)
        self.lratio = np.log(np.asarray(self.ratio))
        rb = run.curve[(self.cst[-1], "stratified")]
        r0 = sum(w * R0[f"fam_{f}"] for f, w in zip(rb["families"], rb["weights"], strict=True))
        self.trivial_to_bayes = r0 / float(rb["R_bayes"])
        self.tail3_lratio = float(np.log(np.mean(
            [run.curve[(s, "stratified")]["R_net"] for s in b1_data.TAIL_STEPS])
            / float(rb["R_bayes"])))  # fmt: skip

    def first_learned(self, theta=THETA):
        return next((s for s, v in zip(self.cst, self.u, strict=True) if v <= theta), None)

    def lratio_at(self, step):
        i = self.cst.index(step)
        return float(self.lratio[i])


def build(ctx):
    """RunData for every run (cached in ctx)."""
    if "rd" not in ctx:
        ctx["rd"] = {k: RunData(r, ctx["R0"]) for k, r in ctx["runs"].items()}
    return ctx["rd"]


def events(ctx, band=BAND, first_step=FIRST_STEP, one_sided=False, theta=THETA, mult=MULT,
           registered=False):  # fmt: skip
    """{run key: event record} of every collapsed run under one event definition. registered:
    the 39 runs of results/collapse/b1.json (their stored steps)."""
    rd = build(ctx)
    out = {}
    for key, d in rd.items():
        if registered:
            if key not in ctx["flags"]["collapsed"]:
                continue
            cs = sorted(set(ctx["flags"]["collapse_steps"][key]))
        else:
            pts = scan(ctx["runs"][key], ctx["R0"], band, first_step, one_sided)
            if not pts:
                continue
            cs = sorted({p["step"] for p in pts})
        c = classify(d.cst, d.u, cs, theta)
        rec = {"run": f"{key[0]}/seed{key[1]}", "prior": key[0], "seed": key[1], "K": d.K,
               "collapsed_steps": cs, **c, "onset": None}  # fmt: skip
        if c["type"] != "P":
            on = find_onset(d.steps, d.loss, after=c["last_learned_before"],
                            until=c["first_collapsed"], mult=mult)  # fmt: skip
            if on is not None:
                lvl = pre_level(d.steps, d.loss, on)
                rec.update(onset=on, onset_phase=phase(on), onset_pre_level=lvl,
                           onset_loss=float(d.loss[np.searchsorted(d.steps, on)]),
                           recovery=recovery_step(d.steps, d.loss, on))  # fmt: skip
        out[key] = rec
    return out


def _bootstrap_share(values, priors, n_boot):
    b = cm.prior_cluster_bootstrap(np.asarray(values, float), priors, cm.weighted_mean_stat,
                                   names=["share"], n_boot=n_boot)  # fmt: skip
    return b["est"]["share"]["ci"]


def _row(aid, estimand, family, main, check=None, extra=None, r_units=False, unit=""):
    r = {"id": aid, "estimand": estimand, "family": family, "unit": unit, "r_units": r_units,
         "main": main}  # fmt: skip
    if check is not None:
        r["check"] = check
    if extra:
        r.update(extra)
    return r


# CL1 ------------------------------------------------------------------------------------------


def cl1(ctx, n_boot):
    reg = events(ctx, registered=True)
    reg_keys = set(reg)
    counts = []
    for fs in (27500, 2500):
        for one in (False, True):
            for band in BANDS:
                ev = events(ctx, band=band, first_step=fs, one_sided=one)
                n = len(ev)
                lo, hi = wilson(n, len(ctx["runs"]))
                kept = len(reg_keys & set(ev))
                counts.append({"band": band, "first_step": fs,
                               "sided": "one-sided (R_net >= (1-band) R0)" if one else "two-sided",
                               "n_runs": len(ctx["runs"]), "n_collapsed": n, "rate": n / 396,
                               "wilson_lo": lo, "wilson_hi": hi,
                               "registered_kept": kept, "registered_kept_share": kept / 39,
                               "new_vs_registered": len(set(ev) - reg_keys)})  # fmt: skip
    rob = {r["band"]: r["registered_kept_share"] for r in counts
           if r["first_step"] == 27500 and r["sided"] == "two-sided"}  # fmt: skip
    types = []
    for theta in THETAS:
        ev = events(ctx, registered=True, theta=theta)
        n = len(ev)
        for t in ("P", "C-R", "C-U"):
            k = sum(1 for e in ev.values() if e["type"] == t)
            lo, hi = wilson(k, n)
            types.append({"theta": theta, "type": t, "n": k, "of": n, "share": k / n,
                          "wilson_lo": lo, "wilson_hi": hi})  # fmt: skip
        for flag in ("partial", "final_only"):
            k = sum(1 for e in ev.values() if e[flag])
            lo, hi = wilson(k, n)
            types.append({"theta": theta, "type": f"flag: {flag}", "n": k, "of": n,
                          "share": k / n, "wilson_lo": lo, "wilson_hi": hi})  # fmt: skip
    for variant, ev in (
        ("band 2%", events(ctx, band=0.02)),
        ("band 0.5%", events(ctx, band=0.005)),
    ):
        n = len(ev)
        for t in ("P", "C-R", "C-U"):
            k = sum(1 for e in ev.values() if e["type"] == t)
            lo, hi = wilson(k, n)
            types.append({"theta": f"0.5 ({variant})", "type": t, "n": k, "of": n,
                          "share": k / n, "wilson_lo": lo, "wilson_hi": hi})  # fmt: skip
    return {"counts": counts, "types": types, "robust": rob,
            "robust_pass": min(rob[0.005], rob[0.02]) >= 0.9, "events": reg}  # fmt: skip


# CL2 ------------------------------------------------------------------------------------------


def _onsets(ev):
    return [e for e in ev.values() if e["onset"] is not None]


def _phase_tests(onsets, n_boot, label):
    pre = [e for e in onsets if e["onset"] < CAP_STEP]
    ph = [e["onset_phase"] for e in pre]
    b1 = phase_binomial(ph, (1,))
    b3 = phase_binomial(ph, (20, 1, 2))
    kp = kuiper_discrete(ph) if ph else {"V": float("nan"), "p": float("nan"), "n": 0}
    ci1 = (
        _bootstrap_share([float(p == 1) for p in ph], [e["prior"] for e in pre], n_boot)
        if ph
        else [float("nan")] * 2
    )
    ci3 = _bootstrap_share([float(p in (20, 1, 2)) for p in ph], [e["prior"] for e in pre],
                           n_boot) if ph else [float("nan")] * 2  # fmt: skip
    return {"label": label, "n_onsets": len(onsets), "n_pre_cap": len(pre),
            "n_post_cap": len(onsets) - len(pre), "phi1": b1, "phi20_1_2": b3, "kuiper": kp,
            "phi1_ci": ci1, "phi20_1_2_ci": ci3,
            "hist": np.bincount(np.asarray(ph, int) - 1, minlength=N_BINS).tolist()
            if ph else [0] * N_BINS}  # fmt: skip


def all_spikes(ctx, mult=MULT, theta=THETA, runs=None):
    """Spike events (first window of each run of flags) after each run's first learned curve
    point, all steps."""
    rd = build(ctx)
    out = []
    for key, d in rd.items():
        if runs is not None and key not in runs:
            continue
        fl = d.first_learned(theta)
        if fl is None:
            continue
        for s in spike_events(d.steps, d.loss, mult=mult, after=fl):
            out.append({"prior": key[0], "seed": key[1], "step": s, "phase": phase(s)})
    return out


def _hazard(ctx, ev, theta=THETA):
    """Onsets per run-window at risk (from the first learned curve point to the onset, or to
    the first collapsed point, or the end), split at the cap (windows <= 92,000 vs after)."""
    rd = build(ctx)
    n_pre = n_post = 0
    e_pre = np.zeros(len(rd))
    e_post = np.zeros(len(rd))
    ev_pre = np.zeros(len(rd))
    ev_post = np.zeros(len(rd))
    priors = []
    for i, (key, d) in enumerate(rd.items()):
        priors.append(key[0])
        fl = d.first_learned(theta)
        if fl is None:
            continue
        end = d.steps[-1]
        e = ev.get(key)
        if e is not None:
            if e["type"] == "P":
                continue
            end = e["onset"] if e["onset"] is not None else e["first_collapsed"]
            if e["onset"] is not None:
                if e["onset"] < CAP_STEP:
                    n_pre += 1
                    ev_pre[i] = 1
                else:
                    n_post += 1
                    ev_post[i] = 1
        w = d.steps[(d.steps > fl) & (d.steps <= end)]
        e_pre[i] = np.sum(w < CAP_STEP)
        e_post[i] = np.sum(w >= CAP_STEP)
    rr = rate_ratio(n_pre, e_pre.sum(), n_post, e_post.sum())

    def stat(V, W):
        W = np.asarray(W, float)
        a = (W * ev_post[:, None]).sum(0) / (W * e_post[:, None]).sum(0)
        b = (W * ev_pre[:, None]).sum(0) / (W * e_pre[:, None]).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(a / b)

    bt = cm.prior_cluster_bootstrap(np.zeros(len(rd)), priors, stat, names=["log_rr"],
                                    n_boot=cm.N_BOOT)  # fmt: skip
    d_ = bt["draws"][:, 0]
    ok = np.isfinite(d_)
    rr["log_ratio"] = float(np.log(rr["ratio"])) if rr["ratio"] > 0 else float("-inf")
    rr["ci_ratio"] = [float(np.exp(x)) for x in cm.percentile_ci(d_[ok])] if ok.any() else None
    rr["n_boot_finite"] = int(ok.sum())
    return rr


def _bump(ctx, theta=THETA):
    """Per non-collapsed run: mean over transitions (pre-cap, after the first learned point) of
    log L(phi = 1) - log L(phi = 20 of the previous cycle), minus the mean adjacent-window log
    change at the other 19 boundaries of the same cycles."""
    rd = build(ctx)
    vals, priors = [], []
    for key, d in rd.items():
        if key in ctx["flags"]["collapsed"]:
            continue
        fl = d.first_learned(theta)
        if fl is None:
            continue
        pos = {int(s): i for i, s in enumerate(d.steps)}
        ll = np.log(d.loss)
        bumps, base = [], []
        for t in transitions():
            if t >= CAP_STEP or t - 1 <= fl:
                continue
            a, b = pos.get(t - 1), pos.get(t + 99)
            if a is None or b is None:
                continue
            bumps.append(ll[b] - ll[a])
            for k in range(1, N_BINS):
                i0, i1 = pos.get(t - 1 + 100 * k), pos.get(t - 1 + 100 * (k + 1))
                if i0 is not None and i1 is not None:
                    base.append(ll[i1] - ll[i0])
        if bumps:
            vals.append(np.mean(bumps) - np.mean(base))
            priors.append(key[0])
    bt = cm.prior_cluster_bootstrap(np.array(vals), priors, cm.weighted_mean_stat,
                                    names=["bump"], n_boot=cm.N_BOOT)  # fmt: skip
    return {
        "n_runs": len(vals),
        "mean_log_bump": bt["est"]["bump"]["estimate"],
        "ci": bt["est"]["bump"]["ci"],
        "bump_ratio": float(np.exp(np.mean(vals))),
    }


def _resumes(ctx, ev):
    rd = build(ctx)
    rows = []
    n_after, exp_after, tot = 0, 0.0, 0
    on_all = _onsets(ev)
    for e in on_all:
        d = rd[(e["prior"], e["seed"])]
        near = [r for r in d.restarts if 0 <= e["onset"] - r <= 2000]
        rows.append({"run": e["run"], "onset": e["onset"], "restarts": d.restarts,
                     "onset_within_2000_after_restart": bool(near),
                     "unequal_resume_rows": d.unequal})  # fmt: skip
        n_after += bool(near)
        fl = d.first_learned() or 0
        span = max(1, e["onset"] - fl)
        cover = sum(min(2000, max(0, e["onset"] - r)) for r in d.restarts if r > fl)
        exp_after += min(1.0, cover / span)
        tot += 1
    coll_unequal = sorted(e["run"] for e in ev.values()
                          if rd[(e["prior"], e["seed"])].unequal)  # fmt: skip
    return {
        "n_onsets": tot,
        "onsets_within_2000_after_a_restart": n_after,
        "expected_under_uniform": exp_after,
        "collapsed_runs_with_unequal_resume_rows": coll_unequal,
        "rows": rows,
    }


def cl2(ctx, n_boot):
    reg = events(ctx, registered=True)
    variants = {
        "main (registered 39, 3x)": reg,
        "check (band 2%, 3x)": events(ctx, band=0.02),
        "onset 2x": events(ctx, registered=True, mult=2.0),
        "onset 5x": events(ctx, registered=True, mult=5.0),
    }
    tests = {k: _phase_tests(_onsets(v), n_boot, k) for k, v in variants.items()}
    coll = ctx["flags"]["collapsed"]
    sp_all = all_spikes(ctx)
    sp_pre = [s for s in sp_all if s["step"] < CAP_STEP]
    sp_nc = [s for s in sp_pre if (s["prior"], s["seed"]) not in coll]
    sp = {"all runs": phase_binomial([s["phase"] for s in sp_pre]),
          "never-collapsed runs": phase_binomial([s["phase"] for s in sp_nc]),
          "all runs {20,1,2}": phase_binomial([s["phase"] for s in sp_pre], (20, 1, 2)),
          "kuiper": kuiper_discrete([s["phase"] for s in sp_pre]),
          "tests_all": {"phi1": phase_binomial([s["phase"] for s in sp_pre]),
                        "phi20_1_2": phase_binomial([s["phase"] for s in sp_pre], (20, 1, 2)),
                        "kuiper": kuiper_discrete([s["phase"] for s in sp_pre])},
          "tests_never": {"phi1": phase_binomial([s["phase"] for s in sp_nc]),
                          "phi20_1_2": phase_binomial([s["phase"] for s in sp_nc], (20, 1, 2)),
                          "kuiper": kuiper_discrete([s["phase"] for s in sp_nc])},
          "ci_phi1": _bootstrap_share([float(s["phase"] == 1) for s in sp_pre],
                                      [s["prior"] for s in sp_pre], n_boot),
          "n_events": len(sp_all), "n_pre_cap": len(sp_pre), "n_runs_with_spikes":
          len({(s["prior"], s["seed"]) for s in sp_all}),
          "hist": np.bincount(np.asarray([s["phase"] for s in sp_pre]) - 1,
                              minlength=N_BINS).tolist()}  # fmt: skip
    hz = _hazard(ctx, reg)
    hz_chk = _hazard(ctx, variants["check (band 2%, 3x)"])
    return {"tests": tests, "spikes": sp, "hazard": hz, "hazard_check": hz_chk,
            "bump": _bump(ctx), "resumes": _resumes(ctx, reg), "events": variants,
            "curriculum_check": curriculum_check(ctx),
            "spike_list": sp_all}  # fmt: skip


def cl2_rows(r):
    m, c = r["tests"]["main (registered 39, 3x)"], r["tests"]["check (band 2%, 3x)"]

    def ver(t, key, est="enrichment"):
        return {
            "estimate": t[key][est] - 1 if est == "enrichment" else t[key][est],
            "p": t[key]["p"],
            "n": t[key]["n"],
        }

    rows = [
        _row(
            "CL2",
            "onsets at phi = 1 (pre-cap): enrichment over 1/20 minus 1",
            FAM_TIMING,
            {**ver(m, "phi1"), "share": m["phi1"]["share"], "ci_share": m["phi1_ci"]},
            {**ver(c, "phi1"), "share": c["phi1"]["share"]},
            unit="ratio - 1",
        ),
        _row(
            "CL2",
            "onsets at phi in {20, 1, 2} (pre-cap): enrichment over 3/20 minus 1",
            FAM_TIMING,
            {
                **ver(m, "phi20_1_2"),
                "share": m["phi20_1_2"]["share"],
                "ci_share": m["phi20_1_2_ci"],
            },
            {**ver(c, "phi20_1_2"), "share": c["phi20_1_2"]["share"]},
            unit="ratio - 1",
        ),
        _row(
            "CL2",
            "onset phases non-uniform (Kuiper V)",
            FAM_TIMING,
            {"estimate": m["kuiper"]["V"], "p": m["kuiper"]["p"], "n": m["kuiper"]["n"]},
            {"estimate": c["kuiper"]["V"], "p": c["kuiper"]["p"], "n": c["kuiper"]["n"]},
            unit="V",
        ),
    ]
    s = r["spikes"]
    for key, est, txt in (
        ("phi1", "enrichment", "at phi = 1: enrichment over 1/20 minus 1"),
        ("phi20_1_2", "enrichment", "at phi in {20, 1, 2}: enrichment over 3/20 minus 1"),
        ("kuiper", "V", "phases non-uniform (Kuiper V)"),
    ):
        a, b = s["tests_all"][key], s["tests_never"][key]
        off = 1 if est == "enrichment" else 0
        rows.append(_row("CL2", f"all loss spikes (pre-cap, after learned) {txt}", FAM_TIMING,
                         {"estimate": a[est] - off, "p": a["p"], "n": a["n"],
                          **({"share": a["share"]} if "share" in a else {}),
                          **({"ci_share": s["ci_phi1"]} if key == "phi1" else {})},
                         {"estimate": b[est] - off, "p": b["p"], "n": b["n"]},
                         unit="ratio - 1" if off else "V"))  # fmt: skip
    hz, hc = r["hazard"], r["hazard_check"]
    rows.append(_row("CL2", "onset hazard after vs before the cap at 92,001 (log rate ratio)",
                     FAM_TIMING,
                     {"estimate": hz["log_ratio"], "p": hz["p"], "ratio": hz["ratio"],
                      "ci_ratio": hz["ci_ratio"], "n_pre": hz["n_pre"], "n_post": hz["n_post"],
                      "exposure_pre": hz["exposure_pre"], "exposure_post": hz["exposure_post"]},
                     {"estimate": hc["log_ratio"], "p": hc["p"], "ratio": hc["ratio"],
                      "n_pre": hc["n_pre"], "n_post": hc["n_post"]},
                     unit="log ratio"))  # fmt: skip
    return rows


# CL7 ------------------------------------------------------------------------------------------


def cl7(ctx, r2, n_perm=10000):
    reg_on = [{"prior": e["prior"], "seed": e["seed"], "step": e["onset"]}
              for e in _onsets(r2["events"]["main (registered 39, 3x)"])]  # fmt: skip
    chk_on = [{"prior": e["prior"], "seed": e["seed"], "step": e["onset"]}
              for e in _onsets(r2["events"]["check (band 2%, 3x)"])]  # fmt: skip
    sp = r2["spike_list"]
    out = {"onsets": coincidence(reg_on, n_perm=n_perm),
           "onsets_plan_null": coincidence(reg_on, n_perm=n_perm, null="phase"),
           "onsets_check": coincidence(chk_on, n_perm=n_perm),
           "onsets_exact_window": coincidence(reg_on, tol=0, n_perm=n_perm),
           "spikes": coincidence(sp, n_perm=min(n_perm, 4000)),
           "spikes_never_collapsed": coincidence(
               [s for s in sp if (s["prior"], s["seed"]) not in ctx["flags"]["collapsed"]],
               n_perm=min(n_perm, 4000))}  # fmt: skip
    # the coincident onset pairs, named
    pairs = []
    for a, b in itertools.combinations(reg_on, 2):
        if (
            a["seed"] == b["seed"]
            and a["prior"] != b["prior"]
            and abs(a["step"] - b["step"]) <= 100
        ):
            pairs.append({"seed": a["seed"], "a": a["prior"], "b": b["prior"],
                          "steps": [a["step"], b["step"]]})  # fmt: skip
    out["coincident_onset_pairs"] = pairs
    return out


def cl7_rows(r):
    o, c = r["onsets"], r["onsets_check"]
    s, sn = r["spikes"], r["spikes_never_collapsed"]
    return [
        _row(
            "CL7",
            "same-seed onset pairs within +-1 window (log (obs + .5)/(exp + .5))",
            FAM_TIMING,
            {
                "estimate": _log_oe(o["observed"], o["expected"]),
                "p": o["p"],
                "observed": o["observed"],
                "expected": o["expected"],
            },
            {
                "estimate": _log_oe(c["observed"], c["expected"]),
                "p": c["p"],
                "observed": c["observed"],
                "expected": c["expected"],
            },
            unit="log ratio",
        ),
        _row(
            "CL7",
            "same-seed loss-spike pairs within +-1 window (log (obs + .5)/(exp + .5))",
            FAM_TIMING,
            {
                "estimate": _log_oe(s["observed"], s["expected"]),
                "p": s["p"],
                "observed": s["observed"],
                "expected": s["expected"],
            },
            {
                "estimate": _log_oe(sn["observed"], sn["expected"]),
                "p": sn["p"],
                "observed": sn["observed"],
                "expected": sn["expected"],
            },
            unit="log ratio",
        ),
    ]


def _log(x):
    return (
        float(np.log(x))
        if x > 0 and math.isfinite(x)
        else (float("-inf") if x == 0 else float("nan"))
    )


def _log_oe(o, e):
    """log((observed + 0.5) / (expected + 0.5)): finite when nothing is observed."""
    return float(np.log((o + 0.5) / (e + 0.5)))


# CL3 ------------------------------------------------------------------------------------------


def _firth_boot(X, y, priors, families, j, n_boot, keep):
    """Firth fit (coefficient j), its PLR p, prior-cluster and family-multiplier bootstraps.
    keep: rows used (a check variant drops rows). Degenerate resamples (no variation of the
    covariate) are left out of the percentile interval and counted."""
    X, y = X[keep], y[keep]
    pri = [p for p, k in zip(priors, keep, strict=True) if k]
    fam = [f for f, k in zip(families, keep, strict=True) if k]
    est = firth(X, y)["beta"][j]
    p_plr = firth_plr_p(X, y, j)

    def stat(V, W):
        W = np.asarray(W, float)
        b = firth_batch(X, y, W)["beta"][:, j]
        xw = X[:, j][:, None]
        m = (W * xw).sum(0) / W.sum(0)
        var = (W * (xw - m) ** 2).sum(0) / W.sum(0)
        ev = (W * y[:, None]).sum(0)
        return np.where((var > 1e-12) & (ev > 0), b, np.nan)

    out = {"estimate": float(est), "p_plr": p_plr, "n": len(y), "events": int(y.sum())}
    for name, fn, arg in (
        ("prior", cm.prior_cluster_bootstrap, pri),
        ("family", cm.family_multiplier_bootstrap, fam),
    ):
        bt = fn(np.zeros(len(y)), arg, stat, names=["b"], n_boot=n_boot)
        d = bt["draws"][:, 0]
        ok = np.isfinite(d)
        out[f"ci_{name}"] = cm.percentile_ci(d[ok]) if ok.sum() > 10 else [float("nan")] * 2
        out[f"p_{name}"] = cm.two_sided_p(d[ok]) if ok.sum() > 10 else float("nan")
        out[f"degenerate_{name}"] = int((~ok).sum())
    out["p"] = out["p_prior"]
    return out


def _run_table(ctx):
    rd = build(ctx)
    keys = sorted(rd)
    reg = events(ctx, registered=True)
    b2 = events(ctx, band=0.02)
    rows = []
    for k in keys:
        d = rd[k]
        rows.append({"key": k, "prior": k[0], "seed": k[1], "families": list(d.run.prior),
                     "size": d.K, "log_trivial_to_bayes": math.log(d.trivial_to_bayes),
                     "y": int(k in reg), "type": reg[k]["type"] if k in reg else "",
                     "y_b2": int(k in b2)})  # fmt: skip
    return rows


def cl3(ctx, n_boot):
    rows = _run_table(ctx)
    n = len(rows)
    y = np.array([r["y"] for r in rows], float)
    yC = np.array([1.0 if r["type"] in ("C-R", "C-U") else 0.0 for r in rows])
    keepC = np.array([r["type"] != "P" for r in rows])
    y2 = np.array([r["y_b2"] for r in rows], float)
    seeds = np.array([r["seed"] for r in rows])
    S = np.stack([(seeds == s).astype(float) for s in (1, 2, 3)], 1)
    priors = [r["prior"] for r in rows]
    fams = [r["families"] for r in rows]
    allk = np.ones(n, bool)
    covs = [("prior size (per family)", np.array([r["size"] for r in rows], float), "per unit")]
    lt = np.array([r["log_trivial_to_bayes"] for r in rows])
    covs.append(("log trivial-to-Bayes ratio (per SD)", (lt - lt.mean()) / lt.std(), "per SD"))
    bank = json.loads(b1_data.DESIGN.read_text())["bank"]
    for f in bank:
        covs.append((f"contains {f}", np.array([float(f in r["families"]) for r in rows]),
                     "membership"))  # fmt: skip
    out = []
    for name, x, unit in covs:
        X = np.c_[np.ones(n), x, S]
        m = _firth_boot(X, y, priors, fams, 1, n_boot, allk)
        c = _firth_boot(X, yC, priors, fams, 1, n_boot, keepC)
        c2 = _firth_boot(X, y2, priors, fams, 1, n_boot, allk)
        rec = {"covariate": name, "unit": unit, "main": m, "check": c, "band2": c2}
        if unit == "membership":
            a = x > 0
            rec["risk_with"] = float(y[a].mean())
            rec["risk_without"] = float(y[~a].mean())
            rec["risk_difference"] = rec["risk_with"] - rec["risk_without"]
            rec["n_runs_with"] = int(a.sum())
        out.append(rec)
    # seed: Freeman-Halton 4 x 2
    seed_tab = {}
    for lab, yy, keep in (("main", y, allk), ("check", yC, keepC), ("band2", y2, allk)):
        t = [[int(yy[(seeds == s) & keep].sum()), int(((seeds == s) & keep).sum() -
              yy[(seeds == s) & keep].sum())] for s in range(4)]  # fmt: skip
        seed_tab[lab] = {"table": t, "p": freeman_halton(t),
                         "max_minus_min_rate": max(a / (a + b) for a, b in t)
                         - min(a / (a + b) for a, b in t)}  # fmt: skip
    clus = {
        lab: within_prior_clustering(
            yy[keep], [p for p, k in zip(priors, keep, strict=True) if k], seeds[keep]
        )
        for lab, yy, keep in (("main", y, allk), ("check", yC, keepC), ("band2", y2, allk))
    }
    return {
        "covariates": out,
        "seed": seed_tab,
        "clustering": clus,
        "pairs": cl3_pairs(ctx, n_boot),
    }


def cl3_pairs(ctx, n_boot):
    """Pair level: the same-seed difference collapse(P') - collapse(S) on K, log novelty, d_rel
    (one at a time with an intercept); two-way (j x seed) bootstrap, j-only and Satterthwaite
    beside."""
    reg = events(ctx, registered=True)
    b2 = events(ctx, band=0.02)
    feats = {("+".join(p["S"]), p["j"]): p for p in ctx["design"]["pairs"]}
    with open(PAIR_SEED) as f:
        rows = [r for r in csv.DictReader(f) if r["measure"] == "Pp"]
    order = sorted({(r["S"], r["j"]) for r in rows}, key=lambda k: (int(feats[k]["K"]), k))

    def key(run):
        name, s = run.rsplit("/seed", 1)
        return (name, int(s))

    out = {}
    for lab, ev, typeC in (("main", reg, False), ("check", reg, True), ("band2", b2, False)):
        M = np.full((len(order), 4), np.nan)
        for r in rows:
            i = order.index((r["S"], r["j"]))
            kP, kPp = key(r["run_P"]), key(r["run_Pp"])

            def flag(k, ev=ev, typeC=typeC):
                e = ev.get(k)
                if e is None:
                    return 0.0
                if typeC and e["type"] == "P":
                    return np.nan
                return 1.0

            M[i, int(r["seed"])] = flag(kPp) - flag(kP)
        out[lab] = M
    res = []
    js = [k[1] for k in order]
    for cname, getx in (
        ("K", lambda p: p["K"]),
        ("log novelty", lambda p: p["log_novelty"]),
        ("d_rel", lambda p: p["d_rel"]),
    ):
        x = np.array([float(getx(feats[k])) for k in order])
        X = np.c_[np.ones(len(x)), x]
        rec = {"covariate": cname}
        for lab, M in out.items():
            tw = cm.two_way(M, js, cm.wls_stat(X), names=["a", "b"], n_boot=n_boot)
            e = tw["est"]["b"]
            rec[lab] = {"estimate": e["estimate"], "ci": e["ci"], "p": e["p"],
                        "j_only": e["j_only"], "satterthwaite": e["satterthwaite"],
                        "n_pairs": int(np.isfinite(M).any(1).sum())}  # fmt: skip
        res.append(rec)
    mean_diff = {lab: float(np.nanmean(M)) for lab, M in out.items()}
    return {"fits": res, "mean_difference": mean_diff, "n_pairs": len(order)}


def cl3_rows(r):
    rows = []
    for c in r["covariates"]:
        m, k = c["main"], c["check"]
        rows.append(_row("CL3", f"collapse log OR: {c['covariate']} (Firth, seed FE)", FAM_RISK,
                         {"estimate": m["estimate"], "p": m["p"], "ci": m["ci_prior"],
                          "ci_family": m["ci_family"], "p_family": m["p_family"],
                          "p_plr": m["p_plr"], "n": m["n"], "events": m["events"]},
                         {"estimate": k["estimate"], "p": k["p"], "ci": k["ci_prior"],
                          "n": k["n"], "events": k["events"]},
                         {"band2": {"estimate": c["band2"]["estimate"], "p": c["band2"]["p"]},
                          "risk_difference": c.get("risk_difference")},
                         unit="log OR " + c["unit"]))  # fmt: skip
    s = r["seed"]
    rows.append(_row("CL3", "collapse rate differs by seed (Freeman-Halton 4 x 2)", FAM_RISK,
                     {"estimate": s["main"]["max_minus_min_rate"], "p": s["main"]["p"],
                      "table": s["main"]["table"]},
                     {"estimate": s["check"]["max_minus_min_rate"], "p": s["check"]["p"],
                      "table": s["check"]["table"]}, unit="max - min rate"))  # fmt: skip
    cl_ = r["clustering"]
    rows.append(_row("CL3", "within-prior clustering of collapses (log observed/expected "
                     "same-prior pairs)", FAM_RISK,
                     {"estimate": _log(cl_["main"]["ratio"]), "p": cl_["main"]["p"],
                      "observed": cl_["main"]["observed"], "expected": cl_["main"]["expected"]},
                     {"estimate": _log(cl_["check"]["ratio"]), "p": cl_["check"]["p"],
                      "observed": cl_["check"]["observed"], "expected": cl_["check"]["expected"]},
                     unit="log ratio"))  # fmt: skip
    for f in r["pairs"]["fits"]:
        m, k = f["main"], f["check"]
        rows.append(_row("CL3", f"pair level: collapse(P') - collapse(S) on {f['covariate']}",
                         FAM_RISK,
                         {"estimate": m["estimate"], "p": m["p"], "ci": m["ci"],
                          "j_only": m["j_only"], "satterthwaite": m["satterthwaite"],
                          "n_pairs": m["n_pairs"]},
                         {"estimate": k["estimate"], "p": k["p"], "ci": k["ci"],
                          "n_pairs": k["n_pairs"]},
                         {"band2": {"estimate": f["band2"]["estimate"], "p": f["band2"]["p"]}},
                         unit="probability difference per unit"))  # fmt: skip
    return rows


# CL4 ------------------------------------------------------------------------------------------


def _siblings(rd, key, coll):
    return [rd[(key[0], s)] for s in range(4) if (key[0], s) in rd and s != key[1]
            and (key[0], s) not in coll]  # fmt: skip


def cl4_data(ctx, ev):
    rd = build(ctx)
    coll = set(ev)
    out = []
    for key, e in ev.items():
        if e["type"] == "P":
            continue
        d = rd[key]
        sib = _siblings(rd, key, coll)
        rec = {"run": e["run"], "prior": key[0], "type": e["type"], "n_siblings": len(sib),
               "families": list(d.run.prior), "onset": e["onset"]}  # fmt: skip
        if e["onset"] is not None:
            rs = e.get("recovery")
            rec["recovery_steps"] = (rs - e["onset"]) if rs is not None else LAST_STEP - e["onset"]
            rec["recovered_loss"] = rs is not None
            rec["steps_left"] = (LAST_STEP - rs) if rs is not None else None
        tl = e["last_learned_before"]
        ub = d.u[d.cst.index(tl)]
        rc = next((s for s, v in zip(d.cst, d.u, strict=True)
                   if s > e["first_collapsed"] and v <= RECOVERY * ub), None)  # fmt: skip
        rec["curve_recovery_steps"] = (
            (rc - e["first_collapsed"]) if rc else (LAST_STEP - e["first_collapsed"])
        )
        rec["recovered_curve"] = rc is not None
        if sib:
            rec["d"] = d.tail3_lratio - float(np.mean([s.tail3_lratio for s in sib]))
            rec["d_pre"] = d.lratio_at(tl) - float(np.mean([s.lratio_at(tl) for s in sib]))
            rec["did"] = rec["d"] - rec["d_pre"]
        out.append(rec)
    return out


def _mean_boot(vals, priors, fams, n_boot):
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return {"estimate": float("nan"), "ci": [float("nan")] * 2, "p": float("nan"), "n": 0}
    pr = [p for p, o in zip(priors, ok, strict=True) if o]
    fm = [f for f, o in zip(fams, ok, strict=True) if o]
    b = cm.prior_cluster_bootstrap(v[ok], pr, cm.weighted_mean_stat, names=["m"], n_boot=n_boot)
    f = cm.family_multiplier_bootstrap(v[ok], fm, cm.weighted_mean_stat, names=["m"],
                                       n_boot=n_boot)  # fmt: skip
    return {
        "estimate": b["est"]["m"]["estimate"],
        "ci": b["est"]["m"]["ci"],
        "p": b["est"]["m"]["p"],
        "ci_family": f["est"]["m"]["ci"],
        "p_family": f["est"]["m"]["p"],
        "n": int(ok.sum()),
        "n_priors": len(set(pr)),
    }


def _slope_boot(x, y, priors, n_boot):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return {"estimate": float("nan"), "ci": [float("nan")] * 2, "p": float("nan"), "n": 0}
    X = np.c_[np.ones(ok.sum()), x[ok]]
    pr = [p for p, o in zip(priors, ok, strict=True) if o]
    b = cm.prior_cluster_bootstrap(y[ok], pr, cm.wls_stat(X), names=["a", "b"], n_boot=n_boot)
    return {
        "estimate": b["est"]["b"]["estimate"],
        "ci": b["est"]["b"]["ci"],
        "p": b["est"]["b"]["p"],
        "n": int(ok.sum()),
    }


def cl4(ctx, n_boot):
    reg = events(ctx, registered=True)
    out = {}
    for lab, ev in (("main", reg), ("check", events(ctx, band=0.02))):
        data = cl4_data(ctx, ev)
        pri = [r["prior"] for r in data]
        fam = [r["families"] for r in data]

        def g(k, data=data):
            return [r.get(k) if r.get(k) is not None else np.nan for r in data]

        on = [r for r in data if r["onset"] is not None]
        km = km_median([r["recovery_steps"] for r in on], [int(r["recovered_loss"]) for r in on])
        kmb = cm.prior_cluster_bootstrap(np.zeros(len(on)), [r["prior"] for r in on],
                                         km_median_stat(np.array([r["recovery_steps"] for r in on],
                                                                 float),
                                                        np.array([int(r["recovered_loss"])
                                                                  for r in on])),
                                         names=["km"], n_boot=n_boot)  # fmt: skip
        kmc = km_median([r["curve_recovery_steps"] for r in data],
                        [int(r["recovered_curve"]) for r in data])  # fmt: skip
        cr = [r.get("d", np.nan) if r["type"] == "C-R" else np.nan for r in data]
        steps_left = [(r["steps_left"] / 10000) if r.get("steps_left") is not None else np.nan
                      for r in data]  # fmt: skip
        out[lab] = {"n": len(data), "n_with_onset": len(on),
                    "km_median_loss": km, "km_ci": cm.percentile_ci(
                        kmb["draws"][:, 0][np.isfinite(kmb["draws"][:, 0])])
                    if np.isfinite(kmb["draws"][:, 0]).sum() > 10 else [float("nan")] * 2,
                    "km_inf_share": float(np.mean(~np.isfinite(kmb["draws"][:, 0]))),
                    "n_recovered_loss": sum(r["recovered_loss"] for r in on),
                    "km_median_curve": kmc,
                    "n_recovered_curve": sum(r["recovered_curve"] for r in data),
                    "mean_d": _mean_boot(g("d"), pri, fam, n_boot),
                    "mean_d_CR": _mean_boot(cr, pri, fam, n_boot),
                    "slope_d_steps_left": _slope_boot(steps_left, g("d"), pri, n_boot),
                    "did": _mean_boot(g("did"), pri, fam, n_boot), "data": data}  # fmt: skip
    return out


def cl4_rows(r):
    m, c = r["main"], r["check"]
    rows = []
    for key, name in (("mean_d", ("collapsed minus siblings: mean d = log tail3 strat. ratio "
                       "difference (type C)")),
                      ("mean_d_CR", "mean d among C-R runs"),
                      ("slope_d_steps_left", ("slope of d on steps left after recovery "
                       "(per 10,000 steps)")),
                      ("did", ("difference-in-differences: d at the tail minus d at the last "
                       "learned point before collapse"))):  # fmt: skip
        rows.append(_row("CL4", name, FAM_REC, dict(m[key]), dict(c[key]), unit="log ratio",
                         extra={"min_effect_log1.05_met": bool(abs(m[key]["estimate"])
                                                                >= math.log(1.05))}))  # fmt: skip
    return rows


# CL5 ------------------------------------------------------------------------------------------

FEATURES = (("a", "relative loss level (log mean loss)"), ("b", "SD of log loss"),
            ("c", "count of minor spikes (>= 1.5x the local median)"))  # fmt: skip


def features(d, s_o, L):
    """Precursor features of RunData d before (pseudo-)onset s_o over L steps: a, b, c over the
    train_log windows s_o - L <= step < s_o; d: log stratified ratio at the last curve point
    before s_o; e: slope of the log ratio (per 10,000 steps) over the curve points in
    [s_o - 10,000, s_o)."""
    m = (d.steps >= s_o - L) & (d.steps < s_o)
    idx = np.nonzero(m)[0]
    out = {}
    if len(idx) == L // WINDOW and idx[0] >= LOOKBACK:
        ll = np.log(d.loss[idx])
        out["a"] = float(np.log(np.mean(d.loss[idx])))
        out["b"] = float(ll.std(ddof=1))
        out["c"] = float(sum(d.loss[i] >= MINOR * _local_median(d.loss, i) for i in idx))
    cs = np.asarray(d.cst)
    before = np.nonzero(cs < s_o)[0]
    if len(before):
        out["d"] = float(d.lratio[before[-1]])
    w = np.nonzero((cs >= s_o - 10000) & (cs < s_o))[0]
    if len(w) >= 3:
        out["e"] = float(np.polyfit(cs[w] / 10000, d.lratio[w], 1)[0])
    return out


def cl5_data(ctx, ev):
    rd = build(ctx)
    coll = set(ev)
    placebo = [d for k, d in rd.items() if k not in coll]
    out = []
    for key, e in ev.items():
        if e["onset"] is None:
            continue
        d = rd[key]
        sib = _siblings(rd, key, coll)
        rec = {"run": e["run"], "prior": key[0], "onset": e["onset"], "n_siblings": len(sib)}
        for L in PRE_WINDOWS:
            fc = features(d, e["onset"], L)
            fs = [features(s, e["onset"], L) for s in sib]
            fp = [features(p, e["onset"], L) for p in placebo]
            for f in ("a", "b", "c", "d", "e"):
                if (f in ("d", "e")) and L != 10000:
                    continue
                tag = f if f in ("d", "e") else f"{f}{L}"
                sv = [x[f] for x in fs if f in x]
                if f in fc and sv:
                    rec[f"diff_{tag}"] = fc[f] - float(np.mean(sv))
                pv = np.array([x[f] for x in fp if f in x])
                if f in fc and len(pv):
                    rec[f"auc_{tag}"] = float(np.mean(pv < fc[f]) + 0.5 * np.mean(pv == fc[f]))
        out.append(rec)
    return out


TAGS = ("a2000", "b2000", "c2000", "a10000", "b10000", "c10000", "d", "e")
TAG_NAMES = {"a": "relative loss level (log mean loss)", "b": "SD of log loss",
             "c": "count of minor spikes (>= 1.5x)", "d": "log strat. curve ratio at the last "
             "point before onset", "e": "slope of log strat. ratio over 10,000 steps"}  # fmt: skip


def cl5(ctx, n_boot):
    out = {}
    for lab, ev in (("main", events(ctx, registered=True)), ("check", events(ctx, band=0.02))):
        data = cl5_data(ctx, ev)
        res = {}
        for t in TAGS:
            vals = [r.get(f"diff_{t}", np.nan) for r in data]
            pri = [r["prior"] for r in data]
            sf = sign_flip(vals, pri)
            ok = np.isfinite(vals)
            bt = (cm.prior_cluster_bootstrap(np.asarray(vals)[ok],
                                             [p for p, o in zip(pri, ok, strict=True) if o],
                                             cm.weighted_mean_stat, names=["m"], n_boot=n_boot)
                  if ok.sum() >= 2 else None)  # fmt: skip
            auc = np.array([r.get(f"auc_{t}", np.nan) for r in data])
            oka = np.isfinite(auc)
            ab = (cm.prior_cluster_bootstrap(auc[oka], [p for p, o in zip(pri, oka, strict=True)
                                                        if o],
                                             cm.weighted_mean_stat, names=["m"], n_boot=n_boot)
                  if oka.sum() >= 2 else None)  # fmt: skip
            res[t] = {**sf, "ci": bt["est"]["m"]["ci"] if bt else None,
                      "auc": float(auc[oka].mean()) if oka.any() else float("nan"),
                      "auc_ci": ab["est"]["m"]["ci"] if ab else None}  # fmt: skip
        out[lab] = {"tests": res, "n_onsets": len(data), "data": data}
    return out


def cl5_rows(r):
    rows = []
    for t in TAGS:
        m, c = r["main"]["tests"][t], r["check"]["tests"][t]
        L = t[1:] if t[0] in "abc" else ("10000" if t == "e" else "last point")
        rows.append(_row("CL5", f"precursor {t[0]}: {TAG_NAMES[t[0]]} (window {L}), "
                         "collapsed minus siblings", FAM_PRE,
                         {"estimate": m["mean"], "p": m["p"], "ci": m["ci"],
                          "std_diff": m["std_diff"], "auc_vs_placebo": m["auc"],
                          "auc_ci": m["auc_ci"], "n": m["n"], "n_clusters": m["n_clusters"]},
                         {"estimate": c["mean"], "p": c["p"], "std_diff": c["std_diff"],
                          "auc_vs_placebo": c["auc"], "n": c["n"]},
                         unit="paired difference"))  # fmt: skip
    return rows


# CL6, snapshot part ---------------------------------------------------------------------------
# The snapshot job (scripts/explore_collapse_probe.py snapshots): per B1 run
# and snapshot (27,344, 54,688, 82,032, and state.pt at 109,375), the total parameter norm and per
# layer the QK norms and LayerNorm gains. The raw table (1 MB gzipped) stays outside the checkout
# ($CPFN_DATA/explore/synced/cl6_snap); its manifest is committed and its SHA-256 checked. CL6's
# task part (task_stats.csv.gz) has not run.

CL6_SNAP_DIR = cm.paths.data_root() / "explore" / "synced" / "cl6_snap"
CL6_MANIFEST = (
    REPO / "results" / "explore" / "collapse" / "jobs" / "cl6_snap" / "manifest_snapshots.json"
)
CL6_RAW = "snapshot_stats.csv.gz"
SNAP_STEPS = (27344, 54688, 82032)  # B1's snapshots before the final state
SNAP_FEATURES = (("total", "log total parameter norm"),
                 ("qk", "log mean over layers of |W_q| |W_k|"),
                 ("qk_spec", "log max over layers of the spectral norm of W_q^T W_k"),
                 ("ln_mean", "log mean LayerNorm gain (ln_1, ln_2 per layer, ln_f)"),
                 ("ln_max", "log max LayerNorm gain"))  # fmt: skip


def load_snapshots(path=CL6_SNAP_DIR, manifest=CL6_MANIFEST):
    """(rows, record) of the snapshot job: refuses a job run from a dirty tree and a raw table whose
    SHA-256 differs from the committed manifest."""
    import gzip

    path = Path(path)
    man = json.loads(Path(manifest).read_text())
    git = man.get("git") or {}
    if git.get("dirty") or git.get("allow_dirty"):
        raise ValueError(f"{manifest}: the snapshot job ran from a dirty tree")
    want = {o["path"]: o["sha256"] for o in man["outputs"]}
    if want.get(CL6_RAW) != cm.sha256(path / CL6_RAW):
        raise ValueError(f"{path / CL6_RAW}: SHA-256 differs from the job's manifest")
    rows = []
    with gzip.open(path / CL6_RAW, "rt", newline="") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if k in ("seed", "step"):
                    out[k] = int(v)
                elif k == "layer":
                    out[k] = int(v) if v != "" else ""
                elif k in ("block", "prior", "file"):
                    out[k] = v
                else:
                    out[k] = float(v) if v != "" else None
            rows.append(out)
    rec = {"raw": str(path / CL6_RAW), "manifest": str(manifest), "git": git,
           "sha256": want[CL6_RAW], "n_rows": len(rows), "command": man.get("command")}  # fmt: skip
    return rows, rec


def snapshot_features(rows):
    """{(prior, seed, step): {feature: value}} of B1 snapshot rows (SNAP_FEATURES, all in logs)."""
    by = {}
    for r in rows:
        if r.get("block", "b1") != "b1":
            continue
        by.setdefault((r["prior"], int(r["seed"]), int(r["step"])), []).append(r)
    out = {}
    for key, rs in by.items():
        top = next(r for r in rs if r["layer"] == "")
        lay = [r for r in rs if r["layer"] != ""]
        ln_means = [r[f"{x}_gain_mean"] for r in lay for x in ("ln_1", "ln_2")]
        ln_maxes = [r[f"{x}_gain_max"] for r in lay for x in ("ln_1", "ln_2")]
        if top.get("ln_f_gain_mean") is not None:
            ln_means.append(top["ln_f_gain_mean"])
            ln_maxes.append(top["ln_f_gain_max"])
        out[key] = {"total": math.log(top["total_norm"]),
                    "qk": math.log(np.mean([r["qk_norm_product"] for r in lay])),
                    "qk_spec": math.log(max(r["qk_spectral"] for r in lay)),
                    "ln_mean": math.log(np.mean(ln_means)),
                    "ln_max": math.log(max(ln_maxes))}  # fmt: skip
    return out


def pre_snapshot(onset, steps=SNAP_STEPS):
    """The last snapshot step strictly before onset, or None."""
    before = [s for s in steps if s < onset]
    return before[-1] if before else None


def _during_snapshot(e, steps=(*SNAP_STEPS, LAST_STEP)):
    end = e.get("recovery") or LAST_STEP + 1
    steps = sorted(set(steps))
    inside = [s for s in steps if e["onset"] <= s < end]
    return inside[0] if inside else None


def cl6_skipped(ev, feats, steps=SNAP_STEPS):
    """Counts of events CL6's pre-onset comparison cannot use, by reason."""
    out = {}
    for e in ev.values():
        if e.get("onset") is None:
            reason = "no onset"
        elif pre_snapshot(e["onset"], steps) is None:
            reason = "onset before the first snapshot"
        elif (e["prior"], e["seed"], pre_snapshot(e["onset"], steps)) not in feats:
            reason = "snapshot missing"
        else:
            continue
        out[reason] = out.get(reason, 0) + 1
    return out


def cl6_data(ev, feats, names=SNAP_FEATURES, steps=SNAP_STEPS):
    """Per collapsed run with an onset and a snapshot before it: the features at the last
    snapshot before onset minus the mean of its non-collapsed sibling seeds at the same step
    (diff_<f>), and the AUC against every non-collapsed run at that step (auc_<f>); beside, the
    same difference at the first snapshot inside the collapse (onset <= step < recovery;
    during_<f>, descriptive)."""
    coll = set(ev)
    keys = {(p, s) for p, s, _ in feats}
    out = []
    for key, e in ev.items():
        if e.get("onset") is None:
            continue
        st = pre_snapshot(e["onset"], steps)
        if st is None or (key[0], key[1], st) not in feats:
            continue
        sib = [(key[0], s) for s in range(4) if s != key[1] and (key[0], s) not in coll
               and (key[0], s, st) in feats]  # fmt: skip
        pla = [k for k in keys if k not in coll and (*k, st) in feats]
        fc = feats[(key[0], key[1], st)]
        rec = {"run": e["run"], "prior": key[0], "onset": e["onset"], "snap_step": st,
               "lag": e["onset"] - st, "n_siblings": len(sib)}  # fmt: skip
        for f, _ in names:
            if sib:
                rec[f"diff_{f}"] = fc[f] - float(np.mean([feats[(*k, st)][f] for k in sib]))
            pv = np.array([feats[(*k, st)][f] for k in pla])
            if len(pv):
                rec[f"auc_{f}"] = float(np.mean(pv < fc[f]) + 0.5 * np.mean(pv == fc[f]))
        sd = _during_snapshot(e, (*steps, LAST_STEP))
        if sd is not None and (key[0], key[1], sd) in feats:
            sibd = [(key[0], s) for s in range(4) if s != key[1] and (key[0], s) not in coll
                    and (key[0], s, sd) in feats]  # fmt: skip
            rec["during_step"] = sd
            if sibd:
                for f, _ in names:
                    rec[f"during_{f}"] = feats[(key[0], key[1], sd)][f] - float(
                        np.mean([feats[(*k, sd)][f] for k in sibd]))  # fmt: skip
        out.append(rec)
    return out


def cl6_tests(data, n_boot, names=SNAP_FEATURES):
    """Per feature: the paired sign-flip test of the mean difference (priors as clusters), its
    prior-cluster bootstrap interval, the mean AUC against placebo runs with its interval; and the
    descriptive mean of the during-collapse difference."""
    res = {}
    pri = [r["prior"] for r in data]
    for f, _ in names:
        vals = np.array([r.get(f"diff_{f}", np.nan) for r in data], float)
        sf = sign_flip(vals, pri)
        ok = np.isfinite(vals)
        bt = (cm.prior_cluster_bootstrap(vals[ok], [p for p, o in zip(pri, ok, strict=True) if o],
                                         cm.weighted_mean_stat, names=["m"], n_boot=n_boot)
              if ok.sum() >= 2 else None)  # fmt: skip
        auc = np.array([r.get(f"auc_{f}", np.nan) for r in data], float)
        oka = np.isfinite(auc)
        ab = (cm.prior_cluster_bootstrap(auc[oka], [p for p, o in zip(pri, oka, strict=True)
                                                    if o],
                                         cm.weighted_mean_stat, names=["m"], n_boot=n_boot)
              if oka.sum() >= 2 else None)  # fmt: skip
        dur = np.array([r.get(f"during_{f}", np.nan) for r in data], float)
        okd = np.isfinite(dur)
        res[f] = {**sf, "ci": bt["est"]["m"]["ci"] if bt else None,
                  "auc": float(auc[oka].mean()) if oka.any() else float("nan"),
                  "auc_ci": ab["est"]["m"]["ci"] if ab else None,
                  "during_mean": float(dur[okd].mean()) if okd.any() else float("nan"),
                  "during_n": int(okd.sum())}  # fmt: skip
    return res


def cl6(ctx, feats, n_boot):
    out = {}
    for lab, ev in (("main", events(ctx, registered=True)), ("check", events(ctx, band=0.02))):
        data = cl6_data(ev, feats)
        out[lab] = {"tests": cl6_tests(data, n_boot), "n_events": len(ev),
                    "n_used": len(data), "skipped": cl6_skipped(ev, feats), "data": data,
                    "median_lag": float(np.median([r["lag"] for r in data])) if data else None}  # fmt: skip
    return out


def cl6_rows(r):
    rows = []
    for f, name in SNAP_FEATURES:
        m, c = r["main"]["tests"][f], r["check"]["tests"][f]
        rows.append(_row("CL6", f"snapshot {f}: {name} at the last snapshot before onset, "
                         "collapsed minus siblings", FAM_PRE,
                         {"estimate": m["mean"], "p": m["p"], "ci": m["ci"],
                          "std_diff": m["std_diff"], "auc_vs_placebo": m["auc"],
                          "auc_ci": m["auc_ci"], "n": m["n"], "n_clusters": m["n_clusters"],
                          "during_mean": m["during_mean"], "during_n": m["during_n"]},
                         {"estimate": c["mean"], "p": c["p"], "std_diff": c["std_diff"],
                          "auc_vs_placebo": c["auc"], "n": c["n"]},
                         unit="paired difference (log)"))  # fmt: skip
    return rows


# CL6, task part ------------------------------------------------------------------------------
# The task job cl6_qt (scripts/explore_collapse_probe.py tasks, the first CL6 line of
# COMMANDS): per run of every prior with a registered collapsed run, its
# curve sets, and each of the 44 curve steps, statistics of tau_hat over the set's 20,000 tasks.
# The raw table (1.9 MB gzipped) stays outside the checkout ($CPFN_DATA/explore/synced/cl6_qt);
# its manifest is committed and its SHA-256 checked. Same comparison as the snapshot part, at the
# last curve point before onset (2,500 steps before it).

CL6_TASK_DIR = cm.paths.data_root() / "explore" / "synced" / "cl6_qt"
CL6_TASK_MANIFEST = REPO / "results" / "explore" / "collapse" / "jobs" / "cl6_qt" / "manifest.json"
CL6_TASK_RAW = "task_stats.csv.gz"
TASK_FEATURES = (("sd", "log SD of tau_hat"), ("slope", "slope of tau_hat on tau"),
                 ("corr", "corr(tau_hat, tau)"),
                 ("small", "share of tasks with |tau_hat| < 0.1 SD(tau)"))  # fmt: skip
TASK_STR = ("block", "prior", "set")


def load_task_stats(path=CL6_TASK_DIR, manifest=CL6_TASK_MANIFEST):
    """(rows, record) of the task job: refuses a job run from a dirty tree, a raw table whose
    SHA-256 differs from the committed manifest, and a job whose recomputed R_net differs from
    the curve's by more than 1e-12."""
    import gzip

    path = Path(path)
    man = json.loads(Path(manifest).read_text())
    git = man.get("git") or {}
    if git.get("dirty") or git.get("allow_dirty"):
        raise ValueError(f"{manifest}: the task job ran from a dirty tree")
    want = {o["path"]: o["sha256"] for o in man["outputs"]}
    if want.get(CL6_TASK_RAW) != cm.sha256(path / CL6_TASK_RAW):
        raise ValueError(f"{path / CL6_TASK_RAW}: SHA-256 differs from the job's manifest")
    dev = man.get("max_abs_R_net_diff")
    if dev is None or dev > 1e-12:
        raise ValueError(f"{manifest}: recomputed R_net differs from the curve by {dev}")
    rows = []
    with gzip.open(path / CL6_TASK_RAW, "rt", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: (v if k in TASK_STR else int(v) if k in ("seed", "step", "n")
                             else float(v) if v != "" else None) for k, v in r.items()})  # fmt: skip
    rec = {"raw": str(path / CL6_TASK_RAW), "manifest": str(manifest), "git": git,
           "sha256": want[CL6_TASK_RAW], "n_rows": len(rows), "command": man.get("command"),
           "max_abs_R_net_diff": dev, "small": man.get("small")}  # fmt: skip
    return rows, rec


def task_features(rows):
    """{(prior, seed, step): {feature: value}}: the mean over the prior's own family sets of log
    sd_pred, slope, corr and share_small (TASK_FEATURES); other sets are ignored."""
    acc = {}
    for r in rows:
        if r.get("block", "b1") != "b1" or r["set"][4:] not in r["prior"].split("+"):
            continue
        acc.setdefault((r["prior"], int(r["seed"]), int(r["step"])), []).append(r)
    return {key: {"sd": float(np.mean([math.log(r["sd_pred"]) for r in rs])),
                  "slope": float(np.mean([r["slope"] for r in rs])),
                  "corr": float(np.mean([r["corr"] for r in rs])),
                  "small": float(np.mean([r["share_small"] for r in rs]))}
            for key, rs in acc.items()}  # fmt: skip


def _task_steps(feats):
    return tuple(sorted({st for _, _, st in feats}))


def cl6_task_data(ev, feats):
    return cl6_data(ev, feats, names=TASK_FEATURES, steps=_task_steps(feats))


def cl6_task_tests(data, n_boot):
    return cl6_tests(data, n_boot, names=TASK_FEATURES)


def cl6_task(ctx, feats, n_boot):
    out = {}
    steps = _task_steps(feats)
    for lab, ev in (("main", events(ctx, registered=True)), ("check", events(ctx, band=0.02))):
        data = cl6_task_data(ev, feats)
        out[lab] = {"tests": cl6_task_tests(data, n_boot), "n_events": len(ev),
                    "n_used": len(data), "skipped": cl6_skipped(ev, feats, steps), "data": data,
                    "median_lag": float(np.median([r["lag"] for r in data])) if data else None}  # fmt: skip
    return out


def cl6_task_rows(r):
    rows = []
    for f, name in TASK_FEATURES:
        m, c = r["main"]["tests"][f], r["check"]["tests"][f]
        rows.append(_row("CL6", f"task {f}: {name} on own sets at the last curve point before "
                         "onset, collapsed minus siblings", FAM_PRE,
                         {"estimate": m["mean"], "p": m["p"], "ci": m["ci"],
                          "std_diff": m["std_diff"], "auc_vs_placebo": m["auc"],
                          "auc_ci": m["auc_ci"], "n": m["n"], "n_clusters": m["n_clusters"],
                          "during_mean": m["during_mean"], "during_n": m["during_n"]},
                         {"estimate": c["mean"], "p": c["p"], "std_diff": c["std_diff"],
                          "auc_vs_placebo": c["auc"], "n": c["n"]},
                         unit="paired difference"))  # fmt: skip
    return rows


# CL8 ------------------------------------------------------------------------------------------

GATE_KNOWN = {1: [97500], 2: [70000, 130000, 135000]}  # gate cell spikes by seed
GATE_SETS = ("conf_s00.1_strong", "conf_s00.5_strong")


def cl8(ctx, gate_root):
    gate_root = Path(gate_root)
    if not gate_root.exists():
        return {"status": "not run: gate cell runs not synced", "root": str(gate_root)}
    R0 = ctx["R0"]
    out = {"root": str(gate_root), "seeds": {}}
    for sd in sorted(gate_root.glob("seed*")):
        seed = int(sd.name[4:])
        rows, dups = b1_data.read_jsonl_dedup(
            sd / "train_log.jsonl", ("step",), ignore=b1_data.TRAIN_IGNORE, strict=False
        )
        steps = np.array([r["step"] for r in rows])
        loss = np.array([r["loss"] for r in rows], float)
        crow, _ = b1_data.read_jsonl_dedup(
            sd / "eval_curve.jsonl", ("step", "evalset"), ignore=b1_data.CURVE_IGNORE, strict=True
        )
        cur = {(r["step"], r["evalset"]): r for r in crow}
        cst = sorted({s for (s, _) in cur})
        u = {nm: [float(cur[(s, nm)]["R_net"]) / R0[nm] for s in cst] for nm in GATE_SETS}
        umax = np.max([u[nm] for nm in GATE_SETS], 0)
        fl = next((s for s, v in zip(cst, umax, strict=True) if v <= THETA), None)
        coll = sorted({s for nm in GATE_SETS for s, v in zip(cst, u[nm], strict=True)
                       if s >= FIRST_STEP and abs(v - 1) <= BAND})  # fmt: skip
        spikes = spike_events(steps, loss, after=fl or 0)
        recs = []
        for s in spikes:
            i = int(np.searchsorted(steps, s))
            after = [c for c in cst if c >= s]
            nxt = after[0] if after else None
            recs.append({"step": s, "phase": phase(s), "pre_cap": s < CAP_STEP,
                         "jump": float(loss[i] / _local_median(loss, i)),
                         "loss": float(loss[i]),
                         "next_curve_u_max": float(umax[cst.index(nxt)]) if nxt else None,
                         "collapsed_within_2500": any(0 <= c - s <= 2500 for c in coll),
                         "near_known_event": any(abs(k - s) <= 2500 for k in
                                                 GATE_KNOWN.get(seed, []))})  # fmt: skip
        out["seeds"][seed] = {"first_learned": fl, "collapsed_steps": coll, "spikes": recs,
                              "n_repeated_rows": len(dups),
                              "known_events": GATE_KNOWN.get(seed, []),
                              "u_max": dict(zip(cst, umax.tolist(), strict=True)),
                              "steps": steps.tolist(), "loss": loss.tolist()}  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------
# Not run here

NOT_RUN = [
    {
        "id": "CL6",
        "family": FAM_PRE,
        "label": "not run",
        "reason": "needs B1's per-task curve predictions and snapshots, which are not in the "
        "repository: scripts/explore_collapse_probe.py, command in collapse_summary.json "
        "'commands'",
    },
    {
        "id": "CL9",
        "family": FAM_TIMING,
        "label": "not run",
        "reason": "needs onset tables for B2 to B4",
    },
    {
        "id": "CL10",
        "family": FAM_PRE,
        "label": "not run",
        "reason": "optional GPU replay of B1 runs up to their collapse onset; not part of this "
        "release",
    },
]

CL6_TASK_NOT_RUN = {
    "id": "CL6",
    "family": FAM_PRE,
    "label": "task part not run",
    "reason": "the snapshot part is tested here (rows CL6 in collapse_tests); the task part "
    "(tau_hat statistics per curve step, task_stats.csv.gz) has not run; the snapshot "
    "job's gate-cell rows (CL8) are absent because its --gate root has no <prior>/seed<k> level",
}

CL8_SNAP_NOT_RUN = {
    "id": "CL8",
    "family": "descriptive",
    "label": "snapshot and task parts not run",
    "reason": "CL6's snapshot job and task job cl6_qt (in 'commands') hold no gate-cell rows: "
    "their --gate root has no <prior>/seed<k> level, which "
    "scripts/explore_collapse_probe.py's run-folder glob expects",
}

COMMANDS = {
    "CL6": [
        (
            'python scripts/explore_collapse_probe.py tasks --runs "$CPFN_DATA/runs/b1" '
            '--evalsets "$CPFN_DATA/evalsets" --collapse results/collapse/b1.json '
            '--gate "$CPFN_DATA/runs/run0_k1_strong_L8" --out "$CPFN_DATA/explore/cl6_qt"'
        ),
        (
            'python scripts/explore_collapse_probe.py snapshots --runs "$CPFN_DATA/runs/b1" '
            '--gate "$CPFN_DATA/runs/run0_k1_strong_L8" --out "$CPFN_DATA/explore/cl6_snap"'
        ),
        (
            "both outputs are copied to $CPFN_DATA/explore/synced/ and read by load_task_stats "
            "and load_snapshots; their manifests are committed under "
            "results/explore/collapse/jobs/"
        ),
    ],
}


# ---------------------------------------------------------------------------------------------
# Figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_types(ctx, ev, path):
    plt = _plt()
    rd = build(ctx)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, t in zip(axes, ("P", "C-R", "C-U"), strict=True):
        for k, e in ev.items():
            if e["type"] != t:
                continue
            d = rd[k]
            ax.plot(np.asarray(d.cst) / 1000, d.u, lw=0.8, alpha=0.7)
        ax.axhline(THETA, color="0.5", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{t} (n = {sum(1 for e in ev.values() if e['type'] == t)})", fontsize=9)
        ax.set_xlabel("step (thousands)")
    axes[0].set_ylabel("u_strat = R_net / R0")
    fig.suptitle(f"{cm.CAPTION_PREFIX} CL1: u_strat of the 39 registered collapsed runs by type",
                 fontsize=8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_phase(r2, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    x = np.arange(1, N_BINS + 1)
    m = r2["tests"]["main (registered 39, 3x)"]
    axes[0].bar(x, m["hist"], color="0.3")
    axes[0].axhline(m["n_pre_cap"] / N_BINS, color="C1", ls="--", lw=1)
    axes[0].set_title(f"onsets before the cap (n = {m['n_pre_cap']})", fontsize=9)
    s = r2["spikes"]
    axes[1].bar(x, s["hist"], color="0.3")
    axes[1].axhline(s["n_pre_cap"] / N_BINS, color="C1", ls="--", lw=1)
    axes[1].set_title(f"all loss spikes before the cap (n = {s['n_pre_cap']})", fontsize=9)
    for ax in axes:
        ax.set_xlabel("phase phi (100-step window after a transition; 1 = right after)")
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("count")
    fig.suptitle(f"{cm.CAPTION_PREFIX} CL2: phase within the 2,000-step curriculum cycle "
                 "(dashed: uniform)", fontsize=8)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_aligned(ctx, ev, path):
    plt = _plt()
    rd = build(ctx)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, e in ev.items():
        if e["onset"] is None:
            continue
        d = rd[k]
        lvl = e["onset_pre_level"]
        m = (d.steps >= e["onset"] - 10000) & (d.steps <= e["onset"] + 30000)
        ax.plot((d.steps[m] - e["onset"]) / 1000, d.loss[m] / lvl, lw=0.6, alpha=0.6)
    ax.axhline(RECOVERY, color="0.4", ls="--", lw=0.8)
    ax.axhline(MULT, color="0.4", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("steps from onset (thousands)")
    ax.set_ylabel("train loss / pre-onset median")
    ax.set_title(f"{cm.CAPTION_PREFIX} CL4/CL5: loss aligned at onset (dashed: recovery 1.5x; "
                 "dotted: onset 3x)", fontsize=7)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_forest(rows, path):
    plt = _plt()
    rs = [r for r in rows if r["id"] == "CL3" and "log OR" in r["unit"]]
    fig, ax = plt.subplots(figsize=(6, 0.22 * len(rs) + 1))
    for i, r in enumerate(rs):
        m = r["main"]
        lo, hi = m.get("ci") or (np.nan, np.nan)
        ax.plot([lo, hi], [i, i], color="0.3", lw=1)
        ax.plot(m["estimate"], i, "o", color="0.1", ms=3)
        c = r.get("check") or {}
        ax.plot(c.get("estimate", np.nan), i + 0.25, "o", mfc="none", color="C0", ms=3)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_yticks(range(len(rs)))
    ax.set_yticklabels([r["estimand"].split(": ", 1)[1].split(" (")[0] for r in rs], fontsize=6)
    ax.set_xlabel("log odds ratio (Firth, seed FE); filled main, open type C only")
    ax.set_title(f"{cm.CAPTION_PREFIX} CL3: collapse risk, one covariate at a time", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_gate(g, path):
    plt = _plt()
    seeds = sorted(g["seeds"])
    fig, axes = plt.subplots(len(seeds), 1, figsize=(8, 1.8 * len(seeds)), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), seeds, strict=True):
        v = g["seeds"][s]
        ax.plot(np.asarray(v["steps"]) / 1000, v["loss"], lw=0.5, color="0.3")
        for sp in v["spikes"]:
            ax.axvline(sp["step"] / 1000, color="C3", lw=0.8)
        for k in v["known_events"]:
            ax.axvline(k / 1000, color="C0", ls=":", lw=0.8)
        ax.axvline(CAP_STEP / 1000, color="0.6", ls="--", lw=0.6)
        ax.set_yscale("log")
        ax.set_ylabel(f"seed {s} loss", fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel(
        "step (thousands); red: detected spikes, blue dotted: known events, grey dashed: cap"
    )
    fig.suptitle(f"{cm.CAPTION_PREFIX} CL8: the gate cell's train loss", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Main


def _runs_digest(ctx):
    import hashlib

    h = hashlib.sha256()
    for k in sorted(ctx["runs"]):
        rdir = ctx["runs"][k].dir
        for f in ("eval_curve.jsonl", "train_log.jsonl"):
            h.update(f"{k[0]}/seed{k[1]}/{f}:{cm.sha256(rdir / f)}\n".encode())
    return h.hexdigest()


def _flat(rows):
    out = []
    for r in rows:
        m, c = r["main"], r.get("check") or {}
        out.append({"id": r["id"], "estimand": r["estimand"], "family": r["family"],
                    "unit": r["unit"], "main_estimate": m.get("estimate"),
                    "main_ci": m.get("ci"), "main_p": m.get("p"), "main_q": m.get("q"),
                    "main_by_q": m.get("by_q"), "main_n": m.get("n", m.get("n_pairs")),
                    "check_estimate": c.get("estimate"), "check_p": c.get("p"),
                    "check_q": c.get("q"), "strength": r["strength"],
                    "strength_reason": r["strength_reason"],
                    "sign_unstable": r["sign_unstable"], "added_after_results": False})  # fmt: skip
    return out


def run_all(ctx, n_boot=cm.N_BOOT, gate_root=None, snap_feats=None, task_feats=None):
    r1 = cl1(ctx, n_boot)
    r2 = cl2(ctx, n_boot)
    r7 = cl7(ctx, r2)
    r3 = cl3(ctx, n_boot)
    r4 = cl4(ctx, n_boot)
    r5 = cl5(ctx, n_boot)
    r6 = cl6(ctx, snap_feats, n_boot) if snap_feats is not None else None
    r6t = cl6_task(ctx, task_feats, n_boot) if task_feats is not None else None
    r8 = cl8(ctx, gate_root or (cm.paths.data_root() / "explore" / "gate_cell"))
    rows = cl2_rows(r2) + cl7_rows(r7) + cl3_rows(r3) + cl4_rows(r4) + cl5_rows(r5)
    if r6 is not None:
        rows += cl6_rows(r6)
    if r6t is not None:
        rows += cl6_task_rows(r6t)
    labelled = cm.label_rows(rows)
    return {
        "cl1": r1,
        "cl2": r2,
        "cl3": r3,
        "cl4": r4,
        "cl5": r5,
        "cl6": r6,
        "cl6_task": r6t,
        "cl7": r7,
        "cl8": r8,
        "rows": labelled,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--runs", default=None, help="synced B1 runs (default $CPFN_DATA/explore/b1_runs)"
    )
    ap.add_argument(
        "--gate", default=None, help="synced gate cell (default $CPFN_DATA/explore/gate_cell)"
    )
    ap.add_argument(
        "--cl6-snap", default=None,
        help="the snapshot job's raw table folder (default $CPFN_DATA/explore/synced/cl6_snap)",
    )  # fmt: skip
    ap.add_argument(
        "--cl6-tasks", default=None,
        help="the task job's raw table folder (default $CPFN_DATA/explore/synced/cl6_qt)",
    )  # fmt: skip
    ap.add_argument("--n-boot", type=int, default=cm.N_BOOT)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument(
        "--results", default=None,
        help="the committed tables' folder (default results/explore/collapse); a folder outside "
        "the checkout keeps the tree clean until the copy",
    )  # fmt: skip
    a = ap.parse_args(argv)
    cm.git_record(a.allow_dirty)
    ctx = load_context(a.runs)
    snap_dir = Path(a.cl6_snap) if a.cl6_snap else CL6_SNAP_DIR
    snap_feats = snap_rec = None
    if (snap_dir / CL6_RAW).exists():
        snap_rows, snap_rec = load_snapshots(snap_dir)
        snap_feats = snapshot_features(snap_rows)
    task_dir = Path(a.cl6_tasks) if a.cl6_tasks else CL6_TASK_DIR
    task_feats = task_rec = None
    if (task_dir / CL6_TASK_RAW).exists():
        task_rows, task_rec = load_task_stats(task_dir)
        task_feats = task_features(task_rows)
        task_rec["gate_cell_rows"] = sum(r["block"] != "b1" for r in task_rows)
    res = run_all(ctx, a.n_boot, a.gate, snap_feats=snap_feats, task_feats=task_feats)
    scratch, repo = cm.out_dirs(GROUP)
    repo = cm.check_out_dir(a.results or repo)
    repo.mkdir(parents=True, exist_ok=True)
    cap = (
        "CL2 to CL7 tested estimands (BH within each F-coll family; the check in place of (b) "
        "is an event-definition variant: type C only for CL3, band 2% for CL2, CL4, CL5, CL6, CL7)"
    )
    flat = _flat(res["rows"])
    notes = ("strength: effects here are not in R units, so strong = BH q < 0.05 in main",
             "families are the plan's F-coll-timing, F-coll-risk, F-coll-recovery, "
             "F-coll-precursors; " + ("CL6's snapshot and task parts are tested here (CL9 and "
                                      "CL10 are listed as not run)"
                                      if snap_feats is not None and task_feats is not None else
                                      "CL6's snapshot part is tested here (its task part, CL9 "
                                      "and CL10 are listed as not run)"
                                      if snap_feats is not None else
                                      "CL6, CL9, CL10 are listed as not run"))  # fmt: skip
    for out in (scratch, repo):
        cm.write_table(out, "collapse_tests", flat, caption=cap, notes=notes)
        cm.write_table(
            out,
            "cl1_counts",
            res["cl1"]["counts"],
            caption="CL1: collapse scan variants (band, first step, sidedness): "
            "counts with Wilson 95% intervals and the registered 39 kept",
        )
        cm.write_table(
            out,
            "cl1_types",
            res["cl1"]["types"],
            caption="CL1: event types of the registered 39 by learned threshold "
            "(P never learned, C-R recovered, C-U not by the end), Wilson 95%",
        )
        ph = [{"variant": k, "n_onsets": v["n_onsets"], "n_pre_cap": v["n_pre_cap"],
               "share_phi1": v["phi1"]["share"], "phi1_ci": v["phi1_ci"], "p_phi1": v["phi1"]["p"],
               "share_phi20_1_2": v["phi20_1_2"]["share"], "p_phi20_1_2": v["phi20_1_2"]["p"],
               "kuiper_V": v["kuiper"]["V"], "kuiper_p": v["kuiper"]["p"],
               "hist": v["hist"]} for k, v in res["cl2"]["tests"].items()]  # fmt: skip
        cm.write_table(out, "cl2_phase", ph, caption="CL2: onset phase within the curriculum "
                       "cycle, pre-cap onsets, by event-definition variant (exact binomial, "
                       "Kuiper by Monte Carlo)")  # fmt: skip
        cm.write_table(out, "cl3_risk", [r for r in flat if r["id"] == "CL3"],
                       caption="CL3: collapse risk, one covariate at a time (Firth logistic with "
                       "seed fixed effects; prior-cluster bootstrap interval)")  # fmt: skip
        cm.write_table(out, "cl4_recovery", [{k: v for k, v in r.items() if k != "families"}
                                             for r in res["cl4"]["main"]["data"]],
                       caption="CL4: per collapsed run (type C): recovery and the tail versus "
                       "sibling seeds")  # fmt: skip
        cm.write_table(out, "cl5_precursors", res["cl5"]["main"]["data"],
                       caption="CL5: precursor features before onset, collapsed minus siblings, "
                       "and AUC against step-matched placebo runs")  # fmt: skip
        cm.write_table(out, "cl7_coincidence",
                       [{"set": k, **{kk: vv for kk, vv in v.items()}} for k, v in
                        res["cl7"].items() if isinstance(v, dict)],
                       caption="CL7: same-seed coincidence of onsets and spikes across priors "
                       "(within +-1 window; null: seed numbers permuted within prior)")  # fmt: skip
        if res["cl6"] is not None:
            cm.write_table(out, "cl6_snapshots", res["cl6"]["main"]["data"],
                           caption="CL6 (snapshot part): per collapsed run with a snapshot before "
                           "onset, log features at that snapshot minus the mean of the "
                           "non-collapsed sibling seeds (diff_), AUC against every "
                           "non-collapsed run at that step (auc_), and the difference at the "
                           "first snapshot inside the collapse (during_, descriptive)")  # fmt: skip
        if res["cl6_task"] is not None:
            cm.write_table(out, "cl6_tasks", res["cl6_task"]["main"]["data"],
                           caption="CL6 (task part): per collapsed run, tau_hat statistics on its "
                           "own sets at the last curve point before onset minus the mean of the "
                           "non-collapsed sibling seeds (diff_), AUC against every non-collapsed "
                           "run of the job at that step (auc_), and the difference at the first "
                           "curve point inside the collapse (during_, descriptive)")  # fmt: skip
        summ = {k: v for k, v in res.items() if k != "rows"}
        if res["cl6"] is not None:
            summ["cl6"] = {lab: {k: v for k, v in d.items() if k != "data"}
                           for lab, d in res["cl6"].items()}  # fmt: skip
            summ["cl6"]["snapshot_job"] = snap_rec
            summ["cl6"]["gate_cell_rows"] = 0
        if res["cl6_task"] is not None:
            summ["cl6_task"] = {lab: {k: v for k, v in d.items() if k != "data"}
                                for lab, d in res["cl6_task"].items()}  # fmt: skip
            summ["cl6_task"]["task_job"] = task_rec
        summ["cl1"] = {k: v for k, v in res["cl1"].items() if k != "events"}
        summ["cl2"] = {k: v for k, v in res["cl2"].items() if k not in ("events", "spike_list")}
        summ["cl8"] = {"root": res["cl8"].get("root"),
                       "seeds": {s: {k: v for k, v in d.items() if k not in ("steps", "loss",
                                                                             "u_max")}
                                 for s, d in res["cl8"].get("seeds", {}).items()}}  # fmt: skip
        others = [r for r in NOT_RUN if r["id"] != "CL6"]
        if res["cl6"] is None:
            summ["not_run"] = NOT_RUN
        elif res["cl6_task"] is None:
            summ["not_run"] = [CL6_TASK_NOT_RUN] + others
        else:
            summ["not_run"] = [CL8_SNAP_NOT_RUN] + others
        summ["commands"] = COMMANDS
        summ["tests"] = res["rows"]
        cm.write_json(out, "collapse_summary", summ)
    # outside the repo: the full event tables
    cm.write_json(scratch, "events_registered", res["cl1"]["events"])
    cm.write_json(scratch, "spikes_all_runs", res["cl2"]["spike_list"])
    cm.write_json(scratch, "gate_cell", res["cl8"])
    for out in (repo,):
        fig_types(ctx, res["cl1"]["events"], out / "cl1_u_by_type.pdf")
        fig_phase(res["cl2"], out / "cl2_phase.pdf")
        fig_forest(res["rows"], out / "cl3_forest.pdf")
        fig_aligned(ctx, res["cl1"]["events"], out / "cl4_aligned.pdf")
        if "seeds" in res["cl8"]:
            fig_gate(res["cl8"], out / "cl8_gate.pdf")
    inputs = {"collapse_b1": REPO / "results/collapse/b1.json", "collapse_ref": COLLAPSE_REF,
              "prior_summary": b1_data.SUMMARY, "design": b1_data.DESIGN,
              "pair_seed_values": PAIR_SEED}  # fmt: skip
    if snap_rec is not None:
        inputs["cl6_snapshot_stats"] = snap_dir / CL6_RAW
        inputs["cl6_manifest_snapshots"] = CL6_MANIFEST
    if task_rec is not None:
        inputs["cl6_task_stats"] = task_dir / CL6_TASK_RAW
        inputs["cl6_manifest_tasks"] = CL6_TASK_MANIFEST
    for out in (scratch, repo):
        cm.write_manifest(out, ids=list(IDS), inputs=inputs,
                          params={"n_boot": a.n_boot, "seed": 0, "band": BAND,
                                  "first_step": FIRST_STEP, "theta": THETA, "mult": MULT,
                                  "floor": FLOOR, "lookback": LOOKBACK, "recovery": RECOVERY},
                          allow_dirty=a.allow_dirty,
                          extra={"runs_root": str(ctx["runs"][next(iter(ctx["runs"]))].dir.parents[1]),
                                 "runs_digest": _runs_digest(ctx), "n_runs": len(ctx["runs"])})  # fmt: skip
    print(
        json.dumps(
            [
                {k: r[k] for k in ("id", "estimand", "strength")}
                | {
                    "est": r["main"].get("estimate"),
                    "p": r["main"].get("p"),
                    "q": r["main"].get("q"),
                }
                for r in res["rows"]
            ],
            indent=0,
            default=str,
        )
    )
    return res


if __name__ == "__main__":
    main()
