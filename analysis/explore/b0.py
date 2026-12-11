"""B0's exploratory analyses: B0-0 to B0-14.

Exploratory only: nothing here changes a registered result. Every table and figure caption starts
with "[descriptive, exploratory]".

Data
- Stage b's point table (875,900 rows, every (S, j) of the 20-family bank with |S| <= 6),
  SHA-256 99cfa31c...65ec, kept outside the repository (--table). Read by columns (no pandas),
  cached as .npz outside the repository.
- Stage a's kappa table (results/b0/stage_a_kappa/table.csv.gz, 54-family pool) for B0-13.
- The 45 design pairs: results/b0/stage_b/ci.csv joined with results/b1/summary/pairs.csv (B0-8).

Outcomes: y1 = log((K + 1) lemma_gain) (log gain_k1, the registered P23 to P25 outcome),
y2 = log U_j, log rho = y1 - y2 (so every coefficient splits into a U_j part and a rho part).
Registered covariates (P23 to P25): log novelty, d_rel, K, and [K >= 2] x (spread, in_range,
spread x in_range).

Inference: a cluster bootstrap on the added family j (20
clusters at stage b, 54 on the pool, 19 on the design pairs; 2,000 resamples of the registered
ANALYSIS_TAG stream, seed 0; percentile 95% intervals; cm.two_sided_p). OLS by per-cluster
sufficient statistics. Beside it the delete-one-family jackknife over any role (every pair that
holds family f in S or as j dropped). The headline fit is unweighted (like the registered fit);
its check is the K-balanced fit (each K given total weight 1/6) on the same draws. Strength: the
confirmed rule (cm.strength; B0 effects are in log units, so BH q alone decides strong), with the
negligible-effect bound (|5 b| or |b x IQR| >= 0.1 log units; nested medians >= 0.05)
reported beside as a check, not a condition.

What the intervals mean: the table enumerates one bank exhaustively, so an interval describes
dependence on which families are in the bank, not population sampling error.

Usage: python analysis/explore/b0.py [--table PATH] [--ids B0-1,B0-3] [--n-boot 2000]
    [--allow-dirty]
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import sys
import time
from array import array
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "analysis") not in sys.path:
    sys.path.insert(0, str(REPO / "analysis"))
import fig_b0

from cpfn.eval.b1_design import BANK
from explore import common as cm

GROUP = "B0"
TABLE_SHA256 = "99cfa31c16b4084b4097f770388fb866d4c585cbd2f5d3108bedc673ed1065ec"
DEFAULT_TABLE = REPO / "results" / "b0" / "stage_b" / "table.csv.gz"  # scripts/download_assets.sh
STAGE_A = REPO / "results" / "b0" / "stage_a_kappa" / "table.csv.gz"
REGISTERED = REPO / "results" / "b0" / "stage_b" / "descriptive_p23_p25.json"
DESIGN_CI = REPO / "results" / "b0" / "stage_b" / "ci.csv"
B1_PAIRS = REPO / "results" / "b1" / "summary" / "pairs.csv"
GATE_TOL = 1e-9
FAMILY = "F-B0"
NEGLIGIBLE = 0.1  # B0's minimum effect in log units (|5 b| or |b x IQR|)
NEGLIGIBLE_STEP = 0.05  # nested steps, |median| in log units
IDS = ("B0-0", "B0-1", "B0-2", "B0-3", "B0-4a", "B0-4b", "B0-4c", "B0-4d", "B0-4e", "B0-5",
       "B0-6", "B0-7", "B0-8", "B0-9", "B0-10", "B0-11", "B0-12", "B0-13", "B0-14")  # fmt: skip
# F-B0's members (the FDR family): 13 headline estimands
FAMILY_MEMBERS = (
    ("B0-1", "y1"), ("B0-1", "y2"), ("B0-2", "y1"), ("B0-2", "y2"), ("B0-3", "y1"), ("B0-3", "y2"),
    ("B0-4b", "y1"), ("B0-4d", "y1"), ("B0-5", "y1"), ("B0-7", "S"), ("B0-7", "Qj"),
    ("B0-9", "y1"), ("B0-13", "y1"),
)  # fmt: skip
KINDS = ("anchor", "scale", "direction", "concentration")
FLOAT_COLS = (
    "K", "s_j", "novelty_bh", "spread_S_bh", "R_Pp_fPp", "dB_Pp", "R_Qj_fj", "dB_Qj", "dB_S",
    "label_err", "label_floor", "bc_data", "U_j", "lemma_gain", "lemma_Qj", "lemma_S", "lemma_ub",
    "kappa", "lemma_lb_kappa", "rho", "lemma_gain_se", "lemma_gain_z",
)  # fmt: skip
REG_TERMS = ("log_novelty", "d_rel", "K", "spread", "in_range", "spread_x_in")


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------
# Family definitions: box (in_range), convex hull, Loewner order, isotropic-only


def family_matrix(names=BANK):
    """(F, d) beta-prior variances of the families, in `names` order."""
    from cpfn.priors.families import candidate_pool

    pool = candidate_pool()
    return np.array([pool[f].beta_var for f in names], dtype=float)


def iso_bits(names=BANK):
    """Bit mask of the isotropic families (all coordinates of the beta variance equal)."""
    V = family_matrix(names)
    return sum(1 << i for i, v in enumerate(V) if np.allclose(v, v[0]))


def enumerate_pairs(F, kmax=6):
    """Every (S, j) with j not in S and 1 <= |S| <= kmax over F families: (masks int64, js,
    K)."""
    masks, js, Ks = [], [], []
    for K in range(1, kmax + 1):
        for j in range(F):
            others = [f for f in range(F) if f != j]
            for S in itertools.combinations(others, K):
                masks.append(sum(1 << f for f in S))
                js.append(j)
                Ks.append(K)
    return np.array(masks, np.int64), np.array(js, np.int16), np.array(Ks, np.int8)


def _bits(masks, f):
    return ((masks >> f) & 1).astype(bool)


def box_flags(masks, js, V):
    """j inside the coordinate-wise box of S's beta variances (fig_b0.in_range, vectorised)."""
    n, d = len(masks), V.shape[1]
    lo = np.full((n, d), np.inf)
    hi = np.full((n, d), -np.inf)
    amax = np.zeros(n)
    for f in range(len(V)):
        s = _bits(masks, f)
        lo[s] = np.minimum(lo[s], V[f])
        hi[s] = np.maximum(hi[s], V[f])
        amax[s] = np.maximum(amax[s], np.abs(V[f]).max())
    tol = (1e-12 * amax)[:, None]
    v = V[np.asarray(js, int)]
    return np.all(v >= lo - tol, axis=1) & np.all(v <= hi + tol, axis=1)


def hull_flags(masks, js, V, candidates=None, tol=1e-9):
    """j inside the convex hull of S's beta variances: NNLS with a sum-to-one row (residual <
    tol, the variances scaled by their largest entry). Only `candidates` are checked (the hull
    lies inside the box); the rest are False."""
    out = np.zeros(len(masks), bool)
    idx = np.flatnonzero(candidates) if candidates is not None else np.arange(len(masks))
    F = len(V)
    for i in idx:
        S = [f for f in range(F) if (masks[i] >> f) & 1]
        A = V[S].T
        sc = np.abs(A).max()
        M = np.vstack([A / sc, np.ones(len(S))])
        b = np.append(V[js[i]] / sc, 1.0)
        out[i] = nnls(M, b)[1] < tol
    return out


def loewner_flags(masks, js, V):
    """j Loewner-ordered against every family of S (each k in S: v_j >= v_k or v_j <= v_k
    coordinatewise; the beta covariances are diagonal)."""
    F = len(V)
    tol = 1e-12 * np.abs(V).max()
    inc = np.zeros(F, np.int64)
    for j in range(F):
        for k in range(F):
            if k != j and not (np.all(V[j] >= V[k] - tol) or np.all(V[j] <= V[k] + tol)):
                inc[j] |= 1 << k
    return (masks & inc[np.asarray(js, int)]) == 0


def iso_flags(masks, js, names=BANK):
    """Every family of S and j isotropic."""
    non = sum(1 << i for i in range(len(names))) & ~iso_bits(names)
    return ((masks | (np.int64(1) << np.asarray(js, np.int64))) & non) == 0


def nested_steps(masks, js, K, F):
    """For every row with K >= 2 and every f in S: (child row, parent row (S minus f, j), f)."""
    key = masks * F + np.asarray(js, np.int64)
    order = np.argsort(key, kind="stable")
    skey = key[order]
    child, parent, added = [], [], []
    for f in range(F):
        sel = np.flatnonzero((K >= 2) & _bits(masks, f))
        pk = (masks[sel] & ~np.int64(1 << f)) * F + np.asarray(js, np.int64)[sel]
        pos = np.searchsorted(skey, pk)
        if not np.array_equal(skey[np.minimum(pos, len(skey) - 1)], pk):
            raise ValueError("a parent row is missing from the table")
        child.append(sel)
        parent.append(order[pos])
        added.append(np.full(len(sel), f, np.int16))
    return np.concatenate(child), np.concatenate(parent), np.concatenate(added)


# ---------------------------------------------------------------------------------------------
# Fit machinery: cluster bootstrap by sufficient statistics, jackknife, medians


def k_balanced(K):
    """Row weights giving each K total weight 1/(number of K values), mean 1."""
    K = np.asarray(K)
    levels, inv, counts = np.unique(K, return_inverse=True, return_counts=True)
    return len(K) / (len(levels) * counts[inv])


def _solve(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def _batch_solve(A, b):
    return np.einsum("bij,bj->bi", np.linalg.pinv(A, hermitian=True), b)


def _summ(point, draws, level=cm.LEVEL):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not d.size:
        return {
            "estimate": float(point),
            "ci": [math.nan, math.nan],
            "p": math.nan,
            "se_boot": math.nan,
        }
    ci = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return {"estimate": float(point), "ci": [float(ci[0]), float(ci[1])],
            "p": float(cm.two_sided_p(d)), "se_boot": float(np.std(d, ddof=1))}  # fmt: skip


def _jack(point, ests):
    e = np.asarray(ests, float)
    ok = e[np.isfinite(e)]
    m = len(ok)
    se = float(np.sqrt((m - 1) / m * np.sum((ok - ok.mean()) ** 2))) if m > 1 else math.nan
    return {"estimates": [float(x) for x in e], "se": se,
            "min": float(ok.min()) if m else math.nan, "max": float(ok.max()) if m else math.nan,
            "sign_flips": int(np.sum(np.sign(ok) != np.sign(point))), "n": m}  # fmt: skip


def cluster_fit(X, y, groups, n_groups=None, *, names, w=None, allmask=None, n_fam=None,
                n_boot=cm.N_BOOT, seed=0, derived=None, level=cm.LEVEL):  # fmt: skip
    """Weighted OLS of y on X with a cluster bootstrap on `groups` (the clusters present, drawn
    by cm.cluster_weight_matrix: the registered ANALYSIS_TAG stream) and, with allmask, the
    delete-one-family jackknife (rows whose allmask holds bit f dropped, f < n_fam).
    derived: {name: fn(beta (..., p)) -> (...)}, evaluated on the point, the draws and the
    jackknife. Returns {names, point, draws, est{name: {estimate, ci, p, se_boot, jackknife}},
    draws_derived, n, n_clusters, r2, rank_deficient_draws}."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    present, gi = np.unique(np.asarray(groups), return_inverse=True)
    G, p = len(present), X.shape[1]
    XtX = np.zeros((G, p, p))
    Xty = np.zeros((G, p))
    sy = np.zeros(G)
    syy = np.zeros(G)
    sw = np.zeros(G)
    order = np.argsort(gi, kind="stable")
    bounds = np.searchsorted(gi[order], np.arange(G + 1))
    for g in range(G):
        r = order[bounds[g] : bounds[g + 1]]
        Xg, yg, wg = X[r], y[r], w[r]
        Xw = Xg * wg[:, None]
        XtX[g] = Xw.T @ Xg
        Xty[g] = Xw.T @ yg
        sy[g], syy[g], sw[g] = wg @ yg, wg @ (yg * yg), wg.sum()
    A, b = XtX.sum(0), Xty.sum(0)
    point = _solve(A, b)
    ssr = syy.sum() - 2 * point @ b + point @ A @ point
    sst = syy.sum() - sy.sum() ** 2 / sw.sum()
    W = cm.cluster_weight_matrix(list(range(G)), n_boot, seed)  # (G, B)
    Ab = np.einsum("gb,gij->bij", W, XtX)
    draws = _batch_solve(Ab, np.einsum("gb,gi->bi", W, Xty))
    rank_def = int(np.sum(np.linalg.matrix_rank(Ab, hermitian=True) < p))
    jack = None
    if allmask is not None:
        jack = np.full((n_fam, p), np.nan)
        for f in range(n_fam):
            keep = ((allmask >> f) & 1) == 0
            if keep.sum() <= p:
                continue
            Xk = X[keep]
            Ak = (Xk * w[keep][:, None]).T @ Xk
            if np.linalg.matrix_rank(Ak, hermitian=True) < p:
                continue
            jack[f] = _solve(Ak, (Xk * w[keep][:, None]).T @ y[keep])
    est = {}
    for i, nm in enumerate(names):
        est[nm] = _summ(point[i], draws[:, i], level)
        if jack is not None:
            est[nm]["jackknife"] = _jack(point[i], jack[:, i])
    dd = {}
    for nm, fn in (derived or {}).items():
        pt = float(fn(point))
        dd[nm] = np.asarray(fn(draws), float)
        est[nm] = _summ(pt, dd[nm], level)
        if jack is not None:
            est[nm]["jackknife"] = _jack(pt, fn(jack))
    return {"names": list(names), "point": point, "draws": draws, "est": est,
            "draws_derived": dd, "n": len(y), "n_clusters": int(G),
            "r2": float(1 - ssr / sst) if sst > 0 else math.nan,
            "rank_deficient_draws": rank_def, "jack": jack}  # fmt: skip


def mediation(Xr, d, y, groups, n_groups=None, *, slope, w=None, allmask=None, n_fam=None,
              n_boot=cm.N_BOOT, seed=0):  # fmt: skip
    """The exact OLS omitted-variable identity for a slope (the sum of Xr's columns `slope`):
    total (y on Xr) = direct (y on Xr and d) + b_d x gamma (d on Xr), on the same draws."""
    i, k = slope
    nr = [f"c{c}" for c in range(Xr.shape[1])]
    kw = {"w": w, "allmask": allmask, "n_fam": n_fam, "n_boot": n_boot, "seed": seed}
    full = cluster_fit(np.column_stack([Xr, d]), y, groups, names=nr + ["d"], **kw)
    red = cluster_fit(Xr, y, groups, names=nr, **kw)
    aux = cluster_fit(Xr, d, groups, names=nr, **kw)

    def parts(bf, br, ba):
        tot = br[..., i] + br[..., k]
        dirc = bf[..., i] + bf[..., k]
        med = bf[..., -1] * (ba[..., i] + ba[..., k])
        return tot, dirc, med

    pt = parts(full["point"], red["point"], aux["point"])
    dr = parts(full["draws"], red["draws"], aux["draws"])
    out = {"total": float(pt[0]), "direct": float(pt[1]), "mediated": float(pt[2])}
    out["share"] = out["mediated"] / out["total"] if out["total"] else math.nan
    est = {nm: _summ(pt[c], dr[c]) for c, nm in enumerate(("total", "direct", "mediated"))}
    est["share"] = _summ(out["share"], dr[2] / dr[0])
    if allmask is not None:
        jk = parts(full["jack"], red["jack"], aux["jack"])
        for c, nm in enumerate(("total", "direct", "mediated")):
            est[nm]["jackknife"] = _jack(pt[c], jk[c])
    out["est"] = est
    out["b_d"] = float(full["point"][-1])
    out["gamma"] = float(aux["point"][i] + aux["point"][k])
    out["draws_mediated"] = dr[2]
    out["n"], out["n_clusters"] = full["n"], full["n_clusters"]
    return out


def oaxaca(X, y, K, b, groups, k0, k1):
    """Split mean(y | K = k1) - mean(y | K = k0) into sum_c b_c (mean X_c | k1 - mean X_c | k0)
    over column groups, plus the residual (the rest)."""
    s0, s1 = K == k0, K == k1
    dX = X[s1].mean(0) - X[s0].mean(0)
    tot = float(y[s1].mean() - y[s0].mean())
    out = {"total": tot}
    used = 0.0
    for nm, cols in groups.items():
        out[nm] = float(np.dot(b[cols], dX[cols]))
        used += out[nm]
    out["residual"] = tot - used
    return out


def weighted_median(v, w):
    """Weighted median; with equal weights it equals np.median (the mean of the two middle values
    when the total weight splits evenly)."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    keep = w > 0
    v, w = v[keep], w[keep]
    o = np.argsort(v, kind="stable")
    v, cw = v[o], np.cumsum(w[o])
    half = cw[-1] / 2
    i = int(np.searchsorted(cw, half))
    if math.isclose(cw[i], half, rel_tol=1e-12) and i + 1 < len(v):
        return float((v[i] + v[i + 1]) / 2)
    return float(v[i])


def cluster_quantile(values, groups, W, w=None, q=0.5, nbins=5000):
    """Bootstrap draws of a weighted quantile under cluster weights W (G, B): per-cluster
    histograms on quantile bins of the pooled values, within-bin linear interpolation."""
    v = np.asarray(values, float)
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    edges = np.unique(np.quantile(v, np.linspace(0, 1, nbins + 1)))
    nb = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, nb - 1)
    H = np.zeros((W.shape[0], nb))
    np.add.at(H, (np.asarray(groups, int), idx), w)
    C = np.cumsum(W.T @ H, axis=1)  # (B, nb)
    tot = C[:, -1]
    tgt = q * tot
    k = np.array([np.searchsorted(C[b], tgt[b]) for b in range(C.shape[0])])
    k = np.clip(k, 0, nb - 1)
    prev = np.where(k > 0, C[np.arange(len(k)), k - 1], 0.0)
    inbin = C[np.arange(len(k)), k] - prev
    frac = np.where(inbin > 0, (tgt - prev) / np.where(inbin > 0, inbin, 1), 0.5)
    return edges[k] + frac * (edges[k + 1] - edges[k])


# ---------------------------------------------------------------------------------------------
# Loading stage b's table


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path):
    """Stage b's table by columns: FLOAT_COLS as float64, mask (int64 bit set of S over BANK), j
    (BANK index), kind (KINDS index), point_measurable (bool)."""
    fi = {f: i for i, f in enumerate(BANK)}
    smask = {}
    buf = array("d")
    masks, js, kinds, meas = array("q"), array("h"), array("b"), array("b")
    with gzip.open(path, "rt", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        ci = [head.index(c) for c in FLOAT_COLS]
        iS, ij, ik, im = (head.index(c) for c in ("S", "j", "kind_j", "point_measurable"))
        for row in rd:
            buf.extend(float(row[c]) for c in ci)
            s = row[iS]
            m = smask.get(s)
            if m is None:
                m = smask[s] = sum(1 << fi[f] for f in s.split("+"))
            masks.append(m)
            js.append(fi[row[ij]])
            kinds.append(KINDS.index(row[ik]))
            meas.append(row[im] == "True")
    A = np.frombuffer(buf, float).reshape(-1, len(FLOAT_COLS))
    T = {c: A[:, i].copy() for i, c in enumerate(FLOAT_COLS)}
    T["K"] = T["K"].astype(np.int8)
    T["mask"] = np.frombuffer(masks, np.int64).copy()
    T["j"] = np.frombuffer(js, np.int16).copy()
    T["kind"] = np.frombuffer(kinds, np.int8).copy()
    T["point_measurable"] = np.frombuffer(meas, np.int8).astype(bool)
    return T


def parent_risk_array(T):
    """R_P(f_P) of every row's S, as fig_b0.parent_risks (first occurrence in file order): a single
    family's from R_Qj_fj, a larger prior's from R_Pp_fPp of a row whose P' it is. Dense over the
    2^20 masks."""
    F = len(BANK)
    risk = np.full(1 << F, np.nan)
    pm = T["mask"] | (np.int64(1) << T["j"].astype(np.int64))
    u, first = np.unique(pm, return_index=True)
    risk[u] = T["R_Pp_fPp"][first]
    u1, first1 = np.unique(T["j"], return_index=True)
    risk[np.int64(1) << u1.astype(np.int64)] = T["R_Qj_fj"][first1]
    return risk


def unit_S(T):
    """The S measure's unit as prior_exp computes it (pairs.csv's unit on "S"): each family k of
    S weighted by its P' weight 1/(K + 1), times its own expert's risk R_k(f_k) (R_Qj_fj of the
    rows with j = k), i.e. K/(K + 1) times the mean of S's own-expert risks."""
    if "unit_S" not in T:
        own = np.zeros(len(BANK))
        for f in range(len(BANK)):
            own[f] = T["R_Qj_fj"][np.flatnonzero(T["j"] == f)[0]]
        tot = np.zeros(len(T["K"]))
        for f in range(len(BANK)):
            tot += own[f] * _bits(T["mask"], f)
        T["unit_S"] = tot / (T["K"].astype(float) + 1)
    return T["unit_S"]


def derive(T):
    """Adds gain_k1, y1, y2, log_rho, parent_R, d_rel, log_novelty, box, hull, ordered, iso,
    big, allmask, ok."""
    V = family_matrix()
    K = T["K"].astype(float)
    T["gain_k1"] = (K + 1) * T["lemma_gain"]
    risk = parent_risk_array(T)
    T["parent_R"] = risk[T["mask"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        T["d_rel"] = np.log(T["R_Qj_fj"]) - np.log(T["parent_R"])
        T["y1"] = np.log(T["gain_k1"])
        T["y2"] = np.log(T["U_j"])
        T["log_novelty"] = np.log(T["novelty_bh"])
    T["log_rho"] = T["y1"] - T["y2"]
    T["big"] = T["K"] >= 2
    T["box"] = box_flags(T["mask"], T["j"], V) & T["big"]
    _log("hull: NNLS on", int(T["box"].sum()), "box-inside rows")
    T["hull"] = hull_flags(T["mask"], T["j"], V, candidates=T["box"])
    T["ordered"] = loewner_flags(T["mask"], T["j"], V)
    T["iso"] = iso_flags(T["mask"], T["j"])
    T["allmask"] = T["mask"] | (np.int64(1) << T["j"].astype(np.int64))
    T["ok"] = ((T["gain_k1"] > 0) & (T["novelty_bh"] > 0) & (T["U_j"] > 0)
               & np.isfinite(T["d_rel"]))  # fmt: skip
    return T


def load(path=DEFAULT_TABLE, sha=TABLE_SHA256, cache_dir=None):
    """Read and derive stage b's table (refused if its SHA-256 differs), cached as .npz outside
    the repository."""
    path = Path(path).expanduser()
    got = file_sha256(path)
    if sha and got != sha:
        raise SystemExit(f"{path}: SHA-256 {got} is not stage b's registered {sha}")
    cache_dir = Path(cache_dir) if cache_dir else cm.out_dirs(GROUP)[0] / "cache"
    cache = cache_dir / f"stage_b_{got[:16]}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    _log("reading", path)
    T = derive(read_table(path))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **T)
    _log("cached", cache)
    return T


# ---------------------------------------------------------------------------------------------
# B0-0: the gate


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def gate(T, registered=REGISTERED, pool=None):
    """B0-0: the column loader reproduces the registered P23 to P25 readings
    (results/b0/stage_b/descriptive_p23_p25.json) to 1e-9 relative, through fig_b0's own
    parent_risks, in_range and _fit, and scipy's spearmanr."""
    from cpfn.priors.families import candidate_pool

    pool = pool or candidate_pool()
    reg = json.loads(Path(registered).read_text())
    n = len(T["K"])
    names = [[BANK[f] for f in range(len(BANK)) if (m >> f) & 1] for m in T["mask"]]
    risks = fig_b0.parent_risks({"S": "+".join(S), "j": BANK[j], "R_Qj_fj": rq, "R_Pp_fPp": rp}
                                for S, j, rq, rp in zip(names, T["j"], T["R_Qj_fj"],
                                                        T["R_Pp_fPp"]))  # fmt: skip
    parent = np.array([risks[frozenset(S)] for S in names])
    risk_equal = bool(np.array_equal(parent, T["parent_R"]))
    inr = np.array([fig_b0.in_range(S, BANK[j], pool) for S, j in zip(names, T["j"])])
    big = T["K"] >= 2
    box_equal = bool(np.array_equal(inr & big, T["box"]))
    d_rel = np.array([math.log(rq) - math.log(p) for rq, p in zip(T["R_Qj_fj"], parent)])
    ok = T["ok"]
    Kf = T["K"].astype(float)
    sp = T["spread_S_bh"] * big
    ins = (inr & big).astype(float)
    cols = {"log_novelty": np.log(T["novelty_bh"][ok]), "d_rel": d_rel[ok], "K": Kf[ok],
            "spread": sp[ok], "in_range": ins[ok], "spread_x_in": (sp * ins)[ok]}  # fmt: skip
    gk1 = (Kf + 1) * T["lemma_gain"]
    fit = {"log_gain_k1": fig_b0._fit(cols, np.log(gk1[ok])),
           "log_U_j": fig_b0._fit(cols, np.log(T["U_j"][ok]))}  # fmt: skip
    dev = []
    for y in fit:
        for c, v in reg["fit"][y].items():
            dev.append((f"fit.{y}.{c}", fit[y][c], v, _rel(fit[y][c], v)))
    counts = {"n_in": int(ins[ok].sum()), "n_out": int(big[ok].sum() - ins[ok].sum()),
              "excluded": int(n - ok.sum())}  # fmt: skip
    cnt_ok = (counts["n_in"] == reg["P23"]["n_in"] and counts["n_out"] == reg["P23"]["n_out"]
              and counts["excluded"] == reg["P24"]["excluded"])  # fmt: skip
    for k, v in reg["P24"]["by_K"].items():
        s = ok & (T["K"] == int(k))
        rho = spearmanr(T["novelty_bh"][s], gk1[s])[0]
        med = float(np.median(gk1[s]))
        dev.append((f"P24.by_K.{k}.spearman", float(rho), v["spearman_log_novelty"],
                    _rel(rho, v["spearman_log_novelty"])))  # fmt: skip
        dev.append(
            (f"P24.by_K.{k}.median", med, v["median_gain_k1"], _rel(med, v["median_gain_k1"]))
        )
        cnt_ok &= int(s.sum()) == v["n"]
    mx = max(d[3] for d in dev)
    return {"passed": bool(mx <= GATE_TOL and cnt_ok and risk_equal and box_equal),
            "max_rel_dev": mx, "tol": GATE_TOL, "counts": counts, "counts_equal": cnt_ok,
            "parent_risk_equal_fig_b0": risk_equal, "box_equal_fig_b0_in_range": box_equal,
            "deviations": [{"name": a, "got": b, "registered": c, "rel_dev": d}
                           for a, b, c, d in dev],
            "registered": str(Path(registered).relative_to(REPO)),
            "registered_sha256": cm.sha256(registered)}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Design matrices


def columns(T, sel, terms, *, inside="box"):
    """X (with a constant) for the rows `sel` (index array) and the named terms. Registered
    terms as in fig_b0.descriptive (uncentred); interaction terms are products of variables
    centred at the selection's unweighted means, so main effects read at the mean."""
    big = T["big"][sel].astype(float)
    ins = T[inside][sel].astype(float) * big
    base = {
        "log_novelty": T["log_novelty"][sel],
        "d_rel": T["d_rel"][sel],
        "K": T["K"][sel].astype(float),
        "spread": T["spread_S_bh"][sel] * big,
        "in_range": ins,
        "spread_x_in": T["spread_S_bh"][sel] * big * ins,
    }
    for k in ("ordered", "box", "hull"):
        if k in T:
            base[k] = T[k][sel].astype(float)
    c = {k: base[k] - base[k].mean() for k in ("log_novelty", "d_rel", "K")}
    inter = {"K_x_nov": c["K"] * c["log_novelty"], "K_x_drel": c["K"] * c["d_rel"],
             "nov_x_drel": c["log_novelty"] * c["d_rel"]}  # fmt: skip
    cols = [np.ones(len(sel))]
    for t in terms:
        if t in base:
            cols.append(base[t])
        elif t in inter:
            cols.append(inter[t])
        elif callable(t):
            raise TypeError("pass extra columns through `extra`")
        else:
            raise KeyError(t)
    return np.column_stack(cols), ["const", *terms]


def reg_terms(K_values):
    """The registered terms available on rows with these K values."""
    ks = {int(k) for k in np.unique(K_values)}
    t = ["log_novelty", "d_rel"]
    if len(ks) > 1:
        t.append("K")
    if max(ks) >= 2:
        t += ["spread", "in_range", "spread_x_in"]
    return t


# ---------------------------------------------------------------------------------------------
# Output rows


def coef_row(aid, outcome, model, variant, term, fit, *, extra=None):
    e = fit["est"][term]
    jk = e.get("jackknife", {})
    r = {"id": aid, "outcome": outcome, "model": model, "variant": variant, "term": term,
         "estimate": e["estimate"], "ci_lo": e["ci"][0], "ci_hi": e["ci"][1], "p": e["p"],
         "se_boot": e["se_boot"], "jk_se": jk.get("se"), "jk_min": jk.get("min"),
         "jk_max": jk.get("max"), "jk_sign_flips": jk.get("sign_flips"), "n_rows": fit["n"],
         "n_clusters": fit["n_clusters"], "r2": fit["r2"]}  # fmt: skip
    r.update(extra or {})
    return r


def tested(aid, outcome, estimand, main_fit, term, check_fit=None, *, effect=None,
           effect_rule="", n_extra=None):  # fmt: skip
    """A row of F-B0 for cm.label_rows: main = the unweighted fit, check = the K-balanced fit on
    the same draws."""
    e = main_fit["est"][term] if isinstance(main_fit, dict) and "est" in main_fit else main_fit
    row = {"id": aid, "outcome": outcome, "estimand": estimand, "family": FAMILY, "r_units": False,
           "main": {"estimate": e["estimate"], "ci": e["ci"], "p": e["p"]},
           "jackknife": e.get("jackknife"), "effect": None, "effect_size": effect,
           "effect_rule": effect_rule,
           "negligible": (abs(effect) < NEGLIGIBLE if effect is not None
                          and "median" not in effect_rule else
                          (abs(effect) < NEGLIGIBLE_STEP if effect is not None else None))}  # fmt: skip
    if n_extra:
        row.update(n_extra)
    if check_fit is not None:
        c = check_fit["est"][term] if "est" in check_fit else check_fit
        row["check"] = {"estimate": c["estimate"], "ci": c["ci"], "p": c["p"],
                        "kind": "K-balanced (each K weight 1/6)"}  # fmt: skip
    return row


# ---------------------------------------------------------------------------------------------
# Stage a (B0-13) and the design pairs (B0-8)


def stage_a_frame(path=STAGE_A):
    """Stage a's kappa table through fig_b0.read and fig_b0.derived, the rows fig_b0.descriptive
    keeps: y1, log_novelty, d_rel, j, S, kind, allmask (bits over the 54-family pool), in_bank."""
    from cpfn.priors.families import candidate_pool

    pool = candidate_pool()
    names = list(pool)
    rows = fig_b0.derived(fig_b0.read(path), pool)
    ok = [r for r in rows if r["gain_k1"] > 0 and r["novelty_bh"] > 0 and r["U_j"] > 0
          and math.isfinite(r["d_rel"])]  # fmt: skip
    bank = set(BANK)
    return {
        "y1": np.log([r["gain_k1"] for r in ok]),
        "y2": np.log([r["U_j"] for r in ok]),
        "log_novelty": np.log([r["novelty_bh"] for r in ok]),
        "d_rel": np.array([r["d_rel"] for r in ok]),
        "j": np.array([names.index(r["j"]) for r in ok]),
        "S": [r["S"] for r in ok],
        "kind": [r["kind_j"] for r in ok],
        "allmask": np.array(
            [(1 << names.index(r["j"])) | (1 << names.index(r["S"])) for r in ok], dtype=object
        ),  # 54 bits: Python ints
        "in_bank": np.array([r["j"] in bank and r["S"] in bank for r in ok]),
        "names": names,
        "n_table": len(rows),
    }


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def design_frame(ci_path=DESIGN_CI, pairs_path=B1_PAIRS):
    """The 45 design pairs: ci.csv's B0 columns joined with pairs.csv's registered covariates and
    per-measure delta_B and unit (keyed by S and j)."""
    ci = _read_csv(ci_path)
    pr = _read_csv(pairs_path)
    by = {}
    for r in pr:
        by.setdefault((r["S"], r["j"]), {})[r["measure"]] = r
    D = {k: [] for k in ("S", "j", "K", "log_novelty", "d_rel", "spread_k2", "in_range_k2",
                         "spread_x_in_k2", "lemma_gain", "U_j", "label_err", "allmask")}  # fmt: skip
    for m in ("Pp", "Qj", "S"):
        D[f"dB_{m}_pairs"], D[f"unit_{m}"], D[f"dB_{m}_ci"] = [], [], []
    fi = {f: i for i, f in enumerate(BANK)}
    for r in ci:
        meas = by[(r["S"], r["j"])]
        p0 = meas["Pp"]
        D["S"].append(r["S"])
        D["j"].append(r["j"])
        D["K"].append(int(p0["K"]))
        for c in ("log_novelty", "d_rel", "spread_k2", "in_range_k2", "spread_x_in_k2"):
            v = p0[c]
            D[c].append(float({"True": 1, "False": 0}.get(v, v)))
        for c in ("lemma_gain", "U_j", "label_err"):
            D[c].append(float(r[c]))
        D["allmask"].append(sum(1 << fi[f] for f in r["S"].split("+")) | (1 << fi[r["j"]]))
        for m, col in (("Pp", "dB_Pp"), ("Qj", "dB_Qj"), ("S", "dB_S")):
            D[f"dB_{m}_pairs"].append(float(meas[m]["delta_B"]))
            D[f"unit_{m}"].append(float(meas[m]["unit"]))
            D[f"dB_{m}_ci"].append(float(r[col]))
    out = {k: (np.array(v) if k not in ("S", "j") else v) for k, v in D.items()}
    out["allmask"] = out["allmask"].astype(np.int64)
    out["jidx"] = np.array([fi[j] for j in out["j"]])
    K = out["K"].astype(float)
    out["y1"] = np.log((K + 1) * out["lemma_gain"])
    out["yB_Pp"] = (K + 1) * out["dB_Pp_pairs"] / out["unit_Pp"]
    out["yB_Qj"] = out["dB_Qj_pairs"] / out["unit_Qj"]
    out["yB_S"] = out["dB_S_pairs"] / out["unit_S"]
    return out


# ---------------------------------------------------------------------------------------------
# The analyses


class Ctx:
    def __init__(self, n_boot=cm.N_BOOT, seed=0, out=None):
        self.n_boot, self.seed = n_boot, seed
        self.out = Path(out) if out else cm.out_dirs(GROUP)[0]
        self.tested = []  # F-B0 rows
        self.notes = {}
        self.figures = []


def _ks(T, lo=1):
    """The K values present in the table, from lo up (1 to 6 at stage b; fewer in synthetic
    tests)."""
    return [int(k) for k in np.unique(T["K"]) if k >= lo]


def _by_name(names, spec):
    """A derived statistic given as a tuple of term names is the sum of their coefficients, so a
    derived slope never rests on a hand-counted column index; callables pass through."""
    if callable(spec):
        return spec
    idx = [names.index(t) for t in spec]
    return lambda b, idx=idx: sum(b[..., i] for i in idx)


def fit_T(T, sel, terms, y, ctx, *, w=None, jack=True, inside="box", derived=None, extra=None):
    """cluster_fit on the rows `sel` of T; derived values are callables on the coefficients or
    tuples of term names (summed)."""
    X, names = columns(T, sel, terms, inside=inside)
    if extra:
        X = np.column_stack([X] + [np.asarray(v, float) for v in extra.values()])
        names = names + list(extra)
    derived = {k: _by_name(names, v) for k, v in (derived or {}).items()} or None
    yy = y[sel] if len(y) == len(T["K"]) else y
    return cluster_fit(X, yy, T["j"][sel], names=names, w=w,
                       allmask=T["allmask"][sel] if jack else None, n_fam=len(BANK),
                       n_boot=ctx.n_boot, seed=ctx.seed, derived=derived)  # fmt: skip


def _iqr(x):
    q = np.quantile(x, [0.25, 0.75])
    return float(q[1] - q[0])


def _ix(names, t):
    return names.index(t)


INTER = {"B0-1": ("K_x_nov", "log_novelty"), "B0-2": ("K_x_drel", "d_rel"),
         "B0-3": ("nov_x_drel", "d_rel")}  # fmt: skip


def run_interactions(T, ctx):
    """B0-1, B0-2, B0-3: K x log novelty, K x d_rel, novelty x d_rel on the registered model."""
    sel = np.flatnonzero(T["ok"])
    wK = k_balanced(T["K"][sel])
    reg = list(REG_TERMS)
    iqr_nov = _iqr(T["log_novelty"][sel])
    Y = {"y1": T["y1"], "y2": T["y2"], "log_rho": T["log_rho"]}
    rows, perK = [], []
    base_r2 = {}
    for yn, y in Y.items():
        base_r2[yn] = fit_T(T, sel, reg, y, ctx, jack=False)["r2"]
    for aid, (term, ref) in INTER.items():
        k = 2 + len(reg)  # index of the interaction (const first)
        r_ref = _ix(["const", *reg], ref)
        scale = iqr_nov if aid == "B0-3" else 5.0
        der = {"rel_effect": (lambda b, k=k, r=r_ref, s=scale: s * b[..., k - 1] / b[..., r])}
        for yn, y in Y.items():
            m = fit_T(T, sel, reg + [term], y, ctx, derived=der)
            c = fit_T(T, sel, reg + [term], y, ctx, w=wK, jack=False, derived=der)
            dr2 = m["r2"] - base_r2[yn]
            for var, f in (("main (unweighted)", m), ("K-balanced", c)):
                for t in (term, "rel_effect", ref):
                    rows.append(coef_row(aid, yn, f"registered + {term}", var, t, f,
                                         extra={"delta_r2": dr2 if f is m else None}))  # fmt: skip
            if yn in ("y1", "y2"):
                rule = ("IQR(log nov) b_ND / b_D" if aid == "B0-3" else
                        f"5 b_{term} / b_{ref}")  # fmt: skip
                ctx.tested.append(tested(aid, yn, f"b_{term}", m, term, c,
                                         effect=m["est"]["rel_effect"]["estimate"],
                                         effect_rule=rule + " (|.| >= 0.1 material)"))  # fmt: skip
            # sensitivities (y1 and y2): drop the lowest 1% of novelty; hull for in_range
            if yn in ("y1", "y2"):
                lo = np.quantile(T["novelty_bh"][sel], 0.01)
                s2 = sel[T["novelty_bh"][sel] > lo]
                f = fit_T(T, s2, reg + [term], y, ctx, jack=False, derived=der)
                rows += [coef_row(aid, yn, f"registered + {term}", "drop lowest 1% novelty", t, f)
                         for t in (term, "rel_effect")]  # fmt: skip
                f = fit_T(T, sel, reg + [term], y, ctx, jack=False, inside="hull", derived=der)
                rows += [coef_row(aid, yn, f"registered + {term}", "in_hull for in_range", t, f)
                         for t in (term, "rel_effect")]  # fmt: skip
        # dB_Pp in place of lemma_gain (y1 only), rows with dB_Pp > 0
        s3 = sel[T["dB_Pp"][sel] > 0]
        ydb = np.full(len(T["K"]), np.nan)
        ydb[s3] = np.log((T["K"][s3] + 1.0) * T["dB_Pp"][s3])
        f = fit_T(T, s3, reg + [term], ydb, ctx, jack=False, derived=der)
        rows += [coef_row(aid, "log((K+1) dB_Pp)", f"registered + {term}", "dB_Pp for lemma_gain",
                          t, f, extra={"n_dropped": int(len(sel) - len(s3))})
                 for t in (term, "rel_effect")]  # fmt: skip
    # the joint model with all three interactions
    for yn, y in Y.items():
        f = fit_T(T, sel, reg + ["K_x_nov", "K_x_drel", "nov_x_drel"], y, ctx)
        rows += [
            coef_row("B0-1/2/3", yn, "registered + all three", "main (unweighted)", t, f)
            for t in ("K_x_nov", "K_x_drel", "nov_x_drel", "log_novelty", "d_rel", "K")
        ]
    # per-K fits (registered within K) and per-K nov x d_rel
    for k in _ks(T):
        sk = sel[T["K"][sel] == k]
        terms = reg_terms([k])
        for yn, y in Y.items():
            f = fit_T(T, sk, terms + ["nov_x_drel"], y, ctx)
            for t in ("log_novelty", "d_rel", "nov_x_drel", *[x for x in ("spread", "in_range",
                      "spread_x_in") if x in terms]):  # fmt: skip
                perK.append(coef_row("B0-1/2/3", yn, "registered within K + nov_x_drel",
                                     f"K = {k}", t, f, extra={"K": k}))  # fmt: skip
    # by kind of j (B0-3)
    for kd, kname in enumerate(KINDS):
        sk = sel[T["kind"][sel] == kd]
        if len(np.unique(T["j"][sk])) < 2:
            continue
        for yn in ("y1", "y2"):
            f = fit_T(T, sk, reg + ["nov_x_drel"], Y[yn], ctx, jack=False)
            rows.append(coef_row("B0-3", yn, "registered + nov_x_drel", f"kind_j = {kname}",
                                 "nov_x_drel", f))  # fmt: skip
    # d_rel by K (B0-2)
    drel = []
    for k in _ks(T):
        d = T["d_rel"][sel][T["K"][sel] == k]
        q = np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])
        drel.append(
            {
                "K": k,
                "n": len(d),
                "mean": float(d.mean()),
                "sd": float(d.std()),
                **{f"q{int(100 * a)}": float(v) for a, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), q)},
            }
        )
    ctx.notes["iqr_log_novelty"] = iqr_nov
    _write(
        ctx,
        "b0_interactions",
        rows,
        "B0-1 to B0-3: interaction coefficients on the registered P23 to P25 model (centred "
        "products), with the K-balanced check and the sensitivities; j-cluster bootstrap (20) "
        "and delete-one-family jackknife.",
        notes=[
            (
                "rel_effect: 5 b_KN / b_N (B0-1), 5 b_KD / b_D (B0-2), IQR(log nov) b_ND / b_D "
                "(B0-3); |rel_effect| < 0.1 is negligible (plan 2.3)."
            ),
            "log_rho = y1 - y2: every y1 coefficient equals its y2 plus its log_rho part.",
        ],
    )
    _write(
        ctx,
        "b0_slopes_by_K",
        perK,
        "B0-1 to B0-3: the registered model fitted within each K (plus novelty x d_rel); "
        "j-cluster bootstrap and jackknife per K.",
    )
    _write(ctx, "b0_drel_by_K", drel, "B0-2: the distribution of d_rel by K.")
    for t, fname, lab in (("log_novelty", "b0_novelty_slope_by_K", "b_N (log novelty)"),
                          ("d_rel", "b0_drel_slope_by_K", "b_D (d_rel)"),
                          ("nov_x_drel", "b0_nov_x_drel", "b_ND (log nov x d_rel)")):  # fmt: skip
        series = {}
        for yn, lbl in (("y1", "y1 = log gain_k1"), ("y2", "y2 = log U_j")):
            rr = [r for r in perK if r["term"] == t and r["outcome"] == yn]
            series[lbl] = (
                [r["K"] for r in rr],
                [r["estimate"] for r in rr],
                [r["ci_lo"] for r in rr],
                [r["ci_hi"] for r in rr],
            )
        dot_by_K(
            ctx,
            fname,
            series,
            lab,
            f"[descriptive, exploratory] B0: {lab} within each K, 95% j-cluster intervals",
        )


def run_p23_by_K(T, ctx):
    """B0-4a: the registered model within each K; pooled vs within-K composition."""
    sel = np.flatnonzero(T["ok"])
    reg = list(REG_TERMS)
    rows, comp = [], []
    der = {"slope_in": ("spread", "spread_x_in")}
    for k in _ks(T, 2):
        sk = sel[T["K"][sel] == k]
        ins = T["box"][sk]
        iqr_in = _iqr(T["spread_S_bh"][sk][ins])
        iqr_out = _iqr(T["spread_S_bh"][sk][~ins])
        for yn in ("y1", "y2"):
            f = fit_T(T, sk, reg_terms([k]), T[yn], ctx, derived=der)
            for t, iq in (
                ("spread", iqr_out),
                ("slope_in", iqr_in),
                ("in_range", None),
                ("spread_x_in", None),
                ("log_novelty", None),
                ("d_rel", None),
            ):
                rows.append(coef_row("B0-4a", yn, "registered within K", f"K = {k}", t, f,
                                     extra={"K": k, "slope_x_iqr": (f["est"][t]["estimate"] * iq
                                            if iq else None), "iqr": iq,
                                            "share_in_range": float(ins.mean())}))  # fmt: skip
    # composition: pooled linear-K fit vs pooled with K dummies vs the per-K slopes weighted
    for yn in ("y1", "y2"):
        f = fit_T(
            T,
            sel,
            reg,
            T[yn],
            ctx,
            jack=False,
            derived={"slope_in": ("spread", "spread_x_in")},
        )
        Kd = {f"K{k}": (T["K"][sel] == k).astype(float) for k in _ks(T, 2)}
        fd = fit_T(T, sel, [t for t in reg if t != "K"], T[yn], ctx, jack=False, extra=Kd,
                   derived={"slope_in": ("spread", "spread_x_in")})  # fmt: skip
        for t in ("spread", "slope_in", "in_range", "spread_x_in"):
            pk = [r for r in rows if r["outcome"] == yn and r["term"] == t]
            nin = np.array([sum((T["K"][sel] == r["K"]) & T["box"][sel]) for r in pk], float)
            avg = float(np.dot(nin, [r["estimate"] for r in pk]) / nin.sum())
            comp.append(
                {
                    "id": "B0-4a",
                    "outcome": yn,
                    "term": t,
                    "pooled_linear_K": f["est"][t]["estimate"],
                    "pooled_K_dummies": fd["est"][t]["estimate"],
                    "within_K_mean_weighted_by_n_inside": avg,
                    "composition_part": f["est"][t]["estimate"] - fd["est"][t]["estimate"],
                }
            )
    _write(ctx, "b0_p23_by_K", rows,
           "B0-4a: P23's spread slopes (outside: spread; inside: spread + spread x in_range) and "
           "b_I within each K; j-cluster bootstrap and jackknife per K.",
           notes=[("Registered row: inside < 0, outside >= 0, b_SI < 0. A revised expectation "
                  "(written before stage b was read): b_I < 0, outside near 0, no sign for "
                  "the inside slope.")])  # fmt: skip
    _write(
        ctx,
        "b0_p23_composition",
        comp,
        "B0-4a: pooled P23 coefficients with linear K, with K dummies, and the per-K "
        "coefficients averaged with weights n inside; composition part = linear - dummies.",
    )
    series = {}
    for t, lbl in (("slope_in", "inside slope"), ("spread", "outside slope")):
        rr = [r for r in rows if r["term"] == t and r["outcome"] == "y1"]
        series[lbl] = (
            [r["K"] for r in rr],
            [r["estimate"] for r in rr],
            [r["ci_lo"] for r in rr],
            [r["ci_hi"] for r in rr],
        )
    dot_by_K(
        ctx,
        "b0_p23_by_K",
        series,
        "spread slope of y1",
        "[descriptive, exploratory] B0-4a: P23's spread slopes within each K (y1)",
    )


def run_hull(T, ctx):
    """B0-4b: P23 under the convex hull (box-only pairs moved outside), and a three-category
    model (outside, box only, hull)."""
    sel = np.flatnonzero(T["ok"])
    wK = k_balanced(T["K"][sel])
    reg = list(REG_TERMS)
    der = {"slope_in": ("spread", "spread_x_in")}
    rows, cnt = [], []
    for k in _ks(T, 2):
        s = T["K"] == k
        cnt.append({"K": k, "n": int(s.sum()), "box": int(T["box"][s].sum()),
                    "hull": int(T["hull"][s].sum()),
                    "box_only": int((T["box"] & ~T["hull"])[s].sum())})  # fmt: skip
    box_fits = {}
    for yn in ("y1", "y2"):
        mb = fit_T(T, sel, reg, T[yn], ctx, jack=False, derived=der)
        mh = fit_T(T, sel, reg, T[yn], ctx, inside="hull", derived=der)
        ch = fit_T(T, sel, reg, T[yn], ctx, w=wK, jack=False, inside="hull", derived=der)
        box_fits[yn] = mb
        for var, f in (("box (registered)", mb), ("hull", mh), ("hull, K-balanced", ch)):
            for t in ("spread_x_in", "slope_in", "spread", "in_range"):
                rows.append(coef_row("B0-4b", yn, "registered", var, t, f))
        d = mh["draws"][:, 6] - mb["draws"][:, 6]
        rows.append({"id": "B0-4b", "outcome": yn, "model": "registered",
                     "variant": "hull - box (paired draws)", "term": "spread_x_in",
                     **_flat(_summ(mh["point"][6] - mb["point"][6], d))})  # fmt: skip
        if yn == "y1":
            iq = _iqr(T["spread_S_bh"][T["hull"]])
            ctx.tested.append(
                tested(
                    "B0-4b",
                    yn,
                    "b_SI under the hull",
                    mh,
                    "spread_x_in",
                    ch,
                    effect=mh["est"]["spread_x_in"]["estimate"] * iq,
                    effect_rule="b_SI(hull) x IQR(spread | hull) (|.| >= 0.1)",
                )
            )
        # three categories
        big = T["big"][sel].astype(float)
        sp = T["spread_S_bh"][sel] * big
        bo = (T["box"] & ~T["hull"])[sel].astype(float)
        hu = T["hull"][sel].astype(float)
        extra = {"box_only": bo, "hull": hu, "spread_x_box_only": sp * bo, "spread_x_hull": sp * hu}
        f3 = fit_T(T, sel, ["log_novelty", "d_rel", "K", "spread"], T[yn], ctx, extra=extra,
                   derived={"slope_box_only": ("spread", "spread_x_box_only"),
                            "slope_hull": ("spread", "spread_x_hull")})  # fmt: skip
        for t in ("spread", "slope_box_only", "slope_hull", "box_only", "hull"):
            rows.append(coef_row("B0-4b", yn, "three categories", "pooled", t, f3))
        for k in _ks(T, 2):
            sk = sel[T["K"][sel] == k]
            big = np.ones(len(sk))
            sp = T["spread_S_bh"][sk]
            bo = (T["box"] & ~T["hull"])[sk].astype(float)
            hu = T["hull"][sk].astype(float)
            ex = {
                "box_only": bo,
                "hull": hu,
                "spread_x_box_only": sp * bo,
                "spread_x_hull": sp * hu,
            }
            fk = fit_T(T, sk, ["log_novelty", "d_rel", "spread"], T[yn], ctx, extra=ex,
                       derived={"slope_box_only": ("spread", "spread_x_box_only"),
                                "slope_hull": ("spread", "spread_x_hull")})  # fmt: skip
            for t in ("spread", "slope_box_only", "slope_hull", "box_only", "hull"):
                rows.append(coef_row("B0-4b", yn, "three categories", f"K = {k}", t, fk,
                                     extra={"K": k}))  # fmt: skip
    _write(
        ctx,
        "b0_p23_box_hull",
        rows,
        "B0-4b: P23 with in_range replaced by the convex hull (NNLS, residual < 1e-9), and a "
        "three-category model (outside, box only, hull); j-cluster bootstrap and jackknife.",
        notes=["The hull is a sensitivity only."],
    )
    _write(ctx, "b0_hull_counts", cnt, "B0-4b: box, hull and box-only counts by K (from family "
           "definitions).")  # fmt: skip
    series = {}
    for t, lbl in (("spread", "outside"), ("slope_box_only", "box only"), ("slope_hull", "hull")):
        rr = [r for r in rows if r["term"] == t and r["outcome"] == "y1"
              and r["model"] == "three categories" and r.get("K")]  # fmt: skip
        series[lbl] = (
            [r["K"] for r in rr],
            [r["estimate"] for r in rr],
            [r["ci_lo"] for r in rr],
            [r["ci_hi"] for r in rr],
        )
    dot_by_K(
        ctx,
        "b0_p23_box_hull",
        series,
        "spread slope of y1",
        "[descriptive, exploratory] B0-4b: spread slopes outside, box only and hull, by K",
    )


def _flat(s):
    return {"estimate": s["estimate"], "ci_lo": s["ci"][0], "ci_hi": s["ci"][1], "p": s["p"],
            "se_boot": s["se_boot"]}  # fmt: skip


def run_spread_bins(T, ctx):
    """B0-4c: residual bins of spread (inside and outside, by K) and piecewise-linear spread terms
    with knots at 2 and 3."""
    sel = np.flatnonzero(T["ok"])
    base = fit_T(T, sel, ["log_novelty", "d_rel", "K", "in_range"], T["y1"], ctx, jack=False)
    X, _ = columns(T, sel, ["log_novelty", "d_rel", "K", "in_range"])
    res = np.full(len(T["K"]), np.nan)
    res[sel] = T["y1"][sel] - X @ base["point"]
    edges = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, np.inf]
    rows = []
    for k in [None, *_ks(T, 2)]:
        for side, flag in (("inside", True), ("outside", False)):
            s = sel[T["big"][sel] & (T["box"][sel] == flag)]
            if k:
                s = s[T["K"][s] == k]
            sp = T["spread_S_bh"][s]
            for lo, hi in itertools.pairwise(edges):
                b = s[(sp >= lo) & (sp < hi)]
                ncl = len(np.unique(T["j"][b]))
                r = {"id": "B0-4c", "K": k or "2-6", "side": side, "bin_lo": lo, "bin_hi": hi,
                     "n": len(b), "n_clusters": ncl}  # fmt: skip
                if len(b) >= 30 and ncl >= 3:
                    f = cluster_fit(np.ones((len(b), 1)), res[b], T["j"][b], names=["mean"],
                                    n_boot=ctx.n_boot, seed=ctx.seed)  # fmt: skip
                    r.update(_flat(f["est"]["mean"]))
                    r["populated"] = True
                else:
                    r["populated"] = False
                rows.append(r)
    # piecewise-linear
    pw = []
    for k in [None, *_ks(T, 2)]:
        s = sel if k is None else sel[T["K"][sel] == k]
        big = T["big"][s].astype(float)
        sp = T["spread_S_bh"][s] * big
        ins = T["box"][s].astype(float)
        ex = {}
        for side, ind in (("in", ins), ("out", big * (1 - ins))):
            ex[f"s_{side}"] = sp * ind
            ex[f"s2_{side}"] = np.maximum(sp - 2, 0) * ind
            ex[f"s3_{side}"] = np.maximum(sp - 3, 0) * ind
        n_in_hi = int(((sp > 3) & (ins > 0)).sum())
        ncl_in_hi = len(np.unique(T["j"][s][(sp > 3) & (ins > 0)]))
        terms = ["log_novelty", "d_rel", "in_range"] + (["K"] if k is None else [])
        if k == 1:
            continue
        f = fit_T(
            T,
            s,
            terms,
            T["y1"],
            ctx,
            jack=False,
            extra=ex,
            derived={
                "diff_in": ("s2_in", "s3_in"),
                "diff_out": ("s2_out", "s3_out"),
            },
        )
        for t in ("s_in", "diff_in", "s_out", "diff_out"):
            pw.append(coef_row("B0-4c", "y1", "piecewise (knots 2, 3)", f"K = {k or '2-6'}", t, f,
                               extra={"n_inside_spread_gt3": n_in_hi,
                                      "clusters_inside_spread_gt3": ncl_in_hi,
                                      "read": n_in_hi >= 200 and ncl_in_hi >= 3}))  # fmt: skip
    _write(
        ctx,
        "b0_p23_spread_bins",
        rows,
        "B0-4c: mean residual of y1 (on log novelty, d_rel, K, in_range) by spread bin, inside "
        "and outside, by K; j-cluster bootstrap; bins with < 30 rows or < 3 clusters not read.",
    )
    _write(
        ctx,
        "b0_p23_piecewise",
        pw,
        "B0-4c: piecewise-linear spread terms (knots 2 and 3); diff = slope above 3 minus slope "
        "below 2; read only where > 200 inside rows and >= 3 clusters have spread > 3.",
    )
    fig_bins(ctx, rows)


def run_mediation(T, ctx):
    """B0-4d: how much of the inside spread slope passes through d_rel (the exact OLS
    omitted-variable identity), and the isotropic inside split."""
    sel = np.flatnonzero(T["ok"])
    wK = k_balanced(T["K"][sel])
    terms = ["log_novelty", "K", "spread", "in_range", "spread_x_in"]
    rows = []
    iq = _iqr(T["spread_S_bh"][T["box"]])
    for yn in ("y1", "y2"):
        Xr, _names = columns(T, sel, terms)
        kw = {"slope": (3, 5), "n_boot": ctx.n_boot, "seed": ctx.seed}
        m = mediation(Xr, T["d_rel"][sel], T[yn][sel], T["j"][sel], allmask=T["allmask"][sel],
                      n_fam=len(BANK), **kw)  # fmt: skip
        c = mediation(Xr, T["d_rel"][sel], T[yn][sel], T["j"][sel], w=wK, **kw)
        for var, mm in (("main (unweighted)", m), ("K-balanced", c)):
            for t in ("total", "direct", "mediated", "share"):
                e = mm["est"][t]
                jk = e.get("jackknife", {})
                rows.append({"id": "B0-4d", "outcome": yn, "variant": var, "term": t,
                             **_flat(e), "jk_se": jk.get("se"), "jk_min": jk.get("min"),
                             "jk_max": jk.get("max"), "jk_sign_flips": jk.get("sign_flips"),
                             "b_drel": mm["b_d"], "gamma_inside_slope_of_drel": mm["gamma"],
                             "n_rows": mm["n"], "n_clusters": mm["n_clusters"]})  # fmt: skip
        if yn == "y1":
            ctx.tested.append(
                tested(
                    "B0-4d",
                    yn,
                    "mediated part of the inside spread slope",
                    m["est"]["mediated"],
                    None,
                    c["est"]["mediated"],
                    effect=m["mediated"] * iq,
                    effect_rule="mediated x IQR(spread | inside) (|.| >= 0.1)",
                )
            )
    # the auxiliary regression d_rel ~ spread x in + K + log nov
    aux = fit_T(T, sel, terms, T["d_rel"], ctx, jack=False,
                derived={"slope_in": ("spread", "spread_x_in")})  # fmt: skip
    for t in ("log_novelty", "K", "spread", "in_range", "spread_x_in", "slope_in"):
        rows.append(
            coef_row("B0-4d", "d_rel", "aux: d_rel on the other covariates", "main", t, aux)
        )
    # isotropic inside pairs: is the far family larger or smaller than j?
    V = family_matrix()
    s_iso = sel[T["iso"][sel] & T["box"][sel]]
    logs = 0.5 * np.log(V[:, 0])
    far_larger = np.zeros(len(s_iso), bool)
    for i, r in enumerate(s_iso):
        S = [f for f in range(len(BANK)) if (T["mask"][r] >> f) & 1]
        dist = np.abs(logs[S] - logs[T["j"][r]])
        far_larger[i] = logs[S][int(np.argmax(dist))] > logs[T["j"][r]]
    iso_rows = []
    for lab, fl in (("far family larger than j", True), ("far family smaller than j", False)):
        s = s_iso[far_larger == fl]
        r = {"id": "B0-4d", "group": lab, "n": len(s), "n_clusters": len(np.unique(T["j"][s])),
             "mean_d_rel": float(T["d_rel"][s].mean()) if len(s) else None,
             "mean_y1": float(T["y1"][s].mean()) if len(s) else None}  # fmt: skip
        if len(s) > 10 and len(np.unique(T["spread_S_bh"][s])) > 2:
            Xs = np.column_stack([np.ones(len(s)), T["spread_S_bh"][s], T["K"][s].astype(float),
                                  T["log_novelty"][s]])  # fmt: skip
            r["spread_slope_y1"] = float(np.linalg.lstsq(Xs, T["y1"][s], rcond=None)[0][1])
            r["spread_slope_d_rel"] = float(np.linalg.lstsq(Xs, T["d_rel"][s], rcond=None)[0][1])
        iso_rows.append(r)
    _write(
        ctx,
        "b0_p23_drel_shift",
        rows,
        "B0-4d: the inside spread slope (spread + spread x in_range) of y1 and y2 without d_rel "
        "(total), with d_rel (direct), and the part through d_rel (mediated = b_D x the inside "
        "slope of d_rel); exact OLS identity on every draw; j-cluster bootstrap and jackknife.",
    )
    _write(
        ctx,
        "b0_p23_drel_iso_split",
        iso_rows,
        "B0-4d: isotropic inside pairs split by whether S's farthest family (in log scale) is "
        "larger or smaller than j; spread slopes by OLS with K and log novelty (no interval).",
    )


def run_isotropic(T, ctx, n_tasks=20000):
    """B0-4e: P23 on isotropic-only pairs, and a check of stage b against analysis/explore/b_spread_k2.py's
    K = 2 points."""
    sel = np.flatnonzero(T["ok"] & T["iso"] & T["big"])
    rows = []
    der = {"slope_in": ("spread", "spread_x_in")}
    for k in [None, *_ks(T, 2)]:
        s = sel if k is None else sel[T["K"][sel] == k]
        terms = reg_terms(T["K"][s]) if k is None else reg_terms([k])
        f = fit_T(T, s, terms, T["y1"], ctx, jack=False, derived=der)
        for t in ("spread", "spread_x_in", "slope_in", "in_range", "log_novelty", "d_rel"):
            rows.append(coef_row("B0-4e", "y1", "registered", f"isotropic, K = {k or '2-6'}", t, f,
                                 extra={"n_inside": int(T["box"][s].sum())}))  # fmt: skip
    # check against analysis/explore/b_spread_k2.py at K = 2, j = S, S = {a, b}, a in {I0.75, I1.33}
    from cpfn.priors.families import DesignSpec, bhattacharyya, candidate_pool, isotropic
    from explore import b_spread_k2 as bs

    pool = candidate_pool()
    D = DesignSpec()
    fi = {f: i for i, f in enumerate(BANK)}
    chk = []
    iso_names = [BANK[i] for i in range(len(BANK)) if (iso_bits() >> i) & 1]
    for a in ("I0.75", "I1.33"):
        for b in iso_names:
            if b in (a, "S"):
                continue
            m = (1 << fi[a]) | (1 << fi[b])
            r = np.flatnonzero((T["mask"] == m) & (T["j"] == fi["S"]))
            if len(r) != 1:
                continue
            r = int(r[0])
            sa, sb = pool[a].s, pool[b].s
            U, se, g, _ = bs.point(sa, sb, n_tasks, design=D)
            se_g = 3 * T["lemma_gain_se"][r]
            sp = bhattacharyya(isotropic("a", sa, D.d), isotropic("b", sb, D.d))
            chk.append(
                {
                    "id": "B0-4e",
                    "a": a,
                    "b": b,
                    "side": "inside" if T["box"][r] else "outside",
                    "spread_table": float(T["spread_S_bh"][r]),
                    "spread_script": float(sp),
                    "U_j_table": float(T["U_j"][r]),
                    "U_j_script": U,
                    "U_j_script_se": se,
                    "U_j_diff_in_se": (T["U_j"][r] - U) / (se * math.sqrt(2)),
                    "gain_k1_table": float(T["gain_k1"][r]),
                    "gain_k1_script": g,
                    "gain_k1_table_se": float(se_g),
                    "gain_diff_in_se": (T["gain_k1"][r] - g) / (se_g * math.sqrt(2)),
                }
            )
    _write(
        ctx,
        "b0_p23_isotropic",
        rows,
        "B0-4e: P23 on isotropic-only pairs (2,142 at K >= 2; 9 j clusters, wide), pooled and "
        "per K; j-cluster bootstrap.",
    )
    _write(ctx, "b0_check_bspread_k2", chk,
           "B0-4e: stage b's K = 2 rows {a, b} with j = S against analysis/explore/b_spread_k2.point at the "
           f"bank's exact scales ({n_tasks} tasks, its own draws); differences in SE units.",
           notes=[("The SE of the difference is taken as sqrt(2) x one side's SE (the script's for "
                  "U_j, the table's lemma_gain_se x 3 for gain_k1): the two use different task "
                  "draws of equal size.")])  # fmt: skip


def run_nested(T, ctx):
    """B0-5: adding one family; does j's share-normalized gain fall when j's nearest family is
    unchanged?"""
    ok = T["ok"]
    child, parent, added = nested_steps(T["mask"], T["j"].astype(np.int64), T["K"], len(BANK))
    keep = ok[child] & ok[parent]
    child, parent, added = child[keep], parent[keep], added[keep]
    dy1 = T["y1"][child] - T["y1"][parent]
    dlg = np.log(T["lemma_gain"][child]) - np.log(T["lemma_gain"][parent])
    dU = T["y2"][child] - T["y2"][parent]
    drho = T["log_rho"][child] - T["log_rho"][parent]
    dd = T["d_rel"][child] - T["d_rel"][parent]
    unch = T["novelty_bh"][child] == T["novelty_bh"][parent]
    Kc = T["K"][child]
    g = T["j"][child].astype(int)
    W = cm.cluster_weight_matrix(list(range(len(BANK))), ctx.n_boot, ctx.seed)
    rows = []
    for lab, s in (("novelty unchanged", unch), ("novelty lowered", ~unch)):
        if not s.any():
            rows.append({"id": "B0-5", "steps": lab, "n": 0, "note": "no such step"})
            continue
        v = dy1[s]
        wk = k_balanced(Kc[s])
        pt = float(np.median(v))
        dr = cluster_quantile(v, g[s], W)
        ptk = weighted_median(v, wk)
        drk = cluster_quantile(v, g[s], W, w=wk)
        am = T["allmask"][child][s]
        jk = [float(np.median(v[((am >> f) & 1) == 0])) for f in range(len(BANK))]
        main, chk = _summ(pt, dr), _summ(ptk, drk)
        main["jackknife"] = _jack(pt, jk)
        rows.append({"id": "B0-5", "steps": lab, "variant": "main (unweighted)", "n": int(s.sum()),
                     **_flat(main), "jk_se": main["jackknife"]["se"],
                     "jk_min": main["jackknife"]["min"], "jk_max": main["jackknife"]["max"],
                     "jk_sign_flips": main["jackknife"]["sign_flips"],
                     "share_decreasing": float((v < 0).mean())})  # fmt: skip
        rows.append(
            {
                "id": "B0-5",
                "steps": lab,
                "variant": "K-balanced",
                "n": int(s.sum()),
                **_flat(chk),
                "share_decreasing": float(np.average(v < 0, weights=wk)),
            }
        )
        if lab == "novelty unchanged":
            ctx.tested.append(tested("B0-5", "y1", "median change of y1 when a family is added "
                                     "and j's nearest family is unchanged", main, None, chk,
                                     effect=pt, effect_rule="median Δy1 (|.| >= 0.05, nested "
                                     "median)"))  # fmt: skip
    tab = []
    for k in _ks(T, 2):
        for lab, s0 in (("novelty unchanged", unch), ("novelty lowered", ~unch)):
            for kd in [None, *range(len(KINDS))]:
                s = s0 & (Kc == k)
                if kd is not None:
                    s &= T["kind"][child] == kd
                if not s.any():
                    continue
                tab.append({"id": "B0-5", "K_child": k, "steps": lab,
                            "kind_j": "all" if kd is None else KINDS[kd], "n": int(s.sum()),
                            "share_decreasing_y1": float((dy1[s] < 0).mean()),
                            "median_d_y1": float(np.median(dy1[s])),
                            "median_d_log_dB": float(np.median(dlg[s])),
                            "median_d_log_U": float(np.median(dU[s])),
                            "median_d_log_rho": float(np.median(drho[s])),
                            "median_d_d_rel": float(np.median(dd[s])),
                            "share_decreasing_log_dB": float((dlg[s] < 0).mean())})  # fmt: skip
    bk = []
    for k in _ks(T, 2):
        for lab, s0 in (("novelty unchanged", unch), ("novelty lowered", ~unch)):
            s = s0 & (Kc == k)
            if not s.any():
                continue
            bk.append(
                {
                    "K": k,
                    "steps": lab,
                    **_flat(_summ(float(np.median(dy1[s])), cluster_quantile(dy1[s], g[s], W))),
                }
            )
    _write(
        ctx,
        "b0_nested_steps",
        rows + tab,
        "B0-5: adding one family f to S (rows (S + f, j) against (S, j)); change of y1 = "
        "log((K + 1) lemma_gain), log lemma_gain, log U_j, log rho and d_rel; by whether j's "
        "nearest family (novelty) is unchanged; j-cluster bootstrap of the median (histogram "
        "interpolation, 5,000 quantile bins) and family jackknife.",
        notes=["y1 includes the share factor K + 1, so Δy1 = 0 is pure dilution of j's share."],
    )
    series = {}
    for lab in ("novelty unchanged", "novelty lowered"):
        rr = [r for r in bk if r["steps"] == lab]
        series[lab] = (
            [r["K"] for r in rr],
            [r["estimate"] for r in rr],
            [r["ci_lo"] for r in rr],
            [r["ci_hi"] for r in rr],
        )
    dot_by_K(
        ctx,
        "b0_nested_steps",
        series,
        "median Δy1 (child K)",
        "[descriptive, exploratory] B0-5: median change of y1 when one family is added",
    )


def run_oaxaca(T, ctx):
    """B0-6: how much of the fall of mean y1 from K = 1 to K passes through novelty and d_rel."""
    sel = np.flatnonzero(T["ok"])
    reg = list(REG_TERMS)
    X, names = columns(T, sel, reg)
    y = T["y1"][sel]
    K = T["K"][sel]
    g = T["j"][sel].astype(int)
    G = len(BANK)
    W = cm.cluster_weight_matrix(list(range(G)), ctx.n_boot, ctx.seed)
    groups = {"novelty": [1], "d_rel": [2], "K": [3], "spread_in_block": [4, 5, 6]}
    SX = np.zeros((G, 7, X.shape[1]))
    SY = np.zeros((G, 7))
    N = np.zeros((G, 7))
    for gg in range(G):
        for k in _ks(T):
            s = (g == gg) & (K == k)
            SX[gg, k], SY[gg, k], N[gg, k] = X[s].sum(0), y[s].sum(), s.sum()
    rows = []
    for var, w in (("main (unweighted)", None), ("K-balanced", k_balanced(K))):
        f = cluster_fit(X, y, g, names=names, w=w, n_boot=ctx.n_boot, seed=ctx.seed)
        for k1 in _ks(T, 2):
            pt = oaxaca(X, y, K, f["point"], groups, 1, k1)
            # draws
            nb = W.T @ N  # (B, 7)
            mX = np.einsum("gb,gkp->bkp", W, SX) / nb[..., None]
            mY = (W.T @ SY) / nb
            dX = mX[:, k1] - mX[:, 1]
            tot = mY[:, k1] - mY[:, 1]
            for nm, cols in [*groups.items(), ("residual", None), ("total", None)]:
                if nm == "total":
                    dr = tot
                elif nm == "residual":
                    dr = tot - np.einsum("bp,bp->b", f["draws"], dX)
                else:
                    dr = np.einsum("bp,bp->b", f["draws"][:, cols], dX[:, cols])
                share_dr = dr / tot
                rows.append(
                    {
                        "id": "B0-6",
                        "variant": var,
                        "K_from": 1,
                        "K_to": k1,
                        "component": nm,
                        "value": pt[nm],
                        **{
                            f"value_{a}": v
                            for a, v in zip(("ci_lo", "ci_hi"), cm.percentile_ci(dr))
                        },
                        "share": pt[nm] / pt["total"],
                        **{
                            f"share_{a}": v
                            for a, v in zip(("ci_lo", "ci_hi"), cm.percentile_ci(share_dr))
                        },
                    }
                )
    med = {k: float(np.median(T["gain_k1"][sel][K == k])) for k in _ks(T)}
    ctx.notes["B0-6_median_gain_k1_by_K"] = med
    km = max(med)
    ctx.notes[f"B0-6_log_median_ratio_{km}_vs_1"] = math.log(med[km] / med[1])
    _write(ctx, "b0_K_total_vs_direct", rows,
           "B0-6: Oaxaca split of mean y1 at K against K = 1 into the parts carried by the "
           "registered fit's novelty, d_rel, K and spread/in_range terms, and the residual; "
           "j-cluster bootstrap (the means and the fit resampled together).",
           notes=[(f"Median gain_k1 by K: {med}; log ratio K = {km} vs 1: "
                  f"{math.log(med[km] / med[1]):.4f} (the plan's '10x fall' is in medians; this "
                  "split is of means of log gain_k1).")])  # fmt: skip


def run_measures(T, ctx):
    """B0-7: the Bayes reference for the S-measure cost and the Q_j gain."""
    sel = np.flatnonzero(T["ok"])
    terms = list(REG_TERMS) + ["K_x_nov", "K_x_drel", "nov_x_drel"]
    outs = {}
    sS = sel[T["lemma_S"][sel] < 0]
    yS = np.full(len(T["K"]), np.nan)
    yS[sS] = np.log(-T["lemma_S"][sS] / unit_S(T)[sS])
    sQ = sel[T["dB_Qj"][sel] > 0]
    yQ = np.full(len(T["K"]), np.nan)
    yQ[sQ] = np.log(T["dB_Qj"][sQ] / T["R_Qj_fj"][sQ])
    sQl = sel[T["lemma_Qj"][sel] > 0]
    yQl = np.full(len(T["K"]), np.nan)
    yQl[sQl] = np.log(T["lemma_Qj"][sQl] / T["R_Qj_fj"][sQl])
    outs = {"S": (sS, yS, "log(-lemma_S / unit_S)"), "Qj": (sQ, yQ, "log(dB_Qj / R_Qj(f_j))"),
            "Qj_lemma": (sQl, yQl, "log(lemma_Qj / R_Qj(f_j))")}  # fmt: skip
    rows, perK = [], []
    for key, (s, y, lab) in outs.items():
        jack = key != "Qj_lemma"
        m = fit_T(T, s, terms, y, ctx, jack=jack)
        c = fit_T(T, s, terms, y, ctx, w=k_balanced(T["K"][s]), jack=False)
        for var, f in (("main (unweighted)", m), ("K-balanced", c)):
            for t in (
                "K",
                "log_novelty",
                "d_rel",
                "K_x_nov",
                "K_x_drel",
                "nov_x_drel",
                "spread",
                "in_range",
                "spread_x_in",
            ):
                rows.append(coef_row("B0-7", lab, "registered + three interactions", var, t, f,
                                     extra={"n_dropped": int(len(sel) - len(s))}))  # fmt: skip
        if key in ("S", "Qj"):
            ctx.tested.append(tested("B0-7", key, f"b_K on {lab}", m, "K", c,
                                     effect=5 * m["est"]["K"]["estimate"],
                                     effect_rule="5 b_K (|.| >= 0.1)",
                                     n_extra={"n_dropped": int(len(sel) - len(s))}))  # fmt: skip
        for k in _ks(T):
            sk = s[T["K"][s] == k]
            f = fit_T(T, sk, reg_terms([k]), y, ctx, jack=False)
            perK.append({"id": "B0-7", "outcome": lab, "K": k, "n": len(sk),
                         "n_dropped": int((T["K"][sel] == k).sum() - len(sk)),
                         "median_ratio": float(np.median(np.exp(y[sk]))),
                         "mean_log": float(y[sk].mean()),
                         **{f"b_N_{a}": v for a, v in zip(("est", "lo", "hi"),
                            [f["est"]["log_novelty"]["estimate"], *f["est"]["log_novelty"]["ci"]])},
                         **{f"b_D_{a}": v for a, v in zip(("est", "lo", "hi"),
                            [f["est"]["d_rel"]["estimate"], *f["est"]["d_rel"]["ci"]])}})  # fmt: skip
    _write(
        ctx,
        "b0_measures_S_Qj",
        rows + perK,
        "B0-7: the S-measure cost log(-lemma_S / unit_S) (rows with lemma_S < 0; unit_S = "
        "sum over k in S of R_k(f_k) / (K + 1), pairs.csv's unit on S) and the Q_j "
        "gain log(dB_Qj / R_Qj(f_j)) (rows with dB_Qj > 0; lemma_Qj as a sensitivity) on the "
        "registered covariates plus the three interactions, and per K; j-cluster bootstrap.",
    )
    rr = [r for r in perK if r["outcome"] == outs["S"][2]]
    dot_by_K(ctx, "b0_S_harm_by_K", {"median -lemma_S / unit_S": (
        [r["K"] for r in rr], [r["median_ratio"] for r in rr], None, None)},
        "median S-measure cost / unit",
        "[descriptive, exploratory] B0-7: the Bayes S-measure cost by K (median over pairs)",
        log=True)  # fmt: skip


B1_TERMS = ("K", "log_novelty", "d_rel", "spread_k2", "in_range_k2", "spread_x_in_k2")
B1G07_MODELS = {
    "registered": (),
    "registered + K_x_nov": ("K_x_nov",),
    "registered + K_x_drel": ("K_x_drel",),
    "registered + nov_x_drel": ("nov_x_drel",),
    "registered + K_x_nov + K_x_drel (B1G-07)": ("K_x_nov", "K_x_drel"),
}


B1G07_POP_MODEL = "registered + K_x_nov + K_x_drel (B1G-07)"
B1_NAME = {
    "K_x_nov": "K_x_log_novelty",
    "K_x_drel": "K_x_d_rel",
    "nov_x_drel": "log_novelty_x_d_rel",
}


def _b1_X(cov, model, centre):
    """X for B1's registered covariates (prior_exp.REGISTERED_COVARIATES) plus the model's
    interactions, the products centred at `centre` (the design pairs' means)."""
    cols = [np.ones(len(cov["K"]))] + [np.asarray(cov[t], float) for t in B1_TERMS]
    c = {t: np.asarray(cov[t], float) - centre[t] for t in ("K", "log_novelty", "d_rel")}
    prod = {"K_x_nov": c["K"] * c["log_novelty"], "K_x_drel": c["K"] * c["d_rel"],
            "nov_x_drel": c["log_novelty"] * c["d_rel"]}  # fmt: skip
    cols += [prod[t] for t in B1G07_MODELS[model]]
    return np.column_stack(cols), ["const", *B1_TERMS, *B1G07_MODELS[model]]


def run_design(T, ctx):
    """B0-8: the Bayes side of the interaction comparison on the 45 design pairs and on the bank;
    writes interactions_for_b1g07.json for B1G-07. T None (the reduced scope): the design pairs
    only, the bank-wide fits deferred."""
    D = design_frame()
    centre = {t: float(np.mean(D[t])) for t in ("K", "log_novelty", "d_rel")}
    pop = ypop = None
    if T is not None:
        sel = np.flatnonzero(T["ok"])
        big = T["big"][sel].astype(float)
        pop = {"K": T["K"][sel].astype(float), "log_novelty": T["log_novelty"][sel],
               "d_rel": T["d_rel"][sel], "spread_k2": T["spread_S_bh"][sel] * big,
               "in_range_k2": T["box"][sel].astype(float),
               "spread_x_in_k2": T["spread_S_bh"][sel] * T["box"][sel]}  # fmt: skip
        Kp = T["K"][sel].astype(float)
        ypop = {"y1": T["y1"][sel],
                "yB_Pp": (Kp + 1) * T["dB_Pp"][sel] / T["R_Pp_fPp"][sel],
                "yB_Qj": T["dB_Qj"][sel] / T["R_Qj_fj"][sel],
                "yB_S": T["dB_S"][sel] / unit_S(T)[sel]}  # fmt: skip
    if ypop is not None:
        pos = ypop["yB_Pp"] > 0
        ypop["log_yB_Pp"] = np.where(pos, np.log(np.where(pos, ypop["yB_Pp"], 1)), np.nan)
    D["log_yB_Pp"] = np.where(D["yB_Pp"] > 0, np.log(np.abs(D["yB_Pp"])), np.nan)
    rows, pop_fits = [], {}
    js = {"models": {}, "design": {}, "design_coefficients": {},
          "population": {} if T is not None else None,
          "population_status": "computed" if T is not None else
          "not run (deferred: population table)"}  # fmt: skip
    labels = {"y1": "log((K+1) lemma_gain)", "yB_Pp": "(K+1) Delta_B / R(f_P') on P'",
              "yB_Qj": "Delta_B / R(f_j) on Q_j", "yB_S": "Delta_B / unit_S on S",
              "log_yB_Pp": "log((K+1) Delta_B / R(f_P')) on P', Delta_B > 0"}  # fmt: skip
    for model, inter in B1G07_MODELS.items():
        for yn, ylab in labels.items():
            okd = np.isfinite(D[yn])
            Xd, names = _b1_X({k: D[k][okd] for k in ("K", *B1_TERMS)}, model, centre)
            fd = cluster_fit(Xd, D[yn][okd], D["jidx"][okd], names=names, allmask=D["allmask"][okd],
                             n_fam=len(BANK), n_boot=ctx.n_boot, seed=ctx.seed)  # fmt: skip
            fp = None
            if T is not None:
                okp = np.isfinite(ypop[yn])
                Xp, _ = _b1_X({k: pop[k][okp] for k in pop}, model, centre)
                fp = cluster_fit(Xp, ypop[yn][okp], T["j"][sel][okp], names=names,
                                 n_boot=ctx.n_boot, seed=ctx.seed)  # fmt: skip
                pop_fits[(model, yn)] = fp
            none = {"estimate": None, "ci": [None, None]}
            for t in names[1:]:
                ed = fd["est"][t]
                ep = fp["est"][t] if fp is not None else none
                rows.append({"id": "B0-8", "outcome": ylab, "model": model, "term": t,
                             "design_estimate": ed["estimate"], "design_ci_lo": ed["ci"][0],
                             "design_ci_hi": ed["ci"][1], "design_p": ed["p"],
                             "design_jk_sign_flips": ed.get("jackknife", {}).get("sign_flips"),
                             "bank_estimate": ep["estimate"], "bank_ci_lo": ep["ci"][0],
                             "bank_ci_hi": ep["ci"][1],
                             "same_sign": None if fp is None else bool(
                                 np.sign(ed["estimate"]) == np.sign(ep["estimate"])),
                             "design_inside_bank_ci": None if fp is None else bool(
                                 ep["ci"][0] <= ed["estimate"] <= ep["ci"][1]),
                             "n_design": fd["n"], "clusters_design": fd["n_clusters"],
                             "rank_deficient_design_draws": fd["rank_deficient_draws"],
                             "n_bank": None if fp is None else fp["n"]})  # fmt: skip
            js["design"].setdefault(model, {})[yn] = {
                "names": names, "point": fd["point"].tolist(),
                "ci": {t: fd["est"][t]["ci"] for t in names}, "p": {t: fd["est"][t]["p"] for t in names},
                "n": fd["n"], "n_clusters": fd["n_clusters"],
                "rank_deficient_draws": fd["rank_deficient_draws"]}  # fmt: skip
            js["design_coefficients"].setdefault(model, {})[yn] = {
                t: {"estimate": fd["est"][t]["estimate"], "ci": fd["est"][t]["ci"],
                    "p": fd["est"][t]["p"],
                    "jk_sign_flips": fd["est"][t].get("jackknife", {}).get("sign_flips")}
                for t in names[1:]}  # fmt: skip
            if fp is not None:
                js["population"].setdefault(model, {})[yn] = {
                    "names": names, "point": fp["point"].tolist(),
                    "ci": {t: fp["est"][t]["ci"] for t in names},
                    "p": {t: fp["est"][t]["p"] for t in names}, "n": fp["n"],
                    "n_clusters": fp["n_clusters"]}  # fmt: skip
        js["models"][model] = list(inter)
    if T is not None:
        # the lookup B1G-07 reads (b1_gains._pop_lookup): {measure: {B1 coefficient name:
        # {estimate, ci, p}}} from the B1G-07 model on the linear scale of each measure
        js["b1g07_lookup_model"] = B1G07_POP_MODEL
        for m in ("Pp", "Qj", "S"):
            pf = pop_fits[(B1G07_POP_MODEL, f"yB_{m}")]
            js[m] = {B1_NAME.get(t, t): {"estimate": pf["est"][t]["estimate"],
                                         "ci": pf["est"][t]["ci"], "p": pf["est"][t]["p"]}
                     for t in pf["names"][1:]}  # fmt: skip
    js.update({
        "caption": "[descriptive, exploratory] B0-8: Bayes coefficients for B1G-07 on the 45 "
                   "design pairs (j-cluster bootstrap, 19 clusters; jackknife sign flips in the "
                   "CSV)" + (" and on the bank's 875,900 pairs (j-cluster, 20)" if T is not None
                             else "; the bank-wide fits not run (deferred: population table)"),
        "covariates": list(B1_TERMS) + [("interactions: products of K, log_novelty, d_rel "
                                         "centred at the design pairs' means")],
        "centre": centre, "outcomes": labels,
        "scales": "linear: (K+1) Delta_B / unit on P', Delta_B / unit on Q_j and S (unit = "
                  "R(f_Q)); log: y1 = log((K+1) lemma_gain) and log((K+1) Delta_B / R(f_P')).",
        "design_values_source": "pairs.csv delta_B and unit (Delta_B = R(f_P) - R(f_P') on each "
                                "measure); covariates from pairs.csv (prior_exp.pair_features)",
        "population_values_source": "stage b dB_Pp, dB_Qj, dB_S with units R_Pp_fPp, R_Qj_fj and "
                                    "unit_S (sum over k in S of R_k(f_k) / (K + 1), as "
                                    "prior_exp); covariates as "
                                    "prior_exp.pair_features from the table's columns",
        "pairs": [{"S": D["S"][i], "j": D["j"][i], "K": int(D["K"][i]),
                   **{t: float(D[t][i]) for t in B1_TERMS if t != "K"},
                   **{yn: (float(D[yn][i]) if np.isfinite(D[yn][i]) else None) for yn in labels}}
                  for i in range(len(D["j"]))],
        "n_boot": ctx.n_boot, "seed": ctx.seed, "stream": "ANALYSIS_TAG",
    })  # fmt: skip
    p = cm.write_json(ctx.out, "interactions_for_b1g07", js)
    ctx.notes["interactions_for_b1g07"] = str(p)
    _write(
        ctx,
        "b0_design_vs_bank",
        rows,
        "B0-8: Bayes coefficients on the 45 design pairs (j-cluster bootstrap, 19 clusters) "
        + (
            "beside the same model on the bank (875,900 pairs, 20 clusters)"
            if T is not None
            else "(the bank columns empty: the population fits are deferred)"
        )
        + ", on the linear and log scales B1G-07 uses; descriptive (the test is B1G-07's).",
    )


def run_loewner(T, ctx):
    """B0-9: is b_D > 0 stronger when j is Loewner-ordered against all of S? (K >= 2)"""
    sel = np.flatnonzero(T["ok"] & T["big"])
    o = T["ordered"][sel].astype(float)
    ex = {"ordered": o, "d_rel_x_ordered": T["d_rel"][sel] * o}
    reg = list(REG_TERMS)
    rows = []
    cnt = [{"K": k, "n": int((T["K"] == k).sum()), "ordered": int((T["ordered"] & (T["K"] == k)).sum())}
           for k in _ks(T)]  # fmt: skip
    for yn in ("y1", "y2"):
        m = fit_T(T, sel, reg, T[yn], ctx, extra=ex,
                  derived={"b_D_ordered": ("d_rel", "d_rel_x_ordered")})  # fmt: skip
        c = fit_T(T, sel, reg, T[yn], ctx, w=k_balanced(T["K"][sel]), jack=False, extra=ex,
                  derived={"b_D_ordered": ("d_rel", "d_rel_x_ordered")})  # fmt: skip
        for var, f in (("main (unweighted)", m), ("K-balanced", c)):
            for t in ("d_rel_x_ordered", "d_rel", "b_D_ordered", "ordered"):
                rows.append(coef_row("B0-9", yn, "registered + ordered + d_rel x ordered", var,
                                     t, f))  # fmt: skip
        if yn == "y1":
            iq = _iqr(T["d_rel"][sel])
            ctx.tested.append(
                tested(
                    "B0-9",
                    yn,
                    "b_D(ordered) - b_D(unordered)",
                    m,
                    "d_rel_x_ordered",
                    c,
                    effect=m["est"]["d_rel_x_ordered"]["estimate"] * iq,
                    effect_rule="interaction x IQR(d_rel) (|.| >= 0.1)",
                )
            )
        for kd, kname in enumerate(KINDS):
            sk = sel[T["kind"][sel] == kd]
            ok_ = T["ordered"][sk].astype(float)
            if len(np.unique(T["j"][sk])) < 2 or ok_.min() == ok_.max():
                continue
            f = fit_T(T, sk, reg, T[yn], ctx, jack=False,
                      extra={"ordered": ok_, "d_rel_x_ordered": T["d_rel"][sk] * ok_})  # fmt: skip
            rows.append(coef_row("B0-9", yn, "registered + ordered + d_rel x ordered",
                                 f"kind_j = {kname}", "d_rel_x_ordered", f))  # fmt: skip
    _write(
        ctx,
        "b0_p25_loewner",
        rows + cnt,
        "B0-9: P25's d_rel slope when j is Loewner-ordered against every family of S, against "
        "the rest (K >= 2); j-cluster bootstrap and jackknife; counts by K.",
    )


def run_per_j(T, ctx):
    """B0-10: per-j fits; the spread of the slopes across j; R^2 with j effects."""
    sel = np.flatnonzero(T["ok"])
    reg = list(REG_TERMS)
    rows, summ = [], []
    for yn in ("y1", "y2"):
        X, names = columns(T, sel, reg)
        y = T[yn][sel]
        g = T["j"][sel].astype(int)
        pooled = np.linalg.lstsq(X, y, rcond=None)[0]
        sst = float(((y - y.mean()) ** 2).sum())
        r2_pooled = 1 - float(((y - X @ pooled) ** 2).sum()) / sst
        Xfe = np.column_stack([X] + [(g == k).astype(float) for k in range(1, len(BANK))])
        bfe = np.linalg.lstsq(Xfe, y, rcond=None)[0]
        r2_fe = 1 - float(((y - Xfe @ bfe) ** 2).sum()) / sst
        ssr_full = 0.0
        coefs = []
        for k in range(len(BANK)):
            s = g == k
            b = np.linalg.lstsq(X[s], y[s], rcond=None)[0]
            ssr_full += float(((y[s] - X[s] @ b) ** 2).sum())
            coefs.append(b)
            rows.append({"id": "B0-10", "outcome": yn, "j": BANK[k], "kind_j": KINDS[T["kind"][sel][s][0]],
                         "n": int(s.sum()), **dict(zip(names, map(float, b)))})  # fmt: skip
        C = np.array(coefs)
        for i, t in enumerate(names[1:], 1):
            summ.append(
                {
                    "id": "B0-10",
                    "outcome": yn,
                    "term": t,
                    "pooled": float(pooled[i]),
                    "mean_over_j": float(C[:, i].mean()),
                    "sd_over_j": float(C[:, i].std(ddof=1)),
                    "min_over_j": float(C[:, i].min()),
                    "max_over_j": float(C[:, i].max()),
                    "n_j_opposite_sign": int(np.sum(np.sign(C[:, i]) != np.sign(pooled[i]))),
                }
            )
        summ.append({"id": "B0-10", "outcome": yn, "term": "R2", "pooled": r2_pooled,
                     "r2_with_j_intercepts": r2_fe, "r2_per_j_fits": 1 - ssr_full / sst,
                     "delta_r2_j_intercepts": r2_fe - r2_pooled,
                     "delta_r2_per_j_slopes": 1 - ssr_full / sst - r2_fe})  # fmt: skip
    _write(
        ctx,
        "b0_per_j_slopes",
        rows + summ,
        "B0-10: the registered model fitted for each added family j; SD of the coefficients "
        "over the 20 j; R^2 pooled, with j intercepts, and with per-j coefficients (no "
        "interval).",
    )
    fig_per_j(ctx, rows)


def run_rho_kappa(T, ctx):
    """B0-11: cap realization rho, the kappa bound's tightness, and |lemma_gain_z| > 3, by K x
    novelty decile."""
    rows = []
    for k in _ks(T):
        s = np.flatnonzero(T["ok"] & (T["K"] == k))
        dec = np.quantile(T["novelty_bh"][s], np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(dec, T["novelty_bh"][s], side="right") - 1, 0, 9)
        for d in [None, *range(10)]:
            r = s if d is None else s[idx == d]
            if not len(r):  # tied novelty values can leave a decile empty
                continue
            rho = T["rho"][r]
            tight = T["lemma_lb_kappa"][r] / T["lemma_gain"][r]
            rows.append({"id": "B0-11", "K": k, "novelty_decile": "all" if d is None else d + 1,
                         "n": len(r), "novelty_lo": float(T["novelty_bh"][r].min()),
                         "novelty_hi": float(T["novelty_bh"][r].max()),
                         "rho_q10": float(np.quantile(rho, 0.1)), "rho_median": float(np.median(rho)),
                         "rho_q90": float(np.quantile(rho, 0.9)),
                         "kappa_lb_over_gain_median": float(np.median(tight)),
                         "share_kappa_lb_negative": float((T["lemma_lb_kappa"][r] < 0).mean()),
                         "share_abs_z_gt3": float((np.abs(T["lemma_gain_z"][r]) > 3).mean()),
                         "median_se_over_gain": float(np.median(T["lemma_gain_se"][r]
                                                                / T["lemma_gain"][r]))})  # fmt: skip
    _write(
        ctx,
        "b0_rho_kappa_by_K",
        rows,
        "B0-11: the cap realization rho = lemma_gain / lemma_ub, the kappa lower bound over the "
        "gain, the share with |lemma_gain_z| > 3, and the task Monte Carlo SE over the gain, by K "
        "and novelty decile (within K); no interval.",
    )


def run_measurable(T, ctx):
    """B0-12: share point-measurable by K x novelty decile x d_rel tercile."""
    rows = []
    for k in _ks(T):
        s = np.flatnonzero(T["ok"] & (T["K"] == k))
        rows.append({"id": "B0-12", "K": k, "novelty_decile": "all", "d_rel_tercile": "all",
                     "n": len(s), "measurable": int(T["point_measurable"][s].sum()),
                     "share": float(T["point_measurable"][s].mean())})  # fmt: skip
        nd = np.quantile(T["novelty_bh"][s], np.linspace(0, 1, 11))
        dt = np.quantile(T["d_rel"][s], [0, 1 / 3, 2 / 3, 1])
        ni = np.clip(np.searchsorted(nd, T["novelty_bh"][s], side="right") - 1, 0, 9)
        di = np.clip(np.searchsorted(dt, T["d_rel"][s], side="right") - 1, 0, 2)
        for a in range(10):
            for b in range(3):
                r = s[(ni == a) & (di == b)]
                rows.append(
                    {
                        "id": "B0-12",
                        "K": k,
                        "novelty_decile": a + 1,
                        "d_rel_tercile": b + 1,
                        "n": len(r),
                        "measurable": int(T["point_measurable"][r].sum()),
                        "share": float(T["point_measurable"][r].mean()) if len(r) else None,
                    }
                )
    _write(
        ctx,
        "b0_measurable_map",
        rows,
        "B0-12: the share of point-measurable pairs (Delta_B >= 0.1 R) by K, novelty decile and "
        "d_rel tercile (both within K); counts, no interval.",
    )
    fig_measurable(ctx, rows)


def run_stage_a(ctx):
    """B0-13: K = 1 novelty x d_rel on stage a's pool (54 families) and the bank (380 pairs)."""
    A = stage_a_frame()
    rows = []
    fits = {}
    for lab, s in (
        ("pool (54 families)", np.ones(len(A["y1"]), bool)),
        ("bank (20)", A["in_bank"]),
    ):
        for yn in ("y1", "y2"):
            ln = A["log_novelty"][s]
            dr = A["d_rel"][s]
            iq_ln = _iqr(ln)
            X = np.column_stack([np.ones(s.sum()), ln, dr, (ln - ln.mean()) * (dr - dr.mean())])
            am = np.array([int(v) for v in A["allmask"][s]], dtype=object)
            names_fam = A["names"] if lab.startswith("pool") else BANK
            fams = [A["names"].index(f) for f in names_fam]
            # jackknife over the families of this set (bits on the pool index)
            f = cluster_fit(
                X,
                A[yn][s],
                A["j"][s],
                names=["const", "log_novelty", "d_rel", "nov_x_drel"],
                n_boot=ctx.n_boot,
                seed=ctx.seed,
                derived={"rel_effect": lambda b, iq=iq_ln: iq * b[..., 3] / b[..., 2]},
            )
            jk = []
            for fam in fams:
                keep = np.array([not ((m >> fam) & 1) for m in am])
                jk.append(np.linalg.lstsq(X[keep], A[yn][s][keep], rcond=None)[0])
            jk = np.array(jk)
            f["est"]["nov_x_drel"]["jackknife"] = _jack(f["point"][3], jk[:, 3])
            fits[(lab, yn)] = f
            for t in ("nov_x_drel", "rel_effect", "log_novelty", "d_rel"):
                rows.append(
                    coef_row("B0-13", yn, "K = 1: log nov + d_rel + nov x d_rel", lab, t, f)
                )
        for kd in sorted(set(A["kind"])):
            sk = s & (np.array(A["kind"]) == kd)
            if len(np.unique(A["j"][sk])) < 2:
                continue
            ln, dr = A["log_novelty"][sk], A["d_rel"][sk]
            X = np.column_stack([np.ones(sk.sum()), ln, dr, (ln - ln.mean()) * (dr - dr.mean())])
            f = cluster_fit(X, A["y1"][sk], A["j"][sk], names=["const", "log_novelty", "d_rel",
                                                               "nov_x_drel"],
                            n_boot=ctx.n_boot, seed=ctx.seed)  # fmt: skip
            rows.append(coef_row("B0-13", "y1", "K = 1: log nov + d_rel + nov x d_rel",
                                 f"{lab}, kind_j = {kd}", "nov_x_drel", f))  # fmt: skip
    m = fits[("pool (54 families)", "y1")]
    c = fits[("bank (20)", "y1")]
    ctx.tested.append(tested("B0-13", "y1", "b_ND at K = 1 (pool)", m, "nov_x_drel", None,
                             effect=m["est"]["rel_effect"]["estimate"],
                             effect_rule="IQR(log nov) b_ND / b_D (|.| >= 0.1)"))  # fmt: skip
    ce = c["est"]["nov_x_drel"]
    ctx.tested[-1]["check"] = {"estimate": ce["estimate"], "ci": ce["ci"], "p": ce["p"],
                               "kind": "the bank's 380 K = 1 pairs (20 clusters)"}  # fmt: skip
    ctx.notes["B0-13_rows"] = {"pool": len(A["y1"]), "bank": int(A["in_bank"].sum()),
                               "table": A["n_table"]}  # fmt: skip
    _write(
        ctx,
        "b0_stage_a_interaction",
        rows,
        "B0-13: the K = 1 reference for B0-3: log novelty x d_rel on stage a's 54-family pool "
        "(2,862 pairs, j-cluster 54, jackknife over 54 families) and the bank's 380 pairs "
        "(20 clusters), by kind of j.",
    )


def run_label(T, ctx):
    """B0-14: label error residualized on log novelty within K, added to the registered model."""
    sel = np.flatnonzero(T["ok"])
    res = np.zeros(len(sel))
    K = T["K"][sel]
    for k in _ks(T):
        s = K == k
        Xk = np.column_stack([np.ones(s.sum()), T["log_novelty"][sel][s]])
        le = T["label_err"][sel][s]
        res[s] = le - Xk @ np.linalg.lstsq(Xk, le, rcond=None)[0]
    rows = []
    for yn in ("y1", "y2"):
        b = fit_T(T, sel, list(REG_TERMS), T[yn], ctx, jack=False)
        f = fit_T(T, sel, list(REG_TERMS), T[yn], ctx, extra={"label_resid": res})
        rows.append(coef_row("B0-14", yn, "registered + label_err residual", "main", "label_resid",
                             f, extra={"delta_r2": f["r2"] - b["r2"],
                                       "label_resid_sd": float(res.std()),
                                       "effect_per_sd": f["est"]["label_resid"]["estimate"]
                                       * float(res.std())}))  # fmt: skip
    _write(
        ctx,
        "b0_label_resid",
        rows,
        "B0-14: label error residualized on log novelty within K, added to the registered model; "
        "j-cluster bootstrap and jackknife; descriptive.",
    )


# ---------------------------------------------------------------------------------------------
# Writing and figures


def _write(ctx, name, rows, caption, notes=()):
    cm.write_table(ctx.out, name, rows, caption=caption, notes=notes)


def _fig():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # fig_b0's validated categorical slots 1 to 3


def dot_by_K(ctx, name, series, ylabel, title, log=False):
    plt = _fig()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    fig.patch.set_facecolor(fig_b0.SURFACE)
    n = len(series)
    for i, (lab, (Ks, est, lo, hi)) in enumerate(series.items()):
        x = np.asarray(Ks, float) + (i - (n - 1) / 2) * 0.12
        col = SERIES[i % 3]
        if lo is not None:
            ax.vlines(x, lo, hi, color=col, lw=1.2)
        ax.plot(x, est, "o" if i == 0 else ("s" if i == 1 else "^"), color=col, ms=4,
                mfc=col if i == 0 else fig_b0.SURFACE, mew=1.2, label=lab, ls="none")  # fmt: skip
    if not log:
        ax.axhline(0, color=fig_b0.INK2, lw=0.7)
    else:
        ax.set_yscale("log")
    ax.set_xlabel("K", fontsize=7, color=fig_b0.INK)
    ax.set_ylabel(ylabel, fontsize=7, color=fig_b0.INK)
    ax.set_title(title, fontsize=6.5, color=fig_b0.INK, loc="left", wrap=True)
    fig_b0._style(ax)
    if n >= 2:
        ax.legend(fontsize=6, frameon=False, labelcolor=fig_b0.INK2)
    fig.tight_layout()
    p = ctx.out / f"{name}.pdf"
    fig.savefig(p)
    plt.close(fig)
    ctx.figures.append(p.name)


def fig_bins(ctx, rows):
    plt = _fig()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    fig.patch.set_facecolor(fig_b0.SURFACE)
    for i, side in enumerate(("inside", "outside")):
        rr = [r for r in rows if r["K"] == "2-6" and r["side"] == side and r["populated"]]
        x = np.array([(r["bin_lo"] + min(r["bin_hi"], 8)) / 2 for r in rr]) + (i - 0.5) * 0.08
        ax.vlines(x, [r["ci_lo"] for r in rr], [r["ci_hi"] for r in rr], color=SERIES[i], lw=1.2)
        ax.plot(x, [r["estimate"] for r in rr], "os"[i], color=SERIES[i], ms=4, ls="none",
                mfc=SERIES[i] if i == 0 else fig_b0.SURFACE, label=side)  # fmt: skip
    ax.axhline(0, color=fig_b0.INK2, lw=0.7)
    ax.set_xlabel("spread of S (bin midpoint)", fontsize=7)
    ax.set_ylabel("mean residual of y1", fontsize=7)
    ax.set_title("[descriptive, exploratory] B0-4c: residual y1 by spread bin, K = 2 to 6",
                 fontsize=6.5, loc="left")  # fmt: skip
    fig_b0._style(ax)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(ctx.out / "b0_p23_spread_bins.pdf")
    plt.close(fig)
    ctx.figures.append("b0_p23_spread_bins.pdf")


def fig_per_j(ctx, rows):
    plt = _fig()
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.4), sharey=True)
    fig.patch.set_facecolor(fig_b0.SURFACE)
    rr = [r for r in rows if r["outcome"] == "y1"]
    order = np.argsort([r["log_novelty"] for r in rr])
    for ax, t in zip(axes, ("log_novelty", "d_rel")):
        ax.plot([rr[i][t] for i in order], range(len(rr)), "o", color=SERIES[0], ms=4)
        ax.set_xlabel(f"b ({t}), y1", fontsize=7)
        fig_b0._style(ax)
    axes[0].set_yticks(range(len(rr)))
    axes[0].set_yticklabels([rr[i]["j"] for i in order], fontsize=5.5)
    fig.suptitle("[descriptive, exploratory] B0-10: the registered model fitted for each j",
                 fontsize=6.5, x=0.02, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(ctx.out / "b0_per_j_slopes.pdf")
    plt.close(fig)
    ctx.figures.append("b0_per_j_slopes.pdf")


def fig_measurable(ctx, rows):
    plt = _fig()
    fig, axes = plt.subplots(2, 3, figsize=(6.0, 3.6), sharex=True, sharey=True)
    fig.patch.set_facecolor(fig_b0.SURFACE)
    for ax, k in zip(axes.flat, range(1, 7)):
        M = np.full((3, 10), np.nan)
        for r in rows:
            if r["K"] == k and r["novelty_decile"] != "all" and r["share"] is not None:
                M[r["d_rel_tercile"] - 1, r["novelty_decile"] - 1] = r["share"]
        im = ax.imshow(M, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="Blues")
        ax.set_title(f"K = {k}", fontsize=6.5, loc="left")
        ax.tick_params(labelsize=5.5)
    for ax in axes[-1]:
        ax.set_xlabel("novelty decile (within K)", fontsize=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("d_rel tercile", fontsize=6)
    fig.colorbar(im, ax=axes, shrink=0.8).ax.tick_params(labelsize=5.5)
    fig.suptitle("[descriptive, exploratory] B0-12: share point-measurable", fontsize=6.5,
                 x=0.02, ha="left")  # fmt: skip
    fig.savefig(ctx.out / "b0_measurable_map.pdf")
    plt.close(fig)
    ctx.figures.append("b0_measurable_map.pdf")


# ---------------------------------------------------------------------------------------------
# Main


RUNNERS = {
    "B0-1": run_interactions, "B0-4a": run_p23_by_K, "B0-4b": run_hull, "B0-4c": run_spread_bins,
    "B0-4d": run_mediation, "B0-4e": run_isotropic, "B0-5": run_nested, "B0-6": run_oaxaca,
    "B0-7": run_measures, "B0-8": run_design, "B0-9": run_loewner, "B0-10": run_per_j,
    "B0-11": run_rho_kappa, "B0-12": run_measurable, "B0-14": run_label,
}  # fmt: skip


def summarize(ctx):
    """F-B0's headline rows, BH (and BY) over the family, the confirmed strength labels."""
    lab = cm.label_rows(ctx.tested)
    out = []
    for r in lab:
        jk = r.get("jackknife") or {}
        chk = r.get("check") or {}
        out.append({"id": r["id"], "outcome": r["outcome"], "estimand": r["estimand"],
                    "family": r["family"], "estimate": r["main"]["estimate"],
                    "ci_lo": r["main"]["ci"][0], "ci_hi": r["main"]["ci"][1], "p": r["main"]["p"],
                    "q_bh": r["main"].get("q"), "q_by": r["main"].get("by_q"),
                    "check_kind": chk.get("kind"), "check_estimate": chk.get("estimate"),
                    "check_ci_lo": (chk.get("ci") or [None, None])[0],
                    "check_ci_hi": (chk.get("ci") or [None, None])[1], "check_p": chk.get("p"),
                    "check_q_bh": chk.get("q"), "jk_sign_flips": jk.get("sign_flips"),
                    "jk_min": jk.get("min"), "jk_max": jk.get("max"),
                    "effect_size": r.get("effect_size"), "effect_rule": r.get("effect_rule"),
                    "negligible": r.get("negligible"), "strength": r["strength"],
                    "strength_reason": r["strength_reason"],
                    "sign_unstable": r["sign_unstable"]})  # fmt: skip
        # BH's q of a member is at most m p whatever the other members' p (q_i <= m p_i / rank),
        # so min(1, 13 p) bounds the q this row would have in the full F-B0 family
        bound = min(1.0, len(FAMILY_MEMBERS) * r["main"]["p"])
        sb = cm.strength({**r["main"], "q": bound}, r.get("check"), r_units=False)
        out[-1].update(q_bh_bound_m13=bound, strength_under_m13_bound=sb["label"])
    return out


NOT_RUN = "not run (deferred: population table)"
REDUCED_IDS = ("B0-8", "B0-13")


def _copy_small(out, res):
    import shutil

    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "manifest.json" and p.stat().st_size < 1_000_000:
            shutil.copy2(p, res / p.name)


def main_reduced(args):
    """The reduced scope (chosen for cost): stage b's 875,900-row table is not read
    (no B0-0 gate, no population fits); B0-8 on the 45 design pairs and B0-13 on stage a only."""
    git = cm.git_record(args.allow_dirty)
    ctx = Ctx(args.n_boot, args.seed, args.out)
    ctx.out = cm.check_out_dir(ctx.out)
    ctx.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run_design(None, ctx)
    _log("B0-8 (design pairs only)", f"{time.time() - t0:.0f}s")
    run_stage_a(ctx)
    _log("B0-13", f"{time.time() - t0:.0f}s")
    not_run = [{"id": i, "status": NOT_RUN,
                "reason": "needs stage b's 875,900-row table, which the reduced scope does not "
                          "read" + ("; B0-8's bank-wide column likewise" if i == "B0-0" else "")}
               for i in IDS if i not in REDUCED_IDS]  # fmt: skip
    _write(ctx, "b0_not_run", not_run,
           "B0 analyses not run under the reduced scope (cost): every analysis "
           "of stage b's population table is deferred; B0-8's bank-wide column too.")  # fmt: skip
    summ = summarize(ctx)
    _write(ctx, "b0_summary", summ,
           "B0's F-B0 family under the reduced scope: only B0-13 was run, so BH runs over m = 1 "
           "(q = p); q_bh_bound_m13 = min(1, 13 p) bounds its q in the full 13-member family, "
           "with the label under that bound beside.",
           notes=[("Intervals are j-cluster bootstraps over one exhaustively enumerated pool: "
                   "they describe dependence on which families are in the pool, not sampling "
                   "error."), "Check: the bank's 380 K = 1 pairs (20 clusters)."])  # fmt: skip
    cm.write_json(ctx.out, "b0_notes", {**ctx.notes, "git": git, "scope": "reduced",
                                        "not_run": [r["id"] for r in not_run]})  # fmt: skip
    inputs = {"design_ci": str(DESIGN_CI), "b1_pairs": str(B1_PAIRS), "stage_a": str(STAGE_A)}
    params = {"n_boot": args.n_boot, "seed": args.seed, "cluster": "added family j",
              "jackknife": "delete-one-family, any role", "scope": "reduced",
              "check": "bank subset for B0-13"}  # fmt: skip
    extra = {"not_run": {r["id"]: NOT_RUN for r in not_run}}
    cm.write_manifest(ctx.out, ids=list(REDUCED_IDS), inputs=inputs, params=params,
                      allow_dirty=args.allow_dirty, extra=extra)  # fmt: skip
    res = cm.check_out_dir(args.results)
    res.mkdir(parents=True, exist_ok=True)
    _copy_small(ctx.out, res)
    cm.write_manifest(res, ids=list(REDUCED_IDS), inputs=inputs, params=params,
                      allow_dirty=args.allow_dirty, extra=extra,
                      notes="small tables copied from the full outputs (manifest there)")  # fmt: skip
    _log("done", f"{time.time() - t0:.0f}s")
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(DEFAULT_TABLE))
    ap.add_argument("--ids", default="all", help="comma list of analysis ids (default all)")
    ap.add_argument("--n-boot", type=int, default=cm.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="full outputs (default $CPFN_DATA/explore/out/B0)")
    ap.add_argument("--results", default=str(cm.out_dirs(GROUP)[1]))
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--reduced", action="store_true",
                    help=f"the reduced scope (for cost): never read stage b's table; run "
                         f"B0-8 on the design pairs and B0-13 only; every other id: {NOT_RUN!r}")  # fmt: skip
    args = ap.parse_args(argv)
    if args.reduced:
        return main_reduced(args)
    git = cm.git_record(args.allow_dirty)
    ids = list(IDS) if args.ids == "all" else args.ids.split(",")
    ctx = Ctx(args.n_boot, args.seed, args.out)
    ctx.out = cm.check_out_dir(ctx.out)
    ctx.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T = load(args.table)
    _log("table", len(T["K"]), "rows", f"{time.time() - t0:.0f}s")
    rep = gate(T)
    cm.write_json(ctx.out, "b0_gate", rep)
    _log(
        "B0-0 gate",
        "passed" if rep["passed"] else "FAILED",
        f"max rel dev {rep['max_rel_dev']:.2e}",
    )
    if not rep["passed"]:
        raise SystemExit("B0-0's gate failed: no B0 analysis runs (see b0_gate.json)")
    done = {"B0-0"}
    for aid in ids:
        key = "B0-1" if aid in ("B0-2", "B0-3") else aid
        if aid in done or key in done:
            continue
        t = time.time()
        if aid == "B0-13":
            run_stage_a(ctx)
        elif key in RUNNERS:
            RUNNERS[key](T, ctx)
        done |= {aid, key} | ({"B0-1", "B0-2", "B0-3"} if key == "B0-1" else set())
        _log(aid, f"{time.time() - t:.0f}s")
    if "B0-8" in done:
        # Figure 1: the exact Bayes map with B1's
        # design pairs, written here so that B0's manifest lists its files
        from explore import fig1

        res = fig1.make(T, ctx.out)
        ctx.figures += res["files"]
        ctx.notes["fig1"] = {k: v for k, v in res.items() if k != "files"}
        _log("Figure 1", f"{time.time() - t0:.0f}s")
    summ = summarize(ctx)
    _write(ctx, "b0_summary", summ,
           "B0's F-B0 family: 13 headline estimands, BH within the family (BY beside), the "
           "confirmed strength labels (log units: q alone), the K-balanced (or bank) check and the "
           "family jackknife beside.",
           notes=[("Intervals are j-cluster bootstraps over one exhaustively enumerated bank: they "
                  "describe dependence on which families are in the bank, not sampling error."),
                  ("negligible: the plan 2.3 bound (|effect| < 0.1 log units; nested medians < "
                  "0.05), a check, not a condition of the label.")])  # fmt: skip
    cm.write_json(ctx.out, "b0_notes", {**ctx.notes, "figures": ctx.figures, "git": git})
    inputs = {
        "stage_b_table": args.table,
        "registered_p23_p25": str(REGISTERED),
        "design_ci": str(DESIGN_CI),
        "b1_pairs": str(B1_PAIRS),
        "stage_a": str(STAGE_A),
        "prior_summary (Figure 1: near pairs)": str(REPO / "results/b1/summary/prior_summary.json"),
    }
    params = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "table_sha256": TABLE_SHA256,
        "cluster": "added family j",
        "jackknife": "delete-one-family, any role",
        "check": "K-balanced fit (each K total weight 1/6); bank subset for B0-13",
    }
    cm.write_manifest(ctx.out, ids=sorted(done | set(ids)), inputs=inputs, params=params,
                      allow_dirty=args.allow_dirty)  # fmt: skip
    # small tables into the repository
    res = cm.check_out_dir(args.results)
    res.mkdir(parents=True, exist_ok=True)
    import shutil

    for p in sorted(ctx.out.iterdir()):
        if p.is_file() and p.name != "manifest.json" and p.stat().st_size < 1_000_000:
            shutil.copy2(p, res / p.name)
    cm.write_manifest(
        res,
        ids=sorted(done | set(ids)),
        inputs=inputs,
        params=params,
        allow_dirty=args.allow_dirty,
        notes="small tables copied from the full outputs (manifest there)",
    )
    _log("done", f"{time.time() - t0:.0f}s")
    return summ


if __name__ == "__main__":
    main()
