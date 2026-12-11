"""B0, the Bayes map.

No training. For a prior S over pool families and an added family j, the gain of the exact
Bayes estimator, Delta_B, computed from the candidate pool's eval sets: set k holds
tau and every pool family's expert f and log marginal likelihood logm on family k's tasks,
and the estimator of any prior over pool families is families.mix_experts on its columns.

A pair (S, j): P = S, P' = S + (j,), uniform weights within each, so P' restricted to S is
proportional to P (Lemma 1 needs it). On set k, R_k(f) = mean of (f - tau)^2. Risks over a
prior are stratified: R_P'(f) = sum_{k in P'} alpha'_k R_k(f).
- dB_Pp = R_P'(f_S) - R_P'(f_P'), with R_P'(f_P') its unit; measurable on P' only.
- dB_Qj = R_j(f_S) - R_j(f_P'), reported only.
- dB_S = sum_{k in S} alpha'_k (R_k(f_S) - R_k(f_P')), the existing families' change.

Stage a (pairs_table): every ordered pair of the sets' families (K = 1), point estimates.
Stage b:
- subsets_points: every S within the bank with |S| <= kmax (6) and every j not in S, point
  estimates, optionally over several processes (identical rows in the same order);
- pairs_ci: paired bootstrap CIs, resampled within each family set, and the measurable
  rule on P', for the given pairs only (the B1 design's).
subsets_table (point estimates and CIs for every pair) is kept as the reference that pairs_ci
is tested against.

Every row carries standard errors for the differences between estimates and the identities
or bounds they should satisfy up to noise (pair_row), and a non-finite value in a set or a
row raises ValueError. lemma_resid, Lemma 1's per-task
residual, checks the code's arithmetic and Assumption A only: it is zero for wrong references
too. The references are checked by the sets' SHA-256 and the set-build tests.
"""

import json
import multiprocessing
from itertools import combinations
from pathlib import Path

import numpy as np

from cpfn.eval.curves import DELTA_B_MIN
from cpfn.priors.families import FamilySpec, bhattacharyya, mix_experts, novelty, spread, sym_kl
from cpfn.utils import rng as rng_streams
from cpfn.utils.run_meta import sha256_file

B0_WORD = 0xB0  # second entropy word of B0's resampling streams [ANALYSIS_TAG, B0_WORD, ...]
LEVEL = 0.95
SET_KEYS = ("tau", "f", "logm", "beta")


# Loading ----------------------------------------------------------------------------


def load_sets(evalsets_dir, families=None):
    """({family: {tau, f, logm, beta}}, pool {name: FamilySpec}, manifest) from the pool sets.

    Every set's SHA-256 must match pool_manifest.json, all sets must share one pool, and every
    value of tau, f, logm, beta must be finite.
    """
    d = Path(evalsets_dir)
    man = json.loads((d / "pool_manifest.json").read_text())
    entries = [e for e in man["sets"] if families is None or e["family"] in families]
    missing = set(families or ()) - {e["family"] for e in entries}
    if missing:
        raise ValueError(f"no set for {sorted(missing)} in {d / 'pool_manifest.json'}")
    sets, pool = {}, None
    for e in entries:
        path = d / e["file"]
        if sha256_file(path) != e["sha256"]:
            raise ValueError(f"{path}: SHA-256 differs from pool_manifest.json")
        with np.load(path) as E:
            sets[e["family"]] = {k: E[k] for k in SET_KEYS}
            here = {
                str(n): FamilySpec(str(n), float(s), tuple(w))
                for n, s, w in zip(E["pool_names"], E["pool_s"], E["pool_w"])
            }
        bad = [k for k in SET_KEYS if not np.all(np.isfinite(sets[e["family"]][k]))]
        if bad:
            raise ValueError(f"{path}: non-finite values in {bad}")
        if pool is not None and here != pool:
            raise ValueError(f"{path} was built with another pool")
        pool = here
    return sets, pool, man


# One pair ------------------------------------------------------------------------------


def _cols(pool, names):
    index = {k: i for i, k in enumerate(pool)}
    return [index[k] for k in names]


def _uniform(m):
    return np.full(m, 1.0 / m)


def pair_weights(S, j, weights=None):
    """(alpha' of P' in the order S + (j,), P's weights over S, uniform) for a pair's weights.

    weights: None (uniform) or {family: alpha'_k} naming exactly the families of P', each finite
    and positive, summing to 1 (within 1e-9). P's weights are alpha' restricted to S and
    renormalized, so P' on S is proportional to P (Lemma 1's condition). Weights equal to
    1/(K + 1) within 1e-12 count as uniform and take the uniform code path, which reproduces
    the default call exactly."""
    Pp = (*tuple(S), j)
    if weights is None:
        return _uniform(len(Pp)), _uniform(len(Pp) - 1), True
    if set(weights) != set(Pp) or len(weights) != len(Pp):
        raise ValueError(
            f"weights must name exactly the families of P' {list(Pp)}, got {sorted(weights)}"
        )
    a = np.array([float(weights[k]) for k in Pp])
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"weights {dict(weights)} must be finite and positive")
    if abs(a.sum() - 1.0) > 1e-9:
        raise ValueError(f"weights {dict(weights)} must sum to 1, not {a.sum()!r}")
    if np.allclose(a, 1.0 / len(Pp), rtol=0, atol=1e-12):
        return _uniform(len(Pp)), _uniform(len(Pp) - 1), True
    return a, a[:-1] / a[:-1].sum(), False


def risk(E, cols, weights):
    """R_k(f_P) on set E for the prior with these pool columns and weights."""
    f = mix_experts(E["f"][:, cols], E["logm"][:, cols], weights)["f"]
    return float(np.mean((f - E["tau"]) ** 2))


def pair_on_set(E, pool, S, j, weights=None):
    """Per-task f_S, f_P', f_j, and pi = P'(K = j | D) on one set, P' = S + (j,).
    weights: pair_weights' argument (None: uniform)."""
    S = tuple(S)
    wPp, wS, _ = pair_weights(S, j, weights)
    fS = mix_experts(E["f"][:, _cols(pool, S)], E["logm"][:, _cols(pool, S)], wS)
    cP = _cols(pool, S + (j,))
    mP = mix_experts(E["f"][:, cP], E["logm"][:, cP], wPp)
    return {
        "tau": E["tau"],
        "f_S": fS["f"],
        "f_Pp": mP["f"],
        "f_j": E["f"][:, cP[-1]],
        "pi": mP["pi"][:, -1],
    }


def _log_normal_diag(beta, var):
    return -0.5 * np.sum(beta**2 / var + np.log(2 * np.pi * var), axis=1)


def beta_logpdf(sets, pool, families):
    """{set k: {family f: log N(beta_k; 0, Sigma_f)}}: the beta-known floor's densities, computed
    once per set and family instead of once per pair (pair_row's beta_lp)."""
    return {k: {f: _log_normal_diag(E["beta"], pool[f].beta_var) for f in families}
            for k, E in sets.items()}  # fmt: skip


def _beta_posterior_j(beta, pool, Pp, lp=None, log_w=None):
    """P'(K = j | beta) with beta known (j last in Pp): the separability floor's posterior.
    lp: precomputed log densities {family: array} (beta_logpdf), else computed here. log_w: the
    log prior weights of Pp (None: uniform, which cancels)."""
    if lp is None:
        lp = np.stack([_log_normal_diag(beta, pool[k].beta_var) for k in Pp], axis=1)
    else:
        lp = np.stack([lp[k] for k in Pp], axis=1)
    if log_w is not None:
        lp = lp + log_w
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p[:, -1] / p.sum(axis=1)


def _se(var_over_n):
    """sqrt of a sum of var / N terms (independent tasks within and across sets)."""
    return float(np.sqrt(sum(var_over_n)))


def _z(diff, se):
    """diff / se; with se == 0, 0 for diff == 0 and a signed infinity otherwise, so that one
    degenerate row is flagged in the table instead of aborting a stage b job."""
    if se > 0:
        return diff / se
    return 0.0 if diff == 0 else float(np.copysign(np.inf, diff))


def _non_finite(k, v):
    if not isinstance(v, float) or np.isfinite(v):
        return False
    return not (k.endswith("_z") and np.isinf(v))  # an infinite z is _z's flag


def _check_finite(row, what):
    bad = [k for k, v in row.items() if _non_finite(k, v)]
    if bad:
        raise ValueError(f"{what}: non-finite values in {bad}")


def pair_row(sets, pool, S, j, beta_lp=None, weights=None):
    """Point estimates for the pair (S, j); see the module docstring.
    beta_lp: beta_logpdf's cache (same numbers, faster).

    weights: None for B0's uniform weights, or
    {family: alpha'_k} of P' (pair_weights; B3's (1 - alpha, alpha)). Then f_S and f_P' mix with
    P's and P''s weights, the stratified sums use alpha'_k, the beta-known floor's posterior has
    the prior alpha', bc_data's half over S is P-weighted, and alpha'_j replaces 1/(K + 1) in
    lemma_gain, lemma_S, lemma_ub, lemma_lb, label_bound, label_lb and their standard errors.
    The row has the same columns either way (no weights column: B0's tables are uniform).

    Noise columns, all from independent tasks within each set:
    - dB_Pp_se, dB_Qj_se, dB_S_se, label_err_se: the standard errors of those estimates;
    - lemma_gain_se, lemma_Qj_se, lemma_S_se: the standard errors of dB_Pp - lemma_gain,
      dB_Qj - lemma_Qj, dB_S - lemma_S (Lemma 1's per-task terms), and the matching z columns
      (+-inf when a standard error is 0 and its difference is not: a flag, not a failure);
    - A4_j = E_j[a^4] (the fourth moment in the bound C2), c3_ub = E_P'[min(pi, 1 - pi) a^2]
      (C3's upper bound on -lemma_S, the stratified estimate over the sets of P'), and
      label_lb, C4's lower bound on label_err from bc_data and alpha'_j (its root argument
      clipped at 0).
    Any other non-finite value in the row raises ValueError.

    Overlap columns:
    - kappa = E_j[sqrt(p_P / p_j) a^2] on Q_j's set, with p_P the parent's mixture density (P's
      weights) and p_j family j's: the overlap term of the gain's lower bound, for every K;
    - lemma_lb_kappa = max(0, lemma_ub - sqrt(w (1 - w)) kappa / 2), w = alpha'_j: (Ckappa). It
      is at most lemma_gain on every sample, since (1 - w) p_P + w p_j >= 2 sqrt(w (1 - w) p_P p_j)
      task by task; its penalty equals (w / 2) E_j[sqrt((1 - pi) / pi) a^2];
    - rho = lemma_gain / lemma_ub = E_j[pi a^2] / U_j, the share of the cap realized."""
    S = tuple(S)
    Pp = S + (j,)
    wPp, wS, uniform = pair_weights(S, j, weights)
    al = dict(zip(Pp, wPp))  # alpha'_k
    w = al[j]  # alpha'_j (1/(K + 1) when uniform)
    log_w = None if uniform else np.log(wPp)

    def wsum(vals, ks):
        """sum_k alpha'_k vals[k], with B0's uniform arithmetic exactly when uniform."""
        if uniform:
            return w * sum(vals[k] for k in ks)
        return sum(al[k] * vals[k] for k in ks)

    cS = _cols(pool, S)
    per, resid = {}, 0.0
    for k in Pp:
        t = pair_on_set(sets[k], pool, S, j, weights=None if uniform else weights)
        a = t["f_S"] - t["f_j"]
        eS, eP = (t["f_S"] - t["tau"]) ** 2, (t["f_Pp"] - t["tau"]) ** 2
        lemma = t["pi"] ** 2 * a**2 + 2 * t["pi"] * a * (t["f_Pp"] - t["tau"])
        r_k = float(np.max(np.abs((eS - eP) - lemma)))
        resid = r_k if not np.isfinite(r_k) else max(resid, r_k)  # NaN is never swallowed
        if not np.isfinite(resid):
            break
        pib = _beta_posterior_j(sets[k]["beta"], pool, Pp,
                                None if beta_lp is None else beta_lp[k], log_w)  # fmt: skip
        # BC(p_j, p_S) = E_S[sqrt(p_j / p_S)] = E_j[sqrt(p_S / p_j)]: the two halves
        E = sets[k]
        lS = _logsumexp(E["logm"][:, cS] + np.log(wS))
        lj = E["logm"][:, _cols(pool, (j,))[0]]
        ratio = np.exp(0.5 * (lS - lj) if k == j else 0.5 * (lj - lS))
        dk = eS - eP
        mk = np.minimum(t["pi"], 1 - t["pi"])
        n_k = len(dk)
        per[k] = {
            "R_S": eS.mean(),
            "R_Pp": eP.mean(),
            "eps": mk.mean(),
            "eps_beta": np.minimum(pib, 1 - pib).mean(),
            "bc": ratio.mean(),
            "c3": np.mean(mk * a**2),
            "var_d": np.var(dk) / n_k,
            "var_eps": np.var(mk) / n_k,
        }
        if k == j:
            pi = t["pi"]
            q = {
                "U": np.mean(a**2),
                "A4": np.mean(a**4),
                "gain": np.mean(pi * a**2),
                "Qj": np.mean((2 * pi - pi**2) * a**2),
                "S": np.mean(pi * (1 - pi) * a**2),
                "R_j_fj": np.mean((t["f_j"] - t["tau"]) ** 2),
                # kappa = E_j[sqrt(p_P / p_j) a^2]: ratio is sqrt(p_P / p_j) on set j
                "kappa": np.mean(ratio * a**2),
                "var_gain": np.var(dk - pi * a**2) / n_k,
                "var_Qj": np.var(dk - (2 * pi - pi**2) * a**2) / n_k,
                "var_S": np.var(pi * (1 - pi) * a**2) / n_k,
            }
    if not np.isfinite(resid):
        raise ValueError(f"pair ({'+'.join(S)}, {j}): non-finite values in lemma_resid")
    d = {k: per[k]["R_S"] - per[k]["R_Pp"] for k in Pp}
    col = {c: {k: per[k][c] for k in Pp} for c in ("R_Pp", "eps", "eps_beta", "bc", "c3")}
    R = wsum(col["R_Pp"], Pp)
    eps = wsum(col["eps"], Pp)
    dB_Pp = wsum(d, Pp)
    if uniform:
        bc_S = np.mean([per[k]["bc"] for k in S])
    else:
        bc_S = sum(b * per[k]["bc"] for k, b in zip(S, wS))
    row = {
        "K": len(S),
        "S": "+".join(S),
        "j": j,
        "s_j": pool[j].s,
        "kind_j": kind(j),
        "novelty_bh": novelty(pool[j], [pool[k] for k in S]),
        "novelty_skl": novelty(pool[j], [pool[k] for k in S], distance=sym_kl),
        "spread_S_bh": spread([pool[k] for k in S]),
        "spread_Pp_bh": spread([pool[k] for k in Pp]),
        "R_Pp_fPp": R,
        "dB_Pp": dB_Pp,
        "dB_Pp_rel": dB_Pp / R,
        "R_Qj_fj": q["R_j_fj"],
        "dB_Qj": d[j],
        "dB_Qj_rel": d[j] / q["R_j_fj"],
        "dB_S": wsum(d, S),
        "label_err": eps,
        "label_floor": wsum(col["eps_beta"], Pp),
        "bc_data": 0.5 * bc_S + 0.5 * per[j]["bc"],
        "U_j": q["U"],
        "lemma_gain": w * q["gain"],
        "lemma_Qj": q["Qj"],
        "lemma_S": -w * q["S"],
        "lemma_ub": w * q["U"],
        "lemma_lb": w * q["U"] - np.sqrt(w * eps) * np.sqrt(q["A4"]),
        "lemma_resid": resid,
    }
    row["label_bound"] = np.sqrt(w * (1 - w)) * row["bc_data"]
    # (Ckappa): the overlap lower bound and the realized share rho_j
    row["kappa"] = q["kappa"]
    row["lemma_lb_kappa"] = max(0.0, w * q["U"] - 0.5 * np.sqrt(w * (1 - w)) * q["kappa"])
    row["rho"] = q["gain"] / q["U"]
    row["point_measurable"] = bool(dB_Pp >= DELTA_B_MIN * R)
    # noise columns
    rest = [al[k] ** 2 * per[k]["var_d"] for k in S]
    row["A4_j"] = q["A4"]
    row["c3_ub"] = wsum(col["c3"], Pp)
    row["label_lb"] = 0.5 * (1 - np.sqrt(max(0.0, 1 - 4 * w * (1 - w) * row["bc_data"] ** 2)))
    row["label_err_se"] = _se(al[k] ** 2 * per[k]["var_eps"] for k in Pp)
    row["dB_Pp_se"] = _se(al[k] ** 2 * per[k]["var_d"] for k in Pp)
    row["dB_Qj_se"] = _se([per[j]["var_d"]])
    row["dB_S_se"] = _se(rest)
    row["lemma_gain_se"] = _se([w**2 * q["var_gain"], *rest])
    row["lemma_Qj_se"] = _se([q["var_Qj"]])
    row["lemma_S_se"] = _se([w**2 * q["var_S"], *rest])
    row["lemma_gain_z"] = _z(row["dB_Pp"] - row["lemma_gain"], row["lemma_gain_se"])
    row["lemma_Qj_z"] = _z(row["dB_Qj"] - row["lemma_Qj"], row["lemma_Qj_se"])
    row["lemma_S_z"] = _z(row["dB_S"] - row["lemma_S"], row["lemma_S_se"])
    row = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in row.items()}
    _check_finite(row, f"pair ({row['S']}, {j})")
    return row


def _logsumexp(a):
    m = a.max(axis=1)
    return m + np.log(np.exp(a - m[:, None]).sum(axis=1))


def kind(name):
    """anchor (W, M, S), scale (I), direction (V), concentration (D)."""
    if name in ("W", "M", "S"):
        return "anchor"
    return {"I": "scale", "V": "direction", "D": "concentration"}.get(name[0], "other")


# Stage a ------------------------------------------------------------------------------


def pairs_table(sets, pool, families=None):
    """Stage a: every ordered pair (S = {k}, j), k != j, among the families with sets."""
    names = [k for k in pool if k in sets and (families is None or k in families)]
    return [pair_row(sets, pool, (k,), j) for k in names for j in names if j != k]


# (excess of the data over the bound, its SE column) for each bound inequality that B0
# reads "up to noise"
NOISE_CHECKS = {
    "dB_Pp_above_lemma_ub": (lambda r: r["dB_Pp"] - r["lemma_ub"], "dB_Pp_se"),
    "lemma_lb_above_dB_Pp": (lambda r: r["lemma_lb"] - r["dB_Pp"], "dB_Pp_se"),
    "dB_S_above_0": (lambda r: r["dB_S"], "dB_S_se"),
    "label_err_below_label_lb": (lambda r: r["label_lb"] - r["label_err"], "label_err_se"),
    "label_err_above_label_bound": (lambda r: r["label_err"] - r["label_bound"], "label_err_se"),
    "label_err_below_label_floor": (lambda r: r["label_floor"] - r["label_err"], "label_err_se"),
}


def _dist(vals):
    v = np.asarray(vals, dtype=float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def kappa_check(rows):
    """(Ckappa) on stage a's rows, for summary.json: the pairs
    where the kappa bound is positive, where it is above C2's lemma_lb, where it exceeds dB_Pp
    on the estimates and by more than 3 and 5 of dB_Pp_se (lemma_lb_kappa <= lemma_gain holds on
    every sample, so an excess over dB_Pp is the noise of dB_Pp - lemma_gain), and rho's range."""
    ex = [(r["lemma_lb_kappa"] - r["dB_Pp"], r["dB_Pp_se"]) for r in rows]
    return {
        "pairs": len(rows),
        "lemma_lb_kappa_positive": sum(r["lemma_lb_kappa"] > 0 for r in rows),
        "lemma_lb_kappa_above_lemma_lb": sum(r["lemma_lb_kappa"] > r["lemma_lb"] for r in rows),
        "lemma_lb_kappa_above_dB_Pp": {
            "se": "dB_Pp_se",
            "raw": sum(e > 0 for e, _ in ex),
            "over_3se": sum(e > 3 * s for e, s in ex),
            "over_5se": sum(e > 5 * s for e, s in ex),
        },
        "rho": _dist([r["rho"] for r in rows]),
    }


def noise_check(rows):
    """Apparent violations of Lemma 1's identities and the bounds, for stage a's summary.json.

    For each inequality of NOISE_CHECKS: the pairs where it fails on the estimates (raw) and
    where it fails by more than 3 and 5 of the named SE (the bound side is taken as fixed). For
    Lemma 1's z columns: the pairs with |z| > 3 and > 5, and the largest |z| (an infinite z, _z's
    flag for a zero SE, counts in both). A description of noise, not a test."""
    out = {"pairs": len(rows)}
    for name, (excess, se) in NOISE_CHECKS.items():
        ex = [(excess(r), r[se]) for r in rows]
        out[name] = {"se": se, "raw": sum(e > 0 for e, _ in ex),
                     "over_3se": sum(e > 3 * s for e, s in ex),
                     "over_5se": sum(e > 5 * s for e, s in ex)}  # fmt: skip
    for col in ("lemma_gain_z", "lemma_Qj_z", "lemma_S_z"):
        z = [abs(r[col]) for r in rows]
        out[col] = {"over_3": sum(v > 3 for v in z), "over_5": sum(v > 5 for v in z),
                    "max_abs": float(max(z, default=0.0))}  # fmt: skip
    return out


def propose_bank(rows, pool, size=12):
    """A candidate bank from stage a, each family with its reason (a proposal; the bank used
    is cpfn.eval.b1_design.BANK).

    rows: stage a rows; pool: the families to choose from. In order:
    1. the anchors W, M, S (the earlier work; their sets carry the earlier predictions);
    2. near S: the direction family whose Delta_B with S on P' stays below DELTA_B_MIN
       R_P'(f_P') at the largest Bhattacharyya distance (H2: a near family adds little);
    3. the boundary: the direction family nearest S with Delta_B/R at or above DELTA_B_MIN;
    4. two concentration families, coordinates 1 and 2, at the mildest level measurable
       against S (same difficulty, a different direction, a known distance apart);
    5. the smallest and largest isotropic scales measurable against their nearest anchor;
    6. then farthest-point fill: the family farthest (Bhattacharyya) from the picks among
       those measurable against their nearest pick.
    """
    rel = {(r["S"], r["j"]): r["dB_Pp_rel"] for r in rows}
    picks = {}

    def add(name, reason):
        if name not in picks and len(picks) < size:
            picks[name] = reason

    def bh(a, b):
        return bhattacharyya(pool[a], pool[b])

    for a in ("W", "M", "S"):
        if a in pool:
            add(
                a, "anchor: an isotropic family of the earlier work (its set has the earlier tasks)"
            )
    if "S" in pool:
        V = [n for n in pool if kind(n) == "direction" and ("S", n) in rel]
        near = [n for n in V if rel[("S", n)] < DELTA_B_MIN]
        if near:
            n = max(near, key=lambda x: bh(x, "S"))
            add(n, f"near S: dB/R = {rel[('S', n)]:.3g} < {DELTA_B_MIN} at the largest "
                   f"distance among such (BD {bh(n, 'S'):.3g})")  # fmt: skip
        far = [n for n in V if rel[("S", n)] >= DELTA_B_MIN]
        if far:
            n = min(far, key=lambda x: bh(x, "S"))
            add(n, f"boundary: the nearest direction family measurable against S "
                   f"(dB/R = {rel[('S', n)]:.3g}, BD {bh(n, 'S'):.3g})")  # fmt: skip
        D = sorted({n.split("_")[1] for n in pool if kind(n) == "concentration"},
                   key=float, reverse=True)  # fmt: skip
        for low in D:
            pair = [f"D1_{low}", f"D2_{low}"]
            if all(("S", n) in rel and rel[("S", n)] >= DELTA_B_MIN for n in pair):
                for n in pair:
                    add(n, f"concentration at the mildest level measurable against S "
                           f"(off-axis weight {low}, dB/R = {rel[('S', n)]:.3g}; "
                           f"BD to the other {bh(*pair):.3g})")  # fmt: skip
                break
    anchors = [a for a in ("W", "M", "S") if a in picks]
    iso = sorted((n for n in pool if kind(n) == "scale"), key=lambda n: pool[n].s)
    if anchors:
        for order in (iso, iso[::-1]):
            for n in order:
                a = min(anchors, key=lambda x: abs(np.log(pool[x].s / pool[n].s)))
                if rel.get((a, n), 0) >= DELTA_B_MIN:
                    add(n, f"scale end: s = {pool[n].s:.3g}, measurable against {a} "
                           f"(dB/R = {rel[(a, n)]:.3g})")  # fmt: skip
                    break
    while len(picks) < size:
        best, best_d = None, -1.0
        for n in pool:
            if n in picks:
                continue
            near_pick = min(picks, key=lambda p: bh(n, p)) if picks else None
            if near_pick is not None and rel.get((near_pick, n), 0) < DELTA_B_MIN:
                continue
            dist = bh(n, near_pick) if near_pick else 0.0
            if dist > best_d:
                best, best_d = n, dist
        if best is None:
            break
        p = min(picks, key=lambda x: bh(best, x)) if picks else None
        add(best, f"fill: farthest from the picks (BD {best_d:.3g} to {p}), "
                  f"measurable against {p} (dB/R = {rel.get((p, best), float('nan')):.3g})")  # fmt: skip
    return [{"family": n, "kind": kind(n), "reason": r} for n, r in picks.items()]


# Stage b ------------------------------------------------------------------------------


def resample_counts(N, n_boot, seed, index):
    """(n_boot, N) resampling counts of one family set; stream [ANALYSIS_TAG, B0_WORD, seed,
    pool index + 1] (the last word is never 0, so no stream collides with a shorter one)."""
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, B0_WORD, seed, index + 1)
    return np.stack([np.bincount(rng.integers(N, size=N), minlength=N) for _ in range(n_boot)])


def _priors(bank, kmax):
    return [P for m in range(1, kmax + 2) for P in combinations(bank, m)]


def bootstrap_risks(sets, pool, bank, kmax, n_boot, seed):
    """{(prior, set): (n_boot,) bootstrap risks} for every prior of size <= kmax + 1 on the
    sets it is scored on. One resample per set, shared by all priors (paired)."""
    bank = tuple(bank)
    need = {k: [P for P in _priors(bank, kmax) if k in P or len(P) <= kmax] for k in bank}
    return _bootstrap(sets, pool, need, n_boot, seed)


def _bootstrap(sets, pool, need, n_boot, seed):
    """{(prior, set): (n_boot,) bootstrap risks} for the priors need[k] on each set k. The
    resample of set k is stream [ANALYSIS_TAG, B0_WORD, seed, pool index of k + 1], shared by
    every prior scored on it (paired)."""
    out = {}
    for k, need_k in need.items():
        E = sets[k]
        N = len(E["tau"])
        loss = np.empty((N, len(need_k)))
        for i, P in enumerate(need_k):
            c = _cols(pool, P)
            loss[:, i] = (mix_experts(E["f"][:, c], E["logm"][:, c], _uniform(len(P)))["f"]
                          - E["tau"]) ** 2  # fmt: skip
        counts = resample_counts(N, n_boot, seed, list(pool).index(k)).astype(float)
        boot = counts @ loss / N
        for i, P in enumerate(need_k):
            out[(P, k)] = boot[:, i]
    return out


def _ci(x):
    q = (1 - LEVEL) / 2
    return float(np.quantile(x, q)), float(np.quantile(x, 1 - q))


def subsets_table(sets, pool, bank, kmax=4, n_boot=2000, seed=0):
    """Stage b: every S within the bank, |S| <= kmax, and every j not in S, with CIs."""
    bank = tuple(bank)
    boot = bootstrap_risks(sets, pool, bank, kmax, n_boot, seed)
    rows = []
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            for j in bank:
                if j in S:
                    continue
                Pp = tuple(k for k in bank if k in S or k == j)  # bank order, as in boot
                w = 1.0 / len(Pp)
                row = pair_row(sets, pool, S, j)
                dPp = sum(w * (boot[(S, k)] - boot[(Pp, k)]) for k in Pp)
                dQj = boot[(S, j)] - boot[(Pp, j)]
                row["dB_Pp_lo"], row["dB_Pp_hi"] = _ci(dPp)
                row["dB_Qj_lo"], row["dB_Qj_hi"] = _ci(dQj)
                row["measurable"] = bool(
                    row["dB_Pp_lo"] > 0 and row["dB_Pp"] >= DELTA_B_MIN * row["R_Pp_fPp"]
                )
                _check_finite(row, f"pair ({row['S']}, {j})")
                rows.append(row)
    return rows


# Stage b: point estimates over processes; CIs on given pairs -------------------------------

_W = {}  # a worker's sets, pool, bank, and beta-density cache (set by _init)


def _init(sets, pool, bank):
    _W.update(sets=sets, pool=pool, bank=bank, lp=beta_logpdf(sets, pool, bank))


def _rows_for(S):
    """The rows of every pair (S, j), j in the bank and not in S, in bank order."""
    sets, pool, bank, lp = _W["sets"], _W["pool"], _W["bank"], _W["lp"]
    return [pair_row(sets, pool, S, j, beta_lp=lp) for j in bank if j not in S]


def subsets_points(sets, pool, bank, kmax=6, workers=1, chunksize=16):
    """Stage b's point estimates: pair_row for every S within the bank with |S| <= kmax and
    every j not in S, ordered by |S|, S (combinations in bank order), then j (bank order).
    A generator, so a large table can be written as it comes. workers > 1 splits the subsets
    over processes; the rows and their order are the same."""
    bank = tuple(bank)
    unknown = [k for k in bank if k not in sets]
    if unknown:
        raise ValueError(f"no set for {unknown}")
    subsets = [S for m in range(1, kmax + 1) for S in combinations(bank, m)]
    if workers <= 1:
        _init(sets, pool, bank)
        for S in subsets:
            yield from _rows_for(S)
        return
    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(sets, pool, bank)) as procs:
        for rows in procs.imap(_rows_for, subsets, chunksize=chunksize):
            yield from rows


def pairs_ci(sets, pool, pairs, n_boot=2000, seed=0):
    """Point estimates, paired bootstrap CIs, and the measurable rule (CI above 0 and Delta_B at
    least DELTA_B_MIN R_P'(f_P')) for the given pairs only: dicts with "S", "j", and "Pp" (P' in bank order), as in the
    B1 design. The resamples are those of subsets_table, so the CIs are the same."""
    need = {}
    for p in pairs:
        S, Pp = tuple(p["S"]), tuple(p["Pp"])
        if set(Pp) != set(S) | {p["j"]}:
            raise ValueError(f"Pp {Pp} is not S {S} plus {p['j']}")
        for k in Pp:
            for P in (S, Pp):
                need.setdefault(k, [])
                if P not in need[k]:
                    need[k].append(P)
    unknown = sorted(set(need) - set(sets))
    if unknown:
        raise ValueError(f"no set for {unknown}")
    boot = _bootstrap(sets, pool, need, n_boot, seed)
    rows = []
    for p in pairs:
        S, j, Pp = tuple(p["S"]), p["j"], tuple(p["Pp"])
        w = 1.0 / len(Pp)
        row = pair_row(sets, pool, S, j)
        dPp = sum(w * (boot[(S, k)] - boot[(Pp, k)]) for k in Pp)
        dQj = boot[(S, j)] - boot[(Pp, j)]
        row["dB_Pp_lo"], row["dB_Pp_hi"] = _ci(dPp)
        row["dB_Qj_lo"], row["dB_Qj_hi"] = _ci(dQj)
        row["measurable"] = bool(
            row["dB_Pp_lo"] > 0 and row["dB_Pp"] >= DELTA_B_MIN * row["R_Pp_fPp"]
        )
        _check_finite(row, f"pair ({row['S']}, {j})")
        rows.append(row)
    return rows
