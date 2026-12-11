"""B1's pairs (S, S + j) from saved per-task predictions.

For a pair, the networks trained on P (over S) and on P' (over S + j), each with its seeds,
are scored on the family sets of P' (cpfn.priors.family_sets). Every quantity is computed on
an eval measure, a weighted list of sets:
- "Pp": P' stratified, the sets of S + j with weights 1/(K + 1), or
  the prior's alpha'_k when pair_inputs is given weights (B3);
- "Qj": the added family's set alone;
- "S": the existing families' sets with their P' weights, so Delta on "S" is the existing
  families' change (B0's dB_S for the Bayes estimators).
On each measure (eval/decompose.py's terms):
- Delta_B = R(f_P) - R(f_P'), Delta_N = R(net_P) - R(net_P'), the gap Delta_N - Delta_B, and
  capture = Delta_N / Delta_B when the lower 95% limit of Delta_B is above 0 and
  Delta_B >= 0.1 x the measure's unit R(f_Q) (f_Q: f_P' on "Pp", the set's own family expert
  on a single set or "S");
- ratio_P = R(net_P)/R(f_P) and ratio_Pp = R(net_P')/R(f_P'); on "Qj", ratio_Pp is the
  added family's excess R_j(net)/R_j(f_P');
- A and I of each arm: A = E(net - f_train)^2, I = 2 E(net - f_train)(f_train - f_Q), and
  G = R(net) - R(f_train), with "_over_unit" (in units of R(f_Q)) for G and the gap.
CIs come from a paired seed x task bootstrap (eval/stats.py): tasks
resampled within each set with the same indices for every estimator and measure, seeds with
replacement within each prior's runs. On one set this is the RUN-1 pilot's capture exactly
(eval/pilot.capture). A group with one seed warns: its CI has no seed variance.

The network outcome is the mean risk over the
last three eval-curve points. In B1 the final step 109,375 is one of them only when the trainer
adds it to the curve (the curve contract; tail_steps(require_final=True)); otherwise the tail is
102,500, 105,000 and 107,500. A network array may carry a checkpoint
axis, (seeds, checkpoints, tasks), and every risk, A and I is then the mean over the checkpoints
(the mean of the checkpoints' risks, not the risk of their mean prediction, which would be an
ensemble). tail_steps picks the three steps from a run's curve.

Outcome roles (OUTCOMES):
- primary: the added family's excess E_j = G_Pp on "Qj" (R_j(net_P') - R_j(f_P')), and the
  existing families' change on "S", as delta_N(S) and as gap(S) = G_P(S) - G_P'(S);
- descriptive: the raw gap on each measure, and capture;
- exploratory (B5): G_P on "Qj", the parent network's out-of-prior excess. On "Pp",
  gap = sum_S alpha'_k [G_P(Q_k) - G_P'(Q_k)] + alpha'_j [G_P(Q_j) - E_j], so the raw gap mixes
  this term with E_j (the pilot's capture 1.15 > 1 came from G_P(Q_j) = 0.040 > E_j = 0.023).
The oracle arm (label_token, P9) has its own measure: G_orc = R(net_orc) - R(f_k), against each
set's family expert f_k.

B1's registered analysis:
- joint_bootstrap: inference conditional on the bank and the design. One task-index vector per
  family set, shared by every pair that scores the set, and one seed draw shared by every prior
  (seed numbers are shared, so each prior's seed-s run is drawn together). Every pair's outcomes
  are recomputed per resample; joint_regression refits the regression on them, pooled_tost runs
  H2's equivalence test, and stats.holm adjusts the confirmatory family. Draws are given plain
  ("joint") and with the seed component corrected by S/(S - 1) ("corrected"; stats.seed_corrected).
  seed_mode "independent" (one seed draw per prior) is the alternative for independent seed
  effects. On synthetic data with 3 seeds, the shared mode's 95% CIs covered only about 0.80 to
  0.82 (corrected), whether the seed effects are shared or independent; the confirmatory tests
  therefore use a seed-replicate t (scripts/prior_summary.py) and these draws are descriptive.
- cluster_regression: the cluster bootstrap alternative (pairs resampled by the added family j).
- pair_contrast: a named contrast of two analysed pairs on the joint draws.
- run_stability: rule 1.4 for family runs (each own set and the stratified risk); unstable runs
  are reported, never dropped.
- seed_correlation, per_seed_curves: diagnostics (same-seed correlation of the two arms;
  per-seed curves of a cell).

regression() fits an OLS model across pairs. B1's model is pre-registered, so it has no
default: the outcome and covariates must be given.
"""

import json
import math
import warnings
from pathlib import Path

import numpy as np

from cpfn.eval import bayes_map, stats
from cpfn.eval.curves import DELTA_B_MIN, _curve, stability
from cpfn.eval.stats import percentile_ci, seed_task_resamples
from cpfn.priors.families import mix_experts

ESTIMATORS = ("f_P", "f_Pp", "net_P", "net_Pp")
NETS = {"net_P": "P", "net_Pp": "Pp", "net_orc": "orc"}  # network arrays and their seed groups
JOINT_KEYS = ("delta_B", "delta_N", "gap", "G_P", "G_Pp")  # linear in the risks
TAIL_POINTS = 3  # the network outcome: mean risk over the last three curve points
OUTCOMES = {
    "primary": {"E_j": ("Qj", "G_Pp"), "S_change": ("S", "delta_N"), "S_gap": ("S", "gap")},
    "descriptive": {
        "gap_Pp": ("Pp", "gap"),
        "gap_Qj": ("Qj", "gap"),
        "gap_S": ("S", "gap"),
        "capture_Pp": ("Pp", "capture"),
        "capture_Qj": ("Qj", "capture"),
    },
    "exploratory": {"G_P_Qj": ("Qj", "G_P")},
}


def _net_err(arr, tau):
    """Squared errors (S, N) of a network array (S, N) or (S, C, N), averaged over checkpoints."""
    err = (np.asarray(arr, dtype=float) - tau) ** 2
    return err.mean(axis=1) if err.ndim == 3 else err


def _checkpoints(arr):
    return 1 if np.ndim(arr) == 2 else np.shape(arr)[1]


def _check_inputs(per_set):
    names = list(per_set)
    nets = [e for e in NETS if all(e in per_set[k] for k in names)]
    groups = {}
    for e in nets:
        S = {np.shape(per_set[k][e])[0] for k in names}
        if len(S) != 1:
            raise ValueError("every set needs the same seeds of each prior")
        groups[NETS[e]] = S.pop()
    C = {_checkpoints(per_set[k][e]) for k in names for e in nets}
    if len(C) != 1:
        raise ValueError(f"every network array needs the same checkpoints, got {sorted(C)}")
    return nets, groups


def pair_summary(per_set, measures, n_boot=2000, seed=0, level=0.95):
    """{measure: quantities} for one pair.

    per_set: {set: {"tau", "f_P", "f_Pp", "f_Q" (N,), "net_P" (S_P, N), "net_Pp" (S_Pp, N),
    optionally "net_orc" (S_orc, N)}}, in the order the bootstrap draws the sets' tasks; a
    network array may be (S, C, N) with C checkpoints (the tail mean). measures: {name:
    ([(set, weight), ...], "own" | "Pp")}, the second entry naming f_Q (the set's own f_Q, or
    f_P'). With "net_orc" (the oracle arm, P9) each measure adds G_orc = R(net_orc) - R(f_k),
    against each set's own expert f_k, with its CI and A_orc."""
    names = list(per_set)
    nets, groups = _check_inputs(per_set)
    notes = []
    for g, S in groups.items():
        if S == 1:
            notes.append(f"group {g} has one seed: its CI has no seed variance")
            warnings.warn(f"pair_summary: {notes[-1]}", UserWarning, stacklevel=2)
    err = {}
    for k in names:
        tau = per_set[k]["tau"]
        err[k] = {e: (per_set[k][e] - tau) ** 2 for e in ("f_P", "f_Pp")}
        err[k].update({e: _net_err(per_set[k][e], tau) for e in nets})
        if "net_orc" in nets:
            err[k]["f_k"] = (per_set[k]["f_Q"] - tau) ** 2
    ref = list(err[names[0]])
    point = {k: {e: float(err[k][e].mean()) for e in ref} for k in names}
    boot = {k: {e: np.empty(n_boot) for e in ref} for k in names}
    n_tasks = {k: len(per_set[k]["tau"]) for k in names}
    for b, (tasks, seeds) in enumerate(seed_task_resamples(n_tasks, groups, n_boot, seed)):
        for k in names:
            t = tasks[k]
            for e in ref:
                if e in NETS:
                    boot[k][e][b] = err[k][e][seeds[NETS[e]]][:, t].mean()
                else:
                    boot[k][e][b] = err[k][e][t].mean()
    out = {}
    for name, (items, fq) in measures.items():
        R = {e: sum(w * point[k][e] for k, w in items) for e in ref}
        Rb = {e: sum(w * boot[k][e] for k, w in items) for e in ref}
        unit = 0.0
        terms = {"A_P": 0.0, "I_P": 0.0, "A_Pp": 0.0, "I_Pp": 0.0}
        if "net_orc" in nets:
            terms.update(A_orc=0.0, I_orc=0.0)
        for k, w in items:
            d = per_set[k]
            f_q = d["f_Q"] if fq == "own" else d["f_Pp"]
            unit += w * float(np.mean((f_q - d["tau"]) ** 2))
            arms = [("P", d["f_P"]), ("Pp", d["f_Pp"])]
            if "net_orc" in nets:
                arms.append(("orc", d["f_Q"]))
            for arm, f_train in arms:
                gap = np.asarray(d[f"net_{arm}"], dtype=float) - f_train
                terms[f"A_{arm}"] += w * float(np.mean(gap**2))
                terms[f"I_{arm}"] += w * float(np.mean(2 * gap * (f_train - f_q)))
        dB, dN = R["f_P"] - R["f_Pp"], R["net_P"] - R["net_Pp"]
        dBb, dNb = Rb["f_P"] - Rb["f_Pp"], Rb["net_P"] - Rb["net_Pp"]
        r = {
            "sets": [[k, w] for k, w in items],
            "f_Q": fq,
            "unit": unit,
            **{f"R_{e}": R[e] for e in ESTIMATORS},
            "delta_B": dB,
            "delta_B_ci": percentile_ci(dBb, level),
            "delta_N": dN,
            "delta_N_ci": percentile_ci(dNb, level),
            "gap": dN - dB,
            "gap_ci": percentile_ci(dNb - dBb, level),
            "gap_over_unit": (dN - dB) / unit,
            "delta_B_over_unit": dB / unit,
            "ratio_P": R["net_P"] / R["f_P"],
            "ratio_P_ci": percentile_ci(Rb["net_P"] / Rb["f_P"], level),
            "ratio_Pp": R["net_Pp"] / R["f_Pp"],
            "ratio_Pp_ci": percentile_ci(Rb["net_Pp"] / Rb["f_Pp"], level),
            "G_P": R["net_P"] - R["f_P"],
            "G_P_ci": percentile_ci(Rb["net_P"] - Rb["f_P"], level),
            "G_P_over_unit": (R["net_P"] - R["f_P"]) / unit,
            "G_Pp": R["net_Pp"] - R["f_Pp"],
            "G_Pp_ci": percentile_ci(Rb["net_Pp"] - Rb["f_Pp"], level),
            "G_Pp_over_unit": (R["net_Pp"] - R["f_Pp"]) / unit,
            **terms,
            "capture": None,
            "capture_ci": None,
            "reason": None,
            "warnings": list(notes),
        }
        if "net_orc" in nets:
            r["R_net_orc"] = R["net_orc"]
            r["R_f_k"] = R["f_k"]
            r["G_orc"] = R["net_orc"] - R["f_k"]
            r["G_orc_ci"] = percentile_ci(Rb["net_orc"] - Rb["f_k"], level)
        reasons = []
        if r["delta_B_ci"][0] <= 0:
            reasons.append("the lower 95% limit of Delta_B is not above zero")
        if dB < DELTA_B_MIN * unit:
            reasons.append(f"Delta_B is below {DELTA_B_MIN} R(f_Q)")
        if reasons:
            r["reason"] = "capture undefined: " + "; ".join(reasons)
        else:
            r["capture"] = dN / dB
            r["capture_ci"] = percentile_ci(dNb / dBb, level)
        out[name] = r
    return out


def _reference(E, pool, prior, w=None):
    """The Bayes estimator of the prior over these pool families with weights w (None: uniform,
    as in every B1 prior)."""
    cols = [list(pool).index(k) for k in prior]
    if w is None:
        w = np.full(len(prior), 1.0 / len(prior))
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]


def pair_inputs(sets, pool, S, j, preds, weights=None):
    """(per_set, measures) of pair_summary for the pair (S, S + j) on family sets.

    preds: {"P": {set: (S_P, N) or (S_P, C, N)}, "Pp": {...}} for every set of S + j, and
    optionally "oracle": {...} (the oracle arm of P', scored against f_k). weights: None (uniform,
    B1) or {family: alpha'_k} of P' (B3's (1 - alpha, alpha)), checked by bayes_map.pair_weights. Then f_P' mixes with alpha', f_P with alpha'
    restricted to S and renormalized (P' on S proportional to P), and the measures "Pp" and "S"
    weight set k by alpha'_k. The network arms must have been trained with those weights; this
    function cannot check it (prior_summary checks B1's uniform task)."""
    S = tuple(S)
    Pp = (*S, j)
    wPp, wS, uniform = bayes_map.pair_weights(S, j, weights)
    al = {k: (1.0 / len(Pp) if uniform else float(a)) for k, a in zip(Pp, wPp)}
    per_set = {}
    for k in Pp:
        E = sets[k]
        per_set[k] = {
            "tau": E["tau"],
            "f_P": _reference(E, pool, S, None if uniform else wS),
            "f_Pp": _reference(E, pool, Pp, None if uniform else wPp),
            "f_Q": E["f"][:, list(pool).index(k)],
            "net_P": np.asarray(preds["P"][k]),
            "net_Pp": np.asarray(preds["Pp"][k]),
        }
        if "oracle" in preds:
            per_set[k]["net_orc"] = np.asarray(preds["oracle"][k])
    measures = {
        "Pp": ([(k, al[k]) for k in Pp], "Pp"),
        "Qj": ([(j, 1.0)], "own"),
        "S": ([(k, al[k]) for k in S], "own"),
    }
    return per_set, measures


def in_range(S, j, pool):
    """Whether j lies in the coordinate-wise box of the beta-prior variances of S's families
    (B-spread; the same definition as analysis/fig_b0.in_range)."""
    V = np.array([pool[k].beta_var for k in S])
    v = np.asarray(pool[j].beta_var)
    tol = 1e-12 * np.abs(V).max()
    return bool(np.all(v >= V.min(axis=0) - tol) and np.all(v <= V.max(axis=0) + tol))


# B1's registered covariates, the columns pair_features writes for them; their one definition
# for the registered H3 and O2.
REGISTERED_COVARIATES = ("K", "log_novelty", "d_rel", "spread_k2", "in_range_k2", "spread_x_in_k2")


def pair_features(sets, pool, S, j, weights=None):
    """The pair's covariates: B0's pair_row columns and the registered covariates: K, log novelty, the signed relative difficulty
    d_rel = log R_Qj(f_j) - log R_P(f_P) (R_P: P's stratified Bayes risk over S's sets), and for
    K >= 2 only spread, the in-range indicator, and their product. weights: pair_inputs'; with
    weights, pair_row and R_P (P-weighted over S's sets) use them."""
    S = tuple(S)
    _, wS, uniform = bayes_map.pair_weights(S, j, weights)
    row = bayes_map.pair_row(sets, pool, S, j, weights=None if uniform else weights)
    risks = [np.mean((_reference(sets[k], pool, S, None if uniform else wS) - sets[k]["tau"]) ** 2)
             for k in S]  # fmt: skip
    R_P = float(np.mean(risks)) if uniform else float(np.dot(wS, risks))
    K = len(S)
    big = float(K >= 2)
    inside = in_range(S, j, pool)
    sp = row["spread_S_bh"] * big
    nov = row["novelty_bh"]
    return {
        "S": list(S),
        "j": j,
        "K": K,
        "spread": row["spread_S_bh"],
        "novelty": nov,
        "log_novelty": float(np.log(nov)) if nov > 0 else -math.inf,
        "log_s_j": float(np.log(row["s_j"])),
        "log_R_fj": float(np.log(row["R_Qj_fj"])),
        "R_P_fP": R_P,
        "d_rel": float(np.log(row["R_Qj_fj"]) - np.log(R_P)),
        "K_ge2": big,
        "in_range": inside,
        "spread_k2": sp,
        "in_range_k2": float(inside) * big,
        "spread_x_in_k2": sp * float(inside) * big,
        "label_err": row["label_err"],
        "label_floor": row["label_floor"],
    }


def outcome_block(res):
    """{role: {name: {measure, key, point, ci, over_unit}}} from a pair's measures (OUTCOMES)."""
    out = {}
    for role, items in OUTCOMES.items():
        out[role] = {}
        for name, (m, key) in items.items():
            r = res[m]
            v = r[key]
            out[role][name] = {
                "measure": m,
                "key": key,
                "point": v,
                "ci": r.get(f"{key}_ci"),
                "over_unit": None if v is None else v / r["unit"],
            }
    return out


def family_pair(sets, pool, S, j, preds, n_boot=2000, seed=0, level=0.95, weights=None):
    """The pair (S, S + j) on family sets: pair_summary's measures "Pp", "Qj", "S", the pair's
    features (pair_features), and its outcomes by role (outcome_block).

    sets: {family: {tau, f, logm, beta}} (bayes_map.load_sets); preds and weights: pair_inputs'."""
    per_set, measures = pair_inputs(sets, pool, S, j, preds, weights=weights)
    out = pair_summary(per_set, measures, n_boot, seed, level)
    out["features"] = pair_features(sets, pool, S, j, weights=weights)
    out["outcomes"] = outcome_block(out)
    return out


# Regression -----------------------------------------------------------------------------------


def _label(i, r):
    return f"row {i} ({r['S']} + {r['j']})" if "S" in r and "j" in r else f"row {i}"


def _value(i, r, col):
    v = r[col]  # a missing column is a KeyError
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(
            f"{_label(i, r)} has {col} = {v!r}, not a number; every regression row needs a "
            "finite value (drop such rows first and report them)"
        ) from None
    if not math.isfinite(x):
        raise ValueError(f"{_label(i, r)} has {col} = {v!r}, not finite")
    return x


def _design_matrix(rows, outcome, covariates):
    y = np.array([_value(i, r, outcome) for i, r in enumerate(rows)])
    cols = [[_value(i, r, c) for i, r in enumerate(rows)] for c in covariates]
    return np.column_stack([np.ones(len(rows)), *cols]), y


def regression(rows, outcome, covariates):
    """OLS of rows[i][outcome] on an intercept and rows[i][c] for c in covariates.

    No default model: B1's is pre-registered. Returns {coef, se, n, r2}; se from the usual OLS covariance. The registered CIs come from
    joint_regression (the joint bootstrap) instead. A row whose outcome or covariate is missing
    (None) or not finite is a ValueError that names it (capture is None where undefined)."""
    X, y = _design_matrix(rows, outcome, covariates)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    names = ["intercept", *covariates]
    return {
        "outcome": outcome,
        "coef": {n: float(b) for n, b in zip(names, beta, strict=True)},
        "se": {n: float(np.sqrt(v)) for n, v in zip(names, np.diag(cov), strict=True)},
        "n": len(y),
        "r2": float(1 - resid @ resid / np.sum((y - y.mean()) ** 2)),
    }


def joint_regression(rows, outcome, covariates, draws, level=0.95):
    """The regression refitted on every joint-bootstrap resample of the outcome.

    rows: one per pair (point outcome and covariates); draws: (n_pairs, B) resampled outcomes in
    the same order (outcome_draws). The covariates are fixed (conditional on the design).
    Returns the OLS coefficients, percentile CIs, and one-sided bootstrap p-values."""
    X, y = _design_matrix(rows, outcome, covariates)
    draws = np.asarray(draws, dtype=float)
    if draws.shape[0] != len(rows):
        raise ValueError(f"draws has {draws.shape[0]} rows for {len(rows)} pairs")
    pinv = np.linalg.pinv(X)
    beta = pinv @ y
    bd = pinv @ draws
    names = ["intercept", *covariates]
    return {
        "outcome": outcome,
        "coef": {n: float(b) for n, b in zip(names, beta, strict=True)},
        "ci": {n: percentile_ci(bd[i], level) for i, n in enumerate(names)},
        "p_greater": {n: stats.one_sided_p(bd[i], side="greater") for i, n in enumerate(names)},
        "p_less": {n: stats.one_sided_p(bd[i], side="less") for i, n in enumerate(names)},
        "n": len(rows),
        "n_boot": draws.shape[1],
        "level": level,
    }


def cluster_regression(rows, outcome, covariates, cluster="j", n_boot=2000, seed=0, level=0.95):
    """The cluster bootstrap alternative: whole clusters of pairs (by default all pairs with the
    same added family j) resampled with replacement and the OLS refitted with their counts as
    weights. It targets between-pair heterogeneity shared within a cluster, which the joint
    bootstrap (conditional on the design) does not."""
    X, y = _design_matrix(rows, outcome, covariates)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    keys = [r[cluster] for r in rows]
    bd = []
    for w in stats.cluster_weights(keys, n_boot, seed):
        sw = np.sqrt(w)
        bd.append(np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0])
    bd = np.array(bd).T
    names = ["intercept", *covariates]
    return {
        "outcome": outcome,
        "cluster": cluster,
        "coef": {n: float(b) for n, b in zip(names, beta, strict=True)},
        "ci": {n: percentile_ci(bd[i], level) for i, n in enumerate(names)},
        "n": len(rows),
        "n_clusters": len(set(keys)),
        "n_boot": n_boot,
        "level": level,
    }


# Joint bootstrap ------------------------------------------------------------------------------


def _pair_name(p):
    return f"{'+'.join(p['S'])} + {p['j']}"


def _arm_groups(pair):
    """{arm: the name of the arm's runs}: the pair's "groups" if given (the run folder names, e.g.
    a B1 prior in bank order or a B2 arm "b2/<pair>/<arm>"), else the priors' "+" names."""
    return pair.get("groups") or {"P": "+".join(pair["S"]),
                                  "Pp": "+".join((*pair["S"], pair["j"]))}  # fmt: skip


def _draw_groups(pair):
    """{arm: the seed group of the arm's runs in independent mode}: the pair's "draw_groups" if
    given (B2: both arms of a pair, one seed trajectory up to S, share one draw), else the arms'
    run names (_arm_groups)."""
    return pair.get("draw_groups") or _arm_groups(pair)


def _seed_rows(pair, seeds, dropped=None):
    """{arm: row positions of the arm's runs in the order of seeds, without dropped runs}.
    dropped: {prior name: set of seeds} (joint_bootstrap's drop_runs)."""
    dropped = dropped or {}
    priors = _arm_groups(pair)
    rows = {}
    for arm in ("P", "Pp"):
        got = [int(s) for s in pair["seeds"][arm]]
        if sorted(got) != sorted(seeds):
            raise ValueError(
                f"pair {_pair_name(pair)}: arm {arm} has seeds {got}, not the shared seed list "
                f"{list(seeds)}"
            )
        gone = dropped.get(priors[arm], set())
        rows[arm] = [got.index(s) for s in seeds if s not in gone]
        if not rows[arm]:
            raise ValueError(
                f"pair {_pair_name(pair)}: prior {priors[arm]} has no run left after drop_runs"
            )
    return rows


def _dropped(drop_runs, seeds):
    """{prior name: set of seeds} from drop_runs [(prior, seed)], prior a tuple or "+" name."""
    out = {}
    for prior, s in drop_runs or ():
        name = prior if isinstance(prior, str) else "+".join(prior)
        if int(s) not in seeds:
            raise ValueError(f"drop_runs names seed {s} of {name}, not in the seed list {seeds}")
        out.setdefault(name, set()).add(int(s))
    return out


def _risk_keys(R):
    return {
        "delta_B": R["f_P"] - R["f_Pp"],
        "delta_N": R["net_P"] - R["net_Pp"],
        "gap": R["net_P"] - R["net_Pp"] - R["f_P"] + R["f_Pp"],
        "G_P": R["net_P"] - R["f_P"],
        "G_Pp": R["net_Pp"] - R["f_Pp"],
    }


SEED_MODES = ("shared", "independent")


def joint_bootstrap(
    pairs,
    seeds,
    n_boot=2000,
    seed=0,
    chunk=100,
    seed_mode="shared",
    drop_runs=None,
    singletons=None,
):
    """Joint seed x task bootstrap of every pair, conditional on the bank and the design.

    pairs: [{"S", "j", "per_set", "measures", "seeds": {"P": [...], "Pp": [...]}}] (per_set and
    measures as pair_inputs gives them); seeds: the seed numbers every prior shares. Each
    resample draws one task-index vector per family set (shared by every pair that scores it)
    and seed positions (stats.joint_count_draws):
    - seed_mode "shared" (the default): one vector for all priors, so every
      prior's run with a given seed number is drawn together. Right when a seed number moves
      different priors' networks alike (common initialization and base draws); then there are
      only len(seeds) independent seed draws in the whole analysis;
    - "independent": one vector per prior (the same prior in two pairs gets the same draw).
      Right when the seed effects of different priors are independent; then the seed component
      pools over priors.
    drop_runs (rule 1.4's sensitivity analysis): runs
    [(prior, seed)] to remove, prior a tuple of families or their "+" name. A prior with runs
    removed keeps its stable runs and is drawn as its own seed group of their number (in shared
    mode too: its seed numbers no longer cover the shared list, so it leaves the shared draw);
    every other prior is drawn as without drop_runs. A prior left with one run has no seed
    component (its seed term is zero, so the seed correction does not apply; listed in
    single_seed_priors), and a prior left with none is refused.
    A pair may carry "groups": {"P": name, "Pp": name}, the names of its arms' runs (default: the
    priors' "+" names, in the order (S, j)). The names key the seed groups in independent mode and
    drop_runs, so two pairs that name the same runs share their draws: prior_summary passes the run
    folder names (B1's priors in bank order), b2_summary each B2 arm's own name. A pair may also
    carry "draw_groups": {"P": group, "Pp": group}, the arms' seed groups in independent mode
    when they differ from the names (b2_pair_input: both arms of a B2 pair draw the pair's group);
    drop_runs is always keyed by the names.
    singletons (singleton_input): [{"j", "tau", "f_j",
    "net", "seeds"}], the singleton prior {j}'s runs on fam_j with its expert f_j. Each is
    resampled with the same task indices of fam_j and the same seed draw as the pairs (its group is
    "j", the name of its runs, so in independent mode it shares the draw of every pair whose parent
    is {j}); its excess E_j(alone) = R_j(net_{j}) - R_j(f_j) is returned under "singletons" with
    the unit R_j(f_j). In shared mode the pairs' draws do not change with singletons; in
    independent mode a singleton that is no pair's arm adds a seed group, which moves the later
    resamples of the stream (a valid bootstrap either way; the registered analysis is one call).
    Which seed mode holds is measured by seed_correlation. On synthetic data with 3 seeds (200
    replications) the corrected 95% CIs covered 0.82 and 0.805 in shared mode (shared and
    independent seed effects), and 0.88 and 0.91 in independent mode: neither reaches 0.95 at 3
    seeds. seed_rule_from_f12 picks the mode from the measured correlation.
    Returns {"families", "seeds", "seed_mode", "n_boot", "dropped_runs", "seed_groups" {group:
    size}, "single_seed_priors", "pairs": [{"S", "j", "point": {m:
    {key}}, "unit": {m}, "joint": {m: {key: (B,)}}, "corrected": {m: {key: (B,)}}}]} for key in
    JOINT_KEYS. Squared errors are cached per array, so pairs that share a prior's predictions
    (the same array objects) share the work."""
    if seed_mode not in SEED_MODES:
        raise ValueError(f"seed_mode must be one of {SEED_MODES}, not {seed_mode!r}")
    seeds = [int(s) for s in seeds]
    if len(seeds) < 2:
        raise ValueError("the joint bootstrap needs at least two seeds (the seed correction)")
    n_seeds = len(seeds)
    dropped = _dropped(drop_runs, seeds)
    singletons = list(singletons or ())
    tau = {}
    for p in pairs:
        for k, d in p["per_set"].items():
            if k not in tau:
                tau[k] = d["tau"]
            elif not np.array_equal(tau[k], d["tau"]):
                raise ValueError(
                    f"pair {_pair_name(p)}: set {k} holds other tasks than another pair's set of "
                    "the same family"
                )
    for sg in singletons:
        k = sg["j"]
        if k not in tau:
            tau[k] = sg["tau"]
        elif not np.array_equal(tau[k], sg["tau"]):
            raise ValueError(f"singleton {k}: its set holds other tasks than a pair's set {k}")
    families = sorted(tau)
    n_tasks = {k: len(tau[k]) for k in families}
    errs = {}

    def vec(arr, k):
        key = ("f", k, id(arr))
        if key not in errs:
            errs[key] = (np.asarray(arr, dtype=float) - tau[k]) ** 2
        return key

    def net(arr, k, rows, name, draw=None):
        if name in dropped:
            group = name  # a prior with removed runs: its stable runs are their own seed group
        else:
            group = "seeds" if seed_mode == "shared" else (draw or name)
        key = ("n", k, id(arr), tuple(rows), group)
        if key not in errs:
            errs[key] = _net_err(arr, tau[k])[rows]
        return key

    plan, out = [], []
    for p in pairs:
        rows = _seed_rows(p, seeds, dropped)
        names, draws = _arm_groups(p), _draw_groups(p)
        keys = {
            k: {
                "f_P": vec(d["f_P"], k),
                "f_Pp": vec(d["f_Pp"], k),
                "net_P": net(d["net_P"], k, rows["P"], names["P"], draws["P"]),
                "net_Pp": net(d["net_Pp"], k, rows["Pp"], names["Pp"], draws["Pp"]),
            }
            for k, d in p["per_set"].items()
        }
        unit, point = {}, {}
        for m, (items, fq) in p["measures"].items():
            u = 0.0
            for k, w in items:
                f_q = p["per_set"][k]["f_Q"] if fq == "own" else p["per_set"][k]["f_Pp"]
                u += w * float(np.mean((f_q - tau[k]) ** 2))
            unit[m] = u
            R = {e: sum(w * float(errs[keys[k][e]].mean()) for k, w in items) for e in ESTIMATORS}
            point[m] = _risk_keys(R)
        plan.append((p, keys))
        empty = {m: {key: [] for key in JOINT_KEYS} for m in p["measures"]}
        out.append({"S": list(p["S"]), "j": p["j"], "point": point, "unit": unit,
                    "joint": empty, "corrected": json.loads(json.dumps(empty))})  # fmt: skip

    splan, sout = [], []
    for sg in singletons:
        k = sg["j"]
        got = [int(x) for x in sg["seeds"]]
        if sorted(got) != sorted(seeds):
            raise ValueError(f"singleton {k} has seeds {got}, not the shared seed list {seeds}")
        gone = dropped.get(k, set())
        rows = [got.index(x) for x in seeds if x not in gone]
        if not rows:
            raise ValueError(f"singleton {k} has no run left after drop_runs")
        kn, kf = net(sg["net"], k, rows, k), vec(sg["f_j"], k)
        unit = float(errs[kf].mean())
        splan.append((kn, kf))
        sout.append({"j": k, "point": float(errs[kn].mean()) - unit, "unit": unit,
                     "joint": [], "corrected": []})  # fmt: skip

    groups = {"seeds": n_seeds} if seed_mode == "shared" else {}
    for key in errs:
        if key[0] == "n" and key[4] not in groups:
            groups[key[4]] = errs[key].shape[0]
    for counts, sc in stats.joint_count_draws(n_tasks, groups, n_boot, seed, chunk):
        cache = {}
        for key, e in errs.items():
            C = counts[key[1]]
            if key[0] == "f":
                v = e @ C / C.shape[0]
                cache[key] = (v, v)  # (joint, corrected): no seed term
            else:
                M = e @ C / C.shape[0]  # (S_g, b): each run's risk on the resampled tasks
                g, n_g = sc[key[4]], e.shape[0]
                joint = (M * g).sum(axis=0) / n_g
                seed_only = (e.mean(axis=1)[:, None] * g).sum(axis=0) / n_g
                pt = e.mean()
                # the S/(S - 1) seed correction (stats.seed_corrected) per estimator; with one
                # run the seed term is zero and the factor does not apply
                c = np.sqrt(n_g / (n_g - 1)) if n_g > 1 else 1.0
                cache[key] = (joint, pt + c * (seed_only - pt) + (M.mean(axis=0) - pt))
        for (p, keys), o in zip(plan, out, strict=True):
            for m, (items, _) in p["measures"].items():
                joint, corrected = (
                    _risk_keys({e: sum(w * cache[keys[k][e]][i] for k, w in items)
                                for e in ESTIMATORS})
                    for i in range(2)
                )  # fmt: skip
                for key in JOINT_KEYS:
                    o["joint"][m][key].append(joint[key])
                    o["corrected"][m][key].append(corrected[key])
        for (kn, kf), o in zip(splan, sout, strict=True):
            for i, kind in enumerate(("joint", "corrected")):
                o[kind].append(cache[kn][i] - cache[kf][i])
    for o in sout:
        for kind in ("joint", "corrected"):
            o[kind] = np.concatenate(o[kind])
    for o in out:
        for kind in ("joint", "corrected"):
            for m in o[kind]:
                for key in JOINT_KEYS:
                    o[kind][m][key] = np.concatenate(o[kind][m][key])
    single = sorted(g for g, n in groups.items() if g != "seeds" and n == 1)
    return {"families": families, "seeds": seeds, "seed_mode": seed_mode, "n_boot": n_boot,
            "dropped_runs": [f"{p}/seed{s}" for p in sorted(dropped) for s in sorted(dropped[p])],
            "seed_groups": groups, "single_seed_priors": single, "pairs": out,
            "singletons": sout}  # fmt: skip


def _parse_outcome(outcome):
    m, _, key = outcome.partition(".")
    scaled = key.endswith("_over_unit")
    base = key.removesuffix("_over_unit")
    if base not in JOINT_KEYS:
        raise ValueError(
            f"outcome {outcome!r}: the joint bootstrap gives {JOINT_KEYS} (optionally "
            "_over_unit) on a measure, e.g. 'Qj.G_Pp_over_unit'"
        )
    return m, base, scaled


def outcome_draws(J, outcome, kind="joint"):
    """(points (n_pairs,), draws (n_pairs, B)) of "measure.key" or "measure.key_over_unit" from
    joint_bootstrap; _over_unit divides by the measure's point unit R(f_Q) (a fixed scale)."""
    m, key, scaled = _parse_outcome(outcome)
    pts, draws = [], []
    for o in J["pairs"]:
        u = o["unit"][m] if scaled else 1.0
        pts.append(o["point"][m][key] / u)
        draws.append(o[kind][m][key] / u)
    return np.array(pts), np.array(draws)


def pooled_tost(J, outcome, mask, margin, alpha=0.05, kind="joint"):
    """H2's equivalence test on one measure: the mean over the selected pairs (mask) of the
    outcome in units of R(f_Q), with two one-sided tests at the margin (stats.tost)."""
    if not outcome.endswith("_over_unit"):
        outcome += "_over_unit"
    pts, draws = outcome_draws(J, outcome, kind)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("no pair is selected for the equivalence test")
    r = stats.tost(pts[mask].mean(), draws[mask].mean(axis=0), margin, alpha)
    return {"outcome": outcome, "n_pairs": int(mask.sum()), "kind": kind, **r}


def pair_contrast(J, a, b, outcome, kind="joint", level=0.95):
    """A named contrast of two analysed pairs (e.g. (S, V4e1.6) against (V4e1.6, S)): outcome(a) - outcome(b) on the same joint resamples, so the sets and priors the
    two pairs share enter both sides. a, b: (S, j). Returns the point, the percentile CI and the
    two one-sided bootstrap p-values."""
    pts, draws = outcome_draws(J, outcome, kind)
    index = {(tuple(o["S"]), o["j"]): i for i, o in enumerate(J["pairs"])}
    rows = []
    for S, j in (a, b):
        key = (tuple(S), j)
        if key not in index:
            raise ValueError(f"{_pair_name({'S': S, 'j': j})} is not in the analysed pairs")
        rows.append(index[key])
    d = draws[rows[0]] - draws[rows[1]]
    return {
        "a": ["+".join(a[0]), a[1]],
        "b": ["+".join(b[0]), b[1]],
        "outcome": outcome,
        "kind": kind,
        "point": float(pts[rows[0]] - pts[rows[1]]),
        "ci": percentile_ci(d, level),
        "p_greater": stats.one_sided_p(d, side="greater"),
        "p_less": stats.one_sided_p(d, side="less"),
    }


# Rule 1.4 for family runs, the tail, and the seed diagnostics ----------------------------------


def run_stability(run_dir, families):
    """Rule 1.4 for a family run: on each of its own family sets and on the
    stratified risk, the final ratio against the median of the five curve points before it
    (pilot.stability; None with fewer). Out-of-prior sets are not checked. Unstable runs are
    reported, never dropped."""
    rd = Path(run_dir)
    summ = json.loads((rd / "eval_summary.json").read_text())
    done = summ["steps_done"]
    has_curve = (rd / "eval_curve.jsonl").exists()
    per_set, flags = {}, []
    finals = {f"fam_{k}": summ["eval"][f"fam_{k}"]["ratio_P"] for k in families}
    finals["stratified"] = summ["eval"]["stratified"]["ratio"]
    for name, final in finals.items():
        rows = _curve(rd, name) if has_curve else {}
        earlier = [rows[s]["ratio"] for s in sorted(rows) if s < done]
        st = per_set[name] = stability(final, earlier)
        if st and st["unstable"]:
            flags.append(
                f"{name}: final ratio {final:.3f} >= 1.2 x median {st['median_previous']:.3f}"
            )
    return {"per_set": per_set, "unstable": bool(flags), "flags": flags}


def tail_steps(rows, steps_done, eval_every, n=TAIL_POINTS, require_final=False):
    """The last n curve steps at or before steps_done; the last must be within one eval
    interval of steps_done. With require_final the last must be steps_done itself: the
    registered reading for B1, where a cell with eval.curve_sets has the final step added to
    its curve, so the tail is 105,000, 107,500 and 109,375. A
    trainer without that change ends the curve at 107,500 (109,375 is not a multiple of 2,500),
    and the tail is then 102,500, 105,000 and 107,500."""
    if require_final and steps_done not in rows:
        raise ValueError(f"the final step {steps_done} is not a curve point (require_final)")
    steps = sorted(s for s in rows if s <= steps_done)
    if len(steps) < n:
        word = {3: "three"}.get(n, str(n))
        raise ValueError(
            f"the network outcome needs the last {word} curve points; found {len(steps)}"
        )
    if steps[-1] <= steps_done - eval_every:
        raise ValueError(
            f"the last curve point (step {steps[-1]}) is not within one eval interval "
            f"({eval_every}) of steps_done = {steps_done}"
        )
    return steps[-n:]


def seed_correlation(net_P, net_Pp, f_P, f_Pp, tau):
    """How the two arms' networks of one seed number co-vary: the mean task
    correlation of their residuals net - f for the same seed and for different seeds, and the
    correlation of their per-seed risks. A positive same-seed correlation means independent seed
    resampling of the two arms is conservative for Delta_N."""
    net_P, net_Pp = np.asarray(net_P), np.asarray(net_Pp)
    rP, rPp = net_P - f_P, net_Pp - f_Pp
    m = min(len(rP), len(rPp))

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    same = [corr(rP[s], rPp[s]) for s in range(m)]
    diff = [corr(rP[s], rPp[t]) for s in range(len(rP)) for t in range(len(rPp)) if s != t]
    risk_P = [float(np.mean((x - tau) ** 2)) for x in net_P]
    risk_Pp = [float(np.mean((x - tau) ** 2)) for x in net_Pp]
    return {
        "same_seed": float(np.mean(same)),
        "different_seed": float(np.mean(diff)) if diff else None,
        "risk_P": risk_P,
        "risk_Pp": risk_Pp,
        "final_risk_corr": corr(risk_P[:m], risk_Pp[:m]) if m >= 3 else None,
    }


def per_seed_curves(runs_dir, evalset):
    """Per seed of a run folder: the curve ratio by step, the steps flagged by rule 1.4's test
    against the five points before (spikes), the final curve ratio, and the mean of the last
    three (whether a spike belongs to one seed; the per-seed spread for power)."""
    out = {}
    for rd in sorted(Path(runs_dir).glob("seed*"), key=lambda p: int(p.name[4:])):
        rows = _curve(rd, evalset)
        steps = sorted(rows)
        ratios = [rows[s]["ratio"] for s in steps]
        spikes = []
        for i, s in enumerate(steps):
            st = stability(ratios[i], ratios[:i])
            if st and st["unstable"]:
                spikes.append(s)
        out[rd.name] = {
            "ratio": {str(s): r for s, r in zip(steps, ratios, strict=True)},
            "spikes": spikes,
            "final": ratios[-1] if ratios else None,
            "tail3_mean": float(np.mean(ratios[-TAIL_POINTS:])) if ratios else None,
        }
    return out


# Registered analysis choices -------------------------------------------------------------------
#
# The family term of B1's regression; H2's expected half-width; the seed rule from the measured
# same-seed correlation; H2's sign reading on single-twin near pairs; the named descriptive
# contrast; H4: the share r from B2's runs and the deadline.

FAMILY_TERMS = ("singleton", "fixed_effect", "none")
OFFSET = "E_j(K) - E_j(alone)"  # the primary family term


def singleton_input(sets, pool, j, net, seeds):
    """joint_bootstrap's singleton entry for the prior {j}: its runs' predictions on fam_j
    ((S, N) or (S, C, N)) and the family expert f_j, its Bayes estimator."""
    E = sets[j]
    return {"j": j, "tau": E["tau"], "f_j": E["f"][:, list(pool).index(j)],
            "net": np.asarray(net), "seeds": [int(s) for s in seeds]}  # fmt: skip


def singleton_offset_draws(J, outcome="Qj.G_Pp_over_unit", kind="joint"):
    """(points, draws) of the offset outcome E_j(K) - E_j(alone): the pair's E_j (on "Qj",
    key G_Pp, absolute or _over_unit) minus the singleton {j}'s excess on the same set, in the same
    units (the "Qj" unit is R_j(f_j), the singleton's unit) and on the same joint resamples."""
    m, key, scaled = _parse_outcome(outcome)
    if (m, key) != ("Qj", "G_Pp"):
        raise ValueError(f"the singleton offset is defined for E_j ('Qj.G_Pp'), not {outcome!r}")
    by = {s["j"]: s for s in J.get("singletons", [])}
    missing = sorted({o["j"] for o in J["pairs"]} - set(by))
    if missing:
        raise ValueError(f"no singleton runs for {', '.join(missing)} (the offset needs {{j}})")
    pts, draws = outcome_draws(J, outcome, kind)
    off_p, off_d = [], []
    for o in J["pairs"]:
        s = by[o["j"]]
        if not math.isclose(s["unit"], o["unit"]["Qj"], rel_tol=1e-9):
            raise ValueError(f"singleton {o['j']}'s unit differs from the pair's Q_j unit")
        u = s["unit"] if scaled else 1.0
        off_p.append(s["point"] / u)
        off_d.append(s[kind] / u)
    return pts - np.array(off_p), draws - np.array(off_d)


def family_dummies(rows, key="j"):
    """(rows with one indicator column fe_<family> per added family but the first in sorted
    order, the indicator names, the reference family): the family fixed effect."""
    fams = sorted({r[key] for r in rows})
    names = [f"fe_{f}" for f in fams[1:]]
    out = [{**r, **{f"fe_{f}": float(r[key] == f) for f in fams[1:]}} for r in rows]
    return out, names, fams[0]


def family_term_fit(J, features, outcome, covariates, family_term, kind="joint", level=0.95):
    """B1's regression with a family term, refitted on the joint draws.

    - "singleton" (primary for E_j): y - offset, offset = E_j(alone) of the singleton prior {j}
      (singleton_offset_draws), with coefficient 1, on the registered covariates;
    - "fixed_effect" (sensitivity): y on the covariates and one indicator per added family j but
      the first (family_dummies); the offset is constant within j, so this fit's slopes are the
      same with or without it;
    - "none": the registered covariates alone, without a family term.
    features: one dict per pair of J (pair_features), in J's order. Every fit reports its design
    matrix's rank, n_params and rank_deficient: a rank-deficient fit's
    coefficients are minimum-norm, not identified."""
    if family_term not in FAMILY_TERMS:
        raise ValueError(f"family_term must be one of {FAMILY_TERMS}, not {family_term!r}")
    if family_term == "singleton":
        pts, draws = singleton_offset_draws(J, outcome, kind)
    else:
        pts, draws = outcome_draws(J, outcome, kind)
    rows = [{**f, outcome: v} for f, v in zip(features, pts, strict=True)]
    cov, extra = list(covariates), {}
    if family_term == "fixed_effect":
        rows, names, ref = family_dummies(rows)
        cov += names
        extra = {"fixed_effects": names, "reference_family": ref}
    X, _ = _design_matrix(rows, outcome, cov)
    rank = int(np.linalg.matrix_rank(X))
    extra.update(rank=rank, n_params=X.shape[1], rank_deficient=rank < X.shape[1])
    if rank < X.shape[1]:
        warnings.warn(f"family_term_fit: the {family_term!r} design is rank deficient ({rank} of "
                      f"{X.shape[1]}); its coefficients are minimum-norm, not identified",
                      UserWarning, stacklevel=2)  # fmt: skip
    fit = joint_regression(rows, outcome, cov, draws, level)
    out = {"family_term": family_term, "kind": kind, **fit, **extra}
    if family_term == "singleton":
        out["offset"] = (f"{OFFSET}: the singleton prior {{j}}'s excess on fam_j subtracted with "
                         "coefficient 1, resampled with the pairs (same seed draw, same tasks)")  # fmt: skip
    return out


# The seed rule ---------------------------------------------------------------------------------

SEED_RULE_THRESHOLD = 0.05
SEED_RULE_COVERAGE = {
    "shared": "synthetic coverage of the nominal 95% interval at three seeds, shared draw, "
    "corrected: 0.80 to 0.82",
    "independent": "synthetic coverage of the nominal 95% interval at three seeds, one draw per "
    "prior, corrected: 0.88 to 0.91",
}


def seed_rule_from_f12(src, threshold=SEED_RULE_THRESHOLD):
    """The seed inference from the measured same-seed correlation of the pilot's runs
    (pilot_seed_correlation's {"<set>/L<depth>": {"same_seed", "different_seed"}}).

    If the same-seed residual correlation exceeds the different-seed one by at least threshold in
    the median over the cells, seed_mode "shared" with ci "corrected"; otherwise "independent"
    with the ci key that covers better in that mode on synthetic data, "corrected" (0.88 to 0.91
    against 0.82 to 0.83 plain). The 0.05 threshold separates a correlation near zero from a
    positive one."""
    data = src if isinstance(src, dict) else json.loads(Path(src).read_text())
    if not data:
        raise ValueError("the seed-correlation check's output has no cell")
    diffs = {}
    for cell, r in data.items():
        if r.get("same_seed") is None or r.get("different_seed") is None:
            raise ValueError(f"seed-correlation cell {cell} lacks same_seed or different_seed")
        diffs[cell] = float(r["same_seed"]) - float(r["different_seed"])
    med = float(np.median(list(diffs.values())))
    mode = "shared" if med >= threshold - 1e-12 else "independent"
    return {
        "seed_mode": mode,
        "ci": "corrected",
        "median_diff": med,
        "threshold": threshold,
        "n_cells": len(diffs),
        "diffs": diffs,
        "rule": "seed_mode shared (ci corrected) if median over the seed-correlation check's cells "
        "of same_seed - different_seed >= threshold, else independent (ci corrected)",
        "label": "an operationalization of 'near zero vs positive' (the 0.05 threshold)",
        "coverage": SEED_RULE_COVERAGE[mode],
    }


# H2's expected half-width ---------------------------------------------------------------------

# H2's registered TOST margin, +/- 0.1 R(f_Q) on each measure. The one value:
# scripts/prior_summary.py refuses a spec whose h2.margin differs, and the power rule compares
# its half-width with it.
H2_MARGIN = 0.1
# The power rule's deciding tau: the between-pair SD cannot be estimated before the network runs,
# so the rule reads the half-width at tau = 0; tau = 0.1 R and 0.2 R are reported beside it.
H2_POWER_DECISION_TAU = 0.0


def h2_seed_term(Ks, a, p, n_seeds=3):
    """The seed term of H2's pooled statistic: the mean over the near pairs of the per-run SD
    a (K + 1)^p (in units of the measure's R), divided by sqrt(n_seeds). Seeds are shared by every
    prior, so the pairs' seed terms add up rather than average out."""
    Ks = np.asarray(Ks, dtype=float)
    if not len(Ks):
        return math.inf
    return float(np.mean(a * (Ks + 1) ** p) / math.sqrt(n_seeds))


def h2_half_width(Ks, a, p, tau, n_seeds=3, alpha=0.05):
    """The expected (1 - 2 alpha) half-width of H2's pooled statistic: z_{1 - alpha}
    sqrt(seed^2 + tau^2 / n), seed = h2_seed_term, tau the between-pair SD, n = len(Ks)."""
    from statistics import NormalDist

    if not len(Ks):
        return math.inf
    z = NormalDist().inv_cdf(1 - alpha)
    seed = h2_seed_term(Ks, a, p, n_seeds)
    return float(z * math.sqrt(seed**2 + tau**2 / len(Ks)))


def h2_power(Ks, models, taus, margin=H2_MARGIN, n_seeds=3, alpha=0.05):
    """H2's power rule: the expected 90% half-width per measure at the design's realized K mix of
    near pairs (Ks), with per-run SDs a (K + 1)^p per measure (models: {measure: {"a", "p"}},
    from measured per-seed spreads) and between-pair SDs taus. H2 is recorded as exploratory,
    before the network outcomes are read, if a half-width exceeds the margin on any measure (H2
    needs equivalence on every measure). h2_exploratory gives that reading per tau; "decision" is
    the registered one, at tau = H2_POWER_DECISION_TAU, so taus must include it."""
    if not any(float(t) == H2_POWER_DECISION_TAU for t in taus):
        raise ValueError(f"taus {list(taus)} lack tau = 0, the value the registered power rule "
                         "reads")  # fmt: skip
    Ks = [int(k) for k in Ks]
    tk = {t: f"{t:g}" for t in taus}
    by = {}
    for m, sd in models.items():
        hw = {tk[t]: h2_half_width(Ks, sd["a"], sd["p"], t, n_seeds, alpha) for t in taus}
        by[m] = {"a": sd["a"], "p": sd["p"], "seed_term": h2_seed_term(Ks, sd["a"], sd["p"], n_seeds),
                 "half_width": hw, "exceeds_margin": {t: bool(v > margin) for t, v in hw.items()}}  # fmt: skip
    explo = {tk[t]: (not Ks) or any(b["exceeds_margin"][tk[t]] for b in by.values()) for t in taus}
    dk = tk[next(t for t in taus if float(t) == H2_POWER_DECISION_TAU)]
    return {
        "decision": {
            "tau": dk,
            "h2_exploratory": explo[dk],
            "rule": "the registered reading at tau = 0: H2 is exploratory if the half-width exceeds "
            "the margin on at least one measure",
        },
        "n_near": len(Ks),
        "K_mix": {str(k): Ks.count(k) for k in sorted(set(Ks))},
        "n_seeds": n_seeds,
        "level": 1 - 2 * alpha,
        "margin": margin,
        "taus": [tk[t] for t in taus],
        "by_measure": by,
        "h2_exploratory": explo,
        "rule": "H2 is recorded as exploratory before any B1 data if the expected 90% half-width of "
        "its pooled statistic exceeds the 0.1 R margin",
    }


# H2's sign reading ----------------------------------------------------------------------------

SINGLE_TWIN_MAX = 0.2  # novelty_bh below this: j is a near-copy of one parent family
T1_ANCHOR = 0.0428  # C/(N0 R) at the T1 anchor


def sharing_model_prediction(model, measure, K, c=T1_ANCHOR):
    """gap / unit predicted by the two parameter-sharing models with equal constants, in units of
    R; c = C/(N0 R)."""
    if model == "separate":
        return -c
    if model != "shared":
        raise ValueError(f"model must be 'shared' or 'separate', not {model!r}")
    return {"Pp": 0.0, "Qj": (K - 1) / 2 * c, "S": -(K - 1) / (2 * K) * c}[measure]


def _pname(o):
    return ["+".join(o["S"]), o["j"]]


def h2_sign_reading(J, features, near, measures, kind="joint", c=T1_ANCHOR, level=0.95):
    """The sign of H2's gap read against the two sharing models only on single-twin near pairs (novelty_bh <
    SINGLE_TWIN_MAX); the other near pairs are jointly covered and get no model prediction. Per
    measure, the pooled point and percentile interval of gap / unit by K = 1 and K >= 2, the mean
    of the models' predictions over the group's pairs, and whether each prediction lies inside
    the interval. Not part of the confirmatory test. Also the per-K point estimates on Q_j over
    every near pair."""
    near = np.asarray(near, dtype=bool)
    nov = np.array([f["novelty"] for f in features], dtype=float)
    Ks = np.array([f["K"] for f in features])
    twin = near & (nov < SINGLE_TWIN_MAX)
    out = {
        "role": "sign reading: descriptive, not part of the confirmatory test",
        "single_twin_max": SINGLE_TWIN_MAX,
        "anchor_c": c,
        "single_twin_pairs": [_pname(o) for o, t in zip(J["pairs"], twin) if t],
        "jointly_covered_pairs": [
            _pname(o) for o, n, t in zip(J["pairs"], near, twin) if n and not t
        ],
        "by_group": {},
    }
    for g, sel in (("K=1", twin & (Ks == 1)), ("K>=2", twin & (Ks >= 2))):
        out["by_group"][g] = {}
        for m in measures:
            pts, draws = outcome_draws(J, f"{m}.gap_over_unit", kind)
            r = {"n_pairs": int(sel.sum())}
            if sel.any():
                d = draws[sel].mean(axis=0)
                ci = percentile_ci(d, level)
                pred = {mod: float(np.mean([sharing_model_prediction(mod, m, int(k), c)
                                            for k in Ks[sel]]))
                        for mod in ("shared", "separate")}  # fmt: skip
                r.update(
                    point=float(pts[sel].mean()),
                    ci=ci,
                    predictions=pred,
                    inside_ci={mod: bool(ci[0] <= v <= ci[1]) for mod, v in pred.items()},
                )
            out["by_group"][g][m] = r
    pts, _ = outcome_draws(J, "Qj.gap_over_unit", kind)
    out["per_K_Qj_all_near"] = {str(k): float(pts[near & (Ks == k)].mean())
                                for k in sorted(set(Ks[near].tolist()))}  # fmt: skip
    return out


# The named descriptive contrast ---------------------------------------------------------------

# ({S}, V4e1.6) and ({V4e1.6}, S) are forced into B1's design and their contrast is a named descriptive result, not in the Holm family. The
# pairs are defined once, in b1_design.NAMED_DESCRIPTIVE_PAIRS; make_b1_configs.py writes them into
# design.json (named_descriptive_pairs), and prior_summary.py passes them here.
NAMED_CONTRAST_OUTCOMES = ("Qj.G_Pp_over_unit", "Pp.gap_over_unit", "Qj.gap_over_unit",
                           "S.gap_over_unit", "Pp.delta_B_over_unit")  # fmt: skip


def named_descriptive_contrasts(J, pairs, kind="joint", level=0.95):
    """pair_contrast of the two named pairs ((S_a, j_a), (S_b, j_b)), from design.json's
    named_descriptive_pairs (b1_design.NAMED_DESCRIPTIVE_PAIRS: ({S}, V4e1.6) against
    ({V4e1.6}, S)), on the joint draws, for each of NAMED_CONTRAST_OUTCOMES (the primary E_j,
    H2's gaps, and the Bayes gain on P'), when both pairs are analysed."""
    a, b = ((tuple(S), j) for S, j in pairs)
    have = {(tuple(o["S"]), o["j"]) for o in J["pairs"]}
    name = f"{'+'.join(a[0])} + {a[1]} vs {'+'.join(b[0])} + {b[1]}"
    base = {"name": name, "a": ["+".join(a[0]), a[1]], "b": ["+".join(b[0]), b[1]],
            "role": "named descriptive result; not confirmatory, not in the Holm family"}  # fmt: skip
    lacking = [f"{'+'.join(S)} + {j}" for S, j in (a, b) if (S, j) not in have]
    if lacking:
        return {**base, "status": f"not computed: {', '.join(lacking)} not analysed"}
    return {**base, "status": "computed", "kind": kind,
            "by_outcome": {o: pair_contrast(J, a, b, o, kind=kind, level=level)
                           for o in NAMED_CONTRAST_OUTCOMES}}  # fmt: skip


# H4: the accumulate arm's share from B2's runs ------------------------------------------------

H4_NULL = 0.5
H4_CUTOFF = "2026-12-01T12:00:00-05:00"  # the registered cutoff for B2's runs


def b2_pair_input(sets, pool, k, j, preds, seeds, names=None):
    """joint_bootstrap's entry for one B2 pair ({k}, j) on Q_j (H4).

    preds: {"rep": (S, C, N), "acc": (S, C, N)} on fam_j (the tail points). The entry maps rep to
    the arm "P" and acc to "Pp" and gives both the reference f_P' (f_P := f_P'), so on "Qj"
    G_P = E_j,rep, G_Pp = E_j,acc and delta_N = c_stat = E_j,rep - E_j,acc (h4_share). Each arm's
    runs are named "b2/<k>_add_<j>/<arm>" (names: the two names), which key rule 1.4's removed runs.
    Both arms draw one seed group, "b2/<k>_add_<j>" ("draw_groups"): rep and acc of a seed are one
    trajectory up to S, so c_stat keeps rule 1.1's same-seed pairing in
    independent mode too (in shared mode every run shares the one draw anyway)."""
    E = sets[j]
    f = _reference(E, pool, (k, j))
    pair = f"b2/{k}_add_{j}"
    return {
        "S": (k,), "j": j,
        "per_set": {j: {"tau": E["tau"], "f_P": f, "f_Pp": f, "f_Q": E["f"][:, list(pool).index(j)],
                        "net_P": np.asarray(preds["rep"]), "net_Pp": np.asarray(preds["acc"])}},
        "measures": {"Qj": ([(j, 1.0)], "own")},
        "seeds": {"P": [int(s) for s in seeds], "Pp": [int(s) for s in seeds]},
        "groups": names or {"P": f"{pair}/rep", "Pp": f"{pair}/acc"},
        "draw_groups": {"P": pair, "Pp": pair},
    }  # fmt: skip


def h4_share(J, kind="joint", null=H4_NULL, level=0.95):
    """H4's r = sum_pairs (E_j,rep - E_j,acc) / sum_pairs E_j,rep from a joint bootstrap of
    b2_pair_input entries, with its percentile interval and the one-sided bootstrap p-value of
    H0: r <= null."""
    num = sum(o["point"]["Qj"]["delta_N"] for o in J["pairs"])
    den = sum(o["point"]["Qj"]["G_P"] for o in J["pairs"])
    nd = sum(o[kind]["Qj"]["delta_N"] for o in J["pairs"])
    dd = sum(o[kind]["Qj"]["G_P"] for o in J["pairs"])
    draws = nd / dd
    pairs = []
    for o in J["pairs"]:
        pt = o["point"]["Qj"]
        pairs.append({"pair": _pname(o), "E_rep": pt["G_P"], "E_acc": pt["G_Pp"],
                      "c_stat": pt["delta_N"], "share_removed": pt["delta_N"] / pt["G_P"],
                      "E_rep_ci": percentile_ci(o[kind]["Qj"]["G_P"], level),
                      "E_acc_ci": percentile_ci(o[kind]["Qj"]["G_Pp"], level),
                      "c_stat_ci": percentile_ci(o[kind]["Qj"]["delta_N"], level)})  # fmt: skip
    return {
        "r": float(num / den),
        "ci": percentile_ci(draws, level),
        "p": stats.one_sided_p(draws, null, side="greater"),
        "null": null,
        "kind": kind,
        "n_pairs": len(J["pairs"]),
        "pairs": pairs,
        "draws_note": "r recomputed on every joint resample (ratio of the summed draws)",
    }


def h4_deadline(runs, expected, cutoff=H4_CUTOFF):
    """H4's deadline rule: confirmatory only if every registered B2 run
    (expected: run names) is complete, passed the run checks, and finished by the cutoff. runs:
    [{"run", "complete", "finished_at" (ISO with offset), optional "failed": reason}]. Reads only
    completion, never an outcome."""
    from datetime import datetime

    cut = datetime.fromisoformat(cutoff)
    by = {r["run"]: r for r in runs}
    missing = [r for r in expected if r not in by]
    failed = [r for r in expected if r in by and by[r].get("failed")]
    incomplete = [r for r in expected if r in by and not by[r].get("failed")
                  and not by[r].get("complete")]  # fmt: skip
    late = [r for r in expected if r in by and by[r].get("complete") and not by[r].get("failed")
            and datetime.fromisoformat(by[r]["finished_at"]) > cut]  # fmt: skip
    return {
        "cutoff": cutoff,
        "n_expected": len(expected),
        "missing": missing,
        "failed_checks": failed,
        "incomplete": incomplete,
        "late": late,
        "confirmatory": not (missing or failed or incomplete or late),
        "rule": "H4 is confirmatory only if every registered B2 run finished its step budget and "
        "passed the run checks by Dec 1, 2026, 12:00 EST",
    }
