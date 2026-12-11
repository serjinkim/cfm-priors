"""Study 2b's analysis: items 1 to 6 of its analysis plan (pre-specified exploratory, not
registered). Item 7 (out of prior) is analysis/explore/s2_ood.py, run on the files this script
lists for it (pairs25.csv, pairs7.csv, ood_files_s2.txt, ood_files_s2b.txt, ood_files.sha256).

Usage:
  python scripts/s2b_summary.py --s2-runs $CPFN_DATA/s2/registered_root/s2_main \
      --s2b-runs $CPFN_DATA/s2b/combined_root/s2b_main --cutoff 2026-12-10T12:00:00-05:00 \
      --out $CPFN_DATA/s2b/summary [--s2-design configs/s2/main/design.json]
      [--s2b-design configs/s2b/design.json] [--b0-ci results/b0/stage_b/ci.csv]
      [--collapse-ref results/b1/collapse_ref.json] [--evalsets DIR] [--n-boot 2000] [--seed 0]
      [--allow-dirty]

The data rule: a pair enters with the seeds its S, S + j and {j} runs have all finished (at
least 4); the seeds used are the set common to every entering pair, and Study 2's 18 pairs are
re-read on the same seeds. Study 2's priors are read from --s2-runs (run names s2_main/<prior>),
Study 2b's new cells from --s2b-runs (s2b_main/<prior>); the reused singletons are Study 2's runs.
A run is finished when its eval_summary.json's finished_at (else the file's modification time) is
at or before the cutoff (s2_interim.run_status, Study 2's interim rule). Before the cutoff the
analysis runs only when every run of the 25 pairs' priors at seeds 10 to 17 has finished; at or
after it, on the pairs that are complete, and it says so (item 5).

The estimators are Study 2's registered ones (configs/s2/analysis_spec.json: tail-3 outcome with
the final step on the curve, H3's outcome, covariates and singleton family term) through
prior_summary.py's own functions, unchanged: the run checks (check_run, PriorRuns.preds), the
instability rule (prior_exp.run_stability), the collapse diagnostic (collapse_block with --collapse-ref) and the
seed-replicate statistics (per_seed_joint, _coef_draws, _seed_parts, seed_t_test: per seed the
statistic on that seed's runs with task-only bootstrap draws, se^2 = var(T_s)/n + the task-only
variance of their mean, t on n - 1 df). Pair-resampled intervals are prior_exp.cluster_regression
(pairs, or added families j for item 3, resampled with replacement).

Written to --out: s2b_summary.json (items 1 to 6, the estimates without collapsed runs beside the
main ones, the runs and coverage, the operationalizations), per_pair.csv (item 1's table with
Study 2's pairs re-read), and item 7's inputs. The rules by which the plan's items are
operationalized are listed in OPERATIONALIZATIONS and written into the JSON.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from cpfn.eval import bayes_map, prior_exp
from cpfn.eval.curves import K1_GATE
from cpfn.utils import paths, run_meta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior_summary as ps
import s2_interim as si

REPO = Path(__file__).resolve().parents[1]
LABEL = "pre-specified exploratory, not registered"
PLAN = "Study 2b's analysis plan (items 1 to 6; item 7 by analysis/explore/s2_ood.py)"
S2B_CUTOFF = "2026-12-10T12:00:00-05:00"  # item 5: the cutoff of the published analysis
MIN_SEEDS = 4  # at least 4 seeds per entering pair
LEVEL_GAP = 0.90  # items 1, 2, 6
LEVEL_FIT = 0.95  # item 3
MEASURES = ("Pp", "Qj", "S")
E_J = "Qj.G_Pp_over_unit"
S2_PREFIX, S2B_PREFIX = "s2_main", "s2b_main"
S2_DESIGN = REPO / "configs" / "s2" / "main" / "design.json"
S2B_DESIGN = REPO / "configs" / "s2b" / "design.json"
B0_CI = REPO / "results" / "b0" / "stage_b" / "ci.csv"
COLLAPSE_REF = REPO / "results" / "b1" / "collapse_ref.json"
SPEC = REPO / "configs" / "s2" / "analysis_spec.json"
S2_NEAR_QUOTED = {"Pp": 0.013, "Qj": 0.039, "S": 0.008}  # item 2: Study 2's registered gaps
OUT_NAME = "s2b_summary.json"
OOD_FILES = {"s2": "ood_files_s2.txt", "s2b": "ood_files_s2b.txt"}
OOD_SHA = "ood_files.sha256"

OPERATIONALIZATIONS = [
    "Operationalizations of Study 2b's analysis plan:",
    (
        "(1) finished: s2_interim.run_status (eval_summary.json's finished_at if written, else its "
        "modification time) at or before Dec 10, 2026, 12:00 EST; before the cutoff the analysis runs "
        "only when every run of the 25 pairs' priors at seeds 10 to 17 has finished, else it stops (wait "
        "for the runs or the cutoff); at or after the cutoff it runs on the pairs that are complete"
    ),
    (
        "(2) the seeds used: the intersection of the entering pairs' common finished seeds (S, S + j, "
        "{j}); Study 2's 18 pairs enter on the same set; if it holds fewer than 4 seeds the analysis "
        "stops rather than drop a pair"
    ),
    (
        "(3) seed mode independent and ci corrected are settings of the joint bootstrap; no item of "
        "section 4 reports a joint-bootstrap interval (each reports a seed-t or a pair-resampled one), "
        "so the joint bootstrap is not run; a pair's seed mean is its pooled point (linear in the risks)"
    ),
    (
        "(4) item 1: seed-t 90% intervals for the gaps (the plan) and, at the same level for one table, "
        "for E_j/R(f_j) and the singleton offset; A and I (pair_summary's terms on Q_j over R(f_j)) as "
        "the mean over seeds of each seed's value, per seed beside, no interval"
    ),
    (
        "(5) item 2: the pair-resampled interval resamples the far pairs with replacement "
        "(prior_exp.cluster_regression with each pair its own cluster, intercept only) on their seed "
        "means; Study 2's 15 near pairs are re-read on the same seeds by the same statistic beside the "
        "registered values the plan quotes (0.013, 0.039, 0.008)"
    ),
    (
        "(6) item 3: the one-sided p for b_K is the seed-t's on the side 'greater' (as Study 2's H3); "
        "b_near has its two-sided 95% interval only; the pair-resampled interval is the cluster bootstrap "
        "by j (cluster_regression, as Study 2's descriptive interval) on the pairs' seed means of the "
        "offset outcome; identified = the 25-pair design matrix and every seed's fit have full rank; "
        "VIF_k = 1/(1 - R^2) of covariate k on the other covariates with an intercept over the pairs "
        "(every covariate reported, K and near among them)"
    ),
    (
        "(7) item 4: the collapse diagnostic and rule 1.4 on every run the analysis reads (the entered "
        "pairs' priors on the seeds used); counts by K of the pairs, a run counted once per pair that "
        "uses it as S, S + j or {j}; the estimates without collapsed runs drop each collapsed (prior, "
        "seed) from every pair that uses it on that seed (per_seed_joint's dropped runs, as Study 2's "
        "interim and registered sensitivity analyses); each seed's statistic is over the pairs it keeps"
    ),
    (
        "(8) item 6: per seed, the OLS slope and intercept of Delta_N/R(f_Q) on Delta_B/R(f_Q) over the "
        "pairs that seed keeps, refitted on each task draw with both drawn; the pair-resampled interval "
        "resamples the pairs (cluster_regression, each pair its own cluster) on (Delta_B, Delta_N seed "
        "mean)"
    ),
    (
        "(9) item 7's inputs: pairs25.csv and pairs7.csv list the entered pairs; ood_files_*.txt list "
        "the eval_summary.json of every Study 2 design prior and every Study 2b new prior that finished "
        "all the seeds used, on those seeds only (ood_files.sha256 for the copy's check); s2_ood.py runs "
        "with --label and --plan naming this plan (its defaults are Study 2's post hoc label)"
    ),
    (
        "(10) prior_summary.check_run (unchanged) checks Study 2's run names s2_main/<prior>; for Study "
        "2b's new cells this script sets its run-name prefix to s2b_main while checking them (restored "
        "after), every other check unchanged; the 2b design's training choice must equal Study 2's"
    ),
    (
        "(11) a prior folder in the other block's root stops the analysis, as does a Study 2b pair that "
        "ci.csv marks near (the 2b rule takes far pairs only)"
    ),
]


def _now():
    """The analysis time (a function, so the tests can set the clock)."""
    return datetime.now(UTC)


def _file(path):
    return {"path": str(path), "sha256": run_meta.sha256_file(path)}


def _parse(argv):
    ap = argparse.ArgumentParser(prog="s2b_summary.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--s2-runs", required=True, help="Study 2's s2_main root (<prior>/seed<s>)")
    ap.add_argument("--s2b-runs", required=True, help="Study 2b's s2b_main root")
    ap.add_argument("--cutoff", default=None,
                    help=f"count only runs finished at or before this time (ISO 8601 with an "
                    f"offset; the published analysis used {S2B_CUTOFF}); default: every finished "
                    "run")  # fmt: skip
    ap.add_argument("--out", required=True)
    ap.add_argument("--s2-design", default=str(S2_DESIGN))
    ap.add_argument("--s2b-design", default=str(S2B_DESIGN))
    ap.add_argument("--b0-ci", default=str(B0_CI))
    ap.add_argument("--collapse-ref", default=str(COLLAPSE_REF))
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--n-boot", type=int, default=ps.REGISTERED_N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-dirty", action="store_true")
    return ap.parse_args(argv)


def _cutoff(text):
    if text is None:
        return datetime.max.replace(tzinfo=UTC)
    try:
        return si.parse_cutoff(text)
    except ValueError as e:
        sys.exit(f"--cutoff: {e}")


@contextmanager
def run_prefix(prefix):
    """prior_summary.check_run's Study 2 run-name prefix set to prefix (Study 2b's new cells are
    s2b_main/<prior>), restored after."""
    old = si.ps.S2_RUN_PREFIX
    si.ps.S2_RUN_PREFIX = prefix
    try:
        yield
    finally:
        si.ps.S2_RUN_PREFIX = old


# The statistics -------------------------------------------------------------------------------


def _est(by_seed, level):
    """The seed-t estimate of one statistic from {seed: (point, task draws)}: point = mean of the
    per-seed points, se^2 = var/n + the task-only variance of their mean, interval point +- t_{(1 +
    level)/2, n - 1} se. Fewer than two seeds: not computed."""
    seeds = sorted(by_seed)
    base = {"level": level, "seeds": seeds,
            "per_seed": {str(s): by_seed[s][0] for s in seeds}}  # fmt: skip
    if len(seeds) < 2:
        return {**base, "computed": False, "point": None, "ci": None,
                "note": "fewer than two seeds have the statistic: no interval"}  # fmt: skip
    parts = ps._seed_parts([by_seed[s][0] for s in seeds],
                           np.mean([by_seed[s][1] for s in seeds], axis=0))  # fmt: skip
    q = float(student_t.ppf(0.5 + level / 2, parts["df"]))
    return {**base, "computed": True, "point": parts["point"],
            "ci": [parts["point"] - q * parts["se"], parts["point"] + q * parts["se"]],
            "se": parts["se"], "df": parts["df"], "n_seeds": parts["n_seeds"],
            "var_seed": parts["var_seed"], "var_task": parts["var_task"], "t_quantile": q}  # fmt: skip


def seed_values(per, outcome, offset=False):
    """{pair index: {seed: (point, task draws)}} of one outcome from per_seed_joint's output; with
    offset, the singleton offset E_j(K) - E_j(alone) on the pairs whose {j} the seed keeps."""
    out = {}
    for s, (keep, J) in per.items():
        if J is None:
            continue
        if offset:
            Jw, _, idx = ps._with_singletons(J, [None] * len(J["pairs"]))
            if not Jw["pairs"]:
                continue
            pts, d = prior_exp.singleton_offset_draws(Jw, outcome, "joint")
            ids = [keep[i] for i in idx]
        else:
            pts, d = prior_exp.outcome_draws(J, outcome, "joint")
            ids = keep
        for i, p, dd in zip(ids, pts, d, strict=True):
            out.setdefault(i, {})[s] = (float(p), dd)
    return out


def _mean_over(vals, idx, level):
    """The seed-t estimate of the mean over the pairs idx (each seed over the pairs it keeps)."""
    by_seed, n = {}, {}
    for s in sorted({s for i in idx for s in vals.get(i, {})}):
        got = [vals[i][s] for i in idx if s in vals.get(i, {})]
        by_seed[s] = (float(np.mean([g[0] for g in got])), np.mean([g[1] for g in got], axis=0))
        n[str(s)] = len(got)
    return {**_est(by_seed, level), "n_pairs_per_seed": n}


def _seed_mean(by_seed):
    return float(np.mean([v[0] for v in by_seed.values()])) if by_seed else None


def vif(rows, covariates):
    """{covariate: 1/(1 - R^2)} of each covariate regressed on the others with an intercept."""
    X = np.array([[float(r[c]) for c in covariates] for r in rows])
    out = {}
    for i, c in enumerate(covariates):
        y = X[:, i]
        Z = np.column_stack([np.ones(len(rows)), np.delete(X, i, axis=1)])
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        res = y - Z @ b
        tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(res @ res) / tot if tot > 0 else 1.0
        out[c] = math.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
    return out


def combined_fit(per, features, covariates, coefficients, seeds, outcome, n_boot, seed,
                 level=LEVEL_FIT, side="greater"):  # fmt: skip
    """Item 3: H3's registered model with the singleton offset on the pairs' features and the
    given covariates. Per coefficient the seed-t estimate (prior_summary._coef_draws per seed),
    the one-sided p for K, and the cluster bootstrap by j on the pairs' seed means; identified only
    when the design matrix and every seed's fit have full rank, else no coefficient is quoted."""
    f = {"outcome": outcome, "covariates": list(covariates), "family_term": "singleton"}
    X, _ = prior_exp._design_matrix([{**x, "_y": 0.0} for x in features], "_y", list(covariates))
    rank, n_params = int(np.linalg.matrix_rank(X)), X.shape[1]
    out = {"outcome": outcome, "covariates": list(covariates), "family_term": "singleton",
           "n_pairs": len(features), "n_params": n_params, "rank": rank, "level": level,
           "vif": vif(features, covariates), "rank_by_seed": {}, "coefficients": {}}  # fmt: skip
    draws = {c: {} for c in coefficients}
    for s in seeds:
        keep, J = per[s]
        if J is None:
            continue
        for c in coefficients:
            got = ps._coef_draws(J, [features[i] for i in keep], f, c)
            if got is None:
                continue
            pt, d, r, _, _ = got
            out["rank_by_seed"][str(s)] = r
            draws[c][s] = (pt, d)
    ident = rank == n_params and all(r == n_params for r in out["rank_by_seed"].values())
    out["identified"] = bool(ident)
    if not ident:
        out["note"] = (f"not identified: rank {rank} of {n_params} parameters (by seed "
                       f"{out['rank_by_seed']}); no coefficient is quoted (plan section 4, item 3)")  # fmt: skip
        out["coefficients"] = {c: {"point": None, "ci": None} for c in coefficients}
        return out
    offs = seed_values(per, outcome, offset=True)
    rows = [{**features[i], outcome: _seed_mean(offs[i])} for i in sorted(offs)]
    cl = prior_exp.cluster_regression(rows, outcome, list(covariates), cluster="j", n_boot=n_boot,
                                      seed=seed, level=level)  # fmt: skip
    for c in coefficients:
        e = _est(draws[c], level)
        if c == "K" and e["computed"]:
            r = ps.seed_t_test([v[0] for _, v in sorted(draws[c].items())],
                               np.mean([v[1] for v in draws[c].values()], axis=0), 0.0, side)  # fmt: skip
            e.update(p_one_sided=r["p"], t=r["t"], side=side)
        e["pair_resampled"] = {"point": cl["coef"][c], "ci": cl["ci"][c], "cluster": "j",
                               "n_clusters": cl["n_clusters"], "n_boot": n_boot, "level": level}  # fmt: skip
        out["coefficients"][c] = e
    return out


def _ols(x, y):
    """(slope, intercept) of y on x with an intercept, along axis 0 (x, y: (n,) or (n, B))."""
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    slope = ((x - xm) * (y - ym)).sum(axis=0) / ((x - xm) ** 2).sum(axis=0)
    return slope, ym - slope * xm


def calibration(per, names, m, n_boot, seed, level=LEVEL_GAP):
    """Item 6 on measure m: Delta_N/R(f_Q) on Delta_B/R(f_Q) with an intercept over the pairs."""
    sl, ic = {}, {}
    for s, (keep, J) in sorted(per.items()):
        if J is None or len(keep) < 3:
            continue
        xp, xd = prior_exp.outcome_draws(J, f"{m}.delta_B_over_unit", "joint")
        yp, yd = prior_exp.outcome_draws(J, f"{m}.delta_N_over_unit", "joint")
        a, b = _ols(xp, yp)
        ad, bd = _ols(xd, yd)
        sl[s], ic[s] = (float(a), ad), (float(b), bd)
    xs, ys = seed_values(per, f"{m}.delta_B_over_unit"), seed_values(per, f"{m}.delta_N_over_unit")
    rows = [{"pair": names[i], "x": _seed_mean(xs[i]), "y": _seed_mean(ys[i])} for i in sorted(ys)]
    cl = prior_exp.cluster_regression(rows, "y", ["x"], cluster="pair", n_boot=n_boot, seed=seed,
                                      level=level)  # fmt: skip
    pr = {"cluster": "pair", "n_boot": n_boot, "level": level}
    return {"x": f"{m}.delta_B_over_unit", "y": f"{m}.delta_N_over_unit", "n_pairs": len(rows),
            "slope": {"seed_t": _est(sl, level),
                      "pair_resampled": {**pr, "point": cl["coef"]["x"], "ci": cl["ci"]["x"]}},
            "intercept": {"seed_t": _est(ic, level),
                          "pair_resampled": {**pr, "point": cl["coef"]["intercept"],
                                             "ci": cl["ci"]["intercept"]}},
            "reading": "slope 1 with intercept 0 is 'the network gains what Bayes gains'; no test "
            "against 1 (plan section 4, item 6)"}  # fmt: skip


def ai_parts(inp, j, row):
    """(A, I) over R(f_j) on Q_j for one seed's row of the P' arm (prior_exp.pair_summary's terms:
    A = mean (net_P' - f_P')^2, I = mean 2 (net_P' - f_P')(f_P' - f_j))."""
    d = inp["per_set"][j]
    tau, f_pp, f_j = d["tau"], d["f_Pp"], d["f_Q"]
    g = np.asarray(d["net_Pp"], dtype=float)[row] - f_pp
    unit = float(np.mean((f_j - tau) ** 2))
    return float(np.mean(g**2)) / unit, float(np.mean(2 * g * (f_pp - f_j))) / unit


def analysis(per, meta, inputs, features, seeds, n_boot, seed, h3):
    """Items 1, 2, 3 and 6 from per_seed_joint's output (per: {seed: (kept pairs, J)}); h3: the
    registered spec's H3 block (outcome, covariates)."""
    names = [m["name"] for m in meta]
    v = {(m, k): seed_values(per, f"{m}.{k}") for m in MEASURES
         for k in ("gap_over_unit", "delta_N_over_unit", "delta_B_over_unit")}  # fmt: skip
    ej, off = seed_values(per, E_J), seed_values(per, E_J, offset=True)
    rows = []
    for i, m in enumerate(meta):
        row = {k: m[k] for k in ("block", "S", "j", "K", "near", "Pp")}
        kept = sorted(v[("Qj", "gap_over_unit")].get(i, {}))
        row["seeds"] = kept
        row["features"] = features[i]
        row["measures"] = {}
        for ms in MEASURES:
            dB = v[(ms, "delta_B_over_unit")].get(i, {})
            row["measures"][ms] = {
                "gap_over_unit": _est(v[(ms, "gap_over_unit")].get(i, {}), LEVEL_GAP),
                "delta_N_over_unit": _est(v[(ms, "delta_N_over_unit")].get(i, {}), LEVEL_GAP),
                "delta_B_over_unit": next(iter(dB.values()))[0] if dB else None,
            }
        row["E_j"] = _est(ej.get(i, {}), LEVEL_GAP)
        row["offset"] = _est(off.get(i, {}), LEVEL_GAP)
        a_i = {s: ai_parts(inputs[i], m["j"], seeds.index(s)) for s in kept}
        for key, n in (("A_over_unit", 0), ("I_over_unit", 1)):
            row[key] = {"point": float(np.mean([x[n] for x in a_i.values()])) if a_i else None,
                        "per_seed": {str(s): x[n] for s, x in a_i.items()}}  # fmt: skip
        rows.append(row)
    far = [i for i, m in enumerate(meta) if m["block"] == "s2b"]
    near2 = [i for i, m in enumerate(meta) if m["block"] == "s2" and m["near"]]
    fm = {"n_pairs": len(far), "level": LEVEL_GAP, "by_measure": {},
          "reading": "descriptive, against Study 2's near pairs; no TOST verdict (the 0.1 R margin "
          "was registered for near pairs; plan section 4, item 2)",
          "study2_near_reread": {},
          "study2_registered_quoted": {"values": S2_NEAR_QUOTED, "source": "Study 2b's analysis plan, "
                                       "item 2 (Study 2's registered near-pair gaps)"}}  # fmt: skip
    for ms in MEASURES:
        g = v[(ms, "gap_over_unit")]
        pr_rows = [{"pair": names[i], "y": _seed_mean(g[i])} for i in far if g.get(i)]
        b = {"seed_t": _mean_over(g, far, LEVEL_GAP), "n_pairs": len(pr_rows)}
        if pr_rows:
            cl = prior_exp.cluster_regression(pr_rows, "y", [], cluster="pair", n_boot=n_boot,
                                              seed=seed, level=LEVEL_GAP)  # fmt: skip
            b["pair_resampled"] = {"point": cl["coef"]["intercept"], "ci": cl["ci"]["intercept"],
                                   "cluster": "pair", "n_boot": n_boot, "level": LEVEL_GAP}  # fmt: skip
        fm["by_measure"][ms] = b
        fm["study2_near_reread"][ms] = {**_mean_over(g, near2, LEVEL_GAP), "n_pairs": len(near2)}
    reg = h3
    combined = {"n_pairs": len(meta), "n_near": sum(m["near"] for m in meta),
                "n_far": sum(not m["near"] for m in meta),
                "near_indicator": "1 for the pairs B0's ci.csv marks near (dB_Pp_hi < 0.1 "
                "R_Pp_fPp), 0 otherwise (plan section 4, item 3)",
                "collinearity_note": "the near indicator is collinear with log novelty by "
                "construction (near pairs have small Delta_B); VIFs reported",
                "with_near": combined_fit(per, features, [*reg["covariates"], "near"],
                                          ["K", "near"], seeds, reg["outcome"], n_boot, seed),
                "without_near": combined_fit(per, features, reg["covariates"], ["K"], seeds,
                                             reg["outcome"], n_boot, seed)}  # fmt: skip
    cal = {ms: calibration(per, names, ms, n_boot, seed) for ms in MEASURES}
    return {"per_pair": rows, "far_mean": fm, "combined": combined, "calibration": cal}


# The runs -------------------------------------------------------------------------------------


def _by_K(meta, flagged, key):
    """Per K of the entered pairs: pairs, Study 2b's pairs, the pairs with a flagged run among
    their S, S + j, {j} runs on the seeds used, and the flagged runs by role."""
    out = {}
    for m in meta:
        d = out.setdefault(str(m["K"]), {"n_pairs": 0, "s2b_pairs": 0, f"pairs_with_{key}_run": 0,
                                         f"s2b_pairs_with_{key}_run": 0,
                                         key: {"P": 0, "Pp": 0, "j": 0}})  # fmt: skip
        d["n_pairs"] += 1
        d["s2b_pairs"] += m["block"] == "s2b"
        hit = 0
        for role, name in (("P", m["S"]), ("Pp", m["Pp"]), ("j", m["j"])):
            n = sum((name, s) in flagged for s in m["seeds_used"])
            d[key][role] += n
            hit += n
        d[f"pairs_with_{key}_run"] += bool(hit)
        d[f"s2b_pairs_with_{key}_run"] += bool(hit) and m["block"] == "s2b"
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def per_pair_csv(rows):
    out = []
    for r in rows:
        d = {"block": r["block"], "S": r["S"], "j": r["j"], "K": r["K"], "near": r["near"],
             "n_seeds": len(r["seeds"])}  # fmt: skip
        for m in MEASURES:
            g = r["measures"][m]["gap_over_unit"]
            d[f"gap_{m}"], (d[f"gap_{m}_lo"], d[f"gap_{m}_hi"]) = (
                g["point"],
                g["ci"] or (None, None),
            )
            d[f"dB_{m}"] = r["measures"][m]["delta_B_over_unit"]
            d[f"dN_{m}"] = r["measures"][m]["delta_N_over_unit"]["point"]
        for k, e in (("E_j", r["E_j"]), ("offset", r["offset"])):
            d[k], (d[f"{k}_lo"], d[f"{k}_hi"]) = e["point"], e["ci"] or (None, None)
        d["A_j"], d["I_j"] = r["A_over_unit"]["point"], r["I_over_unit"]["point"]
        out.append(d)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    commit, status = run_meta.git_state()
    if status and not args.allow_dirty:
        sys.exit("s2b_summary.py refuses a tree with uncommitted changes (--allow-dirty to "
                 "override; the flag is recorded)")  # fmt: skip
    ps.ALLOW_DIRTY_RUNS = bool(args.allow_dirty)
    cutoff = _cutoff(args.cutoff)
    out = Path(args.out).resolve()
    if out.is_relative_to(REPO):
        sys.exit(f"--out {out} is inside the checkout (outputs go under $CPFN_DATA)")
    if (out / OUT_NAME).exists():
        sys.exit(f"{out / OUT_NAME} already exists: the analysis is written once (another --out)")
    now = _now()
    spec = json.loads(SPEC.read_text())
    ps.check_spec(spec, study=ps.STUDY_S2)
    d2 = json.loads(Path(args.s2_design).read_text())
    db = json.loads(Path(args.s2b_design).read_text())
    if d2.get("study") != ps.STUDY_S2 or not isinstance(d2.get("choice"), dict):
        sys.exit(f"{args.s2_design} is not Study 2's design.json (make_s2_configs.py main)")
    if db.get("study") != "s2b":
        sys.exit(f"{args.s2b_design} is not Study 2b's design.json (make_s2b_configs.py)")
    if db["bank"] != d2["bank"]:
        sys.exit("Study 2b's design has another bank than Study 2's")
    c2, cb = d2["choice"], db.get("choice") or {}
    if cb.get("training") != c2.get("training") or cb.get("chosen") != c2.get("chosen"):
        sys.exit(f"Study 2b's training choice {cb.get('chosen')} {cb.get('training')} is not "
                 f"Study 2's {c2.get('chosen')} {c2.get('training')}")  # fmt: skip

    # the priors and their roots
    order = {k: i for i, k in enumerate(d2["bank"])}
    bank_name = lambda fams: "+".join(sorted(fams, key=order.__getitem__))
    s2_priors = [bank_name(p) for p in d2["priors"]]
    new_2b = [bank_name(p) for p in db["priors"]]
    reused = [r["prior"] for r in db.get("reused", [])]
    if bad := sorted(set(new_2b) & set(s2_priors)):
        sys.exit(f"Study 2b's new cells {bad} are Study 2 priors")
    if bad := sorted(set(reused) - set(s2_priors)):
        sys.exit(f"Study 2b's reused priors {bad} are not Study 2 priors")
    roots = {"s2": Path(args.s2_runs), "s2b": Path(args.s2b_runs)}
    block_of = {**{n: "s2" for n in s2_priors}, **{n: "s2b" for n in new_2b}}
    for n in new_2b:
        if (roots["s2"] / n).exists():
            sys.exit(f"{n} (a Study 2b cell) is also in Study 2's root {roots['s2']}")
    for n in s2_priors:
        if (roots["s2b"] / n).exists():
            sys.exit(f"{n} (a Study 2 prior) is also in Study 2b's root {roots['s2b']}")
    pairs = ([{**p, "block": "s2"} for p in ps.s2_design_pairs(d2)]
             + [{**p, "block": "s2b"} for p in ps.s2_design_pairs(db)])  # fmt: skip
    for p in pairs:
        for n in (bank_name(p["S"]), bank_name(p["Pp"]), p["j"]):
            if n not in block_of:
                sys.exit(f"the pair {bank_name(p['S'])} + {p['j']} needs {n}, in neither design")
    near = ps.near_from_b0(args.b0_ci, pairs)
    if bad := [f"{bank_name(p['S'])} + {p['j']}" for p, n in zip(pairs, near, strict=True)
               if n and p["block"] == "s2b"]:  # fmt: skip
        sys.exit(f"{args.b0_ci} marks Study 2b pairs near ({', '.join(bad)}); the 2b rule takes "
                 "far pairs only (a different ci.csv?)")  # fmt: skip

    # the runs and their status (the interim's rule, per root)
    recs, ignored = [], []
    for blk, names in (("s2", s2_priors), ("s2b", new_2b)):
        r, ig = si.find_runs([roots[blk]], [tuple(n.split("+")) for n in names], cutoff)
        recs += [{**x, "block": blk} for x in r]
        ignored += ig
    fin = {}
    for r in recs:
        if r["status"] == "finished":
            fin.setdefault(r["prior"], {})[r["seed"]] = Path(r["dir"])
    needed = sorted({n for p in pairs for n in (bank_name(p["S"]), bank_name(p["Pp"]), p["j"])})
    all_seeds = list(ps.S2_REGISTERED_SEEDS)
    missing = [f"{n}/seed{s}" for n in needed for s in all_seeds if s not in fin.get(n, {})]
    complete = not missing
    if not complete and args.cutoff is not None and now < cutoff:
        sys.exit(f"{len(missing)} of {len(needed) * len(all_seeds)} runs of the pairs' priors have "
                 f"not finished ({', '.join(missing[:3])}, ...) and the analysis time "
                 f"{now.isoformat(timespec='seconds')} is before the cutoff {S2B_CUTOFF}: the plan "
                 "runs once every run has finished, or at the cutoff on the complete pairs; wait")  # fmt: skip

    # pair entry and the common seeds
    meta, pair_recs = [], []
    for p, nr in zip(pairs, near, strict=True):
        P, Pp, j = bank_name(p["S"]), bank_name(p["Pp"]), p["j"]
        a, b, c = (set(fin.get(x, {})) for x in (P, Pp, j))
        common = sorted(a & b & c)
        ok = len(common) >= MIN_SEEDS
        why = (f"S, S + j and {{j}} share {len(common)} finished seeds"
               + ("" if ok else f", fewer than {MIN_SEEDS}: not entered"))  # fmt: skip
        rec = {"block": p["block"], "S": P, "j": j, "K": p["K"], "Pp": Pp, "near": bool(nr),
               "finished_seeds": {"S": sorted(a), "Pp": sorted(b), "j": sorted(c)},
               "common_seeds": common, "entered": ok, "why": why}  # fmt: skip
        pair_recs.append(rec)
        if ok:
            meta.append({**rec, "S_tuple": tuple(p["S"]), "name": f"{P} + {j}"})
    if not meta:
        sys.exit("no pair has at least four finished seeds in common")
    U = sorted(set.intersection(*(set(m["common_seeds"]) for m in meta)))
    if len(U) < MIN_SEEDS:
        sys.exit(f"the seeds common to every entering pair are {U}, fewer than {MIN_SEEDS} (the "
                 "plan uses one common set); per pair: "
                 + "; ".join(f"{m['name']} {m['common_seeds']}" for m in meta))  # fmt: skip
    for rec in pair_recs:
        rec["seeds_used"] = U if rec["entered"] else []
    for m in meta:
        m["seeds_used"] = U

    # the sets, the run checks and the predictions
    fams = sorted({k for m in meta for k in m["Pp"].split("+")})
    evalsets = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    try:
        sets, pool, man = bayes_map.load_sets(evalsets, families=fams)
    except ValueError as e:
        sys.exit(str(e))
    ctx = {"bank": d2["bank"], "gate": json.loads((REPO / K1_GATE["cell"]).read_text()),
           "S": ps.b1_design.step_budget(), "designs": ps.set_designs(evalsets, man, fams),
           "seeds": None, "sha": {e["family"]: e["sha256"] for e in man["sets"]},
           "outcome": spec["network_outcome"]["kind"],
           "final_on_curve": bool(spec["network_outcome"].get("final_on_curve")),
           "skip_missing": False, "unfinished": set(), "study": ps.STUDY_S2,
           "s2": {"training": c2.get("training") or {}, "chosen": c2.get("chosen")},
           "n_tasks": {k: len(sets[k]["tau"]) for k in fams}}  # fmt: skip
    used = sorted({n for m in meta for n in (m["S"], m["Pp"], m["j"])})
    cache = {}
    try:
        for n in used:
            pref = S2B_PREFIX if block_of[n] == "s2b" else S2_PREFIX
            with run_prefix(pref):
                cache[n] = si.InterimPriorRuns(tuple(n.split("+")),
                                               [(s, fin[n][s]) for s in U], ctx)  # fmt: skip
    except ValueError as e:
        sys.exit(f"SHA-256 or run check failed: {e}")
    commits = sorted({seg["git_hash"] for pr in cache.values() for *_, segs in pr.runs
                      for seg in segs if seg.get("git_hash")})  # fmt: skip
    for h in [] if args.allow_dirty else commits[1:]:
        same = ps.training_code_same(commits[0], h)
        if same is None:
            sys.exit(f"cannot verify the training code of commit {h} against {commits[0]} "
                     "(unknown to this repository); refusing mixed commits")  # fmt: skip
        if not same:
            sys.exit(f"the runs mix training code: commits {commits[0]} and {h} differ in "
                     f"{' or '.join(ps.TRAINING_CODE)}")  # fmt: skip

    def arr(name, k):
        try:
            return cache[name].preds(k)
        except ValueError as e:
            sys.exit(f"SHA-256 or run check failed: {e}")

    inputs, features = [], []
    for m in meta:
        Ppt = tuple(m["Pp"].split("+"))
        preds = {"P": {k: arr(m["S"], k) for k in Ppt}, "Pp": {k: arr(m["Pp"], k) for k in Ppt}}
        per_set, measures = prior_exp.pair_inputs(sets, pool, m["S_tuple"], m["j"], preds)
        inputs.append({"S": m["S_tuple"], "j": m["j"], "per_set": per_set, "measures": measures,
                       "seeds": {"P": U, "Pp": U}, "groups": {"P": m["S"], "Pp": m["Pp"]}})  # fmt: skip
        features.append({**prior_exp.pair_features(sets, pool, m["S_tuple"], m["j"]),
                         "near": float(m["near"])})  # fmt: skip
    singles = [prior_exp.singleton_input(sets, pool, j, arr(j, j), U)
               for j in sorted({m["j"] for m in meta})]  # fmt: skip
    tails = {tuple(pr.tail) for pr in cache.values() if pr.tail is not None}
    if len(tails) > 1:
        sys.exit(f"the priors' curves end at different steps: {sorted(tails)}")

    # item 4: the instability rule and the collapse diagnostic of every run read
    stability = []
    for pr in cache.values():
        for rd, *_ in pr.runs:
            try:
                st = prior_exp.run_stability(rd, pr.prior)
            except (OSError, ValueError, KeyError, TypeError) as e:
                sys.exit(f"SHA-256 or run check failed: {rd}: rule 1.4's check cannot read "
                         f"eval_summary.json or eval_curve.jsonl ({e!r})")  # fmt: skip
            stability.append({"run": f"{'+'.join(pr.prior)}/{rd.name}", **st})
    block, collapsed_runs = ps.collapse_block(list(cache.values()), ps.collapse_ref.load(
        args.collapse_ref), args.collapse_ref, stability)  # fmt: skip
    collapsed = set(collapsed_runs)
    unstable = {(s["run"].rsplit("/seed", 1)[0], int(s["run"].rsplit("/seed", 1)[1]))
                for s in stability if s["unstable"]}  # fmt: skip
    runs_read = [(n, s) for n in cache for s in U]
    col = {"rule": "the collapse rule (collapse_ref.collapsed_points through "
           "prior_summary.collapse_block, with --collapse-ref)",
           "overall": si._rate(len(collapsed), len(runs_read)),
           "by_block": {b: si._rate(sum(block_of[n] == b for n, _ in collapsed),
                                    sum(block_of[n] == b for n, _ in runs_read))
                        for b in ("s2", "s2b")},
           "by_K": _by_K(meta, collapsed, "collapsed"), "block": block}  # fmt: skip
    stab = {"rule": "rule 1.4 (prior_exp.run_stability)",
            "unstable": sorted(f"{n}/seed{s}" for n, s in unstable), "n_runs": len(runs_read),
            "by_K": _by_K(meta, unstable, "unstable")}  # fmt: skip

    # items 1, 2, 3, 6: the main estimates and, beside them, without the collapsed runs
    per = {s: ps.per_seed_joint(inputs, singles, s, args.n_boot, args.seed) for s in U}
    main_est = analysis(per, meta, inputs, features, U, args.n_boot, args.seed, spec["h3"])
    dropped = {}
    for n, s in collapsed:
        dropped.setdefault(n, set()).add(s)
    if dropped:
        per_wc = {s: ps.per_seed_joint(inputs, singles, s, args.n_boot, args.seed, dropped)
                  for s in U}  # fmt: skip
        wc = analysis(per_wc, meta, inputs, features, U, args.n_boot, args.seed, spec["h3"])
    else:
        wc = {**main_est, "note": "no run collapsed: the same as the main estimates"}
    wc["dropped"] = {n: sorted(v) for n, v in sorted(dropped.items())}

    # item 5: coverage
    by_K = {}
    for p in pair_recs:
        d = by_K.setdefault(str(p["K"]), {"total": 0, "entered": 0, "s2_total": 0,
                                          "s2_entered": 0, "s2b_total": 0, "s2b_entered": 0,
                                          "near_total": 0, "not_entered": []})  # fmt: skip
        d["total"] += 1
        d[f"{p['block']}_total"] += 1
        d["near_total"] += p["near"]
        if p["entered"]:
            d["entered"] += 1
            d[f"{p['block']}_entered"] += 1
        else:
            d["not_entered"].append([p["S"], p["j"], p["why"]])
    coverage = {"n_pairs": len(pair_recs), "n_entered": len(meta), "seeds_used": U,
                "min_seeds": MIN_SEEDS, "complete": complete,
                "by_K": dict(sorted(by_K.items(), key=lambda kv: int(kv[0]))),
                "statement": ("every run of the pairs' priors finished by the cutoff" if complete
                              else "not every run finished by the cutoff: the analysis runs on "
                              "the complete pairs (plan section 4, item 5)")}  # fmt: skip
    status_n = Counter((r["block"], r["status"]) for r in recs)

    # item 7's inputs: the entered pairs and the eval_summary.json files on the seeds used
    out.mkdir(parents=True, exist_ok=True)
    for name, blocks in (("pairs25.csv", ("s2", "s2b")), ("pairs7.csv", ("s2b",))):
        _write_csv(out / name, [{"S": m["S"], "j": m["j"], "K": m["K"], "block": m["block"],
                                 "near": m["near"]} for m in meta if m["block"] in blocks])  # fmt: skip
    ood_lists, sha_lines, ood_excluded = {}, [], []
    for blk, names in (("s2", s2_priors), ("s2b", new_2b)):
        lst = []
        for n in names:
            if all(s in fin.get(n, {}) for s in U):
                for s in U:
                    rel = f"{n}/seed{s}/eval_summary.json"
                    lst.append(rel)
                    pref = S2B_PREFIX if blk == "s2b" else S2_PREFIX
                    sha_lines.append(f"{run_meta.sha256_file(fin[n][s] / 'eval_summary.json')}  "
                                     f"{pref}/{rel}")  # fmt: skip
            else:
                ood_excluded.append({"prior": n, "block": blk,
                                     "why": "not finished on every seed used"})  # fmt: skip
        ood_lists[blk] = lst
        (out / OOD_FILES[blk]).write_text("".join(x + "\n" for x in lst))
    (out / OOD_SHA).write_text("".join(x + "\n" for x in sha_lines))

    doc = {
        "study": "s2b", "label": LABEL, "plan": PLAN,
        "what": "Study 2b's analysis, items 1 to 6 of Study 2b's analysis plan (per pair, "
        "the far pairs together, the combined fit with a near indicator, collapse and rule 1.4, "
        "coverage, the calibration slope), and item 7's inputs for analysis/explore/s2_ood.py",
        "git": {"commit": commit, "dirty": bool(status), "allow_dirty": args.allow_dirty},
        "versions": run_meta.package_versions(),
        "command": ["python", "scripts/s2b_summary.py", *argv],
        "cutoff": cutoff.isoformat(), "cutoff_given": args.cutoff,
        "analysis_time": now.isoformat(timespec="seconds"), "at_or_after_cutoff": now >= cutoff,
        "complete": complete, "seeds_used": U, "df": len(U) - 1,
        "inputs": {"s2_runs": str(roots["s2"].resolve()), "s2b_runs": str(roots["s2b"].resolve()),
                   "s2_design": _file(args.s2_design), "s2b_design": _file(args.s2b_design),
                   "b0_ci": _file(args.b0_ci), "collapse_ref": _file(args.collapse_ref),
                   "evalsets": str(evalsets),
                   "sets": [{"family": k, "sha256": ctx["sha"][k]} for k in fams],
                   "training_commits": commits},
        "estimators": {"spec": _file(SPEC), "network_outcome": spec["network_outcome"],
                       "h3": spec["h3"], "inference": "seed-replicate t (prior_summary."
                       "per_seed_joint, _seed_parts), t on n_seeds - 1 df",
                       "n_boot": args.n_boot, "bootstrap_seed": args.seed,
                       "levels": {"items_1_2_6": LEVEL_GAP, "item_3": LEVEL_FIT},
                       "tail_steps": list(next(iter(tails))) if tails else None},
        "runs": {"n_found": len(recs), "records": [{k: v for k, v in r.items() if k != "dir"}
                                                   for r in recs],
                 "s2_expected": len(s2_priors) * len(all_seeds),
                 "s2_finished_by_cutoff": status_n[("s2", "finished")],
                 "s2b_expected": len(new_2b) * len(all_seeds),
                 "s2b_finished_by_cutoff": status_n[("s2b", "finished")],
                 "s2b_late": status_n[("s2b", "late")],
                 "s2b_unfinished": len(new_2b) * len(all_seeds) - status_n[("s2b", "finished")]
                 - status_n[("s2b", "late")],
                 "missing_of_needed": missing,
                 "finished_at_sources": dict(Counter(r["finished_at_source"] for r in recs
                                                     if r["finished_at_source"])),
                 "ignored": ignored},
        "pairs": pair_recs,
        "main": main_est,
        "without_collapsed": wc,
        "collapse": col,
        "stability": stab,
        "coverage": coverage,
        "ood_inputs": {"pairs25": "pairs25.csv", "pairs7": "pairs7.csv", "lists": OOD_FILES,
                        "sha256": OOD_SHA, "n_files": len(sha_lines),
                        "n_files_by_block": {b: len(v) for b, v in ood_lists.items()},
                        "excluded_priors": ood_excluded},
        "operationalizations": OPERATIONALIZATIONS,
    }  # fmt: skip
    _write_csv(out / "per_pair.csv", per_pair_csv(main_est["per_pair"]))
    (out / OUT_NAME).write_text(json.dumps(doc, indent=1, default=ps._json))
    print(f"s2b: {len(meta)} of {len(pair_recs)} pairs entered on seeds {U}; "
          f"{'complete' if complete else 'incomplete'}; wrote {out / OUT_NAME}")  # fmt: skip
    return doc


if __name__ == "__main__":
    main()
