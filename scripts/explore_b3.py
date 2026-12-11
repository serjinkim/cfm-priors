"""B3's exploratory analyses: ids B3-01 to B3-13 and B3-L1.

It reads committed files only:

- results/b3/xblock/budget_readout.csv (X0; one row per run, seed, budget and set);
- results/b3/collapse_b3.json (the registered collapse scan);
- configs/b3 (with dilution/ and ref/).

Optionally, --readout-runs takes the readout's per-run CSVs (b3_item4/6/7_runs.csv, from the
per-task curve predictions), which add A_j and I_j at each budget to the long table.

Outcome. E/R = (tail-mean R_net - R(f_P'(alpha))) / R(f_S) on fam_S at each budget (X0's
E_over_RfS). For the alpha = 0 cells, G/R = (R_net_tail - R(f_S)) / R(f_S) on fam_S.

Main and (b). Main uses every run. (b) drops the union of:

- the scan's collapsed runs;
- the runs that rule 1.4 flags at their final step (X0's unstable_at_N at steps_done, on any of
  the run's own sets or the stratified risk).

The dropped runs are listed in every JSON.

Inference. The replicate is a (parent, seed) trajectory.

- B3-01 and B3-02: one N slope per replicate (OLS of log E/R on log N with alpha fixed effects).
  The 4 slopes are tested by t on 3 df (B3-01 against 0, B3-02 against -1).
- B3-03 and B3-04: the same with log alpha and N fixed effects.
- B3-05: the mean, over the six equal-alpha N cell pairs, of log E/R(larger alpha, N) minus
  log E/R(smaller alpha, 2N), per replicate; t on 3 df against 0.
- B3-06: per alpha = 0 run, the slope of G/R on log N; t on 3 df.
- B3-07: G/R at 220,000 per alpha = 0 run; t on 3 df.
- B3-08 and B3-09: dilution, the slope of log E/R on log share per (parent, seed); t on 5 df over
  the 6 slopes (against 0 and against -1).
- B3-10: dilution, a seed-t on 2 df per (parent, share) cell.

Values <= 0 are dropped before a log and counted ("n_nonpositive"). Families F-B3 (B3-01 to 09)
and F-B3cell (B3-10) get BH and BY separately in main and (b). Strong is BH q < 0.05 and, for
E/R or G/R, |effect| >= 0.05. Consistency checks are reported beside the label.

Descriptive ids:

- B3-11: per-parent seed values.
- B3-12: per-budget diagnostics.
- B3-13: collapse episodes against the curriculum's transitions.
- B3-L1 (F-late, added after results): the floor model C_floor + C_sh/N + C_k/(alpha N), fitted
  by nonnegative least squares on the relative scale.

Outputs go to --out (committed as results/b3/explore/):

- one JSON per id;
- b3_tests.csv (one row per tested id and version);
- b3_runs_long.csv (the per-run table);
- CSV tables per descriptive id;
- three PDF figures;
- manifest.json.

Usage (from a clean checkout):
  PYTHONPATH=src python scripts/explore_b3.py --out results/b3/explore
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_common as ec
import explore_x0 as x0

from cpfn.utils import run_meta

IDS_TESTED = [f"B3-{i:02d}" for i in range(1, 11)]
IDS = [*IDS_TESTED, "B3-11", "B3-12", "B3-13", "B3-L1"]
LATE = ("B3-L1",)
F_B3, F_CELL = "F-B3", "F-B3cell"
BATCH = 64


# Inputs -------------------------------------------------------------------------------------


def _f(x):
    return None if x in ("", None) else float(x)


def load_rows(path):
    """X0's budget rows, typed."""
    out = []
    for r in ec.read_csv(path):
        out.append({**r, "seed": int(r["seed"]), "alpha": float(r["alpha"]),
                    "budget": int(r["budget"]), "full_context_step": int(r["full_context_step"]),
                    **{k: _f(r[k]) for k in ("R_net_tail", "R_bayes", "E", "R_f_set",
                                              "E_over_Rf_set", "E_over_RfS", "A_final",
                                              "I_final", "last_quarter_slope")},
                    **{k: r[k] == "true" for k in ("collapsed_run", "collapsed_in_tail",
                                                   "flat_at_N", "below_S_P10")},
                    "unstable_at_N": {"true": True, "false": False}.get(r["unstable_at_N"]),
                    "run": f"{r['run_name']}/seed{r['seed']}"})  # fmt: skip
    return out


def excluded_b(rows):
    """{run: reasons}: (b) drops collapsed runs and runs rule 1.4 flags at their final step."""
    last = {}
    for r in rows:
        last[r["run"]] = max(last.get(r["run"], 0), r["budget"])
    out = {}
    for r in rows:
        why = out.setdefault(r["run"], set())
        if r["collapsed_run"]:
            why.add("collapsed")
        if r["budget"] == last[r["run"]] and r["unstable_at_N"]:
            why.add("unstable (rule 1.4 at the final step)")
    return {k: sorted(v) for k, v in sorted(out.items()) if v}


def readout_ai(paths):
    """{(run, N): (A, I)} from the readout's per-run CSVs (fam_S)."""
    out = {}
    for p in paths or []:
        for r in ec.read_csv(p):
            if r.get("A") not in (None, "") and r.get("N"):
                run = r["run"] if r["run"].startswith("b3/") else f"b3/{r['run']}"
                out[(run, int(r["N"]))] = (float(r["A"]), float(r.get("I") or "nan"))
    return out


# Per-replicate statistics -------------------------------------------------------------------


def _log_pos(y):
    y = np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    return ok


def fe_slope(x, y, groups):
    """OLS slope of y on x with one intercept per group (fixed effects); None if not estimable."""
    x, y, g = np.asarray(x, float), np.asarray(y, float), list(groups)
    levels = sorted(set(g))
    if len(x) < len(levels) + 1:
        return None
    X = np.column_stack([x] + [[1.0 if gi == lv else 0.0 for gi in g] for lv in levels])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    return float(beta[0])


def traj_replicates(rows, drop):
    """{(parent, seed): [rows]} of the trajectory cells on fam_S, without the runs in drop."""
    out = {}
    for r in rows:
        if r["block"] == "b3_traj" and r["evalset"] == "fam_S" and r["run"] not in drop:
            out.setdefault((r["parent"], r["seed"]), []).append(r)
    return dict(sorted(out.items()))


def rep_slopes(reps, axis):
    """Per replicate: the slope of log E/R on log N (alpha FE) or log alpha (N FE)."""
    vals, info = {}, {}
    for k, rs in reps.items():
        y = np.array([r["E_over_RfS"] for r in rs])
        ok = _log_pos(y)
        rs2 = [r for r, o in zip(rs, ok, strict=True) if o]
        if axis == "N":
            s = fe_slope([np.log(r["budget"]) for r in rs2], np.log(y[ok]),
                         [r["alpha"] for r in rs2])  # fmt: skip
        else:
            s = fe_slope([np.log(r["alpha"]) for r in rs2], np.log(y[ok]),
                         [r["budget"] for r in rs2])  # fmt: skip
        vals[k] = s
        info[k] = {"n_points": int(ok.sum()), "n_nonpositive": int((~ok).sum())}
    return vals, info


def equal_alphaN_pairs(budgets):
    """((alpha_small, 2N), (alpha_large, N)): the budget pairs with equal alpha N."""
    b = sorted(budgets)
    out = []
    for n1, n2 in itertools.pairwise(b):
        if n2 == 2 * n1:
            out += [((0.05, n2), (0.1, n1)), ((0.25, n2), (0.5, n1))]
    return out


def rep_equal_alphaN(reps):
    vals, info = {}, {}
    for k, rs in reps.items():
        by = {(r["alpha"], r["budget"]): r["E_over_RfS"] for r in rs}
        d = []
        pairs = equal_alphaN_pairs({r["budget"] for r in rs})
        for small, large in pairs:
            a, b = by.get(small), by.get(large)
            if a and b and a > 0 and b > 0:
                d.append(float(np.log(b) - np.log(a)))
        vals[k] = float(np.mean(d)) if d else None
        info[k] = {"n_pairs": len(d), "pairs": [list(map(list, p)) for p in pairs]}
    return vals, info


def g_over_r(r):
    return (r["R_net_tail"] - r["R_f_set"]) / r["R_f_set"]


def alpha0(rows, drop):
    """{(parent, seed): (slope of G/R on log N, G/R at the largest budget)} on fam_S."""
    out = {}
    for r in rows:
        if r["block"] == "b3_alpha0" and r["evalset"] == "fam_S" and r["run"] not in drop:
            out.setdefault((r["parent"], r["seed"]), []).append(r)
    res = {}
    for k, rs in sorted(out.items()):
        rs = sorted(rs, key=lambda r: r["budget"])
        x = np.log([r["budget"] for r in rs])
        y = np.array([g_over_r(r) for r in rs])
        res[k] = {
            "slope": float(np.polyfit(x, y, 1)[0]) if len(rs) >= 2 else None,
            "G_over_R_last": float(y[-1]),
            "last_budget": rs[-1]["budget"],
            "G_over_R": dict(zip([r["budget"] for r in rs], y.tolist(), strict=True)),
        }
    return res


def dilution(rows, drop):
    """({(parent, seed): slope of log E/R on log share}, {(parent, share): [E/R per seed]})."""
    reps, cells = {}, {}
    for r in rows:
        if r["block"] == "b3_dilution" and r["evalset"] == "fam_S" and r["run"] not in drop:
            reps.setdefault((r["parent"], r["seed"]), []).append(r)
            cells.setdefault((r["parent"], round(r["alpha"], 6)), []).append(r["E_over_RfS"])
    slopes, info = {}, {}
    for k, rs in sorted(reps.items()):
        y = np.array([r["E_over_RfS"] for r in rs])
        ok = _log_pos(y)
        x = np.log([r["alpha"] for r, o in zip(rs, ok, strict=True) if o])
        slopes[k] = float(np.polyfit(x, np.log(y[ok]), 1)[0]) if ok.sum() >= 2 else None
        info[k] = {"n_shares": int(ok.sum()), "n_nonpositive": int((~ok).sum())}
    return slopes, info, dict(sorted(cells.items()))


def _keyed(d):
    return {f"{k[0]}/seed{k[1]}" if isinstance(k[1], int) else f"{k[0]}/{k[1]}": v
            for k, v in d.items()}  # fmt: skip


# Tested ids ---------------------------------------------------------------------------------


def tested(rows, drop_b):
    """Main and (b) of B3-01 to B3-10, before the FDR step."""
    versions = {"main": set(), "b": set(drop_b)}
    parts = {}
    for v, drop in versions.items():
        reps = traj_replicates(rows, drop)
        sN, iN = rep_slopes(reps, "N")
        sA, iA = rep_slopes(reps, "alpha")
        eq, ieq = rep_equal_alphaN(reps)
        a0 = alpha0(rows, drop)
        ds, di, cells = dilution(rows, drop)
        parts[v] = {"sN": sN, "iN": iN, "sA": sA, "iA": iA, "eq": eq, "ieq": ieq, "a0": a0,
                    "ds": ds, "di": di, "cells": cells}  # fmt: skip

    def tt(v, key, null=0.0, sub=None):
        d = parts[v][key]
        vals = [x[sub] if sub else x for x in d.values()]
        out = ec.t_test(vals, null)
        out["clusters"] = list(_keyed(d))
        return out

    specs = [
        ("B3-01", "Does the cost fall with N?", "sN", 0.0, None,
         "slope of log(E/R(f_S)) on log N, alpha fixed effects, per (parent, seed)", False),
        ("B3-02", "Is the N slope -1 (T1)?", "sN", -1.0, None,
         "the same slope, against -1", False),
        ("B3-03", "Does the cost fall with alpha?", "sA", 0.0, None,
         "slope of log(E/R(f_S)) on log alpha, N fixed effects, per (parent, seed)", False),
        ("B3-04", "Is the alpha slope -1 (T1)?", "sA", -1.0, None,
         "the same slope, against -1", False),
        ("B3-05", "At equal alpha N, does the cost still depend on alpha?", "eq", 0.0, None,
         ("mean over the six equal-alpha N pairs of log E/R(larger alpha, N) - log E/R(smaller "
          "alpha, 2N), per (parent, seed)"), False),
        ("B3-06", "With alpha = 0, does G on S stay flat in N (P16)?", "a0", 0.0, "slope",
         "slope of G/R(f_S) on log N per alpha = 0 run", False),
        ("B3-07", "With alpha = 0, is G on S above 0 at 220k?", "a0", 0.0, "G_over_R_last",
         "G/R(f_S) at the largest budget per alpha = 0 run", True),
        ("B3-08", "Does the dilution control's cost fall with share?", "ds", 0.0, None,
         "slope of log(E/R(f_S)) on log share per (parent, seed)", False),
        ("B3-09", "Is the dilution slope -1?", "ds", -1.0, None, "the same slope, against -1",
         False),
    ]  # fmt: skip
    fam = []
    for aid, q, key, null, sub, est, r_units in specs:
        fam.append(ec.result(aid, q, F_B3, est, tt("main", key, null, sub),
                             tt("b", key, null, sub), sorted(drop_b), r_units))  # fmt: skip
    for r in fam:
        k = {"B3-01": "iN", "B3-02": "iN", "B3-03": "iA", "B3-04": "iA", "B3-05": "ieq",
             "B3-08": "di", "B3-09": "di"}.get(r["id"])  # fmt: skip
        if k:
            r["inputs_per_cluster"] = {v: _keyed(parts[v][k]) for v in ("main", "b")}
    cell = []
    for key in parts["main"]["cells"]:
        mm = ec.t_test(parts["main"]["cells"][key])
        bb = ec.t_test(parts["b"]["cells"].get(key, []))
        cell.append({"cell": f"{key[0]}/share{key[1]:.4f}", "parent": key[0], "share": key[1],
                     "main": mm, "b": bb, "r_units": True})  # fmt: skip
    ec.finish(fam)
    ec.finish(cell)
    b310 = ec.result("B3-10", "The dilution cost per cell", F_CELL,
                     "E/R(f_S) per (parent, share), seed-t on 2 df", None, None, sorted(drop_b),
                     True)  # fmt: skip
    b310["cells"] = cell
    b310["strength"] = {c["cell"]: c["strength"] for c in cell}
    return fam, b310, parts


# Descriptive ids ----------------------------------------------------------------------------


def b3_11(parts):
    rows = []
    for v in ("main", "b"):
        p = parts[v]
        for name, d, sub in (("N slope", p["sN"], None), ("alpha slope", p["sA"], None),
                             ("equal-alphaN log ratio", p["eq"], None),
                             ("alpha0 G/R slope", p["a0"], "slope"),
                             ("alpha0 G/R at last budget", p["a0"], "G_over_R_last"),
                             ("dilution share slope", p["ds"], None)):  # fmt: skip
            for parent in ("W", "M"):
                vals = {k[1]: (x[sub] if sub else x) for k, x in d.items() if k[0] == parent}
                good = [x for x in vals.values() if x is not None]
                rows.append({"version": v, "quantity": name, "parent": parent,
                             "seeds": sorted(vals), "values": [vals[s] for s in sorted(vals)],
                             "mean": float(np.mean(good)) if good else None,
                             "n_seeds": len(good)})  # fmt: skip
    return rows


def b3_12(rows):
    keep = ("run", "block", "parent", "alpha", "seed", "budget", "evalset", "flat_at_N",
            "flat_rel_change", "last_quarter_slope", "last_quarter_n_points", "unstable_at_N",
            "unstable_sets_at_N", "below_S_P10", "collapsed_in_tail")  # fmt: skip
    table = [{k: r.get(k) for k in keep} for r in rows]
    summ = {}
    for r in rows:
        s = summ.setdefault((r["block"], r["budget"], r["evalset"]),
                            {"n": 0, "flat": 0, "unstable": 0, "below_S_P10": 0})  # fmt: skip
        s["n"] += 1
        s["flat"] += bool(r["flat_at_N"])
        s["unstable"] += bool(r["unstable_at_N"])
        s["below_S_P10"] += bool(r["below_S_P10"])
    summary = [{"block": k[0], "budget": k[1], "evalset": k[2], **v}
               for k, v in sorted(summ.items(), key=str)]  # fmt: skip
    return table, summary


def run_configs(cfg_dir):
    """{run_name: config} for B3's trajectory, dilution and reference cells."""
    out = {}
    for p in sorted(Path(cfg_dir).rglob("[0-9]*.json")):
        c = json.loads(p.read_text())
        if "run_name" in c:
            out[c["run_name"]] = c
    return out


def b3_13(scan_path, cfgs):
    """Collapse episodes with their distance to the nearest curriculum transition."""
    scan = json.loads(Path(scan_path).read_text())
    eps = []
    for r in scan["runs"]:
        rel, seed = r["run"].rsplit("/seed", 1)
        cfg = cfgs.get(f"b3/{rel}")
        if cfg is None:
            continue
        tr = cfg["training"]
        pts = tr["curriculum"]["points"]
        fc = x0.d.full_context_step(tr["curriculum"])
        trans = list(range(pts["interval"], fc + 1, pts["interval"]))
        gap = tr.get("eval_every_steps") or 2500
        steps = sorted({int(p["step"]) for p in r["points"]})
        start = 0
        for i in range(1, len(steps) + 1):
            if i == len(steps) or steps[i] - steps[i - 1] > gap:
                ep = steps[start:i]
                near = min(trans, key=lambda t: abs(t - ep[0])) if trans else None
                eps.append({"run": r["run"], "block": "b3_ref" if "p10_ref" in rel else "b3",
                            "seed": int(seed), "onset": ep[0], "last": ep[-1],
                            "n_points": len(ep), "curriculum_interval": pts["interval"],
                            "full_context_step": fc, "after_full_context": ep[0] >= fc,
                            "nearest_transition": near,
                            "distance_to_nearest_transition": None if near is None
                            else abs(ep[0] - near),
                            "recovered_by_end": ep[-1] < tr["train_steps"],
                            "train_steps": tr["train_steps"]})  # fmt: skip
                start = i
    shared = {}
    for e in eps:
        shared.setdefault((e["seed"], e["onset"]), []).append(e["run"])
    shared = [{"seed": k[0], "onset": k[1], "runs": v} for k, v in sorted(shared.items())
              if len(v) > 1]  # fmt: skip
    return eps, shared


def floor_fit(rows):
    """E/R = C_floor + C_sh/N + C_k/(alpha N), NNLS with each row divided by its observed value."""
    y = np.array([r["E_over_RfS"] for r in rows])
    ok = np.isfinite(y) & (y > 0)
    rs = [r for r, o in zip(rows, ok, strict=True) if o]
    if len(rs) < 4:
        return None
    X = np.array([[1.0, 1 / r["budget"], 1 / (r["alpha"] * r["budget"])] for r in rs])
    yy = y[ok]
    coef, _ = nnls(X / yy[:, None], np.ones(len(yy)))
    fit = X @ coef
    budgets = sorted({r["budget"] for r in rs})
    share = {}
    for N in budgets:
        idx = [i for i, r in enumerate(rs) if r["budget"] == N]
        share[N] = float(np.mean([coef[0] / fit[i] for i in idx if fit[i] > 0]))
    return {"C_floor": float(coef[0]), "C_sh": float(coef[1]), "C_k": float(coef[2]),
            "N_star_sh": float(coef[1] / coef[0]) if coef[0] > 0 else None,
            "rel_rmse": float(np.sqrt(np.mean((fit / yy - 1) ** 2))), "n_points": len(rs),
            "n_nonpositive": int((~ok).sum()), "floor_share_by_budget": share}  # fmt: skip


def b3_l1(rows, drop_b):
    out = []
    for v, drop in (("main", set()), ("b", set(drop_b))):
        reps = traj_replicates(rows, drop)
        for parent in ("W", "M"):
            pr = [r for k, rs in reps.items() if k[0] == parent for r in rs]
            out.append({"version": v, "unit": parent, **(floor_fit(pr) or {})})
        for k, rs in reps.items():
            out.append({"version": v, "unit": f"{k[0]}/seed{k[1]}", **(floor_fit(rs) or {})})
    return out


# Long table and figures ---------------------------------------------------------------------


def long_table(rows, cfgs, drop_b, ai):
    out = []
    for r in rows:
        c = cfgs.get(r["run_name"], {})
        tr, task = c.get("training", {}), c.get("task", {})
        a, i = ai.get((r["run"], r["budget"]), (None, None)) if r["evalset"] == "fam_S" else (
            None, None)  # fmt: skip
        out.append({"run": r["run"], "block": r["block"], "cell": r["run_name"],
                    "families": task.get("families"), "weights": task.get("weights"),
                    "seed": r["seed"], "arch": "gate cell (configs default)",
                    "lr": tr.get("learning_rate"),
                    "curriculum_interval": r["curriculum_interval"],
                    "budget_steps": r["budget"],
                    "budget_tasks": r["budget"] * tr.get("batch_size", BATCH),
                    "set": r["evalset"], "R_net_tail": r["R_net_tail"],
                    "R_bayes_P": r["R_bayes"], "R_f_k": r["R_f_set"], "E_j": r["E"],
                    "E_over_Rf": r["E_over_Rf_set"], "A_j": a, "I_j": i,
                    "A_final": r["A_final"], "I_final": r["I_final"],
                    "collapsed": r["collapsed_run"], "unstable_at_N": r["unstable_at_N"],
                    "excluded_in_b": r["run"] in drop_b})  # fmt: skip
    return out


def figures(out, rows, drop_b):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, parent in zip(axes, ("W", "M"), strict=True):
        for a in sorted({r["alpha"] for r in rows if r["block"] == "b3_traj"}):
            for s in (0, 1):
                rs = sorted([r for r in rows if r["block"] == "b3_traj" and r["parent"] == parent
                             and r["alpha"] == a and r["seed"] == s
                             and r["evalset"] == "fam_S"], key=lambda r: r["budget"])  # fmt: skip
                if not rs:
                    continue
                y = [r["E_over_RfS"] if r["E_over_RfS"] > 0 else np.nan for r in rs]
                ax.plot([r["budget"] for r in rs], y, marker="o" if s == 0 else "s",
                        fillstyle="full" if rs[0]["run"] not in drop_b else "none",
                        label=f"α {a}" if s == 0 else None, lw=1)  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{parent} + S")
        ax.set_xlabel("budget N (steps)")
    axes[0].set_ylabel("E / R(f_S) on fam_S")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"B3 cost against N {ec.LABEL}; open markers: dropped in (b)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "b3_cost_vs_N.pdf")
    files.append("b3_cost_vs_N.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for parent, m in (("W", "o"), ("M", "s")):
        for r in rows:
            if r["block"] == "b3_dilution" and r["parent"] == parent and r["evalset"] == "fam_S":
                ax.plot(r["alpha"], r["E_over_RfS"] if r["E_over_RfS"] > 0 else np.nan, m,
                        color="C0" if parent == "W" else "C1",
                        fillstyle="full" if r["run"] not in drop_b else "none")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("S's share")
    ax.set_ylabel("E / R(f_S) on fam_S")
    ax.set_title(f"Dilution control (W: circles, M: squares)\n{ec.LABEL}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "b3_dilution.pdf")
    files.append("b3_dilution.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for r0 in sorted({(r["parent"], r["seed"]) for r in rows if r["block"] == "b3_alpha0"}):
        rs = sorted([r for r in rows if r["block"] == "b3_alpha0" and r["evalset"] == "fam_S"
                     and (r["parent"], r["seed"]) == r0], key=lambda r: r["budget"])  # fmt: skip
        ax.plot([r["budget"] for r in rs], [g_over_r(r) for r in rs], marker="o",
                fillstyle="full" if rs[0]["run"] not in drop_b else "none",
                label=f"{r0[0]} seed {r0[1]}")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("budget N (steps)")
    ax.set_ylabel("G / R(f_S) on fam_S")
    ax.legend(fontsize=7)
    ax.set_title(f"α = 0: the parent alone, scored on S\n{ec.LABEL}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "b3_alpha0.pdf")
    files.append("b3_alpha0.pdf")
    plt.close(fig)
    return files


# Main ---------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--xblock", default="results/b3/xblock/budget_readout.csv")
    ap.add_argument("--xblock-manifest", default="results/b3/xblock/manifest.json")
    ap.add_argument("--collapse", default="results/b3/collapse_b3.json")
    ap.add_argument("--configs", default="configs/b3")
    ap.add_argument("--readout-runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    git = run_meta.script_git_state("explore_b3.py", args.allow_dirty)
    rows = load_rows(args.xblock)
    drop = excluded_b(rows)
    cfgs = run_configs(args.configs)
    ai = readout_ai(args.readout_runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fam, b310, parts = tested(rows, drop)
    written = []
    for r in [*fam, b310]:
        name = f"{r['id'].lower().replace('-', '_')}.json"
        ec.write_json(out / name, r)
        written.append(name)
    tests = []
    for r in fam:
        for v in ("main", "b"):
            x = r[v]
            tests.append({"id": r["id"], "family": r["family"], "version": v,
                          "estimate": x["estimate"], "null": x["null"], "effect": x["effect"],
                          "lo": x["interval"]["lo"], "hi": x["interval"]["hi"], "p": x["p"],
                          "q": x.get("q"), "q_BY": x.get("q_BY"), "n": x["n"], "df": x["df"],
                          "median": x["median"], "values": x["values"],
                          "strength": r["strength"] if v == "main" else None})  # fmt: skip
    for c in b310["cells"]:
        for v in ("main", "b"):
            x = c[v]
            tests.append({"id": "B3-10", "family": F_CELL, "version": v, "cell": c["cell"],
                          "estimate": x["estimate"], "null": x["null"], "effect": x["effect"],
                          "lo": x["interval"]["lo"], "hi": x["interval"]["hi"], "p": x["p"],
                          "q": x.get("q"), "q_BY": x.get("q_BY"), "n": x["n"], "df": x["df"],
                          "median": x["median"], "values": x["values"],
                          "strength": c["strength"] if v == "main" else None})  # fmt: skip
    ec.write_csv(out / "b3_tests.csv", tests)
    written.append("b3_tests.csv")

    excl = sorted(drop)
    d11 = b3_11(parts)
    ec.write_json(out / "b3_11.json", ec.descriptive("B3-11", "The slopes per parent", d11, excl))
    ec.write_csv(out / "b3_11.csv", d11)
    t12, s12 = b3_12(rows)
    ec.write_json(
        out / "b3_12.json",
        ec.descriptive(
            "B3-12", "Per-budget diagnostics", s12, excl, note="row-level table in b3_12.csv"
        ),
    )
    ec.write_csv(out / "b3_12.csv", t12)
    eps, shared = b3_13(args.collapse, cfgs)
    d13 = ec.descriptive("B3-13", "Do B3's collapses line up with curriculum transitions?", eps,
                         excl, note="registered scan only; the event-definition variants need "
                         "every set's R0 and are not in the committed files")  # fmt: skip
    d13["shared_onsets_same_seed"] = shared
    ec.write_json(out / "b3_13.json", d13)
    ec.write_csv(out / "b3_13.csv", eps)
    l1 = b3_l1(rows, drop)
    ec.write_json(out / "b3_l1.json", ec.descriptive(
        "B3-L1", "A cost floor: E/R = C_floor + C_sh/N + C_k/(alpha N)", l1, excl, late=True,
        note="devised after the first readout was seen (section 6.1 disclosure)"))  # fmt: skip
    ec.write_csv(out / "b3_l1.csv", l1)
    written += ["b3_11.json", "b3_11.csv", "b3_12.json", "b3_12.csv", "b3_13.json", "b3_13.csv",
                "b3_l1.json", "b3_l1.csv"]  # fmt: skip
    ec.write_csv(out / "b3_runs_long.csv", long_table(rows, cfgs, drop, ai))
    written.append("b3_runs_long.csv")
    if not args.no_figures:
        written += figures(out, rows, drop)

    inputs = [ec.input_rec(args.xblock), ec.input_rec(args.collapse)]
    if Path(args.xblock_manifest).exists():
        inputs.append(ec.input_rec(args.xblock_manifest))
    inputs += [ec.input_rec(p) for p in args.readout_runs]
    inputs += [ec.input_rec(p) for p in sorted(Path(args.configs).rglob("*.json"))]
    manifest = {
        "block": "b3", "tool": "scripts/explore_b3.py", "ids": IDS, "label": ec.LABEL,
        "git": git, "inputs": inputs, "n_boot": None, "stream": None, "seed": None,
        "inference": "t on replicate or seed values (section 2.1, B3 row); no resampling",
        "families": {F_B3: IDS_TESTED[:-1], F_CELL: ["B3-10 (6 cells)"], "F-late": list(LATE)},
        "excluded_in_b": drop,
        "excluded_note": ("section 2.2 says B3's (b) drops 6 runs: the scan's 6 collapsed runs "
                          "include the 2 P10 reference runs, which no id here uses; within the "
                          "42 analysed runs, collapsed (4) union unstable at the final step (3) "
                          "is 7"),
        "n_rows": len(rows), "outputs": [ec.file_rec(out / f) for f in sorted(set(written))],
    }  # fmt: skip
    ec.write_json(out / "manifest.json", manifest)

    print(f"B3 explore: {len(rows)} rows; (b) drops {len(drop)} runs")
    for r in fam:
        m, b = r["main"], r["b"]
        print(
            f"  {r['id']}: est {m['estimate']:+.3f} [{m['interval']['lo']:+.3f}, "
            f"{m['interval']['hi']:+.3f}] p {m['p']:.3g} q {m['q']:.3g} n {m['n']} | (b) "
            f"{b['estimate']:+.3f} q {b['q']:.3g} n {b['n']} -> {r['strength']}"
        )
    for c in b310["cells"]:
        print(
            f"  B3-10 {c['cell']}: {c['main']['estimate']:+.3f} q {c['main']['q']:.3g} "
            f"-> {c['strength']}"
        )


if __name__ == "__main__":
    main()
