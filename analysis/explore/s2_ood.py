"""Study 2's out-of-prior behaviour (post hoc exploratory, not registered).

Reads only the 384 eval_summary.json files of Study 2's main runs (<root>/<prior>/seed<k>), each
holding, per bank set fam_<k>, the network's risk, R_bayes_P (the prior's own Bayes estimator f_P',
misspecified when k is not in P'), bayes_risk = R_k(f_k) and M, A, I with their *_norm (over
R_k(f_k)). No new evaluation, no per-task prediction.

- cell_rows: per (prior P', set k): the network's excess over f_P', (risk - R_bayes_P)/R_k(f_k),
  its A and I parts, Bayes's out-of-prior cost M/R_k(f_k), membership, |P'|, and the novelty of k
  with respect to P' (min over P''s families of B0 stage a's novelty_bh; NaN for a member).
- pair_rows: per Study 2 design pair (S, j), P' = S + j, and each family k in neither:
  dN = (risk_S - risk_P')/R_k(f_k) (seeds paired by number), dB = (R_bayes_S - R_bayes_P')/R_k(f_k),
  gap = dN - dB.
Each per-cell value is the mean over seeds with a seed-t 90% interval (t on n - 1 df; seed variance
only, since the files hold one risk per set). Summaries: shares, medians, Spearman correlations with
cluster-resampled 90% intervals (priors for (i) to (iii), pairs for (iv); 2,000 resamples, seed 0).

Usage:
  python analysis/explore/s2_ood.py --roots ROOT [ROOT ...] --pairs results/s2/summary/pairs.csv \
      --stage-a <stage a table.csv[.gz]> --out results/s2/ood
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

LABEL = "post hoc exploratory, not registered"
PLAN = "the out-of-prior analysis plan"
LEVEL = 0.90
N_BOOT = 2000
BAYES_KEYS = ("R_bayes_P", "bayes_risk", "M_norm")


def load_runs(roots):
    """{(prior, seed): eval dict} over every <root>/<prior>/seed<k>/eval_summary.json."""
    runs, where = {}, {}
    for root in map(Path, roots):
        for f in sorted(root.glob("*/seed*/eval_summary.json")):
            key = (f.parent.parent.name, int(f.parent.name[4:]))
            if key in runs:
                sys.exit(f"{key[0]}/seed{key[1]} is in two roots ({where[key]}, {root})")
            runs[key], where[key] = json.loads(f.read_text())["eval"], root
    if not runs:
        sys.exit(f"no eval_summary.json under {roots}")
    seeds = {}
    for p, s in runs:
        seeds.setdefault(p, set()).add(s)
    want = set.union(*seeds.values())
    if bad := sorted(p for p, ss in seeds.items() if ss != want):
        sys.exit(f"priors without all seeds {sorted(want)}: {bad}")
    return runs


def seed_t(x, level=LEVEL):
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return m, math.nan, math.nan
    h = float(sps.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h


def _priors(runs):
    out = {}
    for (p, s), ev in sorted(runs.items()):
        out.setdefault(p, {"families": ev["stratified"]["families"], "seeds": []})["seeds"].append(
            s
        )
    return out


def _bank(runs):
    ev = next(iter(runs.values()))
    return [k[4:] for k in ev if k.startswith("fam_")]


def _constant(runs, prior, seeds, k, key):
    v = np.array([runs[(prior, s)][f"fam_{k}"][key] for s in seeds])
    if np.max(np.abs(v - v[0])) > 1e-9 * max(1.0, abs(v[0])):
        sys.exit(f"{prior} on fam_{k}: {key} differs across seeds ({v.min()} to {v.max()})")
    return float(v[0])


def novelty(families, k, nov):
    return min(nov[(i, k)] for i in families)


def cell_rows(runs, nov):
    rows = []
    for p, info in _priors(runs).items():
        fams, seeds = info["families"], info["seeds"]
        for k in _bank(runs):
            b = {key: _constant(runs, p, seeds, k, key) for key in BAYES_KEYS}
            sets = [runs[(p, s)][f"fam_{k}"] for s in seeds]
            e = np.array([(x["risk"] - x["R_bayes_P"]) / x["bayes_risk"] for x in sets])
            m, lo, hi = seed_t(e)
            member = k in fams
            n = math.nan if member or not nov else novelty(fams, k, nov)
            rows.append({
                "prior": p, "k": k, "member": member, "prior_size": len(fams),
                "n_seeds": len(seeds), "excess": m, "excess_lo": lo, "excess_hi": hi,
                "A_norm": float(np.mean([x["A_norm"] for x in sets])),
                "I_norm": float(np.mean([x["I_norm"] for x in sets])),
                "M_norm": b["M_norm"], "R_bayes_P": b["R_bayes_P"], "R_k_fk": b["bayes_risk"],
                "novelty": n, "log_novelty": math.log(n) if math.isfinite(n) and n > 0 else math.nan,
            })  # fmt: skip
    return rows


def _find_prior(priors, fams):
    hit = [p for p, info in priors.items() if set(info["families"]) == set(fams)]
    if len(hit) != 1:
        sys.exit(f"no single prior with families {sorted(fams)}: {hit}")
    return hit[0]


def pair_rows(runs, pairs):
    """pairs: [(S name 'a+b', j, K)]."""
    priors, bank, rows = _priors(runs), _bank(runs), []
    for S, j, K in pairs:
        pS = _find_prior(priors, S.split("+"))
        pP = _find_prior(priors, [*S.split("+"), j])
        seeds = sorted(set(priors[pS]["seeds"]) & set(priors[pP]["seeds"]))
        for k in bank:
            if k in priors[pP]["families"]:
                continue
            br = _constant(runs, pP, seeds, k, "bayes_risk")
            dB = (
                _constant(runs, pS, seeds, k, "R_bayes_P")
                - _constant(runs, pP, seeds, k, "R_bayes_P")
            ) / br
            dN = np.array([(runs[(pS, s)][f"fam_{k}"]["risk"] - runs[(pP, s)][f"fam_{k}"]["risk"]) / br
                           for s in seeds])  # fmt: skip
            m, lo, hi = seed_t(dN)
            g, glo, ghi = seed_t(dN - dB)
            rows.append({
                "pair": f"{S}->{j}", "S": S, "j": j, "K": int(K), "k": k, "prior_S": pS,
                "prior_Pp": pP, "n_seeds": len(seeds), "dN": m, "dN_lo": lo, "dN_hi": hi, "dB": dB,
                "gap": g, "gap_lo": glo, "gap_hi": ghi,
            })  # fmt: skip
    return rows


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return math.nan
    return float(sps.spearmanr(x[ok], y[ok])[0])


def cluster_boot(rows, cluster, stat, n_boot=N_BOOT, seed=0):
    """Point and 90% percentile interval of stat(rows) with whole clusters resampled."""
    ids = sorted({r[cluster] for r in rows})
    by = {c: [r for r in rows if r[cluster] == c] for c in ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        v = stat([r for i in pick for r in by[ids[i]]])
        if math.isfinite(v):
            draws.append(v)
    q = (1 - LEVEL) / 2
    ci = (
        [float(np.quantile(draws, q)), float(np.quantile(draws, 1 - q))]
        if draws
        else [math.nan] * 2
    )
    return float(stat(rows)), ci


def _share(rows, f):
    return float(np.mean([bool(f(r)) for r in rows])) if rows else math.nan


def cell_summary(rows, n_boot=N_BOOT):
    def block(rs):
        if not rs:
            return {"n_cells": 0}
        e = np.array([r["excess"] for r in rs])
        return {
            "n_cells": len(rs),
            "excess_median": float(np.median(e)),
            "excess_quartiles": [float(np.quantile(e, 0.25)), float(np.quantile(e, 0.75))],
            "share_beats_fPp": _share(rs, lambda r: r["excess_hi"] < 0),
            "share_worse_than_fPp": _share(rs, lambda r: r["excess_lo"] > 0),
            "M_norm_median": float(np.median([r["M_norm"] for r in rs])),
            "A_norm_median": float(np.median([r["A_norm"] for r in rs])),
            "I_norm_median": float(np.median([r["I_norm"] for r in rs])),
            "share_I_negative": _share(rs, lambda r: r["I_norm"] < 0),
            "A_over_M_median": float(
                np.median([r["A_norm"] / r["M_norm"] for r in rs if r["M_norm"] > 0])
            )
            if any(r["M_norm"] > 0 for r in rs)
            else math.nan,
        }

    non = [r for r in rows if not r["member"]]
    mem = [r for r in rows if r["member"]]
    out = {"nonmember": block(non), "member": block(mem), "by_prior_size": {}}
    for size in sorted({r["prior_size"] for r in rows}):
        out["by_prior_size"][str(size)] = {
            "n_priors": len({r["prior"] for r in rows if r["prior_size"] == size}),
            "nonmember": block([r for r in non if r["prior_size"] == size]),
            "member": block([r for r in mem if r["prior_size"] == size]),
        }
    nov = {}
    for key in ("excess", "M_norm", "A_norm", "I_norm"):
        pt, ci = cluster_boot(non, "prior", lambda rs, key=key: _spearman(
            [r["log_novelty"] for r in rs], [r[key] for r in rs]), n_boot)  # fmt: skip
        nov[key] = {"spearman_with_log_novelty": pt, "ci90_prior_resampled": ci}
    out["novelty"] = nov
    return out


def pair_summary(rows, n_boot=N_BOOT):
    sp, sp_ci = cluster_boot(rows, "pair", lambda rs: _spearman([r["dN"] for r in rs],
                                                               [r["dB"] for r in rs]), n_boot)  # fmt: skip
    same = lambda rs: _share(rs, lambda r: np.sign(r["dN"]) == np.sign(r["dB"]))
    ss, ss_ci = cluster_boot(rows, "pair", same, n_boot)
    out = {
        "n_cells": len(rows), "n_pairs": len({r["pair"] for r in rows}),
        "spearman": sp, "spearman_ci90": sp_ci, "same_sign_share": ss, "same_sign_ci90": ss_ci,
        "share_dB_positive": _share(rows, lambda r: r["dB"] > 0),
        "share_dN_positive": _share(rows, lambda r: r["dN"] > 0),
        "share_dN_interval_above_0": _share(rows, lambda r: r["dN_lo"] > 0),
        "share_dN_interval_below_0": _share(rows, lambda r: r["dN_hi"] < 0),
        "share_gap_interval_excludes_0": _share(rows, lambda r: r["gap_lo"] > 0 or r["gap_hi"] < 0),
        "gap_median": float(np.median([r["gap"] for r in rows])) if rows else math.nan,
        "dB_median": float(np.median([r["dB"] for r in rows])) if rows else math.nan,
        "dN_median": float(np.median([r["dN"] for r in rows])) if rows else math.nan,
        "by_K": {},
    }  # fmt: skip
    for K in sorted({r["K"] for r in rows}):
        rs = [r for r in rows if r["K"] == K]
        out["by_K"][str(K)] = {"n_cells": len(rs), "n_pairs": len({r["pair"] for r in rs}),
                               "spearman": _spearman([r["dN"] for r in rs], [r["dB"] for r in rs]),
                               "same_sign_share": same(rs),
                               "gap_median": float(np.median([r["gap"] for r in rs]))}  # fmt: skip
    return out


def read_novelty(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return {(r["S"], r["j"]): float(r["novelty_bh"]) for r in csv.DictReader(f)}


def read_pairs(path):
    with open(path) as f:
        return sorted({(r["S"], r["j"], int(r["K"])) for r in csv.DictReader(f)},
                      key=lambda t: (t[2], t[0], t[1]))  # fmt: skip


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def figure(cells, prs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), constrained_layout=True)
    non = [r for r in cells if not r["member"]]
    mem = [r for r in cells if r["member"]]
    a = ax[0]
    a.axhline(0, color="0.6", lw=0.8)
    sc = a.scatter([r["log_novelty"] for r in non], [r["excess"] for r in non], s=12,
                   c=[r["prior_size"] for r in non], cmap="viridis", edgecolors="none",
                   label="families outside $P'$")  # fmt: skip
    if mem:
        lo = min(r["log_novelty"] for r in non) - 0.4
        a.scatter([lo] * len(mem), [r["excess"] for r in mem], s=12, marker="_", color="0.3",
                  label="families in $P'$ (at left)")  # fmt: skip
    a.set_yscale("symlog", linthresh=0.1)
    a.set_xlabel("log novelty of $k$ with respect to $P'$")
    a.set_ylabel("$(R_k(\\mathrm{net}_{P'}) - R_k(f_{P'}))/R_k(f_k)$")
    a.set_title("(a) network against its prior's Bayes estimator", fontsize=10)
    a.legend(fontsize=8, loc="upper left", frameon=False)
    fig.colorbar(sc, ax=a, label="$|P'|$", shrink=0.8)
    b = ax[1]
    b.axhline(0, color="0.6", lw=0.8)
    b.axvline(0, color="0.6", lw=0.8)
    xs = np.array([r["dB"] for r in prs])
    ys = np.array([r["dN"] for r in prs])
    lim = max(np.abs(xs).max(), np.abs(ys).max()) * 1.1
    b.plot([-lim, lim], [-lim, lim], color="0.4", lw=0.8, ls="--", label="$\\Delta_N=\\Delta_B$")
    sc2 = b.scatter(xs, ys, s=12, c=[r["K"] for r in prs], cmap="viridis", edgecolors="none")
    b.set_xscale("symlog", linthresh=0.01)
    b.set_yscale("symlog", linthresh=0.01)
    b.set_xlabel("$\\Delta_B^{\\mathrm{OOD}}$ (Bayes gain from adding $j$, on $k\\notin P'$)")
    b.set_ylabel("$\\Delta_N^{\\mathrm{OOD}}$ (network gain)")
    b.set_title("(b) adding $j$, outside the prior", fontsize=10)
    b.legend(fontsize=8, loc="upper left", frameon=False)
    fig.colorbar(sc2, ax=b, label="$K$", shrink=0.8)
    fig.savefig(out / "s2_ood.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--pairs", required=True, help="Study 2's results/s2/summary/pairs.csv")
    ap.add_argument("--stage-a", required=True, help="B0 stage a table (novelty_bh per (S, j))")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--no-figure", action="store_true")
    # Study 2b applies this script unchanged under its own label: these two only rename the record
    ap.add_argument("--label", default=LABEL, help="the label written into summary.json")
    ap.add_argument("--plan", default=PLAN, help="the plan named in summary.json")
    a = ap.parse_args(argv)
    # the git state before any output is written (an output folder inside the checkout is untracked)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent, check=True).stdout.strip()  # fmt: skip
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                    cwd=Path(__file__).parent, check=True).stdout.strip())  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    runs = load_runs(a.roots)
    cells = cell_rows(runs, read_novelty(a.stage_a))
    prs = pair_rows(runs, read_pairs(a.pairs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "cells.csv", cells)
    _write_csv(out / "pair_cells.csv", prs)
    files = sorted(f for r in map(Path, a.roots) for f in r.glob("*/seed*/eval_summary.json"))
    digest = hashlib.sha256("".join(f"{_sha(f)}  {f.parent.parent.name}/{f.parent.name}\n"
                                    for f in files).encode()).hexdigest()  # fmt: skip
    summary = {
        "label": a.label, "plan": a.plan,
        "git": {"commit": commit, "dirty": dirty},
        "inputs": {"n_runs": len(runs), "n_priors": len(_priors(runs)),
                   "seeds": sorted({s for _, s in runs}), "roots": [str(r) for r in a.roots],
                   "eval_summaries_digest": digest, "pairs": {"path": a.pairs, "sha256": _sha(a.pairs)},
                   "stage_a": {"path": a.stage_a, "sha256": _sha(a.stage_a)}},
        "level": LEVEL, "n_boot": a.n_boot,
        "interval_note": "seed-t over seeds (seed variance only; one risk per set in the files)",
        **cell_summary(cells, a.n_boot),
        "pairs_ood": pair_summary(prs, a.n_boot),
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not a.no_figure:
        figure(cells, prs, out)
    print(
        json.dumps({k: summary[k] for k in ("nonmember", "member", "pairs_ood")}, indent=1)[:3000]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
