"""B2's per-task export for B2-07 and B2-05. It reads the runs' curve predictions and the eval
sets, so it runs where those are stored (a CPU job). It is a data export with no test;
scripts/explore_b2.py reads its JSON (--tasks).

For every B2 pair (k, j), on both family sets q in {k, j}, from the eval set (tau, the experts f
and the log marginals) and each run's tail predictions (the last three curve points up to its
budget, as the registered outcome):

- Per (pair, set, arm, seed), with f the run's tail-mean prediction, f_P' the pair's Bayes
  estimator (weights 1/2, 1/2) and f_q the set's own expert, these means over the set's tasks
  (decompose.decomposition's terms; E = A_P + I_P + O_P and G = A_Q + O_Q exactly per task):
  - R = (f - tau)^2;
  - A_P = (f - f_P')^2, I_P = 2 (f - f_P')(f_P' - f_q), O_P = 2 (f - f_P')(f_q - tau);
  - A_Q = (f - f_q)^2, O_Q = 2 (f - f_q)(f_q - tau).
- Per (pair, set):
  - R(f_P') and R(f_q);
  - V_q = R_q(f_P') - R_q(f_q);
  - the Gate-a terms: with pi the posterior
    probability of j under P' and a = f_k - f_j, the means of pi^2 (1 - pi)^2 a^2 and of
    pi (1 - pi) a^2.

  Over P' (the equal mixture of the two sets):
  - W_P' = E_P'[pi^2 (1 - pi)^2 a^2];
  - V(P') = (V_k + V_j) / 2;
  - E_P'[pi (1 - pi) a^2].
- Per pair and version (main, and (b) without the runs given by --exclude), on Q_j: the
  task-only variance of each cost's task mean (c_stat, c_gate, c_comp, raw acc - orc, from the
  seed-mean per-task errors of each arm's kept seeds), in units of R(f_j)^2: var over tasks / n.
  This is the analytic value of the task-only bootstrap variance (the H4 device).

Usage (from a clean checkout; --exclude takes (b)'s runs from results/b2/explore):
  python scripts/explore_b2_tasks.py --runs "$CPFN_DATA/runs" --configs configs/b2 \
      --exclude results/b2/explore/manifest.json --out "$CPFN_DATA/explore/b2_tasks"
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cpfn.pfns.evaluate import family_reference
from cpfn.priors.families import mix_experts
from cpfn.utils import paths, run_meta

ARMS = ("rep", "acc", "orc")
TAIL_POINTS = 3
COSTS = ("c_stat", "c_gate", "c_comp", "raw_acc_minus_orc")


def load_set(path):
    with np.load(path) as E:
        return {k: E[k] for k in ("tau", "f", "logm", "pool_names", "family_index")}


def cells_from_configs(cfg_dir):
    cfg_dir = Path(cfg_dir)
    man = json.loads((cfg_dir / "manifest.json").read_text())
    cells = {}
    for p in sorted(cfg_dir.glob("[0-9]*.json")):
        c = json.loads(p.read_text())
        b = c["b2"]
        cells[(b["S"][0], b["j"], b["arm"])] = {
            "run_name": c["run_name"],
            "train_steps": c["training"]["train_steps"],
        }
    pairs = [(p["S"][0], p["j"]) for p in man["pairs"]]
    return man, pairs, cells


def tail_prediction(run_dir, set_name, budget):
    """(tail steps, the mean of the tail predictions): the last three curve points <= budget on
    the set, a step logged twice keeping its last row."""
    rows = {}
    with open(Path(run_dir) / "eval_curve.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["evalset"] == set_name:
                    rows[int(r["step"])] = r
    steps = sorted(s for s in rows if s <= budget)[-TAIL_POINTS:]
    if len(steps) < TAIL_POINTS:
        raise SystemExit(f"{run_dir}: fewer than {TAIL_POINTS} curve points on {set_name}")
    P = np.stack([np.load(Path(run_dir) / "curve" / f"pred_{set_name}_step{s}.npy") for s in steps])
    return steps, P.astype(np.float64)


def terms(P, tau, fP, fq):
    """Per-task terms of the tail predictions P (points, tasks), averaged over the points."""
    out = {k: 0.0 for k in ("R", "A_P", "I_P", "O_P", "A_Q", "O_Q")}
    for f in P:
        out["R"] = out["R"] + (f - tau) ** 2
        out["A_P"] = out["A_P"] + (f - fP) ** 2
        out["I_P"] = out["I_P"] + 2 * (f - fP) * (fP - fq)
        out["O_P"] = out["O_P"] + 2 * (f - fP) * (fq - tau)
        out["A_Q"] = out["A_Q"] + (f - fq) ** 2
        out["O_Q"] = out["O_Q"] + 2 * (f - fq) * (fq - tau)
    return {k: v / len(P) for k, v in out.items()}


def gate_terms(E, k, j, n):
    """Per-task pi (posterior of j under P' = {k, j} at 1/2, 1/2) and a = f_k - f_j."""
    names = [str(x) for x in E["pool_names"]]
    cols = [names.index(k), names.index(j)]
    mx = mix_experts(E["f"][:n, cols], E["logm"][:n, cols], np.array([0.5, 0.5]))
    pi = mx["pi"][:, 1].astype(np.float64)
    a = (E["f"][:n, cols[0]] - E["f"][:n, cols[1]]).astype(np.float64)
    return pi, a


def task_var(err_by_arm, fP, fq, tau, unit):
    """Task-only variance of each cost's task mean, from seed-mean per-task errors per arm."""
    m = {a: np.mean(v, axis=0) for a, v in err_by_arm.items()}
    rP, rq = (fP - tau) ** 2, (fq - tau) ** 2
    per_task = {"c_stat": m["rep"] - m["acc"], "c_gate": (m["acc"] - rP) - (m["orc"] - rq),
                "c_comp": m["orc"] - rq, "raw_acc_minus_orc": m["acc"] - m["orc"]}  # fmt: skip
    n = len(tau)
    return {c: float(np.var(v / unit, ddof=1) / n) for c, v in per_task.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--runs-label", default="$CPFN_DATA/runs")
    ap.add_argument("--configs", default="configs/b2")
    ap.add_argument("--evalsets", default=None, help="default $CPFN_DATA/evalsets")
    ap.add_argument("--exclude", default=None, help="a manifest with excluded_in_b (B2's (b))")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    git = run_meta.script_git_state("explore_b2_tasks.py", args.allow_dirty)
    man, pairs, cells = cells_from_configs(args.configs)
    seeds = man.get("seeds", [0, 1, 2])
    ev = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    drop = set()
    if args.exclude:
        drop = set(json.loads(Path(args.exclude).read_text()).get("excluded_in_b", {}))
    root = Path(args.runs)
    sets, set_recs, runs, per_set, variances = {}, {}, [], [], []
    for k, j in pairs:
        pair = f"{k}+{j}"
        gate = {}
        for q in (k, j):
            name = f"fam_{q}"
            if name not in sets:
                path = ev / f"{name}.npz"
                sets[name] = load_set(path)
                set_recs[name] = {"sha256": run_meta.sha256_file(path),
                                  "n_tasks": int(sets[name]["tau"].size)}  # fmt: skip
            E = sets[name]
            preds = {}
            for arm in ARMS:
                c = cells[(k, j, arm)]
                for s in seeds:
                    d = root / c["run_name"] / f"seed{s}"
                    steps, P = tail_prediction(d, name, c["train_steps"])
                    preds[(arm, s)] = (steps, P, c["run_name"].split("/", 1)[1] + f"/seed{s}")
            n = min(P.shape[1] for _, P, _ in preds.values())
            tau = np.asarray(E["tau"][:n], dtype=np.float64)
            fP = np.asarray(family_reference(E, [k, j], [0.5, 0.5])[:n], dtype=np.float64)
            fq = np.asarray(E["f"][:n, int(E["family_index"])], dtype=np.float64)
            RfP, Rfq = float(np.mean((fP - tau) ** 2)), float(np.mean((fq - tau) ** 2))
            pi, a = gate_terms(E, k, j, n)
            gate[q] = {
                "w": float(np.mean(pi**2 * (1 - pi) ** 2 * a**2)),
                "v_form": float(np.mean(pi * (1 - pi) * a**2)),
                "V": RfP - Rfq,
            }
            per_set.append({"pair": pair, "set": q, "role": "j" if q == j else "k", "n_tasks": n,
                            "R_fPp": RfP, "R_fq": Rfq, "V_q": RfP - Rfq,
                            "mean_pi2_1mpi2_a2": gate[q]["w"],
                            "mean_pi_1mpi_a2": gate[q]["v_form"]})  # fmt: skip
            err = {}
            for (arm, s), (steps, P, rel) in preds.items():
                t = terms(P[:, :n], tau, fP, fq)
                runs.append({"pair": pair, "set": q, "role": "j" if q == j else "k", "arm": arm,
                             "seed": s, "run": rel, "tail_steps": steps,
                             **{key: float(np.mean(v)) for key, v in t.items()}})  # fmt: skip
                err.setdefault(arm, {})[s] = (rel, t["R"])
            if q == j:
                for version, excl in (("main", set()), ("b", drop)):
                    by_arm = {arm: [e for _, (rel, e) in err[arm].items() if rel not in excl]
                              for arm in ARMS}  # fmt: skip
                    if any(not v for v in by_arm.values()):
                        continue
                    variances.append({"pair": pair, "version": version,
                                      **task_var(by_arm, fP, fq, tau, Rfq)})  # fmt: skip
        per_pair = {"W_Pp": (gate[k]["w"] + gate[j]["w"]) / 2,
                    "V_Pp": (gate[k]["V"] + gate[j]["V"]) / 2,
                    "E_Pp_pi_1mpi_a2": (gate[k]["v_form"] + gate[j]["v_form"]) / 2}  # fmt: skip
        for r in per_set:
            if r["pair"] == pair:
                r.update(per_pair)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"tool": "scripts/explore_b2_tasks.py", "ids": ["B2-05", "B2-07"], "git": git,
           "runs_root": args.runs_label, "evalsets": set_recs, "seeds": seeds,
           "excluded_in_b": sorted(drop), "tail_points": TAIL_POINTS,
           "costs": list(COSTS), "per_set": per_set, "runs": runs,
           "task_variance_Q_j": variances}  # fmt: skip
    (out / "b2_tasks.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"b2_tasks: {len(pairs)} pairs, {len(runs)} run-set rows, {len(variances)} variance rows")
    for r in per_set:
        if r["role"] == "j":
            print(
                f"  {r['pair']}: W_P' {r['W_Pp']:.3g}  V(P') {r['V_Pp']:.3g}  "
                f"W/V {r['W_Pp'] / r['V_Pp']:.3f} (Gate-a bound: <= 0.25)"
            )


if __name__ == "__main__":
    main()
