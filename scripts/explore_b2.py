"""B2's exploratory analyses, ids B2-01 to B2-09.

Inputs:

- the B2 readout's per-run table (b2_item1_runs.csv: the tail-mean risk R of every run on both of
  its pair's family sets, per arm rep, acc, orc and seed);
- its per-pair table (b2_item1_pairs.csv: R(f_P') and R(f_k) on each set; these references do not
  depend on the seed);
- the registered results/b2/summary/b2_summary.json (rule 1.4's unstable runs, H4's r);
- the readout's collapse episodes (b2_item3_collapse_episodes.csv);
- the snapshot-averaging headline (b2_tail_average_headline.csv).

The readout files come from B2's readout and tail-averaging scripts, which read the run folders
(not part of this release). They are recorded by SHA-256 in the manifest, and the per-run table
is written as b2_runs_long.csv.

Costs (Prop. 4, b2_b4_design.three_costs) on the added family's set Q_j, in units of R(f_j):

- c_stat = R_rep - R_acc;
- c_gate = (R_acc - R(f_P')) - (R_orc - R(f_j));
- c_comp = R_orc - R(f_j);
- raw acc - orc.

A pair's value is the cost of its arm means over the seeds kept, as the registered mechanics have
it. Main and (b): (b) drops the union of the collapsed runs (the readout's flag, from the
registered scan) and rule 1.4's unstable runs (b2_summary.json).

Inference:

- B2-01 to B2-04: exact sign-flip randomization on the 6 pair means. The smallest two-sided p is
  0.031.
- B2-05: per pair, a seed-t on 2 df of the per-seed costs. With --tasks, the task-only
  variance of the H4 device (from scripts/explore_b2_tasks.py) is added to the squared
  standard error; without it, the JSON says it is missing.

Families: F-B2 is B2-01 to B2-04 (m = 4); F-B2pair is B2-05 (m = 24). Each gets BH and BY,
separately in main and (b). A result is strong at BH q < 0.05 with |effect| >= 0.05. The
consistency checks (all six pairs share the sign, (b) agrees) are reported beside the label.

Descriptive ids:

- B2-06: the cost split per pair, on both sets, with seed medians.
- B2-08: snapshot averaging.
- B2-09: collapse onsets and loss jumps.
- B2-07 (Gate-a and Gate-b; with --tasks): per pair and set, c_gate split into its A part
  (A_P of acc - A_Q of orc), its I part (I_P of acc) and the mean-zero rest. Per pair, c_gate(P')
  (the mean over the two sets) against W_P' = E_P'[pi^2 (1 - pi)^2 a^2] and V(P') (Gate-a
  predicts c_gate(P') proportional to W_P', with W_P' <= V(P')/4). Across pairs, the
  Spearman correlation of c_gate(P') with W_P' (n = 6, descriptive).

Usage (from a clean checkout):
  PYTHONPATH=src python scripts/explore_b2.py --out results/b2/explore \
      --runs-table <readout>/b2_item1_runs.csv \
      --pairs-table <readout>/b2_item1_pairs.csv \
      --episodes <readout>/b2_item3_collapse_episodes.csv \
      --tail-average <tail_average>/b2_tail_average_headline.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_common as ec

from cpfn.eval import b2_b4_design as d
from cpfn.utils import run_meta

ARMS = ("rep", "acc", "orc")
COSTS = ("c_stat", "c_gate", "c_comp", "raw_acc_minus_orc")
COST_NAMES = {
    "c_stat": "the statistical cost c_stat",
    "c_gate": "the gating cost c_gate",
    "c_comp": "the computational cost c_comp",
    "raw_acc_minus_orc": "raw acc - orc",
}
ANCHORS = ("W+S", "M+S")
NOTE_TVAR = "seed-t on 2 df plus the task-only variance (the H4 device), from --tasks"
NOTE_NO_TVAR = (
    "the task-only bootstrap variance (the H4 device) is not added: it needs the "
    "per-task predictions (--tasks)"
)
IDS = [f"B2-{i:02d}" for i in range(1, 10)]


def _b(x):
    return str(x).strip().lower() == "true"


def load(runs_csv, pairs_csv, summary):
    """(runs, refs, unstable): runs typed; refs[(pair, set)] = (R_fPp, R_fk)."""
    runs = []
    for r in ec.read_csv(runs_csv):
        runs.append({**r, "seed": int(r["seed"]), "R": float(r["R"]),
                     "collapsed_run": _b(r["collapsed_run"])})  # fmt: skip
    refs = {}
    for r in ec.read_csv(pairs_csv):
        if r["variant"] == "all_runs":
            refs[(r["pair"], r["set"])] = (float(r["R_fPp.value"]), float(r["R_fk.value"]))
    reg = json.loads(Path(summary).read_text())
    unstable = {u.removeprefix("b2/") for u in reg["stability"]["unstable"]}
    return runs, refs, unstable, reg


def excluded_b(runs, unstable):
    out = {}
    for r in runs:
        why = set()
        if r["collapsed_run"]:
            why.add("collapsed")
        if r["run"] in unstable:
            why.add("unstable (rule 1.4, registered)")
        if why:
            out.setdefault(r["run"], set()).update(why)
    return {k: sorted(v) for k, v in sorted(out.items())}


def cells(runs, drop):
    """{(pair, set, role): {arm: {seed: R}}} without the runs in drop."""
    out = {}
    for r in runs:
        if r["run"] in drop:
            continue
        key = (r["pair"], r["set"], r["role"])
        out.setdefault(key, {a: {} for a in ARMS})[r["arm"]][r["seed"]] = r["R"]
    return out


def pair_costs(arms, ref):
    """The costs of the arm means (over each arm's kept seeds), relative to R(f_k) of the set."""
    if any(not arms[a] for a in ARMS):
        return None
    R = {a: float(np.mean(list(arms[a].values()))) for a in ARMS}
    c = d.three_costs(R["rep"], R["acc"], R["orc"], *ref)
    return {k: c[k] / ref[1] for k in (*COSTS, "E_rep", "E_acc", "V_k")}


def seed_costs(arms, ref):
    """{seed: costs / R(f_k)} for the seeds every arm kept."""
    seeds = set.intersection(*(set(arms[a]) for a in ARMS))
    out = {}
    for s in sorted(seeds):
        c = d.three_costs(arms["rep"][s], arms["acc"][s], arms["orc"][s], *ref)
        out[s] = {k: c[k] / ref[1] for k in (*COSTS, "E_rep", "E_acc", "V_k")}
    return out


def tables(runs, refs, drop):
    """Per (pair, set): the pair value, the per-seed values, and the seed median."""
    rows, per_seed = [], []
    for (pair, st, role), arms in sorted(cells(runs, drop).items()):
        ref = refs[(pair, st)]
        pc = pair_costs(arms, ref)
        sc = seed_costs(arms, ref)
        row = {
            "pair": pair,
            "set": st,
            "role": role,
            "anchor": pair in ANCHORS,
            "R_fPp": ref[0],
            "R_fk": ref[1],
            "n_seeds": {a: len(arms[a]) for a in ARMS},
            "seeds_all_arms": sorted(sc),
        }
        for k in (*COSTS, "E_rep", "E_acc", "V_k"):
            row[k] = None if pc is None else pc[k]
            vals = [sc[s][k] for s in sc]
            row[f"{k}_seed_median"] = float(np.median(vals)) if vals else None
        rows.append(row)
        for s, c in sc.items():
            per_seed.append({"pair": pair, "set": st, "role": role, "seed": s, **c})
    return rows, per_seed


def tested(runs, refs, drop, tvar=None):
    ver = {"main": set(), "b": set(drop)}
    tab = {v: tables(runs, refs, dr) for v, dr in ver.items()}
    fam = []
    for i, c in enumerate(COSTS, start=1):
        res = {}
        for v in ver:
            jrows = [r for r in tab[v][0] if r["role"] == "j"]
            res[v] = ec.sign_flip([r[c] for r in jrows])
            res[v]["clusters"] = [r["pair"] for r in jrows]
            for grp, sel in (("anchors", True), ("quantile_pairs", False)):
                g = [r[c] for r in jrows if r["anchor"] == sel and r[c] is not None]
                res[v][f"mean_{grp}"] = float(np.mean(g)) if g else None
        fam.append(ec.result(f"B2-{i:02d}", f"Is {COST_NAMES[c]} non-zero across pairs?", "F-B2",
                             f"mean over the 6 pairs of {c} / R(f_j) on Q_j", res["main"],
                             res["b"], sorted(drop), r_units=True))  # fmt: skip
    ec.finish(fam)
    pair_tests = []
    for v in ver:
        seeds = tab[v][1]
        for pair in sorted({r["pair"] for r in seeds}):
            for c in COSTS:
                vals = [r[c] for r in seeds if r["pair"] == pair and r["role"] == "j"]
                t = ec.t_test(vals, extra_var=(tvar or {}).get((pair, v, c), 0.0))
                pair_tests.append({"version": v, "pair": pair, "cost": c, "res": t})
    cellres = []
    for pair in sorted({x["pair"] for x in pair_tests}):
        for c in COSTS:
            m = next(x["res"] for x in pair_tests if x["version"] == "main" and x["pair"] == pair
                     and x["cost"] == c)  # fmt: skip
            b = next((x["res"] for x in pair_tests if x["version"] == "b" and x["pair"] == pair
                      and x["cost"] == c), None)  # fmt: skip
            cellres.append({"cell": f"{pair}/{c}", "pair": pair, "cost": c, "main": m, "b": b,
                            "r_units": True})  # fmt: skip
    ec.finish(cellres)
    b205 = ec.result("B2-05", "The same four costs, per pair", "F-B2pair",
                     "cost / R(f_j) on Q_j per pair, seed-t on 2 df", None, None, sorted(drop),
                     True,
                     note=NOTE_TVAR if tvar else NOTE_NO_TVAR)  # fmt: skip
    b205["cells"] = cellres
    b205["strength"] = {c["cell"]: c["strength"] for c in cellres}
    return fam, b205, tab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-table", required=True)
    ap.add_argument("--pairs-table", required=True)
    ap.add_argument("--summary", default="results/b2/summary/b2_summary.json")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--tail-average", required=True)
    ap.add_argument("--tasks", default=None, help="b2_tasks.json from explore_b2_tasks.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    git = run_meta.script_git_state("explore_b2.py", args.allow_dirty)
    tasks = json.loads(Path(args.tasks).read_text()) if args.tasks else None
    tvar = None
    if tasks:
        tvar = {(r["pair"], r["version"], c): r[c] for r in tasks["task_variance_Q_j"]
                for c in COSTS}  # fmt: skip
    runs, refs, unstable, reg = load(args.runs_table, args.pairs_table, args.summary)
    drop = excluded_b(runs, unstable)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excl = sorted(drop)

    fam, b205, tab = tested(runs, refs, drop, tvar)
    written = []
    for r in [*fam, b205]:
        name = f"{r['id'].lower().replace('-', '_')}.json"
        ec.write_json(out / name, r)
        written.append(name)
    tests = []
    for r in fam:
        for v in ("main", "b"):
            x = r[v]
            tests.append({"id": r["id"], "family": "F-B2", "version": v, "estimate": x["estimate"],
                          "p": x["p"], "q": x.get("q"), "q_BY": x.get("q_BY"), "n": x["n"],
                          "median": x["median"], "range": x.get("range"),
                          "leave_one_out_range": x.get("leave_one_out_range"),
                          "mean_anchors": x.get("mean_anchors"),
                          "mean_quantile_pairs": x.get("mean_quantile_pairs"),
                          "values": x["values"],
                          "strength": r["strength"] if v == "main" else None})  # fmt: skip
    for c in b205["cells"]:
        for v in ("main", "b"):
            x = c[v]
            if x is None:
                continue
            tests.append({"id": "B2-05", "family": "F-B2pair", "version": v, "cell": c["cell"],
                          "estimate": x["estimate"], "lo": x["interval"]["lo"],
                          "hi": x["interval"]["hi"], "p": x["p"], "q": x.get("q"),
                          "q_BY": x.get("q_BY"), "n": x["n"], "median": x["median"],
                          "values": x["values"],
                          "strength": c["strength"] if v == "main" else None})  # fmt: skip
    ec.write_csv(out / "b2_tests.csv", tests)
    written.append("b2_tests.csv")

    rows6 = [{"version": v, **r} for v in ("main", "b") for r in tab[v][0]]
    h4 = reg.get("h4", {})
    d6 = ec.descriptive("B2-06", "How the cost splits, pair by pair", rows6, excl,
                        note="costs in units of R(f_k) of each set; the registered H4 r is "
                        "cited, not re-reported")  # fmt: skip
    d6["registered_h4"] = {"r": h4.get("r"), "ci": h4.get("ci"), "seed_t": h4.get("seed_t"),
                           "source": "results/b2/summary/b2_summary.json"}  # fmt: skip
    ec.write_json(out / "b2_06.json", d6)
    ec.write_csv(out / "b2_06.csv", rows6)
    ec.write_csv(out / "b2_seed_costs.csv",
                 [{"version": v, **r} for v in ("main", "b") for r in tab[v][1]])  # fmt: skip
    if tasks:
        g7 = gate_readout(tasks, drop)
        ec.write_json(out / "b2_07.json", g7)
        ec.write_csv(out / "b2_07.csv", g7["rows"])
        ec.write_csv(out / "b2_07_pairs.csv", g7["pairs"])
        written += ["b2_07.csv", "b2_07_pairs.csv"]
    else:
        ec.write_json(out / "b2_07.json", {
            "id": "B2-07", "question": "Gate-a and Gate-b readouts", "strength": "pending",
            "status": "needs a task job (scripts/explore_b2_tasks.py, then --tasks): W_P' and "
                      "V(P') from the eval sets' per-task posteriors, and the A and I parts of "
                      "c_gate from the acc and orc arms' per-task predictions",
            "label": ec.LABEL, "seen_before_plan": True, "added_after_results": False})  # fmt: skip
    tav = ec.read_csv(args.tail_average)
    ec.write_json(out / "b2_08.json", ec.descriptive(
        "B2-08", "Does averaging the tail snapshots change the cost split?", tav, excl,
        note="tail-averaged snapshots (window 1 equals the curve exactly)"))  # fmt: skip
    ec.write_csv(out / "b2_08.csv", tav)
    eps = ec.read_csv(args.episodes)
    ec.write_json(out / "b2_09.json", ec.descriptive(
        "B2-09", "When do B2's collapses start, and with what loss?", eps, excl,
        note="registered scan; loss jump = 3x the median of the previous 20,000 steps; the "
             "event-definition variants need every set's R0 and are not computed"))  # fmt: skip
    ec.write_csv(out / "b2_09.csv", eps)
    long = []
    for r in runs:
        ref = refs[(r["pair"], r["set"])]
        long.append({**{k: r[k] for k in ("pair", "k", "j", "set", "role", "arm", "seed", "run",
                                          "tail_steps", "R", "collapsed_run")},
                     "block": "b2", "R_bayes_P": ref[0], "R_f_k": ref[1], "E_j": r["R"] - ref[0],
                     "unstable": r["run"] in unstable,
                     "excluded_in_b": r["run"] in drop})  # fmt: skip
    ec.write_csv(out / "b2_runs_long.csv", long)
    written += ["b2_06.json", "b2_06.csv", "b2_seed_costs.csv", "b2_07.json", "b2_08.json",
                "b2_08.csv", "b2_09.json", "b2_09.csv", "b2_runs_long.csv"]  # fmt: skip
    written += figure(out, tab)

    inputs = [ec.input_rec(p) for p in (args.runs_table, args.pairs_table, args.summary,
                                        args.episodes, args.tail_average)]  # fmt: skip
    if args.tasks:
        inputs.append(ec.input_rec(args.tasks))
    manifest = {
        "block": "b2", "tool": "scripts/explore_b2.py", "ids": IDS, "label": ec.LABEL,
        "git": git, "inputs": inputs, "n_boot": None, "stream": None, "seed": None,
        "inference": "exact sign-flip on the 6 pair means (B2-01 to 04); B2-05: "
                     + (NOTE_TVAR if tvar else NOTE_NO_TVAR),
        "families": {"F-B2": IDS[:4], "F-B2pair": ["B2-05 (24 cells)"]},
        "smallest_attainable_p": 2 / 64, "excluded_in_b": drop,
        "outputs": [ec.file_rec(out / f) for f in sorted(set(written))],
    }  # fmt: skip
    ec.write_json(out / "manifest.json", manifest)
    print(f"B2 explore: {len(runs)} run-set rows; (b) drops {len(drop)} runs")
    for r in fam:
        m, b = r["main"], r["b"]
        print(f"  {r['id']}: mean {m['estimate']:+.3f} range [{m['range'][0]:+.3f}, "
              f"{m['range'][1]:+.3f}] p {m['p']:.3g} q {m['q']:.3g} | (b) {b['estimate']:+.3f} "
              f"q {b['q']:.3g} -> {r['strength']} (all six same sign: "
              f"{r['checks'].get('all_clusters_same_sign')})")  # fmt: skip
    n_strong = sum(c["strength"] == "strong" for c in b205["cells"])
    print(f"  B2-05: {n_strong} of {len(b205['cells'])} pair-cost cells strong")


def gate_readout(tasks, drop):
    """B2-07 from the per-task export: c_gate's A, I and rest parts per (pair, set), and per pair
    c_gate(P') against W_P' and V(P'), in main and (b) (arm means over each arm's kept seeds)."""
    from scipy.stats import spearmanr

    sets = {(r["pair"], r["set"]): r for r in tasks["per_set"]}
    rows, per_pair = [], {}
    for v, excl in (("main", set()), ("b", set(drop))):
        for (pair, st), ps in sorted(sets.items()):
            rr = [r for r in tasks["runs"]
                  if (r["pair"], r["set"]) == (pair, st) and r["run"] not in excl]  # fmt: skip

            def m(arm, key, rr=rr):
                vals = [r[key] for r in rr if r["arm"] == arm]
                return float(np.mean(vals)) if vals else None

            if m("acc", "R") is None or m("orc", "R") is None:
                continue
            c_gate = (m("acc", "R") - ps["R_fPp"]) - (m("orc", "R") - ps["R_fq"])
            part_a = m("acc", "A_P") - m("orc", "A_Q")
            part_i = m("acc", "I_P")
            rest = m("acc", "O_P") - m("orc", "O_Q")
            rows.append({"version": v, "pair": pair, "set": st, "role": ps["role"],
                         "c_gate": c_gate, "c_gate_A": part_a, "c_gate_I": part_i,
                         "c_gate_rest": rest, "check_sum": part_a + part_i + rest - c_gate,
                         "R_fPp": ps["R_fPp"], "R_fq": ps["R_fq"], "V_q": ps["V_q"],
                         "c_gate_over_R_fq": c_gate / ps["R_fq"]})  # fmt: skip
            d = per_pair.setdefault((v, pair), {"c": [], "a": [], "i": [], "rp": []})
            d["c"].append(c_gate)
            d["a"].append(part_a)
            d["i"].append(part_i)
            d["rp"].append(ps["R_fPp"])
    pairs = []
    for (v, pair), d in sorted(per_pair.items()):
        ps = next(r for r in tasks["per_set"] if r["pair"] == pair)
        unit = float(np.mean(d["rp"]))
        c = float(np.mean(d["c"]))
        pairs.append({"version": v, "pair": pair, "c_gate_Pp": c,
                      "c_gate_Pp_A": float(np.mean(d["a"])),
                      "c_gate_Pp_I": float(np.mean(d["i"])), "W_Pp": ps["W_Pp"],
                      "V_Pp": ps["V_Pp"], "E_Pp_pi_1mpi_a2": ps["E_Pp_pi_1mpi_a2"],
                      "W_over_V": ps["W_Pp"] / ps["V_Pp"] if ps["V_Pp"] else None,
                      "c_gate_Pp_over_W": c / ps["W_Pp"] if ps["W_Pp"] else None,
                      "R_Pp_fPp": unit, "c_gate_Pp_over_R": c / unit})  # fmt: skip
    spear = {}
    for v in ("main", "b"):
        pp = [p for p in pairs if p["version"] == v]
        if len(pp) >= 3:
            r = spearmanr([p["c_gate_Pp"] for p in pp], [p["W_Pp"] for p in pp])
            spear[v] = {"rho": float(r.statistic), "n": len(pp)}
    out = ec.descriptive("B2-07", "Gate-a and Gate-b readouts", rows, sorted(drop),
                         note="c_gate = A part + I part + a mean-zero rest, exactly per task; "
                         "Gate-a predicts c_gate(P') proportional to W_P' with W_P' <= V(P')/4; "
                         "n = 6 pairs, descriptive")  # fmt: skip
    out["pairs"] = pairs
    out["spearman_c_gate_Pp_vs_W_Pp"] = spear
    out["W_le_V_over_4"] = {p["pair"]: p["W_over_V"] is not None and p["W_over_V"] <= 0.25
                            for p in pairs if p["version"] == "main"}  # fmt: skip
    return out


def figure(out, tab):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in tab["main"][0] if r["role"] == "j"]
    pairs = [r["pair"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(pairs))
    for i, c in enumerate(("c_stat", "c_gate", "c_comp")):
        ax.bar(x + (i - 1) * 0.25, [r[c] for r in rows], 0.25, label=c)
    rb = {r["pair"]: r for r in tab["b"][0] if r["role"] == "j"}
    for i, c in enumerate(("c_stat", "c_gate", "c_comp")):
        ax.plot(x + (i - 1) * 0.25, [rb[p][c] if p in rb else np.nan for p in pairs], "o",
                mfc="none", mec="k", ms=4)  # fmt: skip
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x, pairs, rotation=20, fontsize=7)
    ax.set_ylabel("cost / R(f_j) on Q_j")
    ax.legend(fontsize=7)
    ax.set_title(f"B2 cost split per pair (bars: main; open: (b)) {ec.LABEL}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "b2_cost_split.pdf")
    plt.close(fig)
    return ["b2_cost_split.pdf"]


if __name__ == "__main__":
    main()
