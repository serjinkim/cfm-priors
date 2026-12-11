"""B4's exploratory analyses, ids B4-01 to B4-06.

Inputs:

- the B4 readout's per-run table (b4_item9_runs.csv: the tail-mean risk of every run, nets P = {k}
  and P' = {k, j} of the anchor pairs, at budgets S and S/2, on both sets);
- its per-architecture table (b4_item9_by_arch.csv);
- its JSON (b4_readout.json: the collapse counts by architecture and the lr picks).

These come from B4's readout script, which reads the run folders (not part of this release), and
are recorded by SHA-256. The Bayes
references R(f_P), R(f_P') and R(f_q) on each set do not depend on the network. They are recovered
from the per-architecture rows of all_runs at budget S, as risk mean minus excess. The three
architectures must agree to 1e-9 relative; the largest difference is in the manifest.

Measures, per seed number s, within an architecture:

- E_j = R_j(net_P', s) - R_j(f_P'), over R(f_j) (B4-01);
- Delta_N = R(net_P, s) - R(net_P', s) and Delta_B = R(f_P) - R(f_P');
- gap = Delta_N - Delta_B, over the measure's unit:
  - on Q_k, over R_k(f_k) (B4-02);
  - on Q_j, over R_j(f_j) (B4-03);
  - on P', the equal mixture of Q_k and Q_j, over R_P'(f_P') (B4-04).

Inference: a seed-t on 2 df per (architecture, pair) at budget S. The 24 tests (4 measures × 3
architectures × 2 pairs) form F-B4: BH and BY, main and (b) separately. Strong is BH q < 0.05;
every measure is in R units, so strong also needs |effect| >= 0.05.

Main and (b): (b) drops the collapsed and unstable runs. B4's only one (lr/L4_w256_lr0.003/seed0)
is an lr-sweep run outside these cells, so (b) = main here, and every JSON says so.

Descriptive ids:

- B4-05: everything side by side across architectures and at both budgets. There is no test
  across architectures.
- B4-06: the collapse counts by architecture and the lr sweep's tail ratios.

Usage (from a clean checkout):
  PYTHONPATH=src python scripts/explore_b4.py --out results/b4/explore \
      --runs-table <readout>/b4_item9_runs.csv \
      --by-arch <readout>/b4_item9_by_arch.csv \
      --readout-json <readout>/b4_readout.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_common as ec

from cpfn.utils import run_meta

IDS = [f"B4-{i:02d}" for i in range(1, 7)]
MEASURES = {
    "B4-01": ("E_j", ("Within each architecture, is the cost of adding j (E_j/R(f_j) on Q_j) "
                      "above 0?")),
    "B4-02": ("gap_Q_k", ("Within each architecture, is the P' - P gap (Delta_N - Delta_B) on "
                          "Q_k non-zero?")),
    "B4-03": ("gap_Q_j", "The same gap on Q_j"),
    "B4-04": ("gap_Pp", "The same gap on P'"),
}  # fmt: skip
REL_TOL = 1e-9


def _f(x):
    return None if x in ("", None) else float(x)


def load_runs(path):
    out = []
    for r in ec.read_csv(path):
        out.append({**r, "seed": int(r["seed"]), "R": float(r["R"]), "lr": _f(r["lr"]),
                    "collapsed_run": r["collapsed_run"].strip().lower() == "true"})  # fmt: skip
    return out


def means(runs, arch, pair, budget):
    """{(set, net): mean R over seeds}."""
    acc = {}
    for r in runs:
        if (r["arch"], r["pair"], r["budget"]) == (arch, pair, budget):
            acc.setdefault((r["set"], r["net"]), []).append(r["R"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def references(runs, by_arch):
    """{pair: {(set, who): R}} for who in f_P, f_Pp, f_q, recovered per architecture from the
    readout's all_runs rows at budget S; returns (refs, largest relative disagreement)."""
    per = {}
    for row in ec.read_csv(by_arch):
        if row["variant"] != "all_runs" or row["budget"] != "S" or row["pair"] in ("pooled", ""):
            continue
        arch, pair = row["arch"], row["pair"]
        k, j = pair.split("+")
        m = means(runs, arch, pair, "S")
        v = {c: float(row[f"{c}.value"]) for c in (
            "E_j", "E_k", "G_P", "E_j_over_unit", "delta_B_Q_k", "delta_B_Q_j",
            "gap_Q_k", "gap_over_unit_Q_k")}  # fmt: skip
        ref = {
            (j, "f_Pp"): m[(j, "net_Pp")] - v["E_j"],
            (k, "f_Pp"): m[(k, "net_Pp")] - v["E_k"],
            (k, "f_P"): m[(k, "net_P")] - v["G_P"],
        }
        ref[(j, "f_q")] = v["E_j"] / v["E_j_over_unit"]
        ref[(j, "f_P")] = ref[(j, "f_Pp")] + v["delta_B_Q_j"]
        ref[(k, "f_q")] = v["gap_Q_k"] / v["gap_over_unit_Q_k"]
        per.setdefault(pair, []).append(ref)
    refs, worst = {}, 0.0
    for pair, lst in per.items():
        refs[pair] = {key: float(np.mean([r[key] for r in lst])) for key in lst[0]}
        for r in lst:
            for key, val in r.items():
                worst = max(worst, abs(val - refs[pair][key]) / abs(refs[pair][key]))
    if worst > REL_TOL:
        raise SystemExit(f"the recovered Bayes references disagree across architectures ({worst})")
    return refs, worst


def seed_measures(runs, refs, arch, pair, budget, drop=()):
    """{seed: measures} from the runs of both nets with that seed number (paired by seed)."""
    k, j = pair.split("+")
    ref = refs[pair]
    R = {}
    for r in runs:
        if (r["arch"], r["pair"], r["budget"]) == (arch, pair, budget) and r["run"] not in drop:
            R.setdefault(r["seed"], {})[(r["set"], r["net"])] = r["R"]
    out = {}
    for s, x in sorted(R.items()):
        if len(x) < 4:
            continue
        m = {"E_j": (x[(j, "net_Pp")] - ref[(j, "f_Pp")]) / ref[(j, "f_q")],
             "E_k": (x[(k, "net_Pp")] - ref[(k, "f_Pp")]) / ref[(k, "f_q")],
             "G_P": (x[(k, "net_P")] - ref[(k, "f_P")]) / ref[(k, "f_q")]}  # fmt: skip
        for name, qs in (("Q_k", (k,)), ("Q_j", (j,)), ("Pp", (k, j))):
            dN = np.mean([x[(q, "net_P")] - x[(q, "net_Pp")] for q in qs])
            dB = np.mean([ref[(q, "f_P")] - ref[(q, "f_Pp")] for q in qs])
            unit = np.mean([ref[(q, "f_Pp")] for q in qs]) if name == "Pp" else ref[(qs[0], "f_q")]
            m[f"gap_{name}"] = float((dN - dB) / unit)
            m[f"delta_N_{name}"] = float(dN / unit)
            m[f"delta_B_{name}"] = float(dB / unit)
        out[s] = m
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-table", required=True)
    ap.add_argument("--by-arch", required=True)
    ap.add_argument("--readout-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    git = run_meta.script_git_state("explore_b4.py", args.allow_dirty)
    runs = load_runs(args.runs_table)
    refs, worst = references(runs, args.by_arch)
    rj = json.loads(Path(args.readout_json).read_text())
    drop = {r["run"]: ["collapsed"] for r in runs if r["collapsed_run"]}
    excl_note = ("(b) drops collapsed and unstable runs; B4's only one is an lr-sweep run outside "
                 "these cells (lr/L4_w256_lr0.003/seed0), so (b) = main here")  # fmt: skip
    archs = sorted({r["arch"] for r in runs})
    pairs = sorted({r["pair"] for r in runs}, key=lambda p: (p != "W+S", p))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cells = []
    for aid, (key, question) in MEASURES.items():
        for arch in archs:
            for pair in pairs:
                sm = seed_measures(runs, refs, arch, pair, "S")
                sb = seed_measures(runs, refs, arch, pair, "S", drop)
                cells.append({"id": aid, "measure": key, "question": question,
                              "cell": f"{aid}/{arch}/{pair}", "arch": arch, "pair": pair,
                              "main": ec.t_test([v[key] for v in sm.values()]),
                              "b": ec.t_test([v[key] for v in sb.values()]),
                              "r_units": True})  # fmt: skip
    ec.finish(cells)
    written = []
    for aid, (key, question) in MEASURES.items():
        mine = [c for c in cells if c["id"] == aid]
        r = ec.result(aid, question, "F-B4", f"{key} in R units per (arch, pair) at budget S, "
                      "seed-t on 2 df", None, None, sorted(drop), True, note=excl_note)  # fmt: skip
        r["cells"] = mine
        r["strength"] = {c["cell"]: c["strength"] for c in mine}
        name = f"{aid.lower().replace('-', '_')}.json"
        ec.write_json(out / name, r)
        written.append(name)
    tests = []
    for c in cells:
        for v in ("main", "b"):
            x = c[v]
            tests.append({"id": c["id"], "family": "F-B4", "version": v, "arch": c["arch"],
                          "pair": c["pair"], "estimate": x["estimate"], "lo": x["interval"]["lo"],
                          "hi": x["interval"]["hi"], "p": x["p"], "q": x.get("q"),
                          "q_BY": x.get("q_BY"), "n": x["n"], "median": x["median"],
                          "values": x["values"],
                          "strength": c["strength"] if v == "main" else None})  # fmt: skip
    ec.write_csv(out / "b4_tests.csv", tests)
    written.append("b4_tests.csv")

    side = []
    for budget in ("S", "S/2"):
        for arch in archs:
            for pair in pairs:
                sm = seed_measures(runs, refs, arch, pair, budget)
                keys = sorted(next(iter(sm.values())))
                row = {"arch": arch, "pair": pair, "budget": budget, "n_seeds": len(sm)}
                for key in keys:
                    vals = [v[key] for v in sm.values()]
                    row[key] = float(np.mean(vals))
                    row[f"{key}_seed_median"] = float(np.median(vals))
                side.append(row)
    ec.write_json(out / "b4_05.json", ec.descriptive(
        "B4-05", "How do the cost and the gap change with network size?", side, sorted(drop),
        note="no test across architectures (section 2.1); S/2 descriptive"))  # fmt: skip
    ec.write_csv(out / "b4_05.csv", side)
    d6 = {"collapse_by_arch": rj.get("collapse_by_arch"), "lr": rj.get("lr"),
          "lr_pick": rj.get("lr_pick"), "collapse_scan": rj.get("collapse_scan")}  # fmt: skip
    ec.write_json(out / "b4_06.json", ec.descriptive(
        "B4-06", "The collapse rate by architecture, and the lr check beside the gate cell", d6,
        sorted(drop), note="L8_w128 is B1's run of these priors; the lr check of the gate cell is "
        "joined there"))  # fmt: skip
    long = []
    for r in runs:
        ref = refs[r["pair"]]
        who = "f_Pp" if r["net"] == "net_Pp" else "f_P"
        long.append({**{c: r[c] for c in ("run", "arch", "pair", "k", "j", "prior", "net", "seed",
                                          "budget", "set", "tail_steps", "R", "lr",
                                          "collapsed_run")},
                     "block": "b4", "R_bayes_P": ref[(r["set"], who)],
                     "R_f_k": ref[(r["set"], "f_q")],
                     "E_vs_own_bayes": r["R"] - ref[(r["set"], who)],
                     "excluded_in_b": r["run"] in drop})  # fmt: skip
    ec.write_csv(out / "b4_runs_long.csv", long)
    written += ["b4_05.json", "b4_05.csv", "b4_06.json", "b4_runs_long.csv"]
    written += figure(out, side, archs, pairs)

    manifest = {
        "block": "b4", "tool": "scripts/explore_b4.py", "ids": IDS, "label": ec.LABEL,
        "git": git, "inputs": [ec.input_rec(p) for p in (args.runs_table, args.by_arch,
                                                         args.readout_json)],
        "n_boot": None, "stream": None, "seed": None,
        "inference": "seed-t on 2 df per (architecture, pair) at budget S (section 2.1, B4 row)",
        "families": {"F-B4": [f"{a} (6 cells)" for a in MEASURES]},
        "bayes_references": {p: {f"{q}/{w}": v for (q, w), v in r.items()}
                             for p, r in refs.items()},
        "bayes_references_max_rel_disagreement": worst,
        "excluded_in_b": drop, "excluded_note": excl_note,
        "outputs": [ec.file_rec(out / f) for f in sorted(set(written))],
    }  # fmt: skip
    ec.write_json(out / "manifest.json", manifest)
    print(f"B4 explore: {len(runs)} run rows; refs agree to {worst:.1e}; (b) drops {len(drop)}")
    for c in cells:
        m = c["main"]
        print(
            f"  {c['cell']}: {m['estimate']:+.3f} [{m['interval']['lo']:+.3f}, "
            f"{m['interval']['hi']:+.3f}] q {m['q']:.3g} -> {c['strength']}"
        )


def figure(out, side, archs, pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, key, title in zip(axes, ("E_j", "gap_Q_k", "gap_Q_j", "gap_Pp"),
                              ("E_j / R(f_j)", "gap on Q_k", "gap on Q_j", "gap on P'"),
                              strict=True):  # fmt: skip
        for pair, m in zip(pairs, ("o", "s"), strict=False):
            for budget, fill in (("S", "full"), ("S/2", "none")):
                ys = [next(r[key] for r in side if (r["arch"], r["pair"], r["budget"])
                           == (a, pair, budget)) for a in archs]  # fmt: skip
                ax.plot(range(len(archs)), ys, marker=m, fillstyle=fill,
                        label=f"{pair}, {budget}")  # fmt: skip
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(archs)), archs, fontsize=7)
        ax.set_title(title, fontsize=8)
    axes[0].legend(fontsize=6)
    fig.suptitle(f"B4 by architecture (seed means; S filled, S/2 open) {ec.LABEL}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "b4_by_arch.pdf")
    plt.close(fig)
    return ["b4_by_arch.pdf"]


if __name__ == "__main__":
    main()
