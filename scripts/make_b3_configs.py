"""Write B3's config cells and the P10 reference cell.

Usage: python scripts/make_b3_configs.py --out DIR [--trajectory | --per-budget]
       python scripts/make_b3_configs.py --check-p10 RUNS   # the reference cell's seed*/ dirs

B3's pairs are B2's anchor pairs ({W}, S) and ({M}, S) (K = 1), each at
alpha in {0.02, 0.05, 0.1, 0.25, 0.5} (weights 1 - alpha on the parent, alpha on S) and
N in {S/4, S/2, S, 2S} (b2_b4_design.b3_budgets: 27,500 to 220,000 steps), all on the P10
curriculum. Writes DIR/00.json, ... (seeds 0 1), then the two alpha = 0 cells, {W} and {M}
alone to 2S (b2_b4_design.b3_alpha0_cells); DIR/ref/00.json, the K = 1 gate cell on P10 for the
convergence check (seeds 0 1 2); DIR/dilution/, the dilution-matched control ({W}, S) and
({M}, S) with S at share 1/3, 1/5, 1/7 on B1's protocol (b2_b4_design.dilution_cells; seeds
0 1 2, exploratory, outside H3's analysis set); and DIR/manifest.json. Cells carry no seed;
exp b3 refuses a dirty tree.

The registered generation (b2_b4_design.B3_TRAJECTORY_REGISTERED) is the trajectory option, and
it is the default: one cell per (pair, alpha) to 2S with a snapshot and a curve point at every
budget (10 cells, 20 runs). --per-budget writes one cell per budget (40 cells, 80 runs) instead;
it is not the registered generation, and the manifest and stderr say so.

--check-p10 RUNS: the P10 convergence check on the reference cell's runs: run0.pick_s on
conf_s00.5_strong, then b2_b4_design.p10_check against S; writes RUNS/p10_check.json and prints
it. It reads the reference cell only, never a B2 or B3 run.
"""

import argparse
import json
import sys
from pathlib import Path

from cpfn.eval import b1_design
from cpfn.eval import b2_b4_design as d
from cpfn.eval.curves import K1_GATE, pick_s
from cpfn.utils import run_meta
from cpfn.utils.run_meta import REPO


def write(out, cells):
    out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cells):
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out")
    what.add_argument("--check-p10")
    gen = ap.add_mutually_exclusive_group()
    gen.add_argument("--trajectory", action="store_true", help="the registered default")
    gen.add_argument("--per-budget", action="store_true", help="one cell per budget (not the rule)")
    args = ap.parse_args()
    S = b1_design.step_budget()
    if args.check_p10:
        runs = Path(args.check_p10)
        result = d.p10_check(pick_s(runs, K1_GATE["select_set"]), S)
        text = json.dumps(result, indent=1)
        (runs / "p10_check.json").write_text(text + "\n")
        print(text)
        return
    base = json.loads((REPO / K1_GATE["cell"]).read_text())
    pairs = [{"S": [k], "j": j, "role": "anchor"} for k, j in d.B2_ANCHORS]
    trajectory = (not args.per_budget) if d.B3_TRAJECTORY_REGISTERED else args.trajectory
    registered = trajectory == d.B3_TRAJECTORY_REGISTERED
    cells = d.b3_cells(base, pairs, S, b1_design.BANK, trajectory=trajectory)
    alpha0 = d.b3_alpha0_cells(base, pairs, S, b1_design.BANK)
    ref = d.b3_reference_cell(base, S)
    dilution = d.dilution_cells(base, S, b1_design.BANK)
    out = Path(args.out)
    write(out, cells + alpha0)
    write(out / "ref", [ref])
    write(out / "dilution", dilution)
    manifest = {
        "block": "b3",
        "pairs": pairs,
        "alphas": list(d.B3_ALPHAS),
        "budgets": d.b3_budgets(S),
        "trajectory": trajectory,
        "registered_generation": registered,
        "rule": "B3's registered design, with trajectory cells",
        "S": S,
        "seeds": d.SEEDS["b3"],
        "ref_seeds": d.SEEDS["b3_ref"],
        "git_commit": run_meta.git_state()[0],
        "cells": [c["run_name"] for c in cells + alpha0],
        "alpha0_cells": [c["run_name"] for c in alpha0],
        "ref": [ref["run_name"]],
        "dilution": {
            "role": "exploratory control, outside H3's analysis set and the Holm family",
            "shares_match_K": list(d.DILUTION_KS),
            "parents": list(d.DILUTION_PARENTS),
            "seeds": d.SEEDS["b3_dil"],
            "cells": [c["run_name"] for c in dilution],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if not registered:
        print(
            "not the registered B3 generation (the trajectory cells are registered)",
            file=sys.stderr,
        )
    print(f"wrote manifest.json, {len(cells) + len(alpha0)} cells, ref/00.json, and "
          f"{len(dilution)} dilution cells to {out}")  # fmt: skip


if __name__ == "__main__":
    main()
