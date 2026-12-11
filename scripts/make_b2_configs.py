"""Write B2's pairs and config cells.

Usage: python scripts/make_b2_configs.py --out DIR [--quantiles 0.25,0.5,0.75,0.95]
                                       [--stage-a PATH] [--tail-snapshots {all,anchors}]

Selects B2's pairs by b2_b4_design.select_b2_pairs: the anchor pairs ({W}, S) and ({M}, S),
forced in, and one pair per label-error quantile, from B0 stage a's Bayes-side columns only
(results/b0/stage_a/table.csv.gz; K = |S| = 1). Writes DIR/manifest.json (the pairs with the
columns the rule read, the quantiles, the table's SHA-256, the seeds, the git commit;
make_b1_configs.py --force-b2 reads its pairs) and one cell per pair and arm, DIR/00.json, ...,
in manifest order (seeds 0 1 2). Arms: rep at S steps, acc at S (K + 1)/K, orc at the acc
budget with the family label; all on the P10 curriculum. Every cell keeps a snapshot at every
curve point (b2_b4_design.B2_EVAL_EVERY, for an exploratory window-averaged reading, about
21 GB); --tail-snapshots anchors keeps them for the two anchor pairs only. The manifest's
rule_registered is true only for the registered quantiles (B2_QUANTILES) and the committed stage
a table (B2_STAGE_A_SHA256). Cells carry no seed; exp b2 refuses a dirty tree.
"""

import argparse
import json
import sys
from pathlib import Path

from cpfn.eval import b1_design
from cpfn.eval import b2_b4_design as d
from cpfn.eval.curves import K1_GATE
from cpfn.utils import run_meta
from cpfn.utils.run_meta import REPO

# The manifest's rule_status, by b2_b4_design.B2_RULE_REGISTERED (written also as rule_registered)
_ANCHORS = "anchors ({W}, S) and ({M}, S) fixed; the quantile pairs "
RULE_STATUS = {
    False: _ANCHORS + "proposed, not registered",
    True: _ANCHORS + "registered",
}


def rule_departures(quantiles, stage_a_sha256):
    """How these arguments depart from the registered rule: quantiles other
    than b2_b4_design.B2_QUANTILES, or a stage a table whose SHA-256 is not the committed
    table's (B2_STAGE_A_SHA256). Empty for the registered rule."""
    out = []
    if tuple(float(q) for q in quantiles) != tuple(d.B2_QUANTILES):
        out.append(f"quantiles {list(quantiles)} (registered: {list(d.B2_QUANTILES)})")
    if stage_a_sha256 != d.B2_STAGE_A_SHA256:
        out.append(f"stage a table SHA-256 {stage_a_sha256} is not the committed table's "
                   f"{d.B2_STAGE_A_SHA256}")  # fmt: skip
    return out


def rule_record(quantiles, stage_a_sha256):
    """(rule_registered, rule_status) for the manifest: registered only when
    b2_b4_design.B2_RULE_REGISTERED is set and the arguments are the registered ones; otherwise the status says why not."""
    departures = rule_departures(quantiles, stage_a_sha256)
    if not d.B2_RULE_REGISTERED:
        return False, RULE_STATUS[False]
    if departures:
        return False, ("not the registered rule: "
                       + "; ".join(departures))  # fmt: skip
    return True, RULE_STATUS[True]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--quantiles",
        default=",".join(f"{q:g}" for q in d.B2_QUANTILES),
        help="label-error quantiles, comma-separated (one pair each after the two anchors)",
    )
    ap.add_argument("--stage-a", default=str(d.STAGE_A_TABLE))
    ap.add_argument("--tail-snapshots", choices=["all", "anchors"], default="all")
    args = ap.parse_args()
    rows = d.load_stage_a(args.stage_a)
    quantiles = [float(q) for q in args.quantiles.split(",")]
    pairs = d.select_b2_pairs(rows, quantiles=quantiles)
    base = json.loads((REPO / K1_GATE["cell"]).read_text())
    S = b1_design.step_budget()
    cells = d.b2_cells(base, pairs, S, b1_design.BANK)
    if args.tail_snapshots == "anchors":
        for c in cells:
            if c["b2"]["role"] != "anchor":
                c["training"]["keep_every_steps"] = S
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stage_a_sha256 = run_meta.sha256_file(args.stage_a)
    registered, status = rule_record(quantiles, stage_a_sha256)
    manifest = {
        "block": "b2",
        "rule": "b2_b4_design.select_b2_pairs",
        "rule_status": status,
        "rule_registered": registered,
        "stage_a": str(Path(args.stage_a)),
        "stage_a_sha256": stage_a_sha256,
        "columns_read": list(d.B2_RULE_COLUMNS),
        "quantiles": quantiles,
        "pairs": pairs,
        "S": S,
        "seeds": d.SEEDS["b2"],
        "tail_snapshots": args.tail_snapshots,
        "git_commit": run_meta.git_state()[0],
        "cells": [c["run_name"] for c in cells],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for i, c in enumerate(cells):
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote manifest.json and {len(cells)} cells ({len(pairs)} pairs x 3 arms) to {out}")
    if not registered:
        print(f"warning: {status}", file=sys.stderr)


if __name__ == "__main__":
    main()
