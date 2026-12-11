"""Write B4's lr-sweep cells and, once the sweep is read, its main cells.

Usage: python scripts/make_b4_configs.py --out DIR [--lr L2_w128=..,L4_w128=..,L4_w256=..]
       python scripts/make_b4_configs.py --out DIR --pick-from RUNS_ROOT
       python scripts/make_b4_configs.py --out DIR --extend ARCH=LR [--pick-from RUNS_ROOT]

Always writes DIR/lr/00.json, ...: the K = 1 gate cell at each architecture of
b2_b4_design.B4_ARCHS and each rate of B4_LRS, S steps, one seed (seed 0), then the L = 8 check's
two cells (b2_b4_design.b4_l8_lr_cells: the gate cell at 3e-4 and 3e-3, read beside the gate
cell's 1e-3, never picked from: --pick-from picks B4_ARCHS only). With --lr (the rates picked by
b2_b4_design.pick_lr from the sweep), also writes DIR/main/00.json, ...: the parent prior and P'
of B2's anchor pairs ({W}, S) and ({M}, S) at every architecture, with B1's curriculum and
budget (seeds 0 1 2). DIR/manifest.json records both. B4 is exploratory. Cells carry no seed;
exp b4 refuses a dirty tree.

--pick-from RUNS_ROOT (in place of --lr): reads the sweep's runs,
RUNS_ROOT/b4/lr/<arch>_lr<lr>/seed0/eval_curve.jsonl, takes each run's tail mean (the last
three curve points up to S) of R(net)/R(Bayes) on conf_s00.5_strong (the gate cell's
selection set), picks each architecture's rate with b2_b4_design.pick_lr, writes
DIR/lr_pick.json, and writes the main cells with those rates.

--extend ARCH=LR[,ARCH=LR]: the registered one-rate extension after an edge pick (the grid is
extended once by about 3x; L4_w256 picked the smallest rate, so L4_w256=1e-4). Writes DIR/lr_ext/00.json, ...: the same
sweep cell (b2_b4_design.b4_lr_cells) at that architecture and rate, S steps, seed 0, with run
name b4/lr/<arch>_lr<lr>, and records it in DIR/manifest.json under lr_ext. One rate per
architecture, B4_ARCHS only, and not a rate already in B4_LRS. With --pick-from, the pick for
that architecture is taken over B4_LRS and the extension rate together (edge as in pick_lr:
the smallest or largest rate tried). DIR/lr/ and the rest of the manifest are unchanged.
"""

import argparse
import json
from pathlib import Path

from cpfn.eval import b1_design
from cpfn.eval import b2_b4_design as d
from cpfn.eval.curves import K1_GATE, _curve
from cpfn.utils import run_meta
from cpfn.utils.run_meta import REPO


def write(out, cells):
    out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cells):
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n")


def pick_from(runs_root, S, ext=None):
    """{arch: {lr, edge, tail_ratio: {lr: ratio}}} from the sweep's eval curves, over B4_LRS and
    the arch's extension rates (--extend), if any."""
    ext = ext or {}
    out = {}
    for arch in d.B4_ARCHS:
        tails = {}
        for lr in sorted(set(d.B4_LRS) | set(ext.get(arch, []))):
            run_dir = Path(runs_root) / "b4" / "lr" / f"{arch}_lr{lr:g}" / "seed0"
            if not (run_dir / "eval_curve.jsonl").exists():
                raise SystemExit(
                    f"missing {run_dir / 'eval_curve.jsonl'}: the sweep is not complete"
                )
            rows = _curve(run_dir, K1_GATE["select_set"])
            tails[lr] = d.tail_mean({k: r["R_net"] / r["R_bayes"] for k, r in rows.items()}, S)
        out[arch] = {**d.pick_lr(tails), "tail_ratio": {f"{lr:g}": v for lr, v in tails.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--lr", default="")
    what.add_argument("--pick-from")
    ap.add_argument("--extend", default="", help="ARCH=LR[,ARCH=LR]: the one-rate extension")
    args = ap.parse_args()
    ext = {}
    for item in filter(None, args.extend.split(",")):
        arch, lr = item.split("=")
        if arch not in d.B4_ARCHS:
            raise SystemExit(f"--extend: {arch} is not one of B4_ARCHS {list(d.B4_ARCHS)}")
        if float(lr) in d.B4_LRS:
            raise SystemExit(f"--extend: {lr} is already a sweep rate {list(d.B4_LRS)}")
        if arch in ext:
            raise SystemExit(f"--extend: one extension rate per architecture ({arch})")
        ext[arch] = [float(lr)]
    base = json.loads((REPO / K1_GATE["cell"]).read_text())
    S = b1_design.step_budget()
    out = Path(args.out)
    sweep = d.b4_lr_cells(base, S)
    l8 = d.b4_l8_lr_cells(base, S)  # the L = 8 check at 3e-4 and 3e-3
    write(out / "lr", sweep + l8)
    ext_cells = [
        c for arch in sorted(ext) for c in d.b4_lr_cells(base, S, (arch,), tuple(ext[arch]))
    ]
    if ext_cells:
        write(out / "lr_ext", ext_cells)
    manifest = {
        "block": "b4",
        "archs": d.B4_ARCHS,
        "lrs": list(d.B4_LRS),
        "S": S,
        "lr_seeds": d.SEEDS["b4_lr"],
        "lr_cells": [c["run_name"] for c in sweep + l8],
        "l8_check_cells": [c["run_name"] for c in l8],
        "git_commit": run_meta.git_state()[0],
        "main": None,
    }
    if ext:
        manifest["lr_ext"] = {
            "lrs": {arch: ext[arch] for arch in sorted(ext)},
            "cells": [c["run_name"] for c in ext_cells],
            "rule": "one-rate extension after an edge pick",
        }
    lrs = {}
    if args.pick_from:
        pick = pick_from(args.pick_from, S, ext)
        out.mkdir(parents=True, exist_ok=True)
        (out / "lr_pick.json").write_text(json.dumps(pick, indent=1) + "\n")
        lrs = {arch: p["lr"] for arch, p in pick.items()}
    for item in filter(None, args.lr.split(",")):
        arch, lr = item.split("=")
        lrs[arch] = float(lr)
    if lrs:
        pairs = [{"S": [k], "j": j, "role": "anchor"} for k, j in d.B2_ANCHORS]
        main_cells = d.b4_cells(base, pairs, S, b1_design.BANK, lrs)
        write(out / "main", main_cells)
        manifest["main"] = {
            "pairs": pairs,
            "lr": lrs,
            "seeds": d.SEEDS["b4"],
            "cells": [c["run_name"] for c in main_cells],
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    n_main = len(manifest["main"]["cells"]) if manifest["main"] else 0
    print(f"wrote manifest.json, {len(sweep)} sweep cells and {len(l8)} L = 8 check cells in lr/ "
          f"({len(sweep) + len(l8)} cells), {len(ext_cells)} extension cells in lr_ext/, "
          f"and {n_main} main cells to {out}")  # fmt: skip


if __name__ == "__main__":
    main()
