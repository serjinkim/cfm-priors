"""Study 2b's cells: Study 1's design pairs with K >= 2 that are not near, trained under Study 2's
chosen setting.

Usage:
  python scripts/make_s2b_configs.py write --out DIR      # the new cells and design.json
  python scripts/make_s2b_configs.py check --dir configs/s2b   # DIR equals the generator's output
  python scripts/make_s2b_configs.py print                # the pairs and priors

The pre-specified rule reads only configs/b1/design.json (pair order, K), B0's
results/b0/stage_b/ci.csv (the registered near definition of Studies 1 and 2:
dB_Pp_hi < 0.1 R_Pp_fPp) and Study 2's design (which priors Study 2 trained); no network outcome.
Each pair needs S, S + j and the singleton {j} (H3's singleton offset). A prior Study 2 already
trained is reused from $CPFN_DATA/runs/s2_main/<prior> (same cell, same seeds); every other prior
is a new cell: its B1 cell with Study 2's changes only (make_s2_configs.s2_cell), the training of
results/s2/selection/choice.json, and run name s2b_main/<prior>. New cells are numbered in the
order the pairs first need them. design.json records the pairs, the new and reused priors, and the
SHA-256 of every input; its n_priors_realised is the number of new cells.
"""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import make_s2_configs as mk

B1_DESIGN = REPO / "configs" / "b1" / "design.json"
CI = REPO / "results" / "b0" / "stage_b" / "ci.csv"
S2_DESIGN = REPO / "configs" / "s2" / "main" / "design.json"
CHOICE = REPO / "results" / "s2" / "selection" / "choice.json"
KMIN = 2
NEAR_MARGIN = 0.1  # near: dB_Pp_hi < 0.1 R_Pp_fPp (the registered definition of Studies 1 and 2)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_ci(path=CI):
    with open(path) as f:
        return {(r["S"], r["j"]): r for r in csv.DictReader(f)}


def is_near(row):
    """The registered near definition: B0's upper CI end of dB(P') below 0.1 R_P'(f_P')."""
    return float(row["dB_Pp_hi"]) < NEAR_MARGIN * float(row["R_Pp_fPp"])


def pair_rule(design, ci):
    """Every analysis pair of the design with K >= 2 that is not near, in the design's order."""
    bank = design["bank"]
    out = []
    for p in design["analysis_pairs"]:
        if p["K"] >= KMIN and not is_near(ci[(mk.bank_name(p["S"], bank), p["j"])]):
            out.append(p)
    return out


def priors_needed(pairs, bank, s2_design):
    """(new, reused): the priors the pairs need (S, S + j, {j}) in the order first needed, split
    by whether Study 2 trained them."""
    s2 = {"+".join(p) for p in s2_design["priors"]}
    need = []
    for p in pairs:
        for n in (mk.bank_name(p["S"], bank), mk.bank_name([*p["S"], p["j"]], bank), p["j"]):
            if n not in need:
                need.append(n)
    return [n for n in need if n not in s2], [n for n in need if n in s2]


def write_cells(out, choice=CHOICE):
    out = Path(out)
    if any(out.glob("*.json")):
        sys.exit(f"{out} already holds cells")
    design = json.loads(B1_DESIGN.read_text())
    s2_design = json.loads(S2_DESIGN.read_text())
    ch = json.loads(Path(choice).read_text())
    training = ch["training"]
    if set(training) - set(mk.TRAINING_KEYS):
        sys.exit(f"{choice}: training keys {sorted(training)} are not Study 2's")
    pairs = pair_rule(design, read_ci())
    new, reused = priors_needed(pairs, design["bank"], s2_design)
    cells = mk.b1_cells()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(new):
        src, cell = cells[name]
        c = mk.s2_cell(cell, f"s2b_main/{name}", training,
                       f"Study 2b: B1 cell {src.name} with Study 2's chosen "
                       f"setting {ch['chosen']} and Study 2's curve")  # fmt: skip
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1) + "\n")
        rows.append({"cell": f"{i:02d}", "prior": name, "source": src.name})
    sub = {k: design[k] for k in ("bank", "kmax", "features", "difficulty_axis") if k in design}
    sub.update({
        "study": "s2b", "label": "pre-specified exploratory (plan dated before data), not registered",
        "n_priors": len(new), "n_priors_realised": len(new),
        "analysis_pairs": pairs, "priors": [n.split("+") for n in new],
        "reused": [{"prior": n, "run_name": f"s2_main/{n}"} for n in reused],
        "rule": {"text": pair_rule.__doc__ + " " + is_near.__doc__, "kmin": KMIN,
                 "near_margin": NEAR_MARGIN},
        "sources": {"b1_design": {"path": "configs/b1/design.json", "sha256": sha256_file(B1_DESIGN)},
                    "b0_ci": {"path": "results/b0/stage_b/ci.csv", "sha256": sha256_file(CI)},
                    "s2_design": {"path": "configs/s2/main/design.json",
                                  "sha256": sha256_file(S2_DESIGN)}},
        "choice": {"path": "results/s2/selection/choice.json", "sha256": sha256_file(choice),
                   "chosen": ch["chosen"], "training": training},
        "seeds": list(mk.MAIN_SEEDS), "seed_split": {k: list(v) for k, v in mk.SEED_SPLIT.items()},
        "cells": rows,
    })  # fmt: skip
    (out / "design.json").write_text(json.dumps(sub, indent=1) + "\n")
    return sub


def check(dir_):
    """SystemExit unless dir_ holds exactly the generator's files, byte for byte."""
    with tempfile.TemporaryDirectory() as t:
        write_cells(t)
        want = {p.name: p.read_bytes() for p in Path(t).glob("*.json")}
    got = {p.name: p.read_bytes() for p in Path(dir_).glob("*.json")}
    if got != want:
        bad = sorted(n for n in set(got) | set(want) if got.get(n) != want.get(n))
        sys.exit(f"{dir_} differs from make_s2b_configs.py's output: {bad}")
    print(f"{dir_} matches ({len(want) - 1} cells)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("write").add_argument("--out", required=True)
    sp.add_parser("check").add_argument("--dir", required=True)
    sp.add_parser("print")
    a = ap.parse_args(argv)
    if a.cmd == "write":
        d = write_cells(a.out)
        print(f"{d['n_priors']} new cells, {len(d['reused'])} reused, "
              f"{len(d['analysis_pairs'])} pairs in {a.out}")  # fmt: skip
    elif a.cmd == "check":
        check(a.dir)
    else:
        design = json.loads(B1_DESIGN.read_text())
        pairs = pair_rule(design, read_ci())
        new, reused = priors_needed(pairs, design["bank"], json.loads(S2_DESIGN.read_text()))
        print(json.dumps({"pairs": [[mk.bank_name(p["S"], design["bank"]), p["j"], p["K"]]
                                    for p in pairs], "new": new, "reused": reused}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
