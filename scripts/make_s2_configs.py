"""Study 2's cells: the pilot's and the main study's, each a Study 1 (B1) cell of configs/b1
with only the keys listed in S2_CHANGES changed.

Usage:
  python scripts/make_s2_configs.py pilot --out DIR            # 4 settings x 3 priors = 12 cells
  python scripts/make_s2_configs.py main --choice CHOICE --out DIR   # the subset's cells
  python scripts/make_s2_configs.py subset                     # print the subset rule's priors
  python scripts/make_s2_configs.py check-seeds --account part_b --stage main --seeds "$SEEDS"

pilot: PILOT_SETTINGS x PILOT_PRIORS, run_name s2_pilot/<setting>/<prior>, with manifest.json
(settings, priors, seeds, the source cells' SHA-256). main: the priors of SUBSET_CAP's subset of B1's
design (subset_rule: round robin over K in the design's own pair order; design features only), with
the training keys of CHOICE (scripts/s2_select.py's output), run_name s2_main/<prior>, and a
design.json holding the subset's analysis pairs (n_priors_realised = the number of
cells). Cells are numbered in the order the rule first needs each prior,
so any prefix of the array is mixed in K. Runs land in $CPFN_DATA/runs/s2_pilot/... and
$CPFN_DATA/runs/s2_main/... (cpfn.utils.paths.run_dir).
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
B1_CELLS = REPO / "configs" / "b1"

# The pilot: Study 1's setting and three collapse-reducing candidates
PILOT_SETTINGS = {
    "C0": {"learning_rate": 1e-3},  # Study 1 (the gate cell's rate), control
    "C1": {"learning_rate": 1e-3, "grad_clip_norm": 1.0},
    "C2": {"learning_rate": 3e-4},
    "C3": {"learning_rate": 1e-3, "adam_beta2": 0.95},
}
TRAINING_KEYS = ("learning_rate", "grad_clip_norm", "adam_beta2")
STUDY1_TRAINING = {"learning_rate": 1e-3}
# {W, S} on B1's protocol (the gate cell's families), then the two B1 priors with the most collapsed
# seeds in results/collapse/b1.json (ties by collapsed curve points); chosen by name and collapse
# record only
PILOT_PRIORS = (
    ("W", "S"),
    ("I0.237", "I0.316", "I1.78", "V4e0.8"),
    ("W", "I1.78", "I2.37", "V1e0.8", "V4e1.6"),
)
PILOT_SEEDS = tuple(range(20, 28))  # disjoint from Study 1's 0-3 and Study 2's 10-17
MAIN_SEEDS = tuple(range(10, 18))
SEED_SPLIT = {"part_a": MAIN_SEEDS[:4], "part_b": MAIN_SEEDS[4:]}
PILOT_SEED_SPLIT = {"part_a": PILOT_SEEDS[:4], "part_b": PILOT_SEEDS[4:]}
SUBSET_CAP = 48  # priors in Study 2
TAIL_STEPS = [105_000, 107_500, 109_375]
PROBE_TASKS = 2_000
CURVE = {"curve_tasks": PROBE_TASKS, "curve_full_steps": TAIL_STEPS, "curve_predictions": "tail"}
# every key a Study 2 cell changes in its B1 cell (tests/test_study2_configs.py checks it)
S2_CHANGES = (
    "_comment",
    "exp",
    "run_name",
    "training.learning_rate",
    "training.grad_clip_norm",
    "training.adam_beta2",
    "eval.curve_tasks",
    "eval.curve_full_steps",
    "eval.curve_predictions",
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def b1_cells(cells_dir=B1_CELLS):
    """{prior name (bank order, '+'-joined): (path, cell)} of the B1 cells."""
    out = {}
    for p in sorted(Path(cells_dir).glob("[0-9]*.json")):
        c = json.loads(p.read_text())
        out[c["run_name"].split("/", 1)[1]] = (p, c)
    return out


def bank_name(families, bank):
    order = {k: i for i, k in enumerate(bank)}
    return "+".join(sorted(families, key=order.__getitem__))


def s2_cell(cell, run_name, training, comment):
    """A B1 cell with Study 2's changes: exp s2, the run name, the training keys, the curve."""
    c = json.loads(json.dumps(cell))
    c["_comment"] = comment
    c["exp"] = "s2"
    c["run_name"] = run_name
    for k in TRAINING_KEYS[1:]:
        c["training"].pop(k, None)
    c["training"].update(training)
    c["eval"].update(CURVE)
    return c


def subset_rule(design, cap=SUBSET_CAP):
    """Study 2's pairs: B1's analysis pairs in the design's own order, taken round robin over K
    (K = 1, 2, ..., kmax, then again), each pair with the priors it needs (S, S + j and the
    singleton {j}, for H3's singleton offset); a pair whose priors would exceed cap priors is
    passed over. Reads only the design's pair order and K (no outcome). Returns (pairs, priors),
    priors in the order first needed, each a bank-ordered tuple."""
    bank = design["bank"]
    by_K = defaultdict(list)
    for p in design["analysis_pairs"]:
        by_K[p["K"]].append(p)
    ptr = {K: 0 for K in by_K}
    pairs, priors, seen = [], [], set()
    done = set()
    while len(done) < len(by_K):
        for K in sorted(by_K):
            if K in done:
                continue
            while ptr[K] < len(by_K[K]):
                p = by_K[K][ptr[K]]
                ptr[K] += 1
                need = [bank_name(p["S"], bank), bank_name([*p["S"], p["j"]], bank), p["j"]]
                new = [n for n in dict.fromkeys(need) if n not in seen]
                if len(seen) + len(new) <= cap:
                    pairs.append(p)
                    for n in new:
                        seen.add(n)
                        priors.append(n)
                    break
            else:
                done.add(K)
    return pairs, priors


def check_seeds(account, stage, seeds, solo=False):
    """SystemExit unless seeds are exactly the part's registered split for stage (pilot: 20 to 23
    part_a, 24 to 27 part_b; main: 10 to 13, 14 to 17). solo: part_a's pilot may run either half
    of 20 to 27 (one submission each); nothing else changes."""
    split = PILOT_SEED_SPLIT if stage == "pilot" else SEED_SPLIT
    want = list(split[account])
    if (
        solo
        and account == "part_a"
        and stage == "pilot"
        and list(seeds) in (list(PILOT_SEED_SPLIT["part_a"]), list(PILOT_SEED_SPLIT["part_b"]))
    ):
        return
    if list(seeds) != want:
        sys.exit(f"seeds {list(seeds)} are not {account}'s {stage} seeds {want}; nothing submitted")


def write_pilot(out, cells_dir=B1_CELLS):
    out = Path(out)
    if any(out.glob("[0-9]*.json")):
        sys.exit(f"{out} already holds cells")
    out.mkdir(parents=True, exist_ok=True)
    cells = b1_cells(cells_dir)
    rows, i = [], 0
    for setting, training in PILOT_SETTINGS.items():
        for prior in PILOT_PRIORS:
            name = "+".join(prior)
            src, cell = cells[name]
            c = s2_cell(cell, f"s2_pilot/{setting}/{name}", training,
                        f"Study 2 pilot: setting {setting}, "
                        f"B1 cell {src.name} with {sorted(training)} and Study 2's curve")  # fmt: skip
            (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1) + "\n")
            rows.append({"cell": f"{i:02d}", "setting": setting, "prior": name,
                         "source": src.name, "source_sha256": sha256_file(src)})  # fmt: skip
            i += 1
    manifest = {"what": "Study 2 pilot cells (scripts/make_s2_configs.py pilot)",
                "settings": PILOT_SETTINGS, "study1_training": STUDY1_TRAINING,
                "priors": ["+".join(p) for p in PILOT_PRIORS], "seeds": list(PILOT_SEEDS),
                "seed_split": {k: list(v) for k, v in PILOT_SEED_SPLIT.items()},
                "cells": rows}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def write_main(out, choice, cells_dir=B1_CELLS):
    out = Path(out)
    if any(out.glob("[0-9]*.json")):
        sys.exit(f"{out} already holds cells")
    ch = json.loads(Path(choice).read_text())
    training = ch["training"]
    if set(training) - set(TRAINING_KEYS):
        sys.exit(f"{choice}: training keys {sorted(training)} are not Study 2's")
    design_path = Path(cells_dir) / "design.json"
    design = json.loads(design_path.read_text())
    pairs, priors = subset_rule(design)
    cells = b1_cells(cells_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(priors):
        src, cell = cells[name]
        c = s2_cell(cell, f"s2_main/{name}", training,
                    f"Study 2: B1 cell {src.name} with the "
                    f"pilot's chosen setting {ch['chosen']} and Study 2's curve")  # fmt: skip
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1) + "\n")
        rows.append({"cell": f"{i:02d}", "prior": name, "source": src.name})
    sub = {k: design[k] for k in ("rule", "bank", "kmax", "features", "difficulty_axis")
           if k in design}  # fmt: skip
    sub.update({
        "study": "s2", "n_priors": len(priors), "n_priors_realised": len(priors),
        "analysis_pairs": pairs, "priors": [n.split("+") for n in priors],
        "subset": {"rule": subset_rule.__doc__.split("Returns")[0].strip(), "cap": SUBSET_CAP,
                   "source": "configs/b1/design.json", "source_sha256": sha256_file(design_path)},
        "choice": {"path": str(choice), "sha256": sha256_file(choice), "chosen": ch["chosen"],
                   "training": training},
        "seeds": list(MAIN_SEEDS), "seed_split": {k: list(v) for k, v in SEED_SPLIT.items()},
        "cells": rows,
    })  # fmt: skip
    (out / "design.json").write_text(json.dumps(sub, indent=1) + "\n")
    return sub


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pilot")
    p.add_argument("--out", required=True)
    m = sp.add_parser("main")
    m.add_argument("--choice", required=True)
    m.add_argument("--out", required=True)
    sp.add_parser("subset")
    c = sp.add_parser("check-seeds")
    c.add_argument("--account", required=True, choices=sorted(SEED_SPLIT))
    c.add_argument("--stage", required=True, choices=("pilot", "main"))
    c.add_argument("--seeds", required=True, help='e.g. "14 15 16 17"')
    c.add_argument("--solo", action="store_true", help="part_a's pilot may take 20 to 27")
    a = ap.parse_args(argv)
    if a.cmd == "check-seeds":
        check_seeds(a.account, a.stage, [int(x) for x in a.seeds.split()], solo=a.solo)
        print(f"seeds {a.seeds} are {a.account}'s {a.stage} seeds")
        return
    if a.cmd == "pilot":
        man = write_pilot(a.out)
        print(f"{len(man['cells'])} pilot cells in {a.out}")
    elif a.cmd == "main":
        d = write_main(a.out, a.choice)
        print(f"{d['n_priors']} cells, {len(d['analysis_pairs'])} pairs in {a.out}")
    else:
        pairs, priors = subset_rule(json.loads((B1_CELLS / "design.json").read_text()))
        Ks = defaultdict(int)
        for p in pairs:
            Ks[p["K"]] += 1
        print(json.dumps({"n_priors": len(priors), "n_pairs": len(pairs), "pairs_per_K": Ks,
                          "priors": priors}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
