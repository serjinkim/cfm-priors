"""B2 to B4's designs, config cells, and readings.

- B2 (cause): H4 at K = |S| = 1, uniform weights on the two families of P'. Pairs: the anchors
  ({W}, S) and ({M}, S) plus one pair per label-error quantile of B0 stage a (`select_b2_pairs`).
  Arms replace (S steps), accumulate (S (K + 1)/K) and oracle (accumulate with the family label),
  all trained anew on the P10 curriculum, with a snapshot at every curve point.
- B3 (budget and weight): P10; alpha in B3_ALPHAS, N in `b3_budgets`, as trajectory cells to 2S;
  alpha = 0 cells (`b3_alpha0_cells`), a P10 convergence check (`b3_reference_cell`,
  `p10_check`), and an exploratory dilution-matched control (`dilution_cells`).
- B4 (capacity, exploratory): P and P' at each architecture with the rate from a short sweep
  (`b4_lr_cells`, `pick_lr`), plus an lr check at L = 8 (`b4_l8_lr_cells`).
Every cell is the K = 1 gate cell with what the block changes. Cells carry no seed; exps b2,
b3, b4 refuse a dirty tree.
"""

import csv
import gzip
import itertools
import math

import numpy as np

from cpfn.eval.b1_design import BANK, FIXED_CURVE_SETS
from cpfn.eval.b1_design import keep_every_steps as b1_keep_every_steps
from cpfn.priors.families import candidate_pool
from cpfn.utils.run_meta import REPO

# P10: +2 points every 500 steps from 10 to 101
P10_CURRICULUM = {"points": {"start": 10, "end": 101, "inc": 2, "interval": 500}}

# B0 stage a's table (committed gzipped): every K = 1 pool pair
STAGE_A_TABLE = REPO / "results" / "b0" / "stage_a" / "table.csv.gz"

# B2's rule: the forced anchor pairs as (parent family, added family), in this order.
# b1_design.B2_ANCHORS names the same pairs; a test ties them together.
B2_ANCHORS = (("W", "S"), ("M", "S"))

# Whether B2's selection rule beyond the anchors is the registered one. make_b2_configs.py
# writes it into the manifest as rule_registered, and make_b1_configs.py marks a design forced
# from a manifest without it as not the registered rule.
B2_RULE_REGISTERED = True
# the registered label-error quantiles: one pair each, after the two anchors, so six pairs
B2_QUANTILES = (0.25, 0.5, 0.75, 0.95)
# The SHA-256 of the committed stage a table the registered rule reads: make_b2_configs.py
# marks a manifest registered only when B2_RULE_REGISTERED is set, its quantiles are
# B2_QUANTILES, and its stage a table has this SHA-256 (a test ties it to the file).
B2_STAGE_A_SHA256 = "8b6127b6c57a0726e91978031d315cbf18a90e38ced3e8bf7bd38b68c8989169"
B2_MAX_PAIRS = 8  # 6 to 8 pairs
B2_CAP = 2  # a family is in at most two B2 pairs, as parent or added family, anchors included
# the only stage a columns the rule reads (Bayes side; no network quantity exists yet)
B2_RULE_COLUMNS = ("K", "S", "j", "label_err", "U_j", "R_Qj_fj", "point_measurable")
B2_EVAL_EVERY = 3125  # divides S = 109,375 and 2S, so both budgets are curve points

B3_ALPHAS = (0.02, 0.05, 0.1, 0.25, 0.5)
B3_EVAL_EVERY = 2500  # the gate cell's curve interval
# B3's registered generation: trajectory cells, one per (pair, alpha) to 2S with a snapshot and a curve point at every budget
B3_TRAJECTORY_REGISTERED = True

B4_ARCHS = {
    "L2_w128": {"n_layer": 2, "n_embd": 128, "n_head": 4},
    "L4_w128": {"n_layer": 4, "n_embd": 128, "n_head": 4},
    "L4_w256": {"n_layer": 4, "n_embd": 256, "n_head": 4},  # as run0_k1_strong_L4_w256
}
B4_LRS = (3e-4, 1e-3, 3e-3)
# the L = 8 check: the gate cell's architecture at the sweep's other two rates; its own rate,
# 1e-3, is the gate cell
B4_L8_CHECK_LRS = (3e-4, 3e-3)

# the dilution-matched control: S's share in B1's P' at K = 2, 4, 6 is 1/(K + 1); here it is
# S's weight in a K = 1 prior with each B2 anchor parent
DILUTION_KS = (2, 4, 6)
DILUTION_PARENTS = tuple(k for k, _ in B2_ANCHORS)  # W and M, with S as the added family

SEEDS = {"b2": [0, 1, 2], "b3": [0, 1], "b3_ref": [0, 1, 2], "b4": [0, 1, 2], "b4_lr": [0],
         "b3_dil": [0, 1, 2]}  # fmt: skip


# Curriculum and budgets -------------------------------------------------------------------


def full_context_step(curriculum):
    """The 0-indexed step of the first batch at the curriculum's end: 23,000 for P10, 92,000
    for the gate cell's +2 every 2,000 steps."""
    p = curriculum["points"]
    return math.ceil((p["end"] - p["start"]) / p["inc"]) * p["interval"]


def full_context_steps(curriculum, train_steps):
    """How many of a run's steps are drawn at full context (reported per arm)."""
    return max(0, train_steps - full_context_step(curriculum))


def accumulate_steps(S, K):
    """Accumulate's step budget, S (K + 1)/K with K = |S| (P8 read with K = |S|)."""
    if K < 1:
        raise ValueError(f"K = |S| must be at least 1, got {K}")
    return math.ceil(S * (K + 1) / K)


def b3_budgets(S, grid=B3_EVAL_EVERY):
    """B3's N axis {S/4, S/2, S, 2S} as exact doublings of S/4 rounded up to the curve grid:
    27,500, 55,000, 110,000, 220,000 for S = 109,375, so every budget is a curve point and the
    equal-alpha-N cells match exactly."""
    q = math.ceil(S / 4 / grid) * grid
    return [q, 2 * q, 4 * q, 8 * q]


def block_run_lengths(S, n_b2_pairs=6, n_b3_pairs=2, trajectory=B3_TRAJECTORY_REGISTERED):
    """The run counts and run-lengths (total steps x seeds / S) of B2 to B4 as the generators
    write them, for planning the compute. b3_alpha0: the alpha = 0 cells to the largest budget,
    SEEDS["b3"]; b3_dilution: 6 cells, S steps, SEEDS["b3_dil"]; b4_l8: the L = 8 check, S
    steps, SEEDS["b4_lr"]; all three are in b3b4. B2: rep at S, acc and orc
    at S (K + 1)/K with K = 1, seeds SEEDS["b2"]. B3: per pair and alpha, one cell to the
    largest budget (trajectory) or one per budget, seeds SEEDS["b3"]; its P10 reference cell to
    the largest budget, SEEDS["b3_ref"]. B4: the lr sweep (each architecture and rate, S steps,
    SEEDS["b4_lr"]) and the main cells (the parent and P' of each B3 pair, S steps,
    SEEDS["b4"]); B4's architectures are smaller than L = 8, so its lengths are upper bounds.
    b3b4 = b3 + b3_ref + b4_lr + b4_main + b3_alpha0 + b3_dilution + b4_l8."""
    budgets = b3_budgets(S)
    b3_cell_steps = [budgets[-1]] if trajectory else budgets
    n_b4_priors = 2 * n_b3_pairs  # B3's (= B2's anchor) pairs are K = 1 with distinct parents
    runs = {
        "b2": 3 * n_b2_pairs * len(SEEDS["b2"]),
        "b3": n_b3_pairs * len(B3_ALPHAS) * len(b3_cell_steps) * len(SEEDS["b3"]),
        "b3_ref": len(SEEDS["b3_ref"]),
        "b4_lr": len(B4_ARCHS) * len(B4_LRS) * len(SEEDS["b4_lr"]),
        "b4_main": n_b4_priors * len(B4_ARCHS) * len(SEEDS["b4"]),
        "b3_alpha0": n_b3_pairs * len(SEEDS["b3"]),
        "b3_dilution": len(DILUTION_PARENTS) * len(DILUTION_KS) * len(SEEDS["b3_dil"]),
        "b4_l8": len(B4_L8_CHECK_LRS) * len(SEEDS["b4_lr"]),
    }
    out = {
        "b2": n_b2_pairs * len(SEEDS["b2"]) * (S + 2 * accumulate_steps(S, 1)) / S,
        "b3": n_b3_pairs * len(B3_ALPHAS) * sum(b3_cell_steps) * len(SEEDS["b3"]) / S,
        "b3_ref": len(SEEDS["b3_ref"]) * budgets[-1] / S,
        "b4_lr": float(runs["b4_lr"]),
        "b4_main": float(runs["b4_main"]),
        "b3_alpha0": runs["b3_alpha0"] * budgets[-1] / S,
        "b3_dilution": float(runs["b3_dilution"]),
        "b4_l8": float(runs["b4_l8"]),
    }
    out["b3b4"] = sum(out[k] for k in ("b3", "b3_ref", "b4_lr", "b4_main", "b3_alpha0",
                                       "b3_dilution", "b4_l8"))  # fmt: skip
    out["runs"] = runs
    out["trajectory"] = bool(trajectory)
    return out


# B2's pairs ---------------------------------------------------------------------------------


def _bool(v):
    return v if isinstance(v, bool) else str(v) == "True"


def load_stage_a(path=STAGE_A_TABLE, bank=None):
    """The K = 1 rows of B0 stage a's table within the bank (b1_design.BANK by default), with
    numbers as floats, K as int, and point_measurable as bool."""
    bank = set(BANK if bank is None else bank)
    out = []
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            if r["S"] not in bank or r["j"] not in bank:
                continue
            row = {}
            for k, v in r.items():
                if k in ("S", "j", "kind_j"):
                    row[k] = v
                elif k == "K":
                    row[k] = int(v)
                elif k == "point_measurable":
                    row[k] = _bool(v)
                else:
                    row[k] = float(v)
            out.append(row)
    return out


def _pair(r, role, quantile=None, target=None):
    return {
        "S": [r["S"]],
        "j": r["j"],
        "K": int(r["K"]),
        "role": role,
        "label_err": float(r["label_err"]),
        "U_j": float(r["U_j"]),
        "R_Qj_fj": float(r["R_Qj_fj"]),
        "point_measurable": _bool(r["point_measurable"]),
        "quantile": quantile,
        "target_label_err": target,
    }


def _check_quantiles(quantiles):
    q = [float(x) for x in quantiles]
    if not q or len(q) > B2_MAX_PAIRS - len(B2_ANCHORS):
        raise ValueError(
            f"quantiles: 1 to {B2_MAX_PAIRS - len(B2_ANCHORS)} values (at most {B2_MAX_PAIRS} "
            f"pairs with the anchors), got {quantiles}"
        )
    if any(not 0.0 < x <= 1.0 for x in q) or any(b <= a for a, b in itertools.pairwise(q)):
        raise ValueError(f"quantiles must be increasing and in (0, 1], got {quantiles}")
    return q


def select_b2_pairs(rows, quantiles=B2_QUANTILES, cap=B2_CAP):
    """B2's pairs from B0 stage a's K = 1 rows (the registered selection rule).

    1. The anchor pairs B2_ANCHORS, in that order, whatever their columns.
    2. Eligible: the other K = 1 rows with point_measurable. Targets: numpy's default (linear)
       quantiles of label_err over the eligible rows, at `quantiles` in turn.
    3. For each target, the eligible row nearest to it that is not chosen and whose parent and
       added family are each in fewer than `cap` chosen pairs (either role; the anchors count,
       so S, added in both, is in no further pair). Ties: the larger U_j / R_Qj_fj, then the
       pool order (families.candidate_pool) of the parent, then of the added family.
    Reads only B2_RULE_COLUMNS. Every pair has K = 1."""
    qs = _check_quantiles(quantiles)
    order = {k: i for i, k in enumerate(candidate_pool())}
    rows = [r for r in rows if int(r["K"]) == 1]

    def idx(r):
        return (order.get(r["S"], len(order)), order.get(r["j"], len(order)))

    rows = sorted(rows, key=idx)
    by_key = {(r["S"], r["j"]): r for r in rows}
    chosen = []
    for k, j in B2_ANCHORS:
        if (k, j) not in by_key:
            raise ValueError(f"the anchor pair ({{{k}}}, {j}) is not among the rows")
        chosen.append(_pair(by_key[(k, j)], "anchor"))
    eligible = [
        r for r in rows if _bool(r["point_measurable"]) and (r["S"], r["j"]) not in set(B2_ANCHORS)
    ]
    errs = np.array([float(r["label_err"]) for r in eligible])

    def uses(name):
        return sum(name in (c["S"][0], c["j"]) for c in chosen)

    for q in qs:
        t = float(np.quantile(errs, q))
        taken = {(c["S"][0], c["j"]) for c in chosen}
        cand = [
            r
            for r in eligible
            if (r["S"], r["j"]) not in taken and uses(r["S"]) < cap and uses(r["j"]) < cap
        ]
        if not cand:
            raise ValueError(f"no eligible pair left for the label-error quantile {q}")
        r = min(
            cand,
            key=lambda r: (
                abs(float(r["label_err"]) - t),
                -float(r["U_j"]) / float(r["R_Qj_fj"]),
                idx(r),
            ),
        )
        chosen.append(_pair(r, "label_err_q", quantile=q, target=t))
    return chosen


# Cells --------------------------------------------------------------------------------------


def _training(base, **changes):
    return {**base["training"], **changes}


def _family_task(base, families, weights, bank, label_token=False):
    task = {
        "setting": "family_mixture",
        "families": list(families),
        "weights": weights,
        "bank": list(bank),
        "mix_level": base["task"]["mix_level"],
        "target": base["task"]["target"],
    }
    if label_token:
        task["label_token"] = True
    return task


def _prior(bank, members):
    return [k for k in bank if k in members]


def b2_cells(base, pairs, S, bank):
    """Three cells per pair (K = |S| = 1): rep (S steps), acc (S (K + 1)/K steps), and orc (acc
    with the family label), all on P10 with uniform weights, scored on the pair's two family
    sets every B2_EVAL_EVERY steps, with a snapshot at every curve point (S among them)."""
    cells = []
    for p in pairs:
        K = len(p["S"])
        fams = _prior(bank, set(p["S"]) | {p["j"]})
        name = "+".join(p["S"]) + "_add_" + p["j"]
        acc = accumulate_steps(S, K)
        for arm, steps in (("rep", S), ("acc", acc), ("orc", acc)):
            tr = _training(
                base,
                train_steps=steps,
                keep_every_steps=B2_EVAL_EVERY,
                eval_every_steps=B2_EVAL_EVERY,
                curriculum=P10_CURRICULUM,
            )
            cells.append(
                {
                    "exp": "b2",
                    "run_name": f"b2/{name}/{arm}",
                    "_comment": (
                        "B2, written by scripts/make_b2_configs.py from the K = 1 "
                        f"gate cell: arm {arm} of the pair S = {p['S']} + {p['j']} (K = |S| = {K}, "
                        "uniform weights, P8 read with K = |S|), P10 curriculum, trained anew (no B1 run "
                        "reused); rep at S steps, acc and orc at S (K + 1)/K; orc carries the family label."
                    ),
                    "task": _family_task(base, fams, "uniform", bank, label_token=(arm == "orc")),
                    "model": dict(base["model"]),
                    "training": tr,
                    "eval": {"sets": [f"fam_{k}" for k in fams], "risk": "stratified"},
                    "b2": {
                        "arm": arm,
                        "S": list(p["S"]),
                        "j": p["j"],
                        "K": K,
                        "role": p["role"],
                        "full_context_steps": full_context_steps(P10_CURRICULUM, steps),
                    },
                }
            )
    return cells


def b3_cells(base, pairs, S, bank, alphas=B3_ALPHAS, trajectory=False):
    """B3's cells: per pair (K = 1) and alpha, weights (1 - alpha, alpha) on (parent, added), P10.

    Default: one cell per budget of `b3_budgets` (the plan's alpha x N cells). trajectory=True:
    one cell per (pair, alpha) to 2S with a snapshot at every budget; with a constant learning
    rate, a schedule independent of train_steps, and the task stream from (seed, step), its
    state at each budget is the shorter cell's final state."""
    budgets = b3_budgets(S)
    cells = []
    for p in pairs:
        if len(p["S"]) != 1:
            raise ValueError(f"B3's pairs have K = 1, not S = {p['S']}")
        k, j = p["S"][0], p["j"]
        for a in alphas:
            weights = [1.0 - a, a]
            runs = [budgets[-1]] if trajectory else budgets
            for steps in runs:
                tr = _training(
                    base,
                    train_steps=steps,
                    keep_every_steps=budgets[0],
                    eval_every_steps=B3_EVAL_EVERY,
                    curriculum=P10_CURRICULUM,
                )
                tag = "traj" if trajectory else f"N{steps}"
                cells.append(
                    {
                        "exp": "b3",
                        "run_name": f"b3/{k}_add_{j}/a{a:g}/{tag}",
                        "_comment": (
                            "B3, written by scripts/make_b3_configs.py from the "
                            f"K = 1 gate cell: {k} with weight {1 - a:g} and {j} with weight {a:g}, P10 "
                            f"curriculum, {steps} steps"
                            + (" with a snapshot at every B3 budget" if trajectory else "")
                            + "."
                        ),
                        "task": _family_task(base, [k, j], weights, bank),
                        "model": dict(base["model"]),
                        "training": tr,
                        "eval": {"sets": [f"fam_{k}", f"fam_{j}"], "risk": "stratified"},
                        "b3": {
                            "S": [k],
                            "j": j,
                            "alpha": a,
                            "budgets": budgets if trajectory else [steps],
                        },
                    }
                )
    return cells


def b3_alpha0_cells(base, pairs, S, bank):
    """B3's alpha = 0 cells: per pair (K = 1), the parent family alone on P10 to B3's largest budget, with a snapshot at
    every budget (as the trajectory cells), scored on the parent's and the added family's sets,
    so net_P on Q_j is on the curve (P16's saturation plateau). Seeds SEEDS["b3"]."""
    budgets = b3_budgets(S)
    cells = []
    for p in pairs:
        if len(p["S"]) != 1:
            raise ValueError(f"B3's pairs have K = 1, not S = {p['S']}")
        k, j = p["S"][0], p["j"]
        tr = _training(
            base,
            train_steps=budgets[-1],
            keep_every_steps=budgets[0],
            eval_every_steps=B3_EVAL_EVERY,
            curriculum=P10_CURRICULUM,
        )
        cells.append(
            {
                "exp": "b3",
                "run_name": f"b3/{k}_add_{j}/a0/traj",
                "_comment": (
                    "B3's alpha = 0 cell, written by "
                    f"scripts/make_b3_configs.py from the K = 1 gate cell: {k} alone, P10 curriculum, "
                    f"{budgets[-1]} steps with a snapshot at every B3 budget, scored on fam_{k} and "
                    f"fam_{j} (net_P on Q_j for P16)."
                ),
                "task": _family_task(base, [k], "uniform", bank),
                "model": dict(base["model"]),
                "training": tr,
                "eval": {"sets": [f"fam_{k}", f"fam_{j}"], "risk": "stratified"},
                "b3": {"S": [k], "j": j, "alpha": 0.0, "budgets": budgets},
            }
        )
    return cells


def dilution_cells(base, S, bank, parents=DILUTION_PARENTS, ks=DILUTION_KS):
    """The dilution-matched control: K = 1 priors ({k}, S) with S's weight 1/(K + 1), its share
    in B1's P' at K, for K in DILUTION_KS, on B1's protocol (scripts/make_b1_configs.cell: the
    gate cell's settings and curriculum, S steps, snapshots every ceil(S/4), every bank set at the
    final evaluation, the curve contract's sets). Seeds SEEDS["b3_dil"]. Exploratory, outside
    H3's analysis set and the Holm family."""
    cells = []
    for k in parents:
        for K in ks:
            a = 1.0 / (K + 1)
            fams = [k, "S"]
            curve = fams + [f for f in FIXED_CURVE_SETS if f in bank and f not in fams]
            cells.append(
                {
                    "exp": "b3",
                    "run_name": f"b3/dilution/{k}_add_S/share1of{K + 1}",
                    "_comment": (
                        "The dilution-matched control, written by scripts/make_b3_configs.py: "
                        f"{k} with weight {1 - a:.6g} "
                        f"and S with weight 1/{K + 1}, S's share in B1's P' at K = {K}; B1's protocol "
                        "(the gate cell's curriculum, S steps, snapshots every ceil(S/4), every bank "
                        "set at the final evaluation). Exploratory, outside H3's analysis set."
                    ),
                    "task": _family_task(base, fams, [1.0 - a, a], bank),
                    "model": dict(base["model"]),
                    "training": _training(
                        base, train_steps=S, keep_every_steps=b1_keep_every_steps(S)
                    ),
                    "eval": {
                        "sets": [f"fam_{b}" for b in bank],
                        "risk": "stratified",
                        "curve_sets": curve,
                    },
                    "b3": {"S": [k], "j": "S", "alpha": a, "matches_K": K, "dilution": True},
                }
            )
    return cells


def b3_reference_cell(base, S):
    """The P10 convergence check's cell: the K = 1 gate cell (S alone, its eval sets) on P10,
    trained to B3's largest budget."""
    steps = b3_budgets(S)[-1]
    return {
        **{k: v for k, v in base.items() if k not in ("run_name", "_comment", "training")},
        "exp": "b3",
        "run_name": "b3/p10_ref_k1_S",
        "_comment": (
            "B3's P10 convergence check: the K = 1 gate cell with the P10 "
            f"curriculum, {steps} steps; pick_s on conf_s00.5_strong and the flat rule at S."
        ),
        "training": _training(
            base, train_steps=steps, keep_every_steps=b3_budgets(S)[0], curriculum=P10_CURRICULUM
        ),
    }


def _model(base, arch):
    return {**base["model"], **B4_ARCHS[arch]}


def b4_lr_cells(base, S, archs=tuple(B4_ARCHS), lrs=B4_LRS):
    """The per-architecture lr sweep: the K = 1 gate cell (S alone, its eval sets and
    curriculum) at each architecture and learning rate, S steps, a snapshot at S/2."""
    cells = []
    for arch in archs:
        for lr in lrs:
            cells.append(
                {
                    **{
                        k: v
                        for k, v in base.items()
                        if k not in ("run_name", "_comment", "training", "model")
                    },
                    "exp": "b4",
                    "run_name": f"b4/lr/{arch}_lr{lr:g}",
                    "_comment": (
                        "B4's lr sweep, written by scripts/make_b4_configs.py: "
                        f"the K = 1 gate cell at {arch} with learning rate {lr:g}, S steps; the rate "
                        "with the lowest tail-mean ratio on conf_s00.5_strong at S is used for B4."
                    ),
                    "model": _model(base, arch),
                    "training": _training(
                        base, train_steps=S, learning_rate=lr, keep_every_steps=math.ceil(S / 2)
                    ),
                    "b4": {"arch": arch, "lr": lr, "sweep": True},
                }
            )
    return cells


def b4_l8_lr_cells(base, S, lrs=B4_L8_CHECK_LRS):
    """The L = 8 check: the K = 1 gate
    cell itself (L = 8, width 128) at the sweep's other rates, S steps, a snapshot at S/2, one
    seed. Its own rate, 1e-3, is the gate cell (seed 0's curve at S). Read beside B4's sweep;
    pick_lr's architectures (B4_ARCHS) are unchanged, and the common settings keep 1e-3."""
    return [
        {
            **{k: v for k, v in base.items() if k not in ("run_name", "_comment", "training")},
            "exp": "b4",
            "run_name": f"b4/lr/L8_w128_lr{lr:g}",
            "_comment": (
                "The L = 8 lr check, written by "
                f"scripts/make_b4_configs.py: the K = 1 gate cell at learning rate {lr:g}, S steps; "
                "compared on conf_s00.5_strong's tail-mean ratio at S with the gate cell (1e-3)."
            ),
            "training": _training(
                base, train_steps=S, learning_rate=lr, keep_every_steps=math.ceil(S / 2)
            ),
            "b4": {"arch": "L8_w128", "lr": lr, "sweep": True, "l8_check": True},
        }
        for lr in lrs
    ]


def b4_cells(base, pairs, S, bank, lr_by_arch, archs=tuple(B4_ARCHS)):
    """B4's cells: the parent prior and P' of every pair at every architecture, with B1's
    curriculum, budget S, and snapshots (about S/4, S/2, 3S/4), scored on the pair's sets."""
    missing = [a for a in archs if a not in lr_by_arch]
    if missing:
        raise ValueError(f"no lr for {missing}: run the lr sweep first (pick_lr)")
    priors, sets_of = [], {}
    for p in pairs:
        pair_fams = _prior(bank, set(p["S"]) | {p["j"]})
        for prior in (_prior(bank, set(p["S"])), pair_fams):
            key = tuple(prior)
            if key not in sets_of:
                priors.append(key)
                sets_of[key] = []
            sets_of[key] = _prior(bank, set(sets_of[key]) | set(pair_fams))
    cells = []
    for arch in archs:
        for prior in priors:
            fams = list(prior)
            cells.append(
                {
                    "exp": "b4",
                    "run_name": f"b4/{arch}/" + "+".join(fams),
                    "_comment": (
                        "B4, written by scripts/make_b4_configs.py "
                        f"from the K = 1 gate cell: a uniform prior over {fams} at {arch} with learning "
                        f"rate {lr_by_arch[arch]:g} from the sweep; B1's curriculum, S steps, snapshots "
                        "every ceil(S/4) steps; scored on its pairs' family sets."
                    ),
                    "task": _family_task(base, fams, "uniform", bank),
                    "model": _model(base, arch),
                    "training": _training(
                        base,
                        train_steps=S,
                        learning_rate=lr_by_arch[arch],
                        keep_every_steps=math.ceil(S / 4),
                    ),
                    "eval": {"sets": [f"fam_{k}" for k in sets_of[prior]], "risk": "stratified"},
                    "b4": {
                        "arch": arch,
                        "lr": lr_by_arch[arch],
                        "sweep": False,
                        "pair_sets": [f"fam_{k}" for k in sets_of[prior]],
                    },
                }
            )
    return cells


# Readings -----------------------------------------------------------------------------------


def tail_mean(curve, budget, n=3):
    """The network outcome: the mean of the last n curve values at
    steps <= budget. curve: {step: value}."""
    steps = sorted(s for s in curve if s <= budget)[-n:]
    if len(steps) < n:
        raise ValueError(f"fewer than {n} (three by default) curve points up to step {budget}")
    return float(np.mean([curve[s] for s in steps]))


def pick_lr(tail_ratios):
    """The sweep's rate: the lowest tail-mean ratio (a non-finite ratio, a diverged run, is the
    worst); ties to the smaller rate. edge: the pick is the smallest or largest rate tried."""
    lrs = sorted(tail_ratios)

    def key(lr):
        r = tail_ratios[lr]
        return (r if np.isfinite(r) else np.inf, lr)

    best = min(lrs, key=key)
    return {"lr": best, "edge": best in (lrs[0], lrs[-1])}


def three_costs(R_rep, R_acc, R_orc, R_fPp, R_fk):
    """The three-cost decomposition on one family set Q_k: risks of the replace, accumulate,
    and oracle networks, of f_P', and of the family expert f_k (numbers or per-task arrays).
    c_stat is the one-pass budget cost (tasks, shared updates, and full-context steps change
    together); the raw accumulate - oracle difference is c_gate + V_k."""
    R_rep, R_acc, R_orc, R_fPp, R_fk = map(np.asarray, (R_rep, R_acc, R_orc, R_fPp, R_fk))
    E_rep, E_acc, G_orc = R_rep - R_fPp, R_acc - R_fPp, R_orc - R_fk
    out = {
        "E_rep": E_rep,
        "E_acc": E_acc,
        "c_stat": R_rep - R_acc,
        "c_gate": E_acc - G_orc,
        "c_comp": G_orc,
        "V_k": R_fPp - R_fk,
        "raw_acc_minus_orc": R_acc - R_orc,
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        out["share_removed"] = out["c_stat"] / E_rep
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def flat_rule(curve, budget, rel=0.02):
    """A convergence rule reused for P10: flat when |r_end - r_80| / r_80 < rel, with r_end at the last curve point
    <= budget and r_80 at the last curve point <= 0.8 budget."""
    steps = sorted(s for s in curve if s <= budget)
    end = steps[-1]
    s80 = max(s for s in steps if s <= 0.8 * budget)
    change = abs(curve[end] - curve[s80]) / curve[s80]
    return {"flat": bool(change < rel), "step_end": end, "step_80": s80, "rel_change": change}


def last_quarter_slope(curve, budget, fc_step):
    """A convergence diagnostic: the OLS slope of log value on log step over the curve
    points in [max(fc_step, 0.75 budget), budget], i.e. at full context in the last quarter."""
    lo = max(fc_step, 0.75 * budget)
    steps = sorted(s for s in curve if lo <= s <= budget)
    out = {"first_step": steps[0] if steps else None, "n_points": len(steps), "slope": None}
    if len(steps) >= 2:
        x = np.log(np.array(steps, dtype=float))
        y = np.log(np.array([curve[s] for s in steps], dtype=float))
        out["slope"] = float(np.polyfit(x, y, 1)[0])
    return out


def p10_check(pick, S):
    """The P10 convergence check from run0.pick_s on the reference
    cell's seeds (conf_s00.5_strong): within_S when the S rule gives at most S under P10, and
    flat_at_S when the seed-pooled curve meets the flat rule at S; converged when both hold."""
    curve = dict(zip(pick["steps"], pick["pooled_ratio"]))
    within = pick["S"] is not None and pick["S"] <= S
    flat = flat_rule(curve, S)
    return {
        "S_p10": pick["S"],
        "S": S,
        "within_S": bool(within),
        "flat_at_S": flat["flat"],
        "flat": flat,
        "converged": bool(within and flat["flat"]),
    }
