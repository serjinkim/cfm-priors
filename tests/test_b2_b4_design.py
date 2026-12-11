"""The B2 to B4 config generators and their rules (cpfn.eval.b2_b4_design and
scripts/make_b2/3/4_configs.py): curricula and budgets, B2's registered pair-selection rule, the
cells, the readings, a CPU smoke, and that the committed configs are the generators' output.
"""

import csv
import gzip
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import b1_design
from cpfn.eval import b2_b4_design as d
from cpfn.eval.curves import K1_GATE
from cpfn.pfns import tasks as tasks_mod
from cpfn.pfns.curriculum import Curriculum
from cpfn.pfns.train import _check_family_eval
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
S = 109375
GATE = json.loads((REPO / K1_GATE["cell"]).read_text())
GATE_CURRICULUM = GATE["training"]["curriculum"]


def _keys(obj):
    if isinstance(obj, dict):
        return [k for k in obj] + [x for v in obj.values() for x in _keys(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _keys(v)]
    return []


def _simulated_full_context_step(curriculum):
    """The 0-indexed step of the first batch drawn at the curriculum's end (train.py's loop)."""
    c = Curriculum(curriculum)
    step = 0
    while c.n_points < curriculum["points"]["end"]:
        c.update()
        step += 1
    return step


# 1. Curriculum and budgets ------------------------------------------------------------------


def test_p10_is_the_registered_schedule():
    """P10: start 10, +2 every 500 steps, end 101."""
    assert d.P10_CURRICULUM == {"points": {"start": 10, "end": 101, "inc": 2, "interval": 500}}


@pytest.mark.parametrize("curriculum, step", [(d.P10_CURRICULUM, 23000), (GATE_CURRICULUM, 92000)])
def test_full_context_step(curriculum, step):
    assert d.full_context_step(curriculum) == step == _simulated_full_context_step(curriculum)


def test_full_context_steps_per_arm():
    """The replace and accumulate arms at K = 1 differ in full-context steps as well as in
    tasks; P10 brings the ratio from about 7.3 (gate curriculum) to about 2.3."""
    assert d.full_context_steps(d.P10_CURRICULUM, S) == 86375
    assert d.full_context_steps(d.P10_CURRICULUM, 2 * S) == 195750
    assert d.full_context_steps(GATE_CURRICULUM, S) == 17375
    assert d.full_context_steps(GATE_CURRICULUM, 2 * S) == 126750
    assert d.full_context_steps(GATE_CURRICULUM, 50000) == 0


def test_accumulate_steps_use_k_equal_to_the_size_of_s():
    """P8 read with K = |S|: accumulate trains P' for S (K + 1)/K steps."""
    assert d.accumulate_steps(S, 1) == 2 * S
    assert d.accumulate_steps(S, 2) == math.ceil(S * 3 / 2)
    with pytest.raises(ValueError):
        d.accumulate_steps(S, 0)


def test_b3_budgets_are_exact_doublings_on_the_curve_grid():
    budgets = d.b3_budgets(S)
    assert budgets == [27500, 55000, 110000, 220000]
    assert all(b % d.B3_EVAL_EVERY == 0 for b in budgets)
    assert [Fraction(b, budgets[0]) for b in budgets] == [1, 2, 4, 8]
    assert abs(budgets[2] - S) / S < 0.01  # S rounded up to the 2,500-step grid
    assert budgets[0] > d.full_context_step(d.P10_CURRICULUM)  # even S/4 at full context


def test_b3_grid_holds_the_six_equal_alpha_n_pairs():
    """B3: six pairs of cells with equal alpha N."""
    b = d.b3_budgets(S)
    cells = {(Fraction(str(a)), n) for a in d.B3_ALPHAS for n in b}
    want = [((0.05, b[1]), (0.1, b[0])), ((0.05, b[2]), (0.1, b[1])), ((0.05, b[3]), (0.1, b[2])),
            ((0.25, b[1]), (0.5, b[0])), ((0.25, b[2]), (0.5, b[1])), ((0.25, b[3]), (0.5, b[2]))]  # fmt: skip
    for (a1, n1), (a2, n2) in want:
        c1, c2 = (Fraction(str(a1)), n1), (Fraction(str(a2)), n2)
        assert c1 in cells and c2 in cells and c1[0] * c1[1] == c2[0] * c2[1]


# 2. B2's pair selection ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage_a():
    return d.load_stage_a()


def test_stage_a_rows_are_the_bank_k1_pairs(stage_a):
    assert len(stage_a) == 20 * 19
    assert all(r["K"] == 1 and r["S"] in b1_design.BANK and r["j"] in b1_design.BANK
               for r in stage_a)  # fmt: skip
    assert isinstance(stage_a[0]["point_measurable"], bool)


@pytest.fixture(scope="module")
def b2_pairs(stage_a):
    return d.select_b2_pairs(stage_a)


def test_b2_starts_with_the_forced_anchor_pairs(b2_pairs):
    assert [(p["S"], p["j"], p["role"]) for p in b2_pairs[:2]] == [
        (["W"], "S", "anchor"),
        (["M"], "S", "anchor"),
    ]


# B2's registered quantile pairs on stage a
REGISTERED_B2_PAIRS = [
    (["D2_0.05"], "V4e1.6", 0.043),
    (["D2_0.05"], "D1_0.2", 0.078),
    (["D2_0.2"], "V1e1.6", 0.137),
    (["I0.75"], "D3_0.2", 0.212),
]


def test_b2_has_no_covered_pair_and_no_unsourced_level():
    """The registered rule has no covered pair and no covered level."""
    assert not hasattr(d, "COVERED_LEVEL") and not hasattr(d, "COVERED_FAMILY")
    assert d.B2_QUANTILES == (0.25, 0.5, 0.75, 0.95)


def test_b2_quantile_pairs_on_stage_a(b2_pairs):
    rest = [p for p in b2_pairs if p["role"] == "label_err_q"]
    assert [(p["S"], p["j"]) for p in rest] == [(S, j) for S, j, _ in REGISTERED_B2_PAIRS]
    assert [round(p["label_err"], 3) for p in rest] == [e for _, _, e in REGISTERED_B2_PAIRS]
    assert [p["quantile"] for p in rest] == list(d.B2_QUANTILES)
    assert len(b2_pairs) == 6 and [p["role"] for p in b2_pairs].count("anchor") == 2


def test_b2_targets_are_quantiles_of_the_eligible_label_errors(stage_a, b2_pairs):
    """Targets are numpy's default (linear) quantiles of label_err over the point-measurable
    bank K = 1 pairs, anchors excluded; each chosen pair is the nearest eligible one."""
    anchors = set(d.B2_ANCHORS)
    eligible = [r for r in stage_a if r["point_measurable"] and (r["S"], r["j"]) not in anchors]
    errs = np.array([r["label_err"] for r in eligible])
    rest = [p for p in b2_pairs if p["role"] == "label_err_q"]
    for p, q in zip(rest, d.B2_QUANTILES):
        assert p["target_label_err"] == pytest.approx(float(np.quantile(errs, q)), abs=0)
        assert p["point_measurable"]


def test_b2_spreads_the_label_error_beyond_the_m_s_pair(b2_pairs):
    rest = [p for p in b2_pairs if p["role"] == "label_err_q"]
    m_s = b2_pairs[1]["label_err"]
    assert max(p["label_err"] for p in rest) > m_s  # beyond the (M, S) anchor
    errs = [p["label_err"] for p in rest]
    assert errs == sorted(set(errs))


def test_b2_pairs_are_k1_distinct_and_capped(b2_pairs):
    """A family appears, as parent or as added family, in at most two B2 pairs; the anchors
    count (so S, added in both anchors, is in no further pair)."""
    keys = [(p["S"][0], p["j"]) for p in b2_pairs]
    assert len(keys) == len(set(keys)) == 6
    assert all(p["K"] == 1 and len(p["S"]) == 1 and p["j"] not in p["S"] for p in b2_pairs)
    for name in b1_design.BANK:
        assert sum(name in (k, j) for k, j in keys) <= d.B2_CAP
    assert all("S" not in (k, j) for k, j in keys[2:])


def test_b2_ties_go_to_larger_u_rel_then_pool_order():
    """Two eligible pairs equally near a target: the larger U_j/R_Qj_fj wins; with that equal
    too, the pool order of the parent, then of the added family."""

    def row(S, j, err, U=0.1, R=1.0, meas=True):
        return {"K": 1, "S": S, "j": j, "label_err": err, "U_j": U, "R_Qj_fj": R,
                "point_measurable": meas}  # fmt: skip

    base = [row("W", "S", 0.016), row("M", "S", 0.17)]
    a = row("I0.75", "D3_0.2", 0.2, U=0.1)
    b = row("D2_0.2", "V1e1.6", 0.2, U=0.2)
    got = d.select_b2_pairs(base + [a, b], quantiles=(0.5,))
    assert (got[2]["S"], got[2]["j"]) == (["D2_0.2"], "V1e1.6")
    c = row("I0.75", "D3_0.2", 0.2)
    e = row("I0.237", "D3_0.2", 0.2)  # I0.237 precedes I0.75 in the pool
    got = d.select_b2_pairs(base + [c, e], quantiles=(0.5,))
    assert (got[2]["S"], got[2]["j"]) == (["I0.237"], "D3_0.2")


def test_b2_selection_reads_only_the_bayes_side_columns(stage_a, b2_pairs):
    """The rule uses B0's Bayes-side columns only, and no gain, bound, distance, or scale
    column; with every other column removed the selection is the same."""
    keep = set(d.B2_RULE_COLUMNS)
    assert keep == {"K", "S", "j", "label_err", "U_j", "R_Qj_fj", "point_measurable"}
    assert keep <= set(stage_a[0])
    stripped = [{k: v for k, v in r.items() if k in keep} for r in stage_a]
    again = d.select_b2_pairs(stripped)
    assert again == b2_pairs


def _as_tuples(anchors):
    return [((S,) if isinstance(S, str) else tuple(S), j) for S, j in anchors]


def test_b2_anchors_match_b1_design():
    """The B2 anchor pairs are W-S and M-S, in that order, and b1_design.B2_ANCHORS names the
    same pairs as ((k,), j)."""
    assert d.B2_ANCHORS == (("W", "S"), ("M", "S"))
    assert _as_tuples(d.B2_ANCHORS) == _as_tuples(b1_design.B2_ANCHORS)


@pytest.mark.parametrize("qs", [(0.2, 0.4, 0.6, 0.8, 1.0), (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)])
def test_b2_size_follows_the_quantiles(stage_a, qs):
    pairs = d.select_b2_pairs(stage_a, quantiles=qs)
    assert len(pairs) == 2 + len(qs) and [p["role"] for p in pairs[:2]] == ["anchor", "anchor"]


@pytest.mark.parametrize("qs", [(), (0.5, 0.25), (0.0, 0.5), (0.5, 1.2),
                                (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)])  # fmt: skip
def test_b2_bad_quantiles_are_refused(stage_a, qs):
    with pytest.raises(ValueError, match="quantiles"):
        d.select_b2_pairs(stage_a, quantiles=qs)


def test_b2_without_an_anchor_row_is_refused(stage_a):
    rows = [r for r in stage_a if not (r["S"] == "M" and r["j"] == "S")]
    with pytest.raises(ValueError, match="anchor"):
        d.select_b2_pairs(rows)


def test_b2_is_deterministic(stage_a, b2_pairs):
    assert d.select_b2_pairs(list(reversed(stage_a))) == b2_pairs


# 3. Cells -----------------------------------------------------------------------------------


def _valid(cell):
    assert not [k for k in _keys(cell) if "seed" in k.lower()]  # configs carry no seed
    task = tasks_mod.build_task(cell["task"])
    if cell["task"].get("setting") == "family_mixture":
        _check_family_eval(task, cell)
    return task


def test_b2_cells_three_arms_on_p10(b2_pairs):
    cells = d.b2_cells(GATE, b2_pairs, S, b1_design.BANK)
    assert len(cells) == 3 * len(b2_pairs)
    names = [c["run_name"] for c in cells]
    assert len(set(names)) == len(names)
    for c in cells:
        assert c["exp"] == "b2"
        task = _valid(c)
        tr = c["training"]
        assert tr["curriculum"] == d.P10_CURRICULUM
        assert tr["learning_rate"] == GATE["training"]["learning_rate"]
        assert tr["batch_size"] == GATE["training"]["batch_size"]
        assert c["model"] == GATE["model"]
        assert c["task"]["weights"] == "uniform" and len(task.families) == 2
        assert c["eval"]["sets"] == [f"fam_{k}" for k in task.families]
        assert tr["train_steps"] % tr["eval_every_steps"] == 0
        # a snapshot at every curve point, so S stays a snapshot step
        assert tr["keep_every_steps"] == d.B2_EVAL_EVERY == tr["eval_every_steps"]
        assert S % tr["keep_every_steps"] == 0 and tr["train_steps"] % tr["keep_every_steps"] == 0
        arm = c["b2"]["arm"]
        assert tr["train_steps"] == {"rep": S, "acc": 2 * S, "orc": 2 * S}[arm]
        assert bool(c["task"].get("label_token")) == (arm == "orc")
        assert c["b2"]["full_context_steps"] == d.full_context_steps(
            d.P10_CURRICULUM, tr["train_steps"]
        )


def test_b3_cells_alpha_by_budget(b2_pairs):
    pairs = b2_pairs[:2]
    cells = d.b3_cells(GATE, pairs, S, b1_design.BANK)
    assert len(cells) == 2 * len(d.B3_ALPHAS) * 4
    seen = set()
    for c in cells:
        assert c["exp"] == "b3"
        task = _valid(c)
        a = c["b3"]["alpha"]
        k, j = c["b3"]["S"][0], c["b3"]["j"]
        assert task.families == [k, j]
        assert task.weights == pytest.approx([1 - a, a], abs=0)
        assert sum(task.weights) == 1.0
        tr = c["training"]
        assert tr["curriculum"] == d.P10_CURRICULUM
        assert tr["train_steps"] in d.b3_budgets(S)
        assert tr["train_steps"] % tr["eval_every_steps"] == 0
        seen.add((k, j, a, tr["train_steps"]))
    assert len(seen) == len(cells)


def test_b3_trajectory_cells_end_at_2s_with_budget_snapshots(b2_pairs):
    cells = d.b3_cells(GATE, b2_pairs[:2], S, b1_design.BANK, trajectory=True)
    assert len(cells) == 2 * len(d.B3_ALPHAS)
    b = d.b3_budgets(S)
    for c in cells:
        _valid(c)
        tr = c["training"]
        assert tr["train_steps"] == b[-1] and tr["keep_every_steps"] == b[0]
        assert c["b3"]["budgets"] == b


def test_b3_reference_cell_is_the_gate_cell_on_p10():
    c = d.b3_reference_cell(GATE, S)
    _valid(c)
    assert c["exp"] == "b3" and c["task"] == GATE["task"] and c["model"] == GATE["model"]
    assert c["eval"] == GATE["eval"]
    assert c["training"]["curriculum"] == d.P10_CURRICULUM
    assert c["training"]["train_steps"] == d.b3_budgets(S)[-1]
    assert c["training"]["learning_rate"] == GATE["training"]["learning_rate"]


def test_b4_lr_sweep_cells():
    cells = d.b4_lr_cells(GATE, S)
    assert len(cells) == len(d.B4_ARCHS) * len(d.B4_LRS) == 9
    combos = set()
    for c in cells:
        _valid(c)
        assert c["exp"] == "b4" and c["task"] == GATE["task"] and c["eval"] == GATE["eval"]
        tr = c["training"]
        assert tr["curriculum"] == GATE_CURRICULUM and tr["train_steps"] == S
        assert tr["keep_every_steps"] == math.ceil(S / 2)
        arch = c["b4"]["arch"]
        assert {k: c["model"][k] for k in ("n_layer", "n_embd", "n_head")} == d.B4_ARCHS[arch]
        combos.add((arch, tr["learning_rate"]))
    assert combos == {(a, lr) for a in d.B4_ARCHS for lr in d.B4_LRS}


def test_b4_cells_train_p_and_p_prime_at_each_capacity(b2_pairs):
    lrs = {"L2_w128": 3e-3, "L4_w128": 1e-3, "L4_w256": 3e-4}
    pairs = b2_pairs[:2]
    cells = d.b4_cells(GATE, pairs, S, b1_design.BANK, lrs)
    priors = {tuple(p["S"]) for p in pairs} | {
        tuple(k for k in b1_design.BANK if k in p["S"] or k == p["j"]) for p in pairs
    }
    assert len(cells) == len(priors) * len(d.B4_ARCHS)
    for c in cells:
        task = _valid(c)
        assert c["exp"] == "b4" and tuple(task.families) in priors
        tr = c["training"]
        arch = c["b4"]["arch"]
        assert tr["learning_rate"] == lrs[arch]
        assert tr["curriculum"] == GATE_CURRICULUM  # B1's curriculum: L = 8 is B1's run
        assert tr["train_steps"] == S and tr["keep_every_steps"] == math.ceil(S / 4)
        assert {k: c["model"][k] for k in ("n_layer", "n_embd", "n_head")} == d.B4_ARCHS[arch]
        pair_sets = set(c["b4"]["pair_sets"])
        assert set(c["eval"]["sets"]) == pair_sets
    with pytest.raises(ValueError, match="lr"):
        d.b4_cells(GATE, pairs, S, b1_design.BANK, {"L2_w128": 1e-3})


def test_block_run_lengths_match_the_generated_cells(b2_pairs):
    """The run-lengths (in units of S) of B2 to B4: B2 90, B3's trajectory cells 40.23, its P10
    reference 6.03, B4's sweep 9 and main cells 36, B3's alpha = 0 cells 8.05, the dilution
    control 18, the L = 8 lr check 2."""
    L = d.block_run_lengths(S)
    assert L["b2"] == pytest.approx(90.0)
    assert L["b3"] == pytest.approx(20 * 220000 / S) and round(L["b3"], 1) == 40.2
    assert L["b3_ref"] == pytest.approx(3 * 220000 / S) and round(L["b3_ref"], 1) == 6.0
    assert L["b4_lr"] == pytest.approx(9.0) and L["b4_main"] == pytest.approx(36.0)
    assert L["b3_alpha0"] == pytest.approx(4 * 220000 / S) and round(L["b3_alpha0"], 2) == 8.05
    assert L["b3_dilution"] == pytest.approx(18.0) and L["b4_l8"] == pytest.approx(2.0)
    assert L["b3b4"] == pytest.approx(L["b3"] + L["b3_ref"] + L["b4_lr"] + L["b4_main"]
                                      + L["b3_alpha0"] + L["b3_dilution"] + L["b4_l8"])  # fmt: skip
    assert round(L["b3b4"], 2) == 119.31
    assert (
        round(L["b3"] + L["b3_ref"] + L["b4_lr"] + L["b4_main"], 2) == 91.26
    )  # without the last three
    assert L["runs"] == {"b2": 54, "b3": 20, "b3_ref": 3, "b4_lr": 9, "b4_main": 36,
                         "b3_alpha0": 4, "b3_dilution": 18, "b4_l8": 2}  # fmt: skip
    per = d.block_run_lengths(S, trajectory=False)
    assert round(per["b3"], 1) == 75.4 and per["runs"]["b3"] == 80

    def length(cells, seeds):
        return sum(c["training"]["train_steps"] for c in cells) * len(seeds) / S

    assert length(d.b2_cells(GATE, b2_pairs, S, b1_design.BANK), d.SEEDS["b2"]) == L["b2"]
    anchors = [{"S": [k], "j": j} for k, j in d.B2_ANCHORS]
    traj = d.b3_cells(GATE, anchors, S, b1_design.BANK, trajectory=True)
    assert length(traj, d.SEEDS["b3"]) == pytest.approx(L["b3"])
    assert length([d.b3_reference_cell(GATE, S)], d.SEEDS["b3_ref"]) == pytest.approx(L["b3_ref"])
    assert length(d.b4_lr_cells(GATE, S), d.SEEDS["b4_lr"]) == pytest.approx(L["b4_lr"])
    main = d.b4_cells(GATE, anchors, S, b1_design.BANK, {a: 1e-3 for a in d.B4_ARCHS})
    assert length(main, d.SEEDS["b4"]) == pytest.approx(L["b4_main"])
    a0 = d.b3_alpha0_cells(GATE, anchors, S, b1_design.BANK)
    assert length(a0, d.SEEDS["b3"]) == pytest.approx(L["b3_alpha0"])
    dil = d.dilution_cells(GATE, S, b1_design.BANK)
    assert length(dil, d.SEEDS["b3_dil"]) == pytest.approx(L["b3_dilution"])
    assert length(d.b4_l8_lr_cells(GATE, S), d.SEEDS["b4_lr"]) == pytest.approx(L["b4_l8"])


def test_b3_alpha0_cells_are_the_parents_alone_to_2s(b2_pairs):
    """{W} and {M} alone on P10 to 2S with a snapshot and a curve point at every B3 budget, scored
    on their own set and on fam_S, so net_P on Q_j (P16's plateau) is on the curve."""
    anchors = [{"S": [k], "j": j} for k, j in d.B2_ANCHORS]
    cells = d.b3_alpha0_cells(GATE, anchors, S, b1_design.BANK)
    budgets = d.b3_budgets(S)
    assert [c["run_name"] for c in cells] == ["b3/W_add_S/a0/traj", "b3/M_add_S/a0/traj"]
    for c, (k, j) in zip(cells, d.B2_ANCHORS):
        task = _valid(c)
        assert c["exp"] == "b3" and list(task.families) == [k]
        assert c["task"]["weights"] == "uniform" and not c["task"].get("label_token")
        assert c["eval"]["sets"] == [f"fam_{k}", f"fam_{j}"]
        tr = c["training"]
        assert tr["curriculum"] == d.P10_CURRICULUM and tr["train_steps"] == budgets[-1]
        assert tr["keep_every_steps"] == budgets[0] and tr["eval_every_steps"] == d.B3_EVAL_EVERY
        assert c["model"] == GATE["model"]
        assert c["b3"] == {"S": [k], "j": j, "alpha": 0.0, "budgets": budgets}
    with pytest.raises(ValueError, match="K = 1"):
        d.b3_alpha0_cells(GATE, [{"S": ["W", "M"], "j": "S"}], S, b1_design.BANK)


def test_dilution_cells_are_k1_priors_at_b1s_shares_on_b1s_protocol():
    """The dilution control: ({W}, S) and ({M}, S) with S at share 1/3, 1/5, 1/7 (its share in
    B1's P' at K = 2, 4, 6), on B1's protocol, three seeds; exploratory."""
    cells = d.dilution_cells(GATE, S, b1_design.BANK)
    assert len(cells) == 6 and d.SEEDS["b3_dil"] == [0, 1, 2]
    names = [c["run_name"] for c in cells]
    assert names == [f"b3/dilution/{k}_add_S/share1of{K + 1}" for k in ("W", "M")
                     for K in (2, 4, 6)]  # fmt: skip
    for c in cells:
        task = _valid(c)
        k, K = c["b3"]["S"][0], c["b3"]["matches_K"]
        assert c["exp"] == "b3" and list(task.families) == [k, "S"]
        assert c["task"]["weights"] == pytest.approx([1 - 1 / (K + 1), 1 / (K + 1)])
        assert c["b3"]["alpha"] == pytest.approx(1 / (K + 1)) and c["b3"]["dilution"] is True
        tr = c["training"]
        assert tr["curriculum"] == GATE_CURRICULUM and tr["train_steps"] == S
        assert tr["keep_every_steps"] == b1_design.keep_every_steps(S)
        assert tr["learning_rate"] == GATE["training"]["learning_rate"]
        assert tr["eval_every_steps"] == GATE["training"]["eval_every_steps"]
        assert c["model"] == GATE["model"]
        assert c["eval"]["sets"] == [f"fam_{b}" for b in b1_design.BANK]
        want = [k, "S"] + [f for f in b1_design.FIXED_CURVE_SETS if f not in (k, "S")]
        assert c["eval"]["curve_sets"] == want


def test_the_l8_lr_check_cells():
    """The gate cell's architecture (L = 8, width 128) at 3e-4 and 3e-3 on {S}, S steps, one
    seed, beside B4's sweep; its own rate 1e-3 is the gate cell."""
    cells = d.b4_l8_lr_cells(GATE, S)
    assert [c["run_name"] for c in cells] == ["b4/lr/L8_w128_lr0.0003", "b4/lr/L8_w128_lr0.003"]
    assert "L8_w128" not in d.B4_ARCHS and GATE["training"]["learning_rate"] == 1e-3
    for c, lr in zip(cells, (3e-4, 3e-3)):
        assert c["exp"] == "b4" and c["model"] == GATE["model"] and c["task"] == GATE["task"]
        assert c["eval"] == GATE["eval"]
        tr = c["training"]
        assert tr["learning_rate"] == lr and tr["train_steps"] == S
        assert tr["curriculum"] == GATE_CURRICULUM and tr["keep_every_steps"] == math.ceil(S / 2)
        assert c["b4"] == {"arch": "L8_w128", "lr": lr, "sweep": True, "l8_check": True}


def test_a_trajectory_run_holds_every_budgets_tail_points():
    """B3 is read at each budget N by the mean over its last three curve points up to N
    (tail_mean). A trajectory cell's curve has, at every budget, the same three
    steps as a cell that ends at that budget, so tail_mean reads both the same way."""
    from cpfn.pfns.train import curve_steps

    anchors = [{"S": [k], "j": j} for k, j in d.B2_ANCHORS]
    traj = d.b3_cells(GATE, anchors[:1], S, b1_design.BANK, trajectory=True)[0]["training"]
    steps = curve_steps(traj["train_steps"], traj["eval_every_steps"], final=True)
    snaps = range(traj["keep_every_steps"], traj["train_steps"] + 1, traj["keep_every_steps"])
    curve = {s: 1.0 + 1.0 / s for s in steps}
    for N in d.b3_budgets(S):
        assert N in steps and N in snaps
        short = curve_steps(N, d.B3_EVAL_EVERY, final=True)
        assert sorted(s for s in steps if s <= N)[-3:] == short[-3:]
        assert d.tail_mean(curve, N) == pytest.approx(np.mean([curve[s] for s in short[-3:]]))


# 4. Readings --------------------------------------------------------------------------------


def test_tail_mean_is_the_mean_of_the_last_three_points_up_to_the_budget():
    curve = {2500 * i: float(i) for i in range(1, 11)}
    assert d.tail_mean(curve, 25000) == pytest.approx(9.0)
    assert d.tail_mean(curve, 21000) == pytest.approx(7.0)
    with pytest.raises(ValueError, match="three"):
        d.tail_mean(curve, 6000)


def test_pick_lr_takes_the_lowest_tail_ratio():
    assert d.pick_lr({3e-4: 1.30, 1e-3: 1.20, 3e-3: 1.25}) == {"lr": 1e-3, "edge": False}
    assert d.pick_lr({3e-4: 1.20, 1e-3: 1.20, 3e-3: 1.25}) == {"lr": 3e-4, "edge": True}
    assert d.pick_lr({3e-4: 1.40, 1e-3: 1.30, 3e-3: float("nan")}) == {"lr": 1e-3, "edge": False}
    assert d.pick_lr({3e-4: 1.40, 1e-3: 1.30, 3e-3: 1.10})["edge"] is True


def test_three_costs_telescope():
    """The three costs (Prop. 4) on Q_k telescope to R_rep - R_fk."""
    r = d.three_costs(R_rep=0.031, R_acc=0.029, R_orc=0.0275, R_fPp=0.027, R_fk=0.026)
    assert r["c_stat"] == pytest.approx(0.002)
    assert r["c_gate"] == pytest.approx((0.029 - 0.027) - (0.0275 - 0.026))
    assert r["c_comp"] == pytest.approx(0.0015)
    assert r["V_k"] == pytest.approx(0.001)
    total = r["c_stat"] + r["c_gate"] + r["c_comp"] + r["V_k"]
    assert total == pytest.approx(0.031 - 0.026, abs=1e-15)
    assert r["raw_acc_minus_orc"] == pytest.approx(r["c_gate"] + r["V_k"], abs=1e-15)
    assert r["E_rep"] == pytest.approx(0.004) and r["E_acc"] == pytest.approx(0.002)
    assert r["share_removed"] == pytest.approx(0.5)


def test_three_costs_work_per_task():
    rng = np.random.default_rng(0)
    R = {k: rng.random(5) for k in ("R_rep", "R_acc", "R_orc", "R_fPp", "R_fk")}
    r = d.three_costs(**R)
    total = r["c_stat"] + r["c_gate"] + r["c_comp"] + r["V_k"]
    np.testing.assert_allclose(total, R["R_rep"] - R["R_fk"], atol=1e-15)


def test_flat_rule_over_the_last_fifth():
    """The archived convergence rule, reused for P10: |r_end - r_80| / r_80 < 0.02."""
    steps = range(2500, 110001, 2500)
    flat = {s: 1.05 + 0.001 * (s > 88000) for s in steps}
    falling = {s: 2.0 - s / 110000 for s in steps}
    assert d.flat_rule(flat, 110000)["flat"] is True
    out = d.flat_rule(falling, 110000)
    assert out["flat"] is False and out["step_80"] == 87500


def test_last_quarter_slope_uses_full_context_points_only():
    steps = range(2500, 220001, 2500)
    curve = {s: 3.0 * s**-0.5 for s in steps}
    out = d.last_quarter_slope(curve, 220000, d.full_context_step(d.P10_CURRICULUM))
    assert out["slope"] == pytest.approx(-0.5, abs=1e-9)
    assert out["first_step"] == 165000 and out["n_points"] == 23
    short = d.last_quarter_slope(curve, 27500, 23000)
    assert short["first_step"] == 25000 and short["n_points"] == 2


def test_p10_check():
    good = {"S": 95000, "steps": list(range(2500, 220001, 2500)),
            "pooled_ratio": [1.02] * 88}  # fmt: skip
    out = d.p10_check(good, S)
    assert out["within_S"] is True and out["flat_at_S"] is True and out["converged"] is True
    late = {**good, "S": 140000}
    assert d.p10_check(late, S)["converged"] is False
    never = {**good, "S": None}
    assert d.p10_check(never, S)["within_S"] is False


# 5. Operations ------------------------------------------------------------------------------


def _make(script, *args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), *map(str, args)],
        check=False,
        capture_output=True,
        text=True,
    )


def _numbered(path):
    return sorted(path.glob("[0-9]*.json"), key=lambda p: int(p.stem))


@pytest.mark.parametrize("script", ["make_b2_configs.py", "make_b3_configs.py",
                                    "make_b4_configs.py"])  # fmt: skip
def test_generators_need_an_out_dir(script):
    r = _make(script)
    assert r.returncode != 0 and "--out" in r.stderr


def test_make_b2_configs(tmp_path):
    r = _make("make_b2_configs.py", "--out", tmp_path)
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "manifest.json").read_text())
    files = _numbered(tmp_path)
    assert [p.name for p in files[:2]] == ["00.json", "01.json"]
    assert len(files) == 3 * len(man["pairs"]) == 18
    assert man["seeds"] == [0, 1, 2] and man["stage_a_sha256"]
    assert man["tail_snapshots"] == "all"
    assert all(json.loads(p.read_text())["training"]["keep_every_steps"] == d.B2_EVAL_EVERY
               for p in files)  # fmt: skip
    assert man["quantiles"] == list(d.B2_QUANTILES) and "select_b2_pairs" in man["rule"]
    assert man["rule_registered"] is True and "quantile pairs registered" in man["rule_status"]
    with gzip.open(d.STAGE_A_TABLE, "rt") as f:
        assert sum(1 for _ in csv.reader(f)) == 2863
    assert [json.loads(p.read_text())["run_name"] for p in files] == man["cells"]


def test_make_b2_configs_keeps_tail_snapshots_for_the_anchors_only_on_request(tmp_path):
    """Every B2 cell keeps a snapshot at every curve point; --tail-snapshots
    anchors keeps them for the two anchor pairs only (a snapshot at S for the rest)."""
    r = _make("make_b2_configs.py", "--out", tmp_path, "--tail-snapshots", "anchors")
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["tail_snapshots"] == "anchors"
    for p in _numbered(tmp_path):
        c = json.loads(p.read_text())
        anchor = c["b2"]["role"] == "anchor"
        assert c["training"]["keep_every_steps"] == (d.B2_EVAL_EVERY if anchor else S)


def _read_b2_manifest(path):
    """make_b1_configs.read_b2_manifest itself."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_b1_configs",
                                                  REPO / "scripts" / "make_b1_configs.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_b2_manifest(path)


def test_b2_manifest_meets_the_force_b2_contract(tmp_path, stage_a):
    """make_b1_configs.py --force-b2 reads make_b2_configs.py's manifest: the anchors come
    first, and the pairs are those of select_b2_pairs on stage a."""
    r = _make("make_b2_configs.py", "--out", tmp_path)
    assert r.returncode == 0, r.stderr
    pairs = _read_b2_manifest(tmp_path / "manifest.json")
    assert [(p["S"][0], p["j"]) for p in pairs[:2]] == list(d.B2_ANCHORS)
    expected = d.select_b2_pairs(stage_a)
    assert [(p["S"][0], p["j"]) for p in pairs] == [(e["S"][0], e["j"]) for e in expected]


def test_make_b2_configs_takes_other_quantiles(tmp_path):
    r = _make("make_b2_configs.py", "--out", tmp_path, "--quantiles", "0.2,0.4,0.6,0.8,1.0")
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["quantiles"] == [0.2, 0.4, 0.6, 0.8, 1.0] and len(man["pairs"]) == 7
    assert len(_numbered(tmp_path)) == 21
    # other quantiles are not the registered rule
    assert man["rule_registered"] is False and "not the registered rule" in man["rule_status"]
    assert "quantiles" in man["rule_status"]
    assert any("not registered" in x for x in _b1_departures(tmp_path / "manifest.json"))


def _b1_departures(manifest):
    """make_b1_configs.rule_departures for a design that meets every other registered element
    and is forced from this B2 manifest (read by make_b1_configs.read_b2_manifest_status)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_b1_configs",
                                                  REPO / "scripts" / "make_b1_configs.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pairs, status = mod.read_b2_manifest_status(manifest)
    quota = {str(K): int(q) for K, q in b1_design.REGISTERED_NEAR_QUOTA.items()}
    args = {"bank": list(b1_design.BANK), "seed": 0, "no_j_cap": False, "force": "",
            "n_priors": 300, "kmax": b1_design.REGISTERED_KMAX,
            "k_extra": b1_design.REGISTERED_K_EXTRA(300), "near_quota": quota, "force_b2": pairs,
            "force_b2_rule_registered": status["rule_registered"],
            "force_b2_rule_status": status["rule_status"]}  # fmt: skip
    named = [{"S": list(S), "j": j} for S, j in b1_design.NAMED_DESCRIPTIVE_PAIRS]
    design = {"provisional": False, "anchors_missing": [], "near": {"quota": quota},
              "pairs": named}  # fmt: skip
    return mod.rule_departures(args, design)


def test_b2_stage_a_sha256_is_the_committed_table():
    assert d.B2_STAGE_A_SHA256 == run_meta.sha256_file(d.STAGE_A_TABLE)


def test_registered_b2_manifest_gives_no_b1_departure(tmp_path):
    """The registered manifest (default arguments) feeds a B1 design without a departure; a
    byte-equal copy of the committed table elsewhere is still the registered rule."""
    r = _make("make_b2_configs.py", "--out", tmp_path / "a")
    assert r.returncode == 0, r.stderr
    assert _b1_departures(tmp_path / "a" / "manifest.json") == []
    copy = tmp_path / "copy.csv.gz"
    copy.write_bytes(d.STAGE_A_TABLE.read_bytes())
    r = _make("make_b2_configs.py", "--out", tmp_path / "b", "--stage-a", copy)
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert man["rule_registered"] is True and "quantile pairs registered" in man["rule_status"]


def test_make_b2_configs_on_another_table_is_not_registered(tmp_path):
    """Another stage a table (here the committed one without its last row) is not the
    registered rule, whatever pairs it gives."""
    with gzip.open(d.STAGE_A_TABLE, "rt") as f:
        lines = f.read().splitlines(keepends=True)
    other = tmp_path / "other.csv.gz"
    with gzip.open(other, "wt") as f:
        f.writelines(lines[:-1])
    r = _make("make_b2_configs.py", "--out", tmp_path / "o", "--stage-a", other)
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert man["rule_registered"] is False and "not the registered rule" in man["rule_status"]
    assert "stage a table" in man["rule_status"]
    assert any("not registered" in x for x in _b1_departures(tmp_path / "o" / "manifest.json"))


def test_make_b3_configs(tmp_path):
    """The registered generation is the trajectory option: 2 pairs x 5 alphas,
    each to 2S with a snapshot and a curve point at every budget; --trajectory is accepted and
    is the default; --per-budget writes the plan's 40 cells and is not the registered one."""
    assert d.B3_TRAJECTORY_REGISTERED is True
    r = _make("make_b3_configs.py", "--out", tmp_path)
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "manifest.json").read_text())
    # 2 x 5 trajectory cells, then the two alpha = 0 cells
    assert len(_numbered(tmp_path)) == 2 * 5 + 2 and man["seeds"] == [0, 1]
    assert man["trajectory"] is True and man["registered_generation"] is True
    assert all(json.loads(p.read_text())["training"]["train_steps"] == d.b3_budgets(S)[-1]
               for p in _numbered(tmp_path))  # fmt: skip
    assert man["alpha0_cells"] == ["b3/W_add_S/a0/traj", "b3/M_add_S/a0/traj"]
    assert man["cells"][-2:] == man["alpha0_cells"]
    dil = _numbered(tmp_path / "dilution")
    assert len(dil) == 6 and man["dilution"]["seeds"] == [0, 1, 2]
    assert man["dilution"]["cells"] == [json.loads(p.read_text())["run_name"] for p in dil]
    assert "exploratory" in man["dilution"]["role"]
    r = _make("make_b3_configs.py", "--out", tmp_path / "t", "--trajectory")
    assert r.returncode == 0, r.stderr
    assert len(_numbered(tmp_path / "t")) == 12
    r = _make("make_b3_configs.py", "--out", tmp_path / "pb", "--per-budget")
    assert r.returncode == 0, r.stderr
    man_pb = json.loads((tmp_path / "pb" / "manifest.json").read_text())
    assert len(_numbered(tmp_path / "pb")) == 2 * 5 * 4 + 2
    assert man_pb["trajectory"] is False and man_pb["registered_generation"] is False
    assert "not the registered" in r.stderr
    r = _make("make_b3_configs.py", "--out", tmp_path / "x", "--per-budget", "--trajectory")
    assert r.returncode != 0
    ref = _numbered(tmp_path / "ref")
    assert len(ref) == 1 and json.loads(ref[0].read_text())["training"]["curriculum"] == (
        d.P10_CURRICULUM
    )
    assert man["ref_seeds"] == [0, 1, 2]


def test_make_b4_configs_writes_the_sweep_then_the_main_cells(tmp_path):
    r = _make("make_b4_configs.py", "--out", tmp_path)
    assert r.returncode == 0, r.stderr
    # B4's 9 sweep cells, then the L = 8 check's two
    assert len(_numbered(tmp_path / "lr")) == 9 + 2 and not (tmp_path / "main").exists()
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["lr_seeds"] == [0] and man["main"] is None
    assert man["l8_check_cells"] == ["b4/lr/L8_w128_lr0.0003", "b4/lr/L8_w128_lr0.003"]
    assert man["lr_cells"][-2:] == man["l8_check_cells"]
    assert "(11 cells)" in r.stdout
    r = _make("make_b4_configs.py", "--out", tmp_path / "x",
              "--lr", "L2_w128=0.003,L4_w128=0.001,L4_w256=0.0003")  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert len(_numbered(tmp_path / "x" / "main")) == 4 * 3
    man = json.loads((tmp_path / "x" / "manifest.json").read_text())
    assert man["main"]["seeds"] == [0, 1, 2]


# 6. A CPU smoke: a B2 oracle cell and a B3 cell with alpha = 0.02 train and score -----------


def _run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True, env=env)  # fmt: skip


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpfn_data")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 48)
    assert r.returncode == 0, r.stderr
    # --allow-dirty: the smoke must not fail on a tree with uncommitted changes
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", 48, "--pool",
             "--allow-dirty", "--families", "W,S", "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


@pytest.mark.parametrize("which", ["b2_orc", "b3_alpha"])
def test_cpu_smoke(data_root, tmp_path, b2_pairs, which):
    if which == "b2_orc":
        cell = next(c for c in d.b2_cells(GATE, b2_pairs[:1], S, b1_design.BANK)
                    if c["b2"]["arm"] == "orc")  # fmt: skip
    else:
        cell = next(c for c in d.b3_cells(GATE, b2_pairs[:1], S, b1_design.BANK)
                    if c["b3"]["alpha"] == 0.02)  # fmt: skip
    cell.update(exp="smoke", run_name=f"smoke_{which}",
                model={"n_layer": 1, "n_embd": 16, "n_head": 2})  # fmt: skip
    cell["training"].update(train_steps=12, keep_every_steps=0, eval_every_steps=6,
                            save_every_steps=6, batch_size=8)  # fmt: skip
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(cell))
    env = {**os.environ, "CPFN_DATA": str(data_root)}
    r = _run(REPO / "scripts" / "train.py", "--config", path, "--seed", 0, "--device", "cpu",
             env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr
    summ = json.loads((data_root / "runs" / f"smoke_{which}" / "seed0" / "eval_summary.json")
                      .read_text())  # fmt: skip
    st = summ["eval"]["stratified"]
    assert np.isfinite(st["ratio"])
    if which == "b3_alpha":
        assert st["weights"] == [0.98, 0.02]


# 7. The read-back steps: the lr pick and the P10 check from saved eval curves ----------------


def _write_curve(run_dir, evalset, ratios, step0=2500):
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"step": step0 * (i + 1), "evalset": evalset, "R_net": r, "R_bayes": 1.0, "ratio": r,
             "evalset_sha256": "x"} for i, r in enumerate(ratios)]  # fmt: skip
    (run_dir / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_make_b4_configs_picks_the_rates_from_the_sweep(tmp_path):
    runs = tmp_path / "runs"
    n = S // 2500  # 43 curve points up to S
    best = {"L2_w128": 3e-3, "L4_w128": 1e-3, "L4_w256": 3e-4}
    for arch in d.B4_ARCHS:
        for lr in d.B4_LRS:
            level = 1.1 if lr == best[arch] else 1.3
            _write_curve(runs / "b4" / "lr" / f"{arch}_lr{lr:g}" / "seed0", "conf_s00.5_strong",
                         [level] * n)  # fmt: skip
    out = tmp_path / "b4"
    r = _make("make_b4_configs.py", "--out", out, "--pick-from", runs)
    assert r.returncode == 0, r.stderr
    pick = json.loads((out / "lr_pick.json").read_text())
    assert {a: pick[a]["lr"] for a in d.B4_ARCHS} == best
    assert pick["L4_w128"]["edge"] is False and pick["L2_w128"]["edge"] is True
    assert pick["L4_w128"]["tail_ratio"][f"{1e-3:g}"] == pytest.approx(1.1)
    man = json.loads((out / "manifest.json").read_text())
    assert man["main"]["lr"] == best and len(_numbered(out / "main")) == 12


def test_make_b4_configs_extends_the_sweep_by_one_rate(tmp_path):
    """The registered one-rate extension after an edge pick:
    the sweep cell itself at the new rate, in lr_ext/, recorded in the manifest; lr/ unchanged."""
    out = tmp_path / "b4"
    r = _make("make_b4_configs.py", "--out", out, "--extend", "L4_w256=0.0001")
    assert r.returncode == 0, r.stderr
    ext = [json.loads(p.read_text()) for p in _numbered(out / "lr_ext")]
    want = json.loads(json.dumps(d.b4_lr_cells(GATE, S, ("L4_w256",), (1e-4,))))
    assert ext == want and ext[0]["run_name"] == "b4/lr/L4_w256_lr0.0001"
    assert ext[0]["training"]["train_steps"] == S and ext[0]["b4"]["lr"] == 1e-4
    man = json.loads((out / "manifest.json").read_text())
    assert man["lr_ext"]["lrs"] == {"L4_w256": [1e-4]}
    assert man["lr_ext"]["cells"] == ["b4/lr/L4_w256_lr0.0001"] and man["main"] is None
    plain = tmp_path / "plain"
    assert _make("make_b4_configs.py", "--out", plain).returncode == 0
    assert _same_cells(out / "lr", plain / "lr") == 11 and not (plain / "lr_ext").exists()
    assert "lr_ext" not in json.loads((plain / "manifest.json").read_text())
    for bad in ("L4_w256=0.001", "L8_w128=0.0001", "L4_w256=0.0001,L4_w256=0.00003"):
        assert _make("make_b4_configs.py", "--out", tmp_path / "x", "--extend", bad).returncode != 0


@pytest.mark.parametrize("best_ext, edge", [(True, True), (False, False)])
def test_make_b4_configs_picks_over_the_extension(tmp_path, best_ext, edge):
    runs = tmp_path / "runs"
    n = S // 2500
    for arch in d.B4_ARCHS:
        for lr in [*d.B4_LRS, *([1e-4] if arch == "L4_w256" else [])]:
            good = (lr == 1e-4) if (arch == "L4_w256" and best_ext) else (lr == 3e-4)
            _write_curve(runs / "b4" / "lr" / f"{arch}_lr{lr:g}" / "seed0", "conf_s00.5_strong",
                         [1.1 if good else 1.3] * n)  # fmt: skip
    out = tmp_path / "b4"
    r = _make("make_b4_configs.py", "--out", out, "--extend", "L4_w256=0.0001", "--pick-from", runs)
    assert r.returncode == 0, r.stderr
    pick = json.loads((out / "lr_pick.json").read_text())
    assert pick["L4_w256"]["lr"] == (1e-4 if best_ext else 3e-4)
    assert pick["L4_w256"]["edge"] is edge
    assert set(pick["L4_w256"]["tail_ratio"]) == {f"{lr:g}" for lr in [1e-4, *d.B4_LRS]}
    assert set(pick["L4_w128"]["tail_ratio"]) == {f"{lr:g}" for lr in d.B4_LRS}
    man = json.loads((out / "manifest.json").read_text())
    assert man["main"]["lr"]["L4_w256"] == pick["L4_w256"]["lr"]


def test_make_b4_configs_refuses_a_sweep_with_a_missing_run(tmp_path):
    runs = tmp_path / "runs"
    _write_curve(runs / "b4" / "lr" / "L2_w128_lr0.001" / "seed0", "conf_s00.5_strong", [1.1] * 43)
    r = _make("make_b4_configs.py", "--out", tmp_path / "b4", "--pick-from", runs)
    assert r.returncode != 0 and "eval_curve.jsonl" in r.stderr


def test_make_b3_configs_checks_p10_from_the_reference_runs(tmp_path):
    ref = tmp_path / "runs" / "b3" / "p10_ref_k1_S"
    for s in (0, 1, 2):  # crosses 1.05 at step 50,000 and stays flat
        _write_curve(ref / f"seed{s}", "conf_s00.5_strong",
                     [1.5 - 0.0225 * i if i < 19 else 1.04 for i in range(88)])  # fmt: skip
    r = _make("make_b3_configs.py", "--check-p10", ref)
    assert r.returncode == 0, r.stderr
    out = json.loads((ref / "p10_check.json").read_text())
    assert out["S_p10"] == math.ceil(1.25 * 50000) and out["converged"] is True


# 8. The committed configs ------------------------------------------------------------------
# configs/b2, configs/b4 and configs/b3 (ref, dilution, and the main cells once committed): every
# committed cell must be what the generators write at this commit.

CONFIGS = REPO / "configs"
NOT_COMPARED = ("git_commit", "stage_a")  # the generating commit; the table's path (its SHA is)


def _same_cells(committed, generated):
    """Every committed cell equals the generated one, apart from the free-text "_comment"."""
    names = sorted(p.name for p in committed.glob("[0-9]*.json"))
    assert names == sorted(p.name for p in generated.glob("[0-9]*.json")), committed
    for name in names:
        a = json.loads((committed / name).read_text())
        b = json.loads((generated / name).read_text())
        a.pop("_comment", None), b.pop("_comment", None)
        assert a == b, committed / name
    return len(names)


FREE_TEXT = ("rule", "rule_status", "role", "_comment")  # descriptions, not values


def _values(obj):
    """obj without its free-text descriptions, at every level."""
    if isinstance(obj, dict):
        return {k: _values(v) for k, v in obj.items() if k not in FREE_TEXT}
    if isinstance(obj, list):
        return [_values(v) for v in obj]
    return obj


def _same_manifest(committed, generated):
    a = json.loads(committed.read_text())
    b = json.loads(generated.read_text())
    assert _values({k: v for k, v in a.items() if k not in NOT_COMPARED}) == _values(
        {k: v for k, v in b.items() if k not in NOT_COMPARED}
    ), committed
    return a


def test_the_committed_b2_configs_are_the_registered_generators_output(tmp_path):
    r = _make("make_b2_configs.py", "--out", tmp_path, "--stage-a", d.STAGE_A_TABLE)
    assert r.returncode == 0, r.stderr
    assert _same_cells(CONFIGS / "b2", tmp_path) == 18  # 54 runs at seeds 0 1 2
    man = _same_manifest(CONFIGS / "b2" / "manifest.json", tmp_path / "manifest.json")
    assert man["rule_registered"] is True and man["tail_snapshots"] == "all"
    assert man["seeds"] == [0, 1, 2] and man["stage_a_sha256"] == d.B2_STAGE_A_SHA256
    assert man["stage_a"] == "results/b0/stage_a/table.csv.gz"  # relative to the checkout


def test_the_committed_b4_configs_are_the_generators_output(tmp_path):
    man = json.loads((CONFIGS / "b4" / "manifest.json").read_text())
    args = ["--out", tmp_path]
    if man["main"] is not None:  # B4's main cells, once committed after the lr pick
        args += ["--lr", ",".join(f"{a}={lr!r}" for a, lr in man["main"]["lr"].items())]
    if man.get("lr_ext"):  # the one-rate extension after an edge pick, once committed
        args += ["--extend", ",".join(f"{a}={lr!r}" for a, lrs in man["lr_ext"]["lrs"].items()
                                      for lr in lrs)]  # fmt: skip
    r = _make("make_b4_configs.py", *args)
    assert r.returncode == 0, r.stderr
    assert _same_cells(CONFIGS / "b4" / "lr", tmp_path / "lr") == 11  # 9 sweep + 2 L = 8 check
    _same_manifest(CONFIGS / "b4" / "manifest.json", tmp_path / "manifest.json")
    if man["main"] is not None:
        assert _same_cells(CONFIGS / "b4" / "main", tmp_path / "main") == 12
    else:
        assert not (CONFIGS / "b4" / "main").exists()
    if man.get("lr_ext"):
        n_ext = _same_cells(CONFIGS / "b4" / "lr_ext", tmp_path / "lr_ext")
        assert n_ext == len(man["lr_ext"]["cells"])
    else:
        assert not (CONFIGS / "b4" / "lr_ext").exists()


def test_the_committed_b3_configs_are_the_generators_output(tmp_path):
    r = _make("make_b3_configs.py", "--out", tmp_path)
    assert r.returncode == 0, r.stderr
    assert _same_cells(CONFIGS / "b3" / "ref", tmp_path / "ref") == 1  # seeds 0 1 2: 3 runs
    assert _same_cells(CONFIGS / "b3" / "dilution", tmp_path / "dilution") == 6  # 18 runs
    if (CONFIGS / "b3" / "00.json").exists():  # B3's main cells, once committed after P10
        assert _same_cells(CONFIGS / "b3", tmp_path) == 12
        _same_manifest(CONFIGS / "b3" / "manifest.json", tmp_path / "manifest.json")
    else:
        assert not list((CONFIGS / "b3").glob("[0-9]*.json"))
