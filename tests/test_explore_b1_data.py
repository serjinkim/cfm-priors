"""analysis/explore/b1_data.py: B1G-00, the gate of every exploratory B1 analysis.

The synthetic tests build a small runs tree whose curve rows are computed from per-task arrays, so
that the curve-based per-seed values can be compared with src/cpfn/eval/prior_exp.py's own
pair_summary and joint_bootstrap on the same arrays (the registered code path). The last test is
the gate itself on the synced B1 runs (skipped where they are absent, e.g. in CI)."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import prior_exp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from explore import b1_data

TAIL = b1_data.TAIL_STEPS
STEPS = (2500, 100000, 102500, *TAIL)
SEEDS = (0, 1, 2, 3)
POOL = ("A", "B", "C")
N = 400


def _load_script(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constants_are_the_registered_ones():
    ps = _load_script("prior_summary")
    assert tuple(ps.REGISTERED_TAIL_STEPS) == b1_data.TAIL_STEPS
    assert tuple(ps.REGISTERED_SEEDS) == b1_data.SEEDS
    assert b1_data.SENS_B == ps.SENS_UNION


# A synthetic world: three families, sets with experts f and log marginals, networks per step ----


def _world(seed=0):
    rng = np.random.default_rng(seed)
    sets = {}
    for k in POOL:
        tau = rng.normal(size=N)
        f = tau[:, None] + rng.normal(scale=0.3, size=(N, len(POOL)))
        logm = rng.normal(size=(N, len(POOL)))
        sets[k] = {"tau": tau, "f": f, "logm": logm}
    return sets, {k: None for k in POOL}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _make_tree(root, sets, pool, priors, rng, dup_curve=False, bad_train_dup=False):
    """Writes every prior's four runs; returns {(name, seed): {set: (C, N) tail predictions}}."""
    preds = {}
    for prior in priors:
        name = "+".join(prior)
        for s in SEEDS:
            rd = root / name / f"seed{s}"
            rd.mkdir(parents=True)
            curve, tails = [], {}
            for step in STEPS:
                per = {}
                for k in POOL:  # every set on the curve (a superset of the curve contract)
                    E = sets[k]
                    noise = rng.normal(scale=0.05 + 0.02 * len(prior), size=N)
                    pred = E["tau"] + noise + 0.01 * s
                    if step in TAIL:
                        tails.setdefault(k, []).append(pred)
                    r_net = float(np.mean((pred - E["tau"]) ** 2))
                    fP = prior_exp._reference(E, pool, prior)
                    r_b = float(np.mean((fP - E["tau"]) ** 2))
                    per[k] = (r_net, r_b)
                    curve.append(
                        {
                            "step": step,
                            "evalset": f"fam_{k}",
                            "R_net": r_net,
                            "R_bayes": r_b,
                            "ratio": r_net / r_b,
                            "train_wall_seconds": float(step),
                        }
                    )
                rn = float(np.mean([per[k][0] for k in prior]))
                rb = float(np.mean([per[k][1] for k in prior]))
                curve.append(
                    {
                        "step": step,
                        "evalset": "stratified",
                        "families": list(prior),
                        "weights": [1 / len(prior)] * len(prior),
                        "R_net": rn,
                        "R_bayes": rb,
                        "ratio": rn / rb,
                        "train_wall_seconds": float(step),
                    }
                )
            if dup_curve:  # a resumed segment rewrites a step: identical but for the wall time
                again = [dict(r, train_wall_seconds=-1.0) for r in curve if r["step"] == 100000]
                curve = curve + again
            _write_jsonl(rd / "eval_curve.jsonl", curve)
            train = [
                {"step": t, "loss": 1.0 / t, "n_points": 10, "t_sample_ms": 1.0}
                for t in (100, 200, 300)
            ]
            train.append({"step": 200, "loss": 1.0 / 200, "n_points": 10, "t_sample_ms": 9.0})
            if bad_train_dup:
                train.append({"step": 300, "loss": 0.5, "n_points": 10, "t_sample_ms": 1.0})
            _write_jsonl(rd / "train_log.jsonl", train)
            ev = {}
            for k in POOL:
                E = sets[k]
                ev[f"fam_{k}"] = {
                    "bayes_risk": float(np.mean((E["f"][:, POOL.index(k)] - E["tau"]) ** 2)),
                    "R_bayes_P": per[k][1],
                    "risk": per[k][0],
                    "A": 0.0,
                    "I": 0.0,
                }
            (rd / "eval_summary.json").write_text(json.dumps({"steps_done": TAIL[-1], "eval": ev}))
            (rd / "meta.json").write_text(json.dumps({"run_name": f"b1/{name}", "seed": s}))
            (rd / "config.json").write_text(json.dumps({"run_name": f"b1/{name}"}))
            preds[(name, s)] = {k: np.stack(v) for k, v in tails.items()}
    return preds


def _design(pairs):
    return {
        "bank": list(POOL),
        "pairs": [{"S": list(S), "j": j, "Pp": [*S, j], "K": len(S)} for S, j in pairs],
    }


PAIRS = [(("A",), "B"), (("A", "B"), "C")]
PRIORS = [("A",), ("B",), ("C",), ("A", "B"), ("A", "B", "C")]


@pytest.fixture
def world(tmp_path):
    sets, pool = _world()
    rng = np.random.default_rng(1)
    preds = _make_tree(tmp_path / "runs", sets, pool, PRIORS, rng, dup_curve=True)
    return {
        "root": tmp_path / "runs",
        "sets": sets,
        "pool": pool,
        "preds": preds,
        "design": _design(PAIRS),
    }


def _registered_inputs(w, pair):
    """prior_exp.pair_inputs on the synthetic arrays: the registered code path."""
    S, j = pair
    Pp = (*S, j)
    pr = {
        "P": {k: np.stack([w["preds"][("+".join(S), s)][k] for s in SEEDS]) for k in Pp},
        "Pp": {k: np.stack([w["preds"][("+".join(Pp), s)][k] for s in SEEDS]) for k in Pp},
    }
    return prior_exp.pair_inputs(w["sets"], w["pool"], S, j, pr)


# Reading the run files --------------------------------------------------------------------------


def test_read_jsonl_keeps_the_last_row_and_checks_duplicates(tmp_path):
    p = tmp_path / "x.jsonl"
    _write_jsonl(
        p,
        [
            {"step": 1, "v": 1.0, "t_ms": 1},
            {"step": 2, "v": 2.0, "t_ms": 1},
            {"step": 1, "v": 1.0, "t_ms": 5},
        ],
    )
    rows, dups = b1_data.read_jsonl_dedup(p, key=("step",), ignore=("t_ms",))
    assert [r["step"] for r in rows] == [1, 2]
    assert rows[0]["t_ms"] == 5  # the last row of a repeated step is kept
    assert len(dups) == 1 and dups[0]["equal"]
    _write_jsonl(p, [{"step": 1, "v": 1.0}, {"step": 1, "v": 1.5}])
    with pytest.raises(b1_data.DuplicateMismatch):
        b1_data.read_jsonl_dedup(p, key=("step",), strict=True)
    rows, dups = b1_data.read_jsonl_dedup(p, key=("step",), strict=False)
    assert rows[0]["v"] == 1.5 and not dups[0]["equal"]
    assert dups[0]["max_abs_diff"] == pytest.approx(0.5)


def test_load_runs_and_tail3(world):
    runs = b1_data.load_runs(world["root"])
    assert len(runs) == len(PRIORS) * len(SEEDS)
    r = runs[("A+B", 2)]
    assert r.prior == ("A", "B") and r.K == 2
    want = float(
        np.mean(
            [np.mean((x - world["sets"]["C"]["tau"]) ** 2) for x in world["preds"][("A+B", 2)]["C"]]
        )
    )
    assert r.tail3("C") == pytest.approx(want, abs=1e-14)
    # the repeated step (equal rows) was deduplicated and reported as equal
    assert r.curve_dups and all(d["equal"] for d in r.curve_dups)


def test_tail3_needs_every_tail_step(world):
    rd = world["root"] / "A" / "seed0"
    rows = [json.loads(x) for x in (rd / "eval_curve.jsonl").read_text().splitlines()]
    _write_jsonl(rd / "eval_curve.jsonl", [r for r in rows if r["step"] != TAIL[1]])
    runs = b1_data.load_runs(world["root"])
    with pytest.raises(ValueError, match="tail step"):
        runs[("A", 0)].tail3("A")


def test_unequal_curve_duplicates_are_refused(tmp_path):
    sets, pool = _world()
    root = tmp_path / "runs"
    _make_tree(root, sets, pool, [("A",)], np.random.default_rng(2))
    rd = root / "A" / "seed1"
    rows = [json.loads(x) for x in (rd / "eval_curve.jsonl").read_text().splitlines()]
    _write_jsonl(rd / "eval_curve.jsonl", rows + [dict(rows[-1], R_net=rows[-1]["R_net"] + 1)])
    with pytest.raises(b1_data.DuplicateMismatch):
        b1_data.load_runs(root)


def test_unequal_train_log_duplicates_are_reported_not_fatal(tmp_path):
    sets, pool = _world()
    root = tmp_path / "runs"
    _make_tree(root, sets, pool, [("A",)], np.random.default_rng(3), bad_train_dup=True)
    runs = b1_data.load_runs(root)
    tl, dups = runs[("A", 0)].train_log()
    assert [r["step"] for r in tl] == [100, 200, 300]
    assert tl[-1]["loss"] == 0.5  # the last (resumed) row
    assert [d["equal"] for d in dups] == [True, False]
    rep = b1_data.dedup_report(runs)
    assert rep["train_log"]["unequal_rows"] == len(SEEDS)
    assert rep["train_log"]["runs_with_unequal"] == len(SEEDS)


# The per-seed pair values against prior_exp's registered code path ------------------------------


def test_pair_points_equal_prior_exps_pair_summary(world):
    runs = b1_data.load_runs(world["root"])
    table = b1_data.pair_seed_table(runs, world["design"])
    assert len(table) == len(PAIRS) * 3 * len(SEEDS)
    pts = b1_data.pair_points(table)
    for pair in PAIRS:
        per_set, measures = _registered_inputs(world, pair)
        reg = prior_exp.pair_summary(per_set, measures, n_boot=10, seed=0)
        got = pts[("+".join(pair[0]), pair[1])]
        for m in ("Pp", "Qj", "S"):
            for key in (
                "delta_B",
                "delta_N",
                "gap",
                "G_P",
                "G_Pp",
                "unit",
                "R_f_P",
                "R_f_Pp",
                "R_net_P",
                "R_net_Pp",
                "gap_over_unit",
                "G_Pp_over_unit",
            ):
                assert got[m][key] == pytest.approx(reg[m][key], abs=1e-12), (pair, m, key)


def test_per_seed_rows_and_planted_seed_effect(world):
    runs = b1_data.load_runs(world["root"])
    table = b1_data.pair_seed_table(runs, world["design"])
    rows = [r for r in table if r["S"] == "A" and r["j"] == "B" and r["measure"] == "Qj"]
    assert [r["seed"] for r in rows] == list(SEEDS)
    for r in rows:
        assert r["delta_N"] == pytest.approx(r["R_net_P"] - r["R_net_Pp"], abs=1e-15)
        assert r["gap"] == pytest.approx(r["delta_N"] - r["delta_B"], abs=1e-15)
        assert r["G_Pp_over_unit"] == pytest.approx(r["G_Pp"] / r["unit"], abs=1e-15)
        assert r["run_P"] == f"A/seed{r['seed']}" and r["run_Pp"] == f"A+B/seed{r['seed']}"
    # the S measure weights S's sets by alpha' = 1/(K + 1) (pair_inputs), not 1/K
    r = next(x for x in table if x["S"] == "A+B" and x["measure"] == "S" and x["seed"] == 0)
    want = (runs[("A+B", 0)].tail3("A") + runs[("A+B", 0)].tail3("B")) / 3
    assert r["R_net_P"] == pytest.approx(want, abs=1e-15)


def test_b_points_equal_joint_bootstraps_drop_runs(world):
    runs = b1_data.load_runs(world["root"])
    table = b1_data.pair_seed_table(runs, world["design"])
    drop = {("A+B", 1), ("A+B", 3), ("A+B+C", 0), ("B", 2)}
    pts = b1_data.pair_points(table, exclude=drop)
    inputs = []
    for pair in PAIRS:
        per_set, measures = _registered_inputs(world, pair)
        inputs.append(
            {
                "S": pair[0],
                "j": pair[1],
                "per_set": per_set,
                "measures": measures,
                "seeds": {"P": list(SEEDS), "Pp": list(SEEDS)},
            }
        )
    J = prior_exp.joint_bootstrap(
        inputs, list(SEEDS), n_boot=4, seed=0, seed_mode="independent", drop_runs=sorted(drop)
    )
    for o in J["pairs"]:
        got = pts[("+".join(o["S"]), o["j"])]
        for m in o["point"]:
            assert got[m]["unit"] == pytest.approx(o["unit"][m], abs=1e-12)
            for key, v in o["point"][m].items():
                assert got[m][key] == pytest.approx(v, abs=1e-12), (o["S"], o["j"], m, key)
    # a pair whose prior lost every seed has no (b) point
    all_gone = {("A", s) for s in SEEDS}
    assert ("A", "B") not in b1_data.pair_points(table, exclude=all_gone)


def test_singleton_offsets_equal_joint_bootstraps_singletons(world):
    runs = b1_data.load_runs(world["root"])
    off = b1_data.singleton_offsets(runs, ["B", "C"])
    sg = []
    for j in ("B", "C"):
        net = np.stack([world["preds"][(j, s)][j] for s in SEEDS])
        sg.append(prior_exp.singleton_input(world["sets"], world["pool"], j, net, SEEDS))
    per_set, measures = _registered_inputs(world, PAIRS[0])
    inp = [
        {
            "S": PAIRS[0][0],
            "j": PAIRS[0][1],
            "per_set": per_set,
            "measures": measures,
            "seeds": {"P": list(SEEDS), "Pp": list(SEEDS)},
        }
    ]
    for drop in (None, [("C", 1), ("C", 2)]):
        J = prior_exp.joint_bootstrap(
            inp,
            list(SEEDS),
            n_boot=4,
            seed=0,
            singletons=sg,
            seed_mode="independent",
            drop_runs=drop,
        )
        pts = b1_data.singleton_points(off, exclude=set(drop or ()))
        for o in J["singletons"]:
            assert pts[o["j"]]["point"] == pytest.approx(o["point"], abs=1e-12)
            assert pts[o["j"]]["unit"] == pytest.approx(o["unit"], abs=1e-12)
    rows = [r for r in off if r["j"] == "B"]
    assert [r["seed"] for r in rows] == list(SEEDS)
    r = rows[0]
    assert r["E_alone"] == pytest.approx(runs[("B", 0)].tail3("B") - r["unit"], abs=1e-15)


# The tables -------------------------------------------------------------------------------------


def test_curve_and_train_tables(world):
    runs = b1_data.load_runs(world["root"])
    rows = b1_data.curve_table(runs)
    assert len(rows) == len(runs) * len(STEPS) * (len(POOL) + 1)
    r = next(
        x
        for x in rows
        if x["prior"] == "A+B" and x["seed"] == 1 and x["step"] == TAIL[0] and x["set"] == "fam_C"
    )
    assert r["K"] == 2 and not r["own_set"]
    assert r["ratio"] == pytest.approx(r["R_net"] / r["R_bayes"])
    st = next(
        x
        for x in rows
        if x["prior"] == "A+B"
        and x["seed"] == 1
        and x["step"] == TAIL[0]
        and x["set"] == "stratified"
    )
    assert r["stratified_ratio"] == st["ratio"]
    tr = b1_data.train_table(runs)
    assert len(tr) == len(runs) * 3
    assert set(tr[0]) == {"prior", "seed", "K", "step", "loss", "n_points"}


def test_run_flags_from_the_registered_files(tmp_path):
    coll = {"runs": [{"run": "A+B/seed1", "steps": [30000, 32500]}]}
    summ = {
        "stability": {"unstable": [{"run": "A/seed2", "flags": ["x"]}]},
        "sensitivity_excluding_unstable_or_collapsed": {"excluded_runs": ["A+B/seed1", "A/seed2"]},
    }
    (tmp_path / "c.json").write_text(json.dumps(coll))
    (tmp_path / "s.json").write_text(json.dumps(summ))
    flags = b1_data.run_flags(tmp_path / "c.json", tmp_path / "s.json")
    assert flags["collapsed"] == {("A+B", 1)}
    assert flags["unstable"] == {("A", 2)}
    assert flags["excluded_b"] == {("A+B", 1), ("A", 2)}
    assert flags["collapse_steps"][("A+B", 1)] == [30000, 32500]


def test_write_pair_seed_csv_round_trip(world, tmp_path):
    runs = b1_data.load_runs(world["root"])
    table = b1_data.pair_seed_table(runs, world["design"])
    out = tmp_path / "pair_seed_values.csv"
    b1_data.write_csv(out, table)
    with open(out) as f:
        back = list(csv.DictReader(f))
    assert len(back) == len(table)
    assert float(back[0]["gap"]) == table[0]["gap"]  # repr round trip, no precision lost


# The gate on the synced B1 runs -----------------------------------------------------------------

REAL = b1_data.default_runs_root()


@pytest.mark.skipif(
    not (REAL / "S" / "seed0" / "eval_curve.jsonl").exists(),
    reason="the synced B1 runs are not on this machine",
)
def test_the_gate_on_the_synced_b1_runs():
    g = b1_data.gate(REAL)
    assert g["n_runs"] == 396 and g["n_pairs"] == 45
    assert g["main"]["max_abs_dev"] < 1e-9
    assert g["b"]["max_abs_dev"] < 1e-9
    assert g["main"]["h3_coef_max_abs_dev"] < 1e-9
    assert g["b"]["h3_coef_max_abs_dev"] < 1e-9
    assert g["main"]["seed_t_max_abs_dev"] < 1e-9
    assert g["b"]["seed_t_max_abs_dev"] < 1e-9
    assert g["b"]["n_excluded_runs"] == 48
    assert g["passed"]


def test_pp_in_bank_order_names_the_run_folder(world):
    """design.json writes P' in bank order (prior_summary checks sorted(Pp) == sorted(S + j)), so
    (S, j) = ({B}, A) reads P''s runs from the folder A+B."""
    runs = b1_data.load_runs(world["root"])
    design = {"pairs": [{"S": ["B"], "j": "A", "Pp": ["A", "B"], "K": 1}]}
    table = b1_data.pair_seed_table(runs, design)
    assert {r["run_Pp"] for r in table} == {f"A+B/seed{s}" for s in SEEDS}
    pr = {
        "P": {k: np.stack([world["preds"][("B", s)][k] for s in SEEDS]) for k in "AB"},
        "Pp": {k: np.stack([world["preds"][("A+B", s)][k] for s in SEEDS]) for k in "AB"},
    }
    per_set, measures = prior_exp.pair_inputs(world["sets"], world["pool"], ("B",), "A", pr)
    reg = prior_exp.pair_summary(per_set, measures, n_boot=4, seed=0)
    got = b1_data.pair_points(table)[("B", "A")]
    for m in ("Pp", "Qj", "S"):
        for key in ("delta_B", "delta_N", "gap", "unit"):
            assert got[m][key] == pytest.approx(reg[m][key], abs=1e-12)
    with pytest.raises(ValueError, match="not S \\+ j"):
        b1_data.pair_seed_table(runs, {"pairs": [{"S": ["B"], "j": "A", "Pp": ["A", "C"]}]})
