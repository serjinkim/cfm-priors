"""scripts/explore_x0.py: the X0 export of B3's curves. Synthetic configs and runs only, so every
exported value is known in closed form."""

import csv
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVERY = 2
END = 40
BUDGETS = [20, 40]
R_FS = 0.025


def _load():
    spec = importlib.util.spec_from_file_location("explore_x0", REPO / "scripts" / "explore_x0.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["explore_x0"] = mod
    spec.loader.exec_module(mod)
    return mod


x0 = _load()


def _cfg(name, fams, w, steps, interval, b3):
    return {"run_name": name, "task": {"families": fams, "weights": w},
            "training": {"train_steps": steps, "eval_every_steps": EVERY,
                         "curriculum": {"points": {"start": 10, "end": 14, "inc": 2,
                                                   "interval": interval}}},
            "b3": b3}  # fmt: skip


def _r_net(seed, step, name):
    """A smooth curve; seed 1 of the trajectory run jumps at its last point (rule 1.4)."""
    base = {"fam_S": 0.05, "fam_W": 0.02, "stratified": 0.03}[name]
    v = base * (1 + 10 / step) * (1 + 0.01 * seed)
    if seed == 1 and step == END:
        v *= 3
    return v


@pytest.fixture
def world(tmp_path):
    cfg = tmp_path / "configs"
    (cfg / "dilution").mkdir(parents=True)
    (cfg / "manifest.json").write_text(json.dumps(
        {"budgets": BUDGETS, "seeds": [0, 1], "dilution": {"seeds": [0]}}))  # fmt: skip
    cells = {
        "00.json": _cfg("b3/W_add_S/a0.5/traj", ["W", "S"], [0.5, 0.5], END, 2,
                        {"S": ["W"], "j": "S", "alpha": 0.5, "budgets": BUDGETS}),
        "01.json": _cfg("b3/W_add_S/a0/traj", ["W", "S"], [1.0, 0.0], END, 2,
                        {"S": ["W"], "j": "S", "alpha": 0.0, "budgets": BUDGETS}),
    }  # fmt: skip
    for k, c in cells.items():
        (cfg / k).write_text(json.dumps(c))
    (cfg / "dilution" / "00.json").write_text(json.dumps(_cfg(
        "b3/dilution/W_add_S/share1of3", ["W", "S"], [2 / 3, 1 / 3], 30, 4,
        {"S": ["W"], "j": "S", "alpha": 1 / 3, "matches_K": 2, "dilution": True})))  # fmt: skip
    (cfg / "p10_check.json").write_text(json.dumps({"S_p10": None, "converged": False}))

    runs = tmp_path / "runs"
    layout = [("b3/W_add_S/a0.5/traj", [0, 1], END), ("b3/W_add_S/a0/traj", [0, 1], END),
              ("b3/dilution/W_add_S/share1of3", [0], 30)]  # fmt: skip
    for name, seeds, steps in layout:
        for s in seeds:
            rd = runs / name / f"seed{s}"
            rd.mkdir(parents=True)
            lines = []
            for step in range(EVERY, steps + 1, EVERY):
                for ev in ("fam_W", "fam_S", "stratified"):
                    rb = {"fam_S": 0.03, "fam_W": 0.01, "stratified": 0.02}[ev]
                    r = {"step": step, "evalset": ev, "R_net": _r_net(s, step, ev),
                         "R_bayes": rb, "ratio": _r_net(s, step, ev) / rb}  # fmt: skip
                    if ev != "stratified":
                        r["evalset_sha256"] = f"sha_{ev}"
                    lines.append(json.dumps(r))
            # a resume logged step 10 twice; the last row must win
            lines.append(
                json.dumps(
                    {
                        "step": 10,
                        "evalset": "fam_S",
                        "evalset_sha256": "sha_fam_S",
                        "R_net": 0.5,
                        "R_bayes": 0.03,
                        "ratio": 0.5 / 0.03,
                    }
                )
            )
            (rd / "eval_curve.jsonl").write_text("\n".join(lines) + "\n")
            ev = {"fam_S": {"bayes_risk": R_FS, "A": 0.004, "I": 0.0001},
                  "fam_W": {"bayes_risk": 0.009, "A": 0.001, "I": 0.0}}  # fmt: skip
            (rd / "eval_summary.json").write_text(json.dumps({"steps_done": steps, "eval": ev}))
            meta = {
                "git_hash": "aaa",
                "git_dirty": False,
                "training_code": {"src": "s1", "scripts/train.py": "t1"},
                "resumes": [
                    {
                        "git_hash": "bbb",
                        "git_dirty": False,
                        "training_code": {"src": "s2", "scripts/train.py": "t2"},
                    }
                ],
            }
            (rd / "meta.json").write_text(json.dumps(meta))
    scan = tmp_path / "b3.json"
    scan.write_text(
        json.dumps(
            {
                "n_runs": 5,
                "n_collapsed": 1,
                "runs": [
                    {
                        "run": "W_add_S/a0.5/traj/seed0",
                        "points": [{"step": 36, "set": "fam_W"}, {"step": 38, "set": "fam_W"}],
                    }
                ],
            }
        )
    )
    out = tmp_path / "out"
    x0.main(["--runs", str(runs), "--configs", str(cfg), "--collapse", str(scan),
             "--out", str(out), "--allow-dirty"])  # fmt: skip
    return out


def _budget(out):
    with open(out / "budget_readout.csv") as f:
        return list(csv.DictReader(f))


def _curve(out):
    with gzip.open(out / "curve_rows.csv.gz", "rt") as f:
        return list(csv.DictReader(f))


def test_counts_and_blocks(world):
    man = json.loads((world / "manifest.json").read_text())
    assert man["by_block"] == {"b3_traj": 2, "b3_alpha0": 2, "b3_dilution": 1}
    # curve: 20 steps x 3 sets for four runs, 15 x 3 for the dilution run (duplicates kept once)
    assert len(_curve(world)) == 4 * 20 * 3 + 15 * 3
    # budget: two sets, two budgets for four runs; two sets, one budget for the dilution run
    assert len(_budget(world)) == 4 * 2 * 2 + 2
    assert man["runs_root"] == "$CPFN_DATA/runs"
    assert man["evalsets"] == {"fam_S": ["sha_fam_S"], "fam_W": ["sha_fam_W"]}
    assert man["n_boot"] is None and man["problems"] == []


def test_resume_keeps_last_row(world):
    rows = [r for r in _curve(world) if r["step"] == "10" and r["evalset"] == "fam_S"]
    assert len(rows) == 5 and all(float(r["R_net"]) == 0.5 for r in rows)
    assert all(r["git_commit"] == "aaa;bbb" and r["training_code_src"] == "s2" for r in rows)


def test_tail_mean_and_E(world):
    r = next(r for r in _budget(world) if r["run_name"] == "b3/W_add_S/a0.5/traj"
             and r["seed"] == "0" and r["budget"] == "20" and r["evalset"] == "fam_S")  # fmt: skip
    assert r["tail_steps"] == "16;18;20"
    tail = sum(_r_net(0, k, "fam_S") for k in (16, 18, 20)) / 3
    assert float(r["R_net_tail"]) == pytest.approx(tail)
    assert float(r["E"]) == pytest.approx(tail - 0.03)
    assert float(r["E_over_RfS"]) == pytest.approx((tail - 0.03) / R_FS)
    assert r["alpha"] == "0.5" and r["below_S_P10"] == "true"
    assert r["A_final"] == "" and r["full_context_step"] == "4"


def test_collapse_columns(world):
    rows = {(r["budget"], r["evalset"]): r for r in _budget(world)
            if r["run_name"] == "b3/W_add_S/a0.5/traj" and r["seed"] == "0"}  # fmt: skip
    assert rows[("20", "fam_S")]["collapsed_run"] == "true"
    assert rows[("20", "fam_S")]["collapsed_in_tail"] == "false"
    assert rows[("20", "fam_S")]["steps_since_last_collapsed_point_at_N"] == ""
    assert rows[("40", "fam_W")]["collapsed_in_tail"] == "true"  # tail 36, 38, 40
    assert rows[("40", "fam_W")]["steps_since_last_collapsed_point_at_N"] == "2"
    assert rows[("40", "fam_S")]["A_final"] == "0.004"


def test_unstable_at_N(world):
    b = _budget(world)
    jump = [r for r in b if r["run_name"] == "b3/W_add_S/a0.5/traj" and r["seed"] == "1"]
    assert {r["budget"]: r["unstable_at_N"] for r in jump} == {"20": "false", "40": "true"}
    assert (
        next(r for r in jump if r["budget"] == "40")["unstable_sets_at_N"]
        == "fam_W;fam_S;stratified"
    )
    # alpha = 0: fam_S is outside the prior and is not checked
    a0 = next(
        r for r in b if r["block"] == "b3_alpha0" and r["seed"] == "1" and r["budget"] == "40"
    )
    assert a0["unstable_sets_at_N"] == "fam_W;stratified" and a0["alpha"] == "0.0"


def test_deterministic_outputs(world, tmp_path):
    man = json.loads((world / "manifest.json").read_text())
    for o in man["outputs"]:
        assert hashlib.sha256((world / o["file"]).read_bytes()).hexdigest() == o["sha256"]
