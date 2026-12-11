"""scripts/explore_b2.py: B2's exploratory costs on synthetic readout tables with known costs."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ec = _load("explore_common")
b2 = _load("explore_b2")

PAIRS = [("W", "S"), ("M", "S"), ("A", "B"), ("C", "D"), ("E", "F"), ("G", "H")]
R_FK, R_FPP = 0.02, 0.022
# per pair: R_rep, R_acc, R_orc on Q_j (seed 0; seeds 1 and 2 add +-0.0002 to every arm)
ARM_R = {"rep": 0.026, "acc": 0.025, "orc": 0.021}


def _rows():
    runs, pairs = [], []
    for k, j in PAIRS:
        pair = f"{k}+{j}"
        for st, role in ((k, "k"), (j, "j")):
            pairs.append({"variant": "all_runs", "pair": pair, "k": k, "j": j, "set": st,
                          "role": role, "R_fPp.value": R_FPP, "R_fk.value": R_FK})  # fmt: skip
            for arm, base in ARM_R.items():
                for s, dlt in ((0, 0.0), (1, 0.0002), (2, -0.0002)):
                    run = f"{k}_add_{j}/{arm}/seed{s}"
                    R = base + dlt
                    if (pair, arm, s) == ("W+S", "orc", 0):
                        R = 0.05  # the unstable outlier; dropped in (b)
                    runs.append({"pair": pair, "k": k, "j": j, "set": st, "role": role,
                                 "arm": arm, "seed": s, "run": run, "tail_steps": "[1, 2, 3]",
                                 "R": R, "E_vs_fPp": R - R_FPP,
                                 "collapsed_run": (pair, arm, s) == ("A+B", "acc", 2),
                                 "full_context_steps": 1})  # fmt: skip
    return runs, pairs


@pytest.fixture
def world(tmp_path):
    runs, pairs = _rows()
    ec.write_csv(tmp_path / "runs.csv", runs)
    ec.write_csv(tmp_path / "pairs.csv", pairs)
    (tmp_path / "summary.json").write_text(json.dumps({
        "stability": {"unstable": ["b2/W_add_S/orc/seed0"]}, "h4": {"r": 0.4}}))  # fmt: skip
    ec.write_csv(tmp_path / "eps.csv", [{"run": "x", "onset": 1}])
    ec.write_csv(tmp_path / "tav.csv", [{"source": "avg_W1", "r": 0.4}])
    out = tmp_path / "out"
    b2.main(["--runs-table", str(tmp_path / "runs.csv"), "--pairs-table",
             str(tmp_path / "pairs.csv"), "--summary", str(tmp_path / "summary.json"),
             "--episodes", str(tmp_path / "eps.csv"), "--tail-average", str(tmp_path / "tav.csv"),
             "--out", str(out), "--allow-dirty"])  # fmt: skip
    return out


def _j(out, aid):
    return json.loads((out / f"{aid.lower().replace('-', '_')}.json").read_text())


def test_costs_and_sign_flip(world):
    c_stat = (ARM_R["rep"] - ARM_R["acc"]) / R_FK
    r = _j(world, "B2-01")
    # (b): A+B's acc arm keeps seeds 0 and 1 (mean 0.0251), its rep arm all three (each arm keeps
    # its own seeds, as the registered mechanics have it)
    got = dict(zip(r["b"]["clusters"], r["b"]["values"], strict=True))
    assert got.pop("A+B") == pytest.approx((ARM_R["rep"] - 0.0251) / R_FK)
    assert list(got.values()) == pytest.approx([c_stat] * 5)
    assert r["main"]["p"] == pytest.approx(2 / 64)  # all six positive: the floor
    assert r["checks"]["all_clusters_same_sign"]
    c_comp = (ARM_R["orc"] - R_FK) / R_FK
    assert _j(world, "B2-03")["b"]["median"] == pytest.approx(c_comp)
    c_gate = ((ARM_R["acc"] - R_FPP) - (ARM_R["orc"] - R_FK)) / R_FK
    assert _j(world, "B2-02")["b"]["median"] == pytest.approx(c_gate)
    # main: W+S's orc arm mean includes the outlier
    w = (0.05 + ARM_R["orc"] * 2) / 3
    vals = _j(world, "B2-03")["main"]["values"]
    assert max(vals) == pytest.approx((w - R_FK) / R_FK)


def test_exclusions(world):
    man = json.loads((world / "manifest.json").read_text())
    assert man["excluded_in_b"] == {
        "A_add_B/acc/seed2": ["collapsed"],
        "W_add_S/orc/seed0": ["unstable (rule 1.4, registered)"],
    }


def test_pair_cells(world):
    r = _j(world, "B2-05")
    assert len(r["cells"]) == 24 and all(c["main"]["n"] == 3 for c in r["cells"])
    ab = next(c for c in r["cells"] if c["cell"] == "A+B/c_stat")
    assert ab["b"]["n"] == 2  # seed 2 lost its acc run in (b)
    assert _j(world, "B2-07")["strength"] == "pending"


def test_sign_flip_basic():
    r = ec.sign_flip([1, 2, 3, 4, 5, -1])
    assert r["p_floor"] == pytest.approx(2 / 64)
    assert r["p"] == pytest.approx(6 / 64)  # sums 14 or 16 and their mirrors
    assert r["leave_one_out_range"] == pytest.approx([1.8, 3.0])
