"""scripts/explore_b2_tasks.py (the per-task export for B2-05 and B2-07) and explore_b2.py's use
of it. Synthetic eval sets and runs, so every term is known."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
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
bt = _load("explore_b2_tasks")
b2 = _load("explore_b2")

N = 400
POOL = ["W", "S", "X"]
STEPS = [100, 200, 300, 400]


def _set(d, fam, seed):
    rng = np.random.default_rng(seed)
    tau = rng.normal(size=N)
    f = np.stack([tau + rng.normal(scale=s, size=N) for s in (0.3, 0.4, 0.5)], axis=1)
    logm = rng.normal(size=(N, 3))
    np.savez(d / f"fam_{fam}.npz", tau=tau, f=f, logm=logm, pool_names=np.array(POOL),
             family_index=np.array(POOL.index(fam)))  # fmt: skip


@pytest.fixture
def world(tmp_path):
    ev = tmp_path / "evalsets"
    ev.mkdir()
    _set(ev, "W", 1)
    _set(ev, "S", 2)
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "manifest.json").write_text(json.dumps({"pairs": [{"S": ["W"], "j": "S"}],
                                                    "seeds": [0, 1, 2]}))  # fmt: skip
    for i, (arm, steps) in enumerate((("rep", 300), ("acc", 400), ("orc", 400))):
        (cfg / f"{i:02d}.json").write_text(json.dumps({
            "run_name": f"b2/W_add_S/{arm}", "training": {"train_steps": steps},
            "b2": {"S": ["W"], "j": "S", "arm": arm}}))  # fmt: skip
    runs = tmp_path / "runs"
    rng = np.random.default_rng(7)
    for arm in ("rep", "acc", "orc"):
        for s in (0, 1, 2):
            d = runs / "b2" / "W_add_S" / arm / f"seed{s}"
            (d / "curve").mkdir(parents=True)
            rows = []
            for fam in ("W", "S"):
                with np.load(ev / f"fam_{fam}.npz") as E:
                    tau = E["tau"]
                for st in STEPS:
                    np.save(d / "curve" / f"pred_fam_{fam}_step{st}.npy",
                            tau + rng.normal(scale=0.5, size=N))  # fmt: skip
                    rows.append(json.dumps({"step": st, "evalset": f"fam_{fam}"}))
            (d / "eval_curve.jsonl").write_text("\n".join(rows) + "\n")
    excl = tmp_path / "excl.json"
    excl.write_text(json.dumps({"excluded_in_b": {"W_add_S/orc/seed0": ["unstable"]}}))
    out = tmp_path / "out"
    bt.main(["--runs", str(runs), "--configs", str(cfg), "--evalsets", str(ev), "--exclude",
             str(excl), "--out", str(out), "--allow-dirty"])  # fmt: skip
    return json.loads((out / "b2_tasks.json").read_text()), ev, runs


def test_terms_add_up(world):
    rec, _, _ = world
    ps = {(r["pair"], r["set"]): r for r in rec["per_set"]}
    for r in rec["runs"]:
        p = ps[(r["pair"], r["set"])]
        assert r["R"] - p["R_fPp"] == pytest.approx(r["A_P"] + r["I_P"] + r["O_P"])
        assert r["R"] - p["R_fq"] == pytest.approx(r["A_Q"] + r["O_Q"])
    acc = [r for r in rec["runs"] if r["arm"] == "acc"]
    assert all(r["tail_steps"] == [200, 300, 400] for r in acc)
    rep = [r for r in rec["runs"] if r["arm"] == "rep"]
    assert all(r["tail_steps"] == [100, 200, 300] for r in rep)


def test_gate_terms(world):
    rec, ev, _ = world
    with np.load(ev / "fam_S.npz") as E:
        lw = np.log(0.5) + E["logm"][:, :2]
        pi = np.exp(lw[:, 1] - np.logaddexp(lw[:, 0], lw[:, 1]))
        a = E["f"][:, 0] - E["f"][:, 1]
    r = next(x for x in rec["per_set"] if x["set"] == "S")
    assert r["mean_pi2_1mpi2_a2"] == pytest.approx(np.mean(pi**2 * (1 - pi) ** 2 * a**2))
    rw = next(x for x in rec["per_set"] if x["set"] == "W")
    assert r["W_Pp"] == pytest.approx((r["mean_pi2_1mpi2_a2"] + rw["mean_pi2_1mpi2_a2"]) / 2)
    assert r["V_Pp"] == pytest.approx((r["V_q"] + rw["V_q"]) / 2)


def test_task_variance(world):
    rec, _, _ = world
    v = {r["version"]: r for r in rec["task_variance_Q_j"]}
    assert set(v) == {"main", "b"}
    assert v["main"]["c_comp"] > 0 and v["main"]["c_comp"] != v["b"]["c_comp"]


def test_gate_readout_and_extra_var(world):
    rec, _, _ = world
    g = b2.gate_readout(rec, {"W_add_S/orc/seed0": ["unstable"]})
    assert all(abs(r["check_sum"]) < 1e-12 for r in g["rows"])
    main = next(p for p in g["pairs"] if p["version"] == "main")
    rows = [r for r in g["rows"] if r["version"] == "main"]
    assert main["c_gate_Pp"] == pytest.approx(np.mean([r["c_gate"] for r in rows]))
    t0 = ec.t_test([0.1, 0.2, 0.3])
    t1 = ec.t_test([0.1, 0.2, 0.3], extra_var=0.01)
    assert t1["se"] == pytest.approx(np.sqrt(t0["se"] ** 2 + 0.01))
    assert t1["p"] > t0["p"]
