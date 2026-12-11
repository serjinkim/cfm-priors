"""scripts/explore_b3.py and scripts/explore_common.py: B3's exploratory slopes on synthetic X0
rows whose slopes are known exactly."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ec = _load("explore_common")
x0 = _load("explore_x0")
b3 = _load("explore_b3")

ALPHAS = [0.02, 0.05, 0.1, 0.25, 0.5]
BUDGETS = [27500, 55000, 110000, 220000]
SLOPE_N = {("W", 0): -1.1, ("W", 1): -0.9, ("M", 0): -0.7, ("M", 1): -0.5}
SLOPE_A = {("W", 0): -0.7, ("W", 1): -0.5, ("M", 0): -0.6, ("M", 1): -0.6}
SLOPE_DIL = {("W", 0): -1.2, ("W", 1): -1.0, ("W", 2): -0.8, ("M", 0): -0.4, ("M", 1): -0.6,
             ("M", 2): -0.5}  # fmt: skip
G_SLOPE = {("W", 0): 0.1, ("W", 1): -0.1, ("M", 0): 0.0, ("M", 1): 0.2}
R_F = 0.0264


def _row(block, parent, seed, alpha, budget, evalset, e_over_r, **kw):
    if block == "b3_traj":
        name = f"b3/{parent}_add_S/a{alpha}/traj"
    elif block == "b3_alpha0":
        name = f"b3/{parent}_add_S/a0/traj"
    else:
        name = f"b3/dilution/{parent}_add_S/share1of{round(1 / alpha)}"
    r = {c: "" for c in x0.BUDGET_COLS}
    r.update(block=block, run_name=name, seed=seed, parent=parent, j="S", alpha=alpha,
             budget=budget, evalset=evalset, full_context_step=23000, curriculum_interval=500,
             R_net_tail=R_F * (1 + e_over_r), R_bayes=R_F, E=R_F * e_over_r, R_f_set=R_F,
             E_over_Rf_set=e_over_r, E_over_RfS=e_over_r if evalset == "fam_S" else "",
             collapsed_run="false", collapsed_in_tail="false", flat_at_N="false",
             below_S_P10="true", unstable_at_N="false", last_quarter_slope=-0.1)  # fmt: skip
    r.update(kw)
    return r


@pytest.fixture
def world(tmp_path):
    rows = []
    for (p, s), bn in SLOPE_N.items():
        for a in ALPHAS:
            for N in BUDGETS:
                e = 3.0 * N**bn * a ** SLOPE_A[(p, s)] * 1e4
                kw = {}
                if (p, s, a) == ("W", 0, 0.25):
                    kw = {"collapsed_run": "true"}
                rows.append(_row("b3_traj", p, s, a, N, "fam_S", e, **kw))
                rows.append(_row("b3_traj", p, s, a, N, f"fam_{p}", 0.01))
    for (p, s), g in G_SLOPE.items():
        for N in BUDGETS:
            rows.append(_row("b3_alpha0", p, s, 0.0, N, "fam_S", 2.0 + g * math.log(N)))
    for (p, s), b in SLOPE_DIL.items():
        for k in (3, 5, 7):
            kw = {"unstable_at_N": "true"} if (p, s, k) == ("M", 1, 7) else {}
            rows.append(_row("b3_dilution", p, s, 1 / k, 109375, "fam_S", 0.5 * (1 / k) ** b, **kw))
    path = tmp_path / "budget_readout.csv"
    ec.write_csv(path, rows, list(x0.BUDGET_COLS))

    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "00.json").write_text(json.dumps({"run_name": "b3/W_add_S/a0.25/traj", "training": {
        "train_steps": 220000, "eval_every_steps": 2500, "curriculum": {"points": {
            "start": 10, "end": 101, "inc": 2, "interval": 500}}}}))  # fmt: skip
    scan = tmp_path / "scan.json"
    scan.write_text(json.dumps({"runs": [{"run": "W_add_S/a0.25/traj/seed0", "points": [
        {"step": 32500, "set": "fam_W"}, {"step": 35000, "set": "fam_W"},
        {"step": 60000, "set": "fam_W"}]}]}))  # fmt: skip
    out = tmp_path / "out"
    b3.main(["--xblock", str(path), "--xblock-manifest", str(tmp_path / "none.json"),
             "--collapse", str(scan), "--configs", str(cfg),
             "--out", str(out), "--allow-dirty", "--no-figures"])  # fmt: skip
    return out


def _j(out, aid):
    return json.loads((out / f"{aid.lower().replace('-', '_')}.json").read_text())


def test_n_and_alpha_slopes(world):
    r1 = _j(world, "B3-01")
    assert r1["main"]["estimate"] == pytest.approx(np.mean(list(SLOPE_N.values())))
    assert r1["main"]["n"] == 4 and r1["main"]["df"] == 3
    assert r1["main"]["values"] == pytest.approx([SLOPE_N[k] for k in sorted(SLOPE_N)])
    # (b) drops W seed 0's alpha 0.25 run; the FE slope over the other four alphas is unchanged
    assert r1["b"]["estimate"] == pytest.approx(r1["main"]["estimate"])
    r2 = _j(world, "B3-02")
    assert r2["main"]["effect"] == pytest.approx(np.mean(list(SLOPE_N.values())) + 1)
    r3 = _j(world, "B3-03")
    assert r3["main"]["estimate"] == pytest.approx(np.mean(list(SLOPE_A.values())))


def test_equal_alphaN(world):
    r = _j(world, "B3-05")
    want = np.mean([(SLOPE_A[k] - SLOPE_N[k]) * math.log(2) for k in sorted(SLOPE_N)])
    assert r["main"]["estimate"] == pytest.approx(want)


def test_alpha0(world):
    r6, r7 = _j(world, "B3-06"), _j(world, "B3-07")
    assert r6["main"]["estimate"] == pytest.approx(np.mean(list(G_SLOPE.values())))
    want = np.mean([2.0 + g * math.log(220000) for g in G_SLOPE.values()])
    assert r7["main"]["estimate"] == pytest.approx(want)
    assert r7["r_units"] is True


def test_dilution_and_cells(world):
    r = _j(world, "B3-08")
    assert r["main"]["estimate"] == pytest.approx(np.mean(list(SLOPE_DIL.values())))
    assert r["main"]["n"] == 6 and r["main"]["df"] == 5
    assert r["inputs_per_cluster"]["b"]["M/seed1"]["n_shares"] == 2
    cells = _j(world, "B3-10")["cells"]
    assert len(cells) == 6 and all(c["main"]["n"] == 3 for c in cells)


def test_exclusions_and_fdr(world):
    man = json.loads((world / "manifest.json").read_text())
    assert set(man["excluded_in_b"]) == {"b3/W_add_S/a0.25/traj/seed0",
                                         "b3/dilution/M_add_S/share1of7/seed1"}  # fmt: skip
    fam = [_j(world, f"B3-{i:02d}") for i in range(1, 10)]
    p = [r["main"]["p"] for r in fam]
    assert [r["main"]["q"] for r in fam] == pytest.approx(ec.bh(p))
    assert all(r["family"] == "F-B3" for r in fam)
    assert all(r["seen_before_plan"] for r in fam)


def test_collapse_episodes(world):
    eps = _j(world, "B3-13")["rows"]
    assert [(e["onset"], e["last"]) for e in eps] == [(32500, 35000), (60000, 60000)]
    assert eps[0]["full_context_step"] == 23000 and eps[0]["after_full_context"]
    assert eps[0]["distance_to_nearest_transition"] == 9500


def test_floor_is_late(world):
    r = _j(world, "B3-L1")
    assert r["added_after_results"] and r["family"] == "F-late"
    assert {x["unit"] for x in r["rows"]} >= {"W", "M", "W/seed0"}


def test_t_test_matches_scipy():
    v = [-1.1, -0.9, -0.7, -0.5]
    r = ec.t_test(v, -1.0)
    ref = sps.ttest_1samp(v, -1.0)
    assert r["p"] == pytest.approx(ref.pvalue) and r["t"] == pytest.approx(ref.statistic)
    lo, hi = sps.t.interval(0.95, 3, loc=np.mean(v), scale=sps.sem(v))
    assert (r["interval"]["lo"], r["interval"]["hi"]) == pytest.approx((lo, hi))


def test_bh_by():
    p = [0.01, 0.04, 0.03, None, 0.5]
    assert ec.bh(p) == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, None, 0.5])
    c = 1 + 1 / 2 + 1 / 3 + 1 / 4
    assert ec.by(p)[0] == pytest.approx(0.04 * c)


def test_strength_labels():
    def m(eff, p, q):
        return {"effect": eff, "p": p, "q": q}

    assert ec.strength(m(0.1, 0.001, 0.01), None, r_units=True) == "strong"
    assert ec.strength(m(0.01, 0.001, 0.01), None, r_units=True) == "weak"  # below 0.05 R
    assert ec.strength(m(-0.3, 0.001, 0.01), None, r_units=False) == "strong"
    assert ec.strength(m(0.3, 0.04, 0.3), m(0.2, 0.03, 0.4), r_units=False) == "weak"
    assert ec.strength(m(0.3, 0.04, 0.3), m(-0.2, 0.03, 0.4), r_units=False) == "no evidence"
