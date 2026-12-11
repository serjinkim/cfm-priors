"""scripts/explore_b4.py: B4's exploratory measures on a synthetic readout whose per-architecture
rows are built from known Bayes references, so the recovery and every measure are known exactly."""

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
b4 = _load("explore_b4")

ARCHS = ("L2_w128", "L4_w128")
REF = {("S", "f_Pp"): 0.027, ("W", "f_Pp"): 0.008, ("W", "f_P"): 0.0076, ("S", "f_q"): 0.0264,
       ("S", "f_P"): 0.14, ("W", "f_q"): 0.0076}  # fmt: skip
NET = {("W", "net_P"): 0.009, ("S", "net_P"): 0.2, ("W", "net_Pp"): 0.0095, ("S", "net_Pp"): 0.03}
SEED_D = {0: 0.0, 1: 0.0004, 2: -0.0002}


def _runs():
    rows = []
    for a, scale in zip(ARCHS, (2.0, 1.0), strict=True):
        for (st, net), base in NET.items():
            for s, dl in SEED_D.items():
                for budget in ("S", "S/2"):
                    prior = "W" if net == "net_P" else "W+S"
                    rows.append({"arch": a, "pair": "W+S", "k": "W", "j": "S", "prior": prior,
                                 "net": net, "seed": s, "budget": budget, "set": st,
                                 "run": f"{a}/{prior}/seed{s}", "tail_steps": "[1, 2, 3]",
                                 "R": base * scale + dl, "lr": 0.001,
                                 "collapsed_run": False})  # fmt: skip
    return rows


def _by_arch(rows):
    out = []
    for a in ARCHS:
        m = b4.means(rows, a, "W+S", "S")
        E_j = m[("S", "net_Pp")] - REF[("S", "f_Pp")]
        gap_k = (m[("W", "net_P")] - m[("W", "net_Pp")]) - (REF[("W", "f_P")] - REF[("W", "f_Pp")])
        v = {"E_j": E_j, "E_k": m[("W", "net_Pp")] - REF[("W", "f_Pp")],
             "G_P": m[("W", "net_P")] - REF[("W", "f_P")], "E_j_over_unit": E_j / REF[("S", "f_q")],
             "delta_B_Q_k": REF[("W", "f_P")] - REF[("W", "f_Pp")],
             "delta_B_Q_j": REF[("S", "f_P")] - REF[("S", "f_Pp")],
             "gap_Q_k": gap_k, "gap_over_unit_Q_k": gap_k / REF[("W", "f_q")]}  # fmt: skip
        out.append({"arch": a, "budget": "S", "pair": "W+S", "variant": "all_runs",
                    **{f"{k}.value": x for k, x in v.items()}})  # fmt: skip
        out.append({"arch": a, "budget": "S", "pair": "pooled", "variant": "all_runs"})
    return out


@pytest.fixture
def world(tmp_path):
    rows = _runs()
    ec.write_csv(tmp_path / "runs.csv", rows)
    ec.write_csv(tmp_path / "by_arch.csv", _by_arch(rows))
    (tmp_path / "r.json").write_text(json.dumps({"collapse_by_arch": {"n_collapsed": 0}}))
    out = tmp_path / "out"
    b4.main(["--runs-table", str(tmp_path / "runs.csv"), "--by-arch",
             str(tmp_path / "by_arch.csv"), "--readout-json", str(tmp_path / "r.json"),
             "--out", str(out), "--allow-dirty"])  # fmt: skip
    return out


def _cell(out, aid, arch):
    r = json.loads((out / f"{aid.lower().replace('-', '_')}.json").read_text())
    return next(c for c in r["cells"] if c["arch"] == arch)


def test_references_recovered(world):
    man = json.loads((world / "manifest.json").read_text())
    got = man["bayes_references"]["W+S"]
    for (q, w), v in REF.items():
        assert got[f"{q}/{w}"] == pytest.approx(v, rel=1e-12)
    assert man["bayes_references_max_rel_disagreement"] < 1e-9


def test_measures_per_seed(world):
    c = _cell(world, "B4-01", "L4_w128")
    want = [(NET[("S", "net_Pp")] + d - REF[("S", "f_Pp")]) / REF[("S", "f_q")]
            for d in SEED_D.values()]  # fmt: skip
    assert c["main"]["values"] == pytest.approx(want)
    assert c["main"]["df"] == 2
    g = _cell(world, "B4-02", "L2_w128")
    dN = 2 * NET[("W", "net_P")] - 2 * NET[("W", "net_Pp")]  # seed shifts cancel within a seed
    dB = REF[("W", "f_P")] - REF[("W", "f_Pp")]
    assert g["main"]["values"] == pytest.approx([(dN - dB) / REF[("W", "f_q")]] * 3)
    p = _cell(world, "B4-04", "L4_w128")
    dN = np.mean([NET[(q, "net_P")] - NET[(q, "net_Pp")] for q in ("W", "S")])
    dB = np.mean([REF[(q, "f_P")] - REF[(q, "f_Pp")] for q in ("W", "S")])
    unit = np.mean([REF[(q, "f_Pp")] for q in ("W", "S")])
    assert p["main"]["estimate"] == pytest.approx((dN - dB) / unit)


def test_family_and_b(world):
    tests = ec.read_csv(world / "b4_tests.csv")
    main = [t for t in tests if t["version"] == "main"]
    assert len(main) == 4 * len(ARCHS)
    assert all(t["family"] == "F-B4" for t in tests)
    r = json.loads((world / "b4_01.json").read_text())
    assert r["excluded_runs"] == [] and "(b) = main" in r["note"]
