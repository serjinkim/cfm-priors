"""Study 2b's analysis (items 1 to 6 of its plan; pre-specified exploratory, not registered):
scripts/s2b_summary.py on synthetic data, built as tests/test_prior_summary_s2.py builds Study 2's
tree.

The tree:
- Study 2: the 15-pair design of tests/test_prior_summary_s2.py, seeds 10 to 17 under one root
  (s2/s2_main); W seed 12 collapsed (tail);
- Study 2b: three far pairs at K = 2, 2, 3 whose S and S + j are new cells (run names
  s2b_main/<prior>, under s2b/s2b_main); their singletons
  {V4e1.6} and {W} are Study 2's runs, reused; W+M+V4e1.6 seed 15 collapsed (tail), M+D1_0.2 seed
  11 unstable (rule 1.4);
- every eval_summary.json also carries the out-of-prior keys (bayes_risk, M, A, I and their
  *_norm on every bank set, the stratified families), as the trainer writes them, so item 7's
  inputs run analysis/explore/s2_ood.py end to end on the copied files.
"""

import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import test_b2_h4_and_family_term as t24
import test_prior_summary_s2 as ts2
from scipy.stats import t as student_t
from test_prior_summary_s2 import s2_sets  # noqa: F401 (fixture)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
CUTOFF = "2026-12-10T12:00:00-05:00"
NOW = "2026-12-09T15:00:00-05:00"  # before the cutoff, every run finished
AFTER_CUTOFF = "2026-12-10T13:00:00-05:00"
BEFORE = datetime.fromisoformat("2026-12-08T10:00:00-05:00").timestamp()
LATE = datetime.fromisoformat("2026-12-10T12:30:00-05:00").timestamp()
SEEDS = tuple(range(10, 18))
BANK = ts2.BANK
ORDER = {k: i for i, k in enumerate(BANK)}
NEAR = {("S", "V4e1.6"), ("S", "D1_0.2"), ("W+S", "M"), ("S+D1_0.2", "V4e1.6"),
        ("W+S+V4e1.6", "M")}  # fmt: skip
PAIRS2B = [(["W", "M"], "V4e1.6"), (["M", "D1_0.2"], "W"), (["W", "M", "D1_0.2"], "V4e1.6")]
COLLAPSED = {("W", 12): "tail_collapse"}
COLLAPSED_2B = {("W+M+V4e1.6", 15): "tail_collapse", ("M+D1_0.2", 11): "unstable"}
LABEL = "pre-specified exploratory, not registered"
FORBIDDEN = {"equivalent", "tost", "holm", "reject", "supported", "registered_complete",
             "confirmatory", "p_bootstrap"}  # fmt: skip


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sb = _load("s2b_summary", REPO / "scripts" / "s2b_summary.py")
ood = _load("s2_ood", REPO / "analysis" / "explore" / "s2_ood.py")
from cpfn.eval import bayes_map, prior_exp


def _name(fams):
    return "+".join(sorted(fams, key=ORDER.__getitem__))


def _add_ood_keys(tree):
    """The trainer's out-of-prior keys on every bank set (synthetic values, the Bayes ones equal
    across seeds), leaving the curve sets' risk, R_bayes_P and SHA-256 as written."""
    for f in sorted(Path(tree).glob("*/seed*/eval_summary.json")):
        prior, seed = f.parent.parent.name.split("+"), int(f.parent.name[4:])
        d = json.loads(f.read_text())
        for i, k in enumerate(BANK):
            e = d["eval"].setdefault(f"fam_{k}", {})
            member = k in prior
            if "R_bayes_P" not in e:
                rb = 0.01 * (i + 1) * (1.0 if member else 1.4 + 0.1 * len(prior))
                e.update(R_bayes_P=rb, risk=rb * 1.03 + 1e-4 * (seed - 13.5))
            br = e["R_bayes_P"] * (1.0 if member else 0.6)
            M = e["R_bayes_P"] - br
            A = abs(e["risk"] - e["R_bayes_P"]) + 1e-5
            Ii = e["risk"] - e["R_bayes_P"] - A
            e.update(bayes_risk=br, M=M, A=A, I=Ii, M_norm=M / br, A_norm=A / br, I_norm=Ii / br)
        d["eval"]["stratified"].update(families=prior, weights=[1 / len(prior)] * len(prior))
        f.write_text(json.dumps(d))


def _write_s2b(root):
    """Study 2b's design.json and new cells for PAIRS2B (as make_s2b_configs.py writes them)."""
    s2_design = json.loads((root / "main_cells" / "design.json").read_text())
    have = {"+".join(p) for p in s2_design["priors"]}
    new, reused = [], []
    for S, j in PAIRS2B:
        for n in (_name(S), _name([*S, j]), j):
            if n not in new + reused:
                (reused if n in have else new).append(n)
    b1like = t24._design([(S, j) for S, j in PAIRS2B], BANK)
    cells, out = {}, root / "s2b_cells"
    out.mkdir()
    for i, n in enumerate(new):
        c = ts2.s2c.s2_cell(t24._b1_cell(b1like, n.split("+")), f"s2b_main/{n}",
                            ts2.CHOICE["training"], "Study 2b test cell")  # fmt: skip
        cells[n] = c
        (out / f"{i:02d}.json").write_text(json.dumps(c))
    design = {"study": "s2b", "label": LABEL, "bank": list(BANK),
              "analysis_pairs": [{"S": S, "j": j, "K": len(S)} for S, j in PAIRS2B],
              "priors": [n.split("+") for n in new],
              "reused": [{"prior": n, "run_name": f"s2_main/{n}"} for n in reused],
              "choice": {"path": "choice.json", "chosen": ts2.CHOICE["chosen"],
                         "training": ts2.CHOICE["training"]},
              "seeds": list(SEEDS)}  # fmt: skip
    (out / "design.json").write_text(json.dumps(design))
    return cells, new, reused


def _stage_a(path):
    rows = [{"S": a, "j": b, "novelty_bh": 0.3 + 0.2 * abs(ORDER[a] - ORDER[b]) + 0.01 * ORDER[b]}
            for a in BANK for b in BANK if a != b]  # fmt: skip
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _set_mtimes(tree, when):
    for f in Path(tree).glob("*/seed*/eval_summary.json"):
        os.utime(f, (when, when))


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, s2_sets):  # noqa: F811
    root = tmp_path_factory.mktemp("s2b")
    ts2.small_b1_cells(root / "b1cells")
    (root / "choice.json").write_text(json.dumps(ts2.CHOICE))
    ts2.s2c.write_main(root / "main_cells", root / "choice.json", cells_dir=root / "b1cells")
    cells = ts2.rs2.read_cells(root / "main_cells")
    ts2.rs2.write_s2_runs(root / "s2" / "s2_main", s2_sets, cells, SEEDS, plants=COLLAPSED,
                          state_pt=False)  # fmt: skip
    cells_b, new, reused = _write_s2b(root)
    assert sorted(reused) == ["V4e1.6", "W"] and len(new) == 5
    ts2.rs2.write_s2_runs(root / "s2b" / "s2b_main", s2_sets, cells_b, SEEDS, plants=COLLAPSED_2B,
                          rng_seed=2, state_pt=False)  # fmt: skip
    for tree in (root / "s2" / "s2_main", root / "s2b" / "s2b_main"):
        _add_ood_keys(tree)
        _set_mtimes(tree, BEFORE)
    design = json.loads((root / "main_cells" / "design.json").read_text())
    pairs = [(p["S"], p["j"]) for p in design["analysis_pairs"]] + PAIRS2B
    t24._ci_csv(root / "ci.csv", pairs, NEAR)
    r = ts2._run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
                 root / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    _stage_a(root / "stage_a.csv")
    return root


def _argv(work, sets, *extra, n_boot=40):
    a = ["--s2-runs", work / "s2" / "s2_main", "--s2b-runs", work / "s2b" / "s2b_main",
         "--s2-design", work / "main_cells" / "design.json",
         "--s2b-design", work / "s2b_cells" / "design.json", "--evalsets", sets,
         "--b0-ci", work / "ci.csv", "--collapse-ref", work / "collapse_ref.json",
         "--cutoff", CUTOFF, "--n-boot", n_boot, "--out", work / "out", "--allow-dirty"]  # fmt: skip
    return [str(x) for x in (*a, *extra)]


def _run_sb(work, sets, *extra, **kw):
    sb.main(_argv(work, sets, *extra, **kw))
    return json.loads((work / "out" / sb.OUT_NAME).read_text())


@pytest.fixture(scope="module")
def done(pristine, s2_sets, tmp_path_factory):  # noqa: F811
    work = tmp_path_factory.mktemp("s2bw") / "w"
    shutil.copytree(pristine, work)
    from conftest import _CLOCK

    _CLOCK.set(NOW)
    return work, _run_sb(work, s2_sets)


@pytest.fixture
def work(pristine, tmp_path, clock):
    w = tmp_path / "w"
    shutil.copytree(pristine, w)
    clock.set(NOW)
    return w


def _keys(x):
    if isinstance(x, dict):
        return set(x) | {k for v in x.values() for k in _keys(v)}
    if isinstance(x, list):
        return {k for v in x for k in _keys(v)}
    return set()


def _row(doc, S, j, part="main"):
    hit = [r for r in doc[part]["per_pair"] if (r["S"], r["j"]) == (S, j)]
    assert len(hit) == 1, (S, j)
    return hit[0]


def _t(level, df):
    return float(student_t.ppf(0.5 + level / 2, df))


# The record -----------------------------------------------------------------------------------


def test_the_record(done):
    _, doc = done
    assert doc["study"] == "s2b" and doc["label"] == LABEL
    assert doc["plan"] == sb.PLAN
    assert doc["cutoff"] == CUTOFF and doc["at_or_after_cutoff"] is False
    assert doc["complete"] is True
    assert doc["seeds_used"] == list(SEEDS) and doc["df"] == 7
    est = doc["estimators"]
    assert est["network_outcome"] == {"kind": "tail3", "final_on_curve": True}
    assert est["spec"]["sha256"] == hashlib.sha256(
        (REPO / "configs" / "s2" / "analysis_spec.json").read_bytes()).hexdigest()  # fmt: skip
    assert est["n_boot"] == 40 and est["bootstrap_seed"] == 0
    for k in ("s2_design", "s2b_design", "b0_ci", "collapse_ref"):
        assert len(doc["inputs"][k]["sha256"]) == 64
    assert doc["git"]["allow_dirty"] is True
    assert doc["operationalizations"] and all(
        isinstance(x, str) for x in doc["operationalizations"]
    )
    assert not (_keys(doc) & FORBIDDEN)
    # the pairs: Study 2's 15 re-read and the three far pairs, every one entered on all seeds
    assert [p["block"] for p in doc["pairs"]].count("s2b") == 3
    assert all(p["entered"] and p["seeds_used"] == list(SEEDS) for p in doc["pairs"])
    assert len(doc["main"]["per_pair"]) == 18


def test_the_near_indicator_from_b0_and_the_far_pairs(done):
    _, doc = done
    near = {(p["S"], p["j"]): p["near"] for p in doc["pairs"]}
    assert sum(near.values()) == len(NEAR)
    assert not any(near[(_name(S), j)] for S, j in PAIRS2B)
    assert doc["main"]["combined"]["n_near"] == 5 and doc["main"]["combined"]["n_far"] == 13


# Item 1: per pair ------------------------------------------------------------------------------


def _preds(work, block, prior, k, seed):
    root = work / ("s2" if block == "s2" else "s2b") / f"{block}_main"
    rd = root / prior / f"seed{seed}"
    return np.stack([np.load(p) for p in sorted((rd / "curve").glob(f"pred_fam_{k}_step*.npy"))])


def _block(prior, work):
    return "s2b" if (work / "s2b" / "s2b_main" / prior).is_dir() else "s2"


def _direct(work, sets, S, j, seed):
    """E_j / R(f_j), its A and I parts, gap / R(f_Q) on Q_j and the singleton offset of one seed,
    from the runs' tail predictions (outside the bootstrap)."""
    Pp = _name([*S, j])
    E, pool, _ = bayes_map.load_sets(sets, families=Pp.split("+"))
    Ej = E[j]
    tau = np.asarray(Ej["tau"], dtype=float)
    f_pp = prior_exp._reference(Ej, pool, Pp.split("+"))
    f_p = prior_exp._reference(Ej, pool, _name(S).split("+"))
    f_j = Ej["f"][:, list(pool).index(j)]
    unit = float(np.mean((f_j - tau) ** 2))
    net_pp = _preds(work, _block(Pp, work), Pp, j, seed)
    net_p = _preds(work, _block(_name(S), work), _name(S), j, seed)
    net_j = _preds(work, _block(j, work), j, j, seed)
    r = lambda x: float(np.mean((x - tau) ** 2))
    E_j = (r(net_pp) - r(f_pp)) / unit
    gap = ((r(net_p) - r(net_pp)) - (r(f_p) - r(f_pp))) / unit
    g = net_pp - f_pp
    A = float(np.mean(g**2)) / unit
    Ii = float(np.mean(2 * g * (f_pp - f_j))) / unit
    alone = (r(net_j) - unit) / unit
    return {"E_j": E_j, "gap": gap, "A": A, "I": Ii, "offset": E_j - alone}


def test_item_1_per_pair_gap_E_j_its_A_and_I_and_the_offset(done, s2_sets):  # noqa: F811
    work, doc = done
    t90 = _t(0.90, 7)
    for S, j in PAIRS2B:
        row = _row(doc, _name(S), j)
        assert row["block"] == "s2b" and row["K"] == len(S) and row["near"] is False
        assert set(row["measures"]) == {"Pp", "Qj", "S"}
        for m in ("Pp", "Qj", "S"):
            g = row["measures"][m]["gap_over_unit"]
            assert g["level"] == 0.90 and g["df"] == 7 and g["n_seeds"] == 8
            assert g["point"] == pytest.approx(np.mean(list(g["per_seed"].values())))
            assert g["ci"] == pytest.approx(
                [g["point"] - t90 * g["se"], g["point"] + t90 * g["se"]]
            )
            assert g["se"] == pytest.approx(math.sqrt(g["var_seed"] + g["var_task"]))
        for s in (10, 15):
            d = _direct(work, s2_sets, S, j, s)
            assert row["measures"]["Qj"]["gap_over_unit"]["per_seed"][str(s)] == pytest.approx(
                d["gap"], rel=1e-9, abs=1e-12)  # fmt: skip
            assert row["E_j"]["per_seed"][str(s)] == pytest.approx(d["E_j"], rel=1e-9)
            assert row["offset"]["per_seed"][str(s)] == pytest.approx(d["offset"], rel=1e-9)
            assert row["A_over_unit"]["per_seed"][str(s)] == pytest.approx(d["A"], rel=1e-9)
            assert row["I_over_unit"]["per_seed"][str(s)] == pytest.approx(d["I"], rel=1e-9,
                                                                           abs=1e-12)  # fmt: skip
        assert row["A_over_unit"]["point"] == pytest.approx(
            np.mean(list(row["A_over_unit"]["per_seed"].values())))  # fmt: skip
        assert row["E_j"]["level"] == 0.90 and row["offset"]["level"] == 0.90
    # the 7-pair table (here 3) as a CSV, whatever the values
    with open(work / "out" / "per_pair.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 and sum(r["block"] == "s2b" for r in rows) == 3
    assert {"gap_Pp", "gap_Pp_lo", "gap_Pp_hi", "E_j", "A_j", "I_j", "offset"} <= set(rows[0])


# Item 2: the far pairs together ----------------------------------------------------------------


def test_item_2_the_far_pairs_mean_with_both_intervals(done):
    _, doc = done
    fm = doc["main"]["far_mean"]
    assert fm["n_pairs"] == 3 and "TOST" not in json.dumps(fm).upper().replace("NO TOST", "")
    rows = [_row(doc, _name(S), j) for S, j in PAIRS2B]
    for m in ("Pp", "Qj", "S"):
        b = fm["by_measure"][m]
        st = b["seed_t"]
        for s in SEEDS:
            want = np.mean([r["measures"][m]["gap_over_unit"]["per_seed"][str(s)] for r in rows])
            assert st["per_seed"][str(s)] == pytest.approx(want)
        t90 = _t(0.90, 7)
        assert st["ci"] == pytest.approx(
            [st["point"] - t90 * st["se"], st["point"] + t90 * st["se"]]
        )
        pr = b["pair_resampled"]
        cl = prior_exp.cluster_regression(
            [{"pair": f"{r['S']} + {r['j']}", "y": r["measures"][m]["gap_over_unit"]["point"]}
             for r in rows], "y", [], cluster="pair", n_boot=40, seed=0, level=0.90)  # fmt: skip
        assert pr["level"] == 0.90 and pr["point"] == pytest.approx(cl["coef"]["intercept"])
        assert pr["ci"] == pytest.approx(cl["ci"]["intercept"])
    # read against Study 2's near pairs: re-read on the same seeds, and the registered values
    assert set(fm["study2_near_reread"]) == {"Pp", "Qj", "S"}
    assert fm["study2_registered_quoted"]["values"] == {"Pp": 0.013, "Qj": 0.039, "S": 0.008}


# Item 3: the combined fit ----------------------------------------------------------------------


def _vif(rows, cov, c):
    X = np.column_stack([np.ones(len(rows))] + [[r[x] for r in rows] for x in cov if x != c])
    y = np.array([r[c] for r in rows])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    r2 = 1 - res @ res / np.sum((y - y.mean()) ** 2)
    return math.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)


def test_item_3_the_combined_fit_with_and_without_the_near_indicator(done):
    _, doc = done
    c = doc["main"]["combined"]
    reg = ts2.S2_SPEC["h3"]["covariates"]
    w, wo = c["with_near"], c["without_near"]
    assert w["covariates"] == [*reg, "near"] and wo["covariates"] == reg
    assert w["outcome"] == "Qj.G_Pp_over_unit" and w["family_term"] == "singleton"
    assert w["n_pairs"] == 18 and w["n_params"] == len(reg) + 2
    assert w["identified"] == (w["rank"] == w["n_params"]) and w["identified"]
    t95 = _t(0.95, 7)
    k = w["coefficients"]["K"]
    assert k["ci"] == pytest.approx([k["point"] - t95 * k["se"], k["point"] + t95 * k["se"]])
    assert k["level"] == 0.95 and 0 <= k["p_one_sided"] <= 1 and k["side"] == "greater"
    assert k["p_one_sided"] == pytest.approx(float(student_t.sf(k["point"] / k["se"], 7)))
    n = w["coefficients"]["near"]
    assert "p_one_sided" not in n and n["level"] == 0.95
    assert "near" not in wo["coefficients"] and "K" in wo["coefficients"]
    # the pair-resampled interval: the cluster bootstrap by j on the pairs' seed means
    rows = [{**r["features"], "near": float(r["near"]), "y": r["offset"]["point"]}
            for r in doc["main"]["per_pair"]]  # fmt: skip
    cl = prior_exp.cluster_regression(rows, "y", [*reg, "near"], cluster="j", n_boot=40, seed=0)
    assert k["pair_resampled"]["point"] == pytest.approx(cl["coef"]["K"])
    assert k["pair_resampled"]["ci"] == pytest.approx(cl["ci"]["K"])
    assert n["pair_resampled"]["ci"] == pytest.approx(cl["ci"]["near"])
    # VIFs of K and near (and of every covariate) on the 18 pairs
    for x in ("K", "near"):
        assert w["vif"][x] == pytest.approx(_vif(rows, [*reg, "near"], x))


def _fake_per(feats, seeds, B=20):
    """per_seed_joint's output shape for synthetic pairs: Q_j's G_P' with unit 1 and singletons."""
    rng = np.random.default_rng(0)
    per = {}
    for s in seeds:
        pairs = [{"S": f["S"], "j": f["j"], "unit": {"Qj": 1.0},
                  "point": {"Qj": {"G_Pp": float(rng.normal())}},
                  "joint": {"Qj": {"G_Pp": rng.normal(size=B)}}} for f in feats]  # fmt: skip
        sing = [{"j": j, "unit": 1.0, "point": 0.1, "joint": rng.normal(size=B)}
                for j in sorted({f["j"] for f in feats})]  # fmt: skip
        per[s] = (list(range(len(feats))), {"pairs": pairs, "singletons": sing})
    return per


def test_a_rank_deficient_fit_is_not_identified_and_quotes_no_coefficient():
    feats = [{"S": ["a"], "j": "xyz"[i % 3], "K": 1 + i % 4, "dup": 2 * (1 + i % 4), "z": i * i}
             for i in range(8)]  # fmt: skip
    seeds = (10, 11, 12)
    fit = sb.combined_fit(_fake_per(feats, seeds), feats, ["K", "dup", "z"], ["K"], seeds,
                          "Qj.G_Pp_over_unit", n_boot=20, seed=0)  # fmt: skip
    assert fit["identified"] is False and fit["rank"] < fit["n_params"]
    assert fit["coefficients"]["K"]["point"] is None and fit["coefficients"]["K"]["ci"] is None
    assert "not identified" in fit["note"]
    assert math.isinf(fit["vif"]["K"])
    ok = sb.combined_fit(_fake_per(feats, seeds), feats, ["K", "z"], ["K"], seeds,
                         "Qj.G_Pp_over_unit", n_boot=20, seed=0)  # fmt: skip
    assert ok["identified"] is True and ok["coefficients"]["K"]["point"] is not None


# Item 4: collapse and rule 1.4 -----------------------------------------------------------------


def test_item_4_collapse_rule_14_and_the_estimates_without_collapsed_runs(done):
    _, doc = done
    col = doc["collapse"]
    names = {r["run"] for r in col["block"]["runs"]}
    assert names == {"W/seed12", "W+M+V4e1.6/seed15"}
    assert col["overall"]["n_collapsed"] == 2
    assert "M+D1_0.2/seed11" in doc["stability"]["unstable"]
    byK = col["by_K"]
    # ({W, M}, V4e1.6): its P' collapsed at 15; ({M, D1_0.2}, W): its {W} at 12
    assert byK["2"]["pairs_with_collapsed_run"] >= 2
    assert byK["2"]["collapsed"]["Pp"] >= 1 and byK["2"]["collapsed"]["j"] >= 1
    assert set(col["by_block"]) == {"s2", "s2b"}
    st = doc["stability"]["by_K"]
    assert st["2"]["pairs_with_unstable_run"] >= 1
    # beside the main estimates: without the collapsed runs (no run removed from the main ones)
    wc = doc["without_collapsed"]
    assert wc["dropped"] == {"W": [12], "W+M+V4e1.6": [15]}
    r1 = _row(doc, "W+M", "V4e1.6", "without_collapsed")
    assert sorted(map(int, r1["measures"]["Qj"]["gap_over_unit"]["per_seed"])) == [
        s for s in SEEDS if s != 15]  # fmt: skip
    r2 = _row(doc, "M+D1_0.2", "W", "without_collapsed")
    assert len(r2["measures"]["Pp"]["gap_over_unit"]["per_seed"]) == 8
    assert sorted(map(int, r2["offset"]["per_seed"])) == [s for s in SEEDS if s != 12]
    assert len(_row(doc, "W+M", "V4e1.6")["measures"]["Qj"]["gap_over_unit"]["per_seed"]) == 8
    assert "combined" in wc and "calibration" in wc and "far_mean" in wc


# Item 5: coverage -------------------------------------------------------------------------------


def test_item_5_coverage_by_K(done):
    _, doc = done
    cov = doc["coverage"]
    assert cov["n_pairs"] == 18 and cov["n_entered"] == 18
    assert cov["by_K"]["2"]["s2b_total"] == 2 and cov["by_K"]["3"]["s2b_total"] == 1
    assert cov["seeds_used"] == list(SEEDS)
    runs = doc["runs"]
    assert runs["s2b_expected"] == 5 * 8 and runs["s2b_finished_by_cutoff"] == 40


# Item 6: the calibration slope -------------------------------------------------------------------


def test_item_6_the_calibration_slope_per_measure(done):
    _, doc = done
    rows = doc["main"]["per_pair"]
    t90 = _t(0.90, 7)
    for m in ("Pp", "Qj", "S"):
        cal = doc["main"]["calibration"][m]
        assert cal["n_pairs"] == 18
        x = np.array([r["measures"][m]["delta_B_over_unit"] for r in rows])
        for s in (10, 17):
            y = np.array([r["measures"][m]["delta_N_over_unit"]["per_seed"][str(s)] for r in rows])
            slope, icpt = np.polyfit(x, y, 1)
            assert cal["slope"]["seed_t"]["per_seed"][str(s)] == pytest.approx(slope, rel=1e-9)
            assert cal["intercept"]["seed_t"]["per_seed"][str(s)] == pytest.approx(icpt, abs=1e-12)
        st = cal["slope"]["seed_t"]
        assert st["level"] == 0.90
        assert st["ci"] == pytest.approx(
            [st["point"] - t90 * st["se"], st["point"] + t90 * st["se"]]
        )
        ym = [r["measures"][m]["delta_N_over_unit"]["point"] for r in rows]
        cl = prior_exp.cluster_regression(
            [{"pair": f"{r['S']} + {r['j']}", "x": xi, "y": yi} for r, xi, yi in zip(rows, x, ym)],
            "y", ["x"], cluster="pair", n_boot=40, seed=0, level=0.90)  # fmt: skip
        assert cal["slope"]["pair_resampled"]["ci"] == pytest.approx(cl["ci"]["x"])
        assert cal["intercept"]["pair_resampled"]["ci"] == pytest.approx(cl["ci"]["intercept"])
        assert "test" not in cal


# Item 7's inputs: the pairs files and the eval_summary.json list ----------------------------------


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_item_7_hand_off_and_s2_ood_end_to_end_on_the_synced_files(done, tmp_path):
    work, doc = done
    out = work / "out"
    assert len(ood.read_pairs(out / "pairs25.csv")) == 18
    assert len(ood.read_pairs(out / "pairs7.csv")) == 3
    # the laptop: copy only the listed files (rsync --files-from) and check the manifest
    lap = tmp_path / "ood_in"
    for lst, src, dst in (("ood_files_s2.txt", work / "s2" / "s2_main", lap / "s2_main"),
                          ("ood_files_s2b.txt", work / "s2b" / "s2b_main", lap / "s2b_main")):  # fmt: skip
        for rel in (out / lst).read_text().split():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
    for ln in (out / "ood_files.sha256").read_text().splitlines():
        h, rel = ln.split("  ", 1)
        assert _sha(lap / rel) == h
    n_s2 = len((out / "ood_files_s2.txt").read_text().split())
    n_s2b = len((out / "ood_files_s2b.txt").read_text().split())
    s2_priors = json.loads((work / "main_cells" / "design.json").read_text())["priors"]
    assert n_s2 == len(s2_priors) * 8 and n_s2b == 5 * 8
    assert doc["ood_inputs"]["n_files"] == n_s2 + n_s2b
    _stage = work / "stage_a.csv"
    lab = "pre-specified exploratory (Study 2b's plan, item 7), not registered"
    for roots, pairs, name in (([lap / "s2_main", lap / "s2b_main"], out / "pairs25.csv", "o25"),
                               ([lap / "s2b_main"], out / "pairs7.csv", "o7")):  # fmt: skip
        rc = ood.main(["--roots", *map(str, roots), "--pairs", str(pairs), "--stage-a", str(_stage),
                       "--out", str(tmp_path / name), "--n-boot", "40", "--no-figure",
                       "--label", lab, "--plan", "Study 2b's plan, item 7"])  # fmt: skip
        assert rc == 0
        s = json.loads((tmp_path / name / "summary.json").read_text())
        assert s["label"] == lab and s["plan"] == "Study 2b's plan, item 7"
        assert s["inputs"]["seeds"] == list(SEEDS)
    s7 = json.loads((tmp_path / "o7" / "summary.json").read_text())
    assert s7["inputs"]["n_priors"] == 5


# Incomplete runs and the cutoff -------------------------------------------------------------------


def _unfinish(work, prior, seeds):
    for s in seeds:
        (work / "s2b" / "s2b_main" / prior / f"seed{s}" / "eval_summary.json").unlink()


def test_an_unfinished_run_before_the_cutoff_waits(work, s2_sets):  # noqa: F811
    _unfinish(work, "W+M+D1_0.2", [17])
    with pytest.raises(SystemExit, match="cutoff"):
        _run_sb(work, s2_sets)


def test_after_the_cutoff_the_complete_pairs_on_their_common_seeds(work, s2_sets, clock):  # noqa: F811
    clock.set(AFTER_CUTOFF)
    _unfinish(work, "W+M+D1_0.2", [17])  # pairs 2 (P') and 3 (S): seeds 10 to 16
    _unfinish(work, "M+D1_0.2", [13, 14, 15, 16, 17])  # pair 2: three seeds, not entered
    f = work / "s2b" / "s2b_main" / "W+M" / "seed16" / "eval_summary.json"
    os.utime(f, (LATE, LATE))  # pair 1: finished after the cutoff, so seeds 10-15 and 17
    doc = _run_sb(work, s2_sets)
    assert doc["at_or_after_cutoff"] is True and doc["complete"] is False
    assert doc["seeds_used"] == [10, 11, 12, 13, 14, 15] and doc["df"] == 5
    entered = {(p["S"], p["j"]): p for p in doc["pairs"]}
    assert entered[("M+D1_0.2", "W")]["entered"] is False
    assert "3" in entered[("M+D1_0.2", "W")]["why"]
    assert entered[("W+M", "V4e1.6")]["entered"] and entered[("W+M+D1_0.2", "V4e1.6")]["entered"]
    assert len(doc["main"]["per_pair"]) == 17
    late = [r for r in doc["runs"]["records"] if r["status"] == "late"]
    assert [r["run"] for r in late] == ["W+M/seed16"]
    assert doc["coverage"]["by_K"]["2"]["s2b_entered"] == 1
    assert doc["main"]["far_mean"]["n_pairs"] == 2


def test_common_seeds_below_four_stop_the_analysis(work, s2_sets, clock):  # noqa: F811
    clock.set(AFTER_CUTOFF)
    _unfinish(work, "W+M", [14, 15, 16, 17])  # pair 1: 10 to 13
    _unfinish(work, "W+M+D1_0.2", [10, 11, 12, 13])  # pairs 2 and 3: 14 to 17
    with pytest.raises(SystemExit, match="fewer than 4"):
        _run_sb(work, s2_sets)


# Refusals ---------------------------------------------------------------------------------------


def test_a_prior_in_the_other_root_is_refused(work, s2_sets):  # noqa: F811
    shutil.copytree(work / "s2b" / "s2b_main" / "W+M", work / "s2" / "s2_main" / "W+M")
    with pytest.raises(SystemExit, match="W\\+M"):
        _run_sb(work, s2_sets)


def test_a_cutoff_without_a_zone_is_refused(work, s2_sets):  # noqa: F811
    argv = _argv(work, s2_sets)
    argv[argv.index("--cutoff") + 1] = "2026-12-10T12:00:00"
    with pytest.raises(SystemExit, match="--cutoff"):
        sb.main(argv)


def test_a_dirty_tree_is_refused_without_allow_dirty(work, s2_sets, monkeypatch):  # noqa: F811
    from cpfn.utils import run_meta

    monkeypatch.setattr(run_meta, "git_state", lambda *a, **k: ("abc", ["M x"]))
    with pytest.raises(SystemExit, match="allow-dirty"):
        sb.main([a for a in _argv(work, s2_sets) if a != "--allow-dirty"])


def test_the_output_is_outside_the_checkout_and_written_once(work, s2_sets):  # noqa: F811
    argv = _argv(work, s2_sets)
    argv[argv.index("--out") + 1] = str(REPO / "tmp_s2b_out")
    with pytest.raises(SystemExit, match="checkout"):
        sb.main(argv)
    (work / "out").mkdir()
    (work / "out" / sb.OUT_NAME).write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        _run_sb(work, s2_sets)


def test_a_near_pair_in_study_2b_or_another_training_choice_is_refused(work, s2_sets):  # noqa: F811
    with open(work / "ci.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if (r["S"], r["j"]) == ("W+M", "V4e1.6"):
            r["dB_Pp_hi"] = "0.001"
    with open(work / "ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit, match="near"):
        _run_sb(work, s2_sets)
    t24._ci_csv(work / "ci.csv", [(p["S"], p["j"]) for p in json.loads(
        (work / "main_cells" / "design.json").read_text())["analysis_pairs"]] + PAIRS2B, NEAR)  # fmt: skip
    d = json.loads((work / "s2b_cells" / "design.json").read_text())
    d["choice"]["training"] = {"learning_rate": 3e-4}
    (work / "s2b_cells" / "design.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="choice"):
        _run_sb(work, s2_sets)
