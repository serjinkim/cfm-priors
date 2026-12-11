"""Study 2's interim analysis (prior_summary.py --study s2 --s2-interim, scripts/s2_interim.py)
on a synthetic tree: the 15-pair design of tests/test_prior_summary_s2.py, seeds 10 to 13 in one
root and 14 to 17 in another, with unfinished, late and collapsed runs planted (see the fixture).
"""

import csv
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
from test_prior_summary_s2 import s2_sets  # noqa: F401 (fixture)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import s2_interim as si  # the module prior_summary.py hands --s2-interim to

CUTOFF = "2026-12-03T18:00:00-05:00"
BEFORE = datetime.fromisoformat("2026-12-03T10:00:00-05:00").timestamp()
AFTER = datetime.fromisoformat("2026-12-03T19:30:00-05:00").timestamp()
SEEDS = tuple(range(10, 18))
NEAR = {("S", "V4e1.6"), ("S", "D1_0.2"), ("W+S", "M"), ("S+D1_0.2", "V4e1.6"),
        ("W+S+V4e1.6", "M")}  # fmt: skip
LATE = {"W+M+S": (14, 15, 16, 17), "W+M+S+V4e1.6": (13, 14, 15, 16, 17)}
FINISHED_AT_LATE = ("M+S", 17)
COLLAPSED = ("W", 12)
FORBIDDEN = {"p", "p_lower", "p_upper", "p_bootstrap", "t", "t_lower", "t_upper", "holm",
             "equivalent", "reject", "supported", "registered_complete", "confirmatory"}  # fmt: skip


ps = ts2.ps


def _set_mtime(rd, when):
    f = rd / "eval_summary.json"
    os.utime(f, (when, when))


def _s1_csv(path):
    """A synthetic Study 1 pair_seed_values.csv: two design pairs (one in another family order),
    one pair outside the design, Qj and Pp rows on seeds 0 to 3."""
    rows = []
    vals = {("W", "S"): [0.10, 0.12, 0.11, 0.30], ("V4e1.6+S", "W"): [0.2, 0.2, 0.25, 0.21],
            ("D1_0.2", "W"): [1.0, 2.0, 3.0, 4.0]}  # fmt: skip
    for (S, j), vs in vals.items():
        for s, v in enumerate(vs):
            for m in ("Pp", "Qj"):
                rows.append({"S": S, "j": j, "K": len(S.split("+")), "measure": m, "seed": s,
                             "G_Pp_over_unit": v if m == "Qj" else 99.0,
                             "collapsed_P": "False",
                             "collapsed_Pp": str((S, j, s) == ("W", "S", 3))})  # fmt: skip
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture(scope="module")
def pristine_interim(tmp_path_factory, s2_sets):  # noqa: F811
    """The tree: {D1_0.2} unfinished at every seed, so ({S}, D1_0.2) does not enter; W+M+S late
    at 14 to 17 (eval_summary.json's mtime), so ({W, S}, M) enters with 10 to 13; W+M+S+V4e1.6
    late at 13 to 17, so ({W, S, V4e1.6}, M) has three seeds and does not enter; M+S seed 17 late
    by its finished_at (mtime before the cutoff); W seed 12 collapsed from step 95,000."""
    root = tmp_path_factory.mktemp("s2i")
    ts2.small_b1_cells(root / "b1cells")
    (root / "choice.json").write_text(json.dumps(ts2.CHOICE))
    ts2.s2c.write_main(root / "main_cells", root / "choice.json", cells_dir=root / "b1cells")
    cells = ts2.rs2.read_cells(root / "main_cells")
    plants = {COLLAPSED: "tail_collapse"}
    ts2.rs2.write_s2_runs(root / "part_a" / "s2_main", s2_sets, cells, SEEDS[:4], plants=plants)
    ts2.rs2.write_s2_runs(root / "part_b" / "s2_main", s2_sets, cells, SEEDS[4:], plants=plants,
                          rng_seed=1, state_pt=False)  # fmt: skip
    for r in (root / "part_a" / "s2_main", root / "part_b" / "s2_main"):
        for rd in r.glob("*/seed*"):
            _set_mtime(rd, BEFORE)
    for prior, seeds in LATE.items():
        for s in seeds:
            part = "part_a" if s < 14 else "part_b"
            _set_mtime(root / part / "s2_main" / prior / f"seed{s}", AFTER)
    for rd in (root / "part_a" / "s2_main" / "D1_0.2").glob("seed*"):
        (rd / "eval_summary.json").unlink()
    for rd in (root / "part_b" / "s2_main" / "D1_0.2").glob("seed*"):
        (rd / "eval_summary.json").unlink()
    prior, s = FINISHED_AT_LATE
    rd = root / "part_b" / "s2_main" / prior / f"seed{s}"
    summ = json.loads((rd / "eval_summary.json").read_text())
    summ["finished_at"] = "2026-12-03T18:30:00-05:00"
    (rd / "eval_summary.json").write_text(json.dumps(summ))
    _set_mtime(rd, BEFORE)
    design = json.loads((root / "main_cells" / "design.json").read_text())
    t24._ci_csv(root / "ci.csv", [(p["S"], p["j"]) for p in design["analysis_pairs"]], NEAR)
    r = ts2._run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
                 root / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    _s1_csv(root / "s1_pair_seeds.csv")
    return root


def _argv(work, sets, *extra, n_boot=40, roots=("part_a", "part_b")):
    a = ["--study", "s2", "--s2-interim", "--cutoff", CUTOFF,
         "--design", work / "main_cells" / "design.json", "--evalsets", sets,
         "--b0-ci", work / "ci.csv", "--collapse-ref", work / "collapse_ref.json",
         "--s1-pair-seeds", work / "s1_pair_seeds.csv", "--n-boot", n_boot,
         "--out", work / "out", "--allow-dirty"]  # fmt: skip
    for r in roots:
        a += ["--runs", work / r / "s2_main"]
    return [str(x) for x in (*a, *extra)]


def _interim(work, sets, *extra, **kw):
    ps.main(_argv(work, sets, *extra, **kw))
    return json.loads((work / "out" / "s2_interim.json").read_text())


@pytest.fixture(scope="module")
def interim(pristine_interim, s2_sets, tmp_path_factory):  # noqa: F811
    work = tmp_path_factory.mktemp("s2iw") / "w"
    shutil.copytree(pristine_interim, work)
    return work, _interim(work, s2_sets)


def _keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from _keys(v)


def _pair(doc, S, j):
    return next(p for p in doc["pairs"] if p["S"] == S and p["j"] == j)


# The record ----------------------------------------------------------------------------------


def test_the_interim_record(interim):
    work, doc = interim
    assert doc["mode"] == "s2_interim" and doc["study"] == "s2" and doc["role"] == "interim"
    assert doc["label"] == "interim (amended, not registered)"
    assert "amendment" not in doc
    assert doc["cutoff"] == CUTOFF and "analysis_time" in doc
    assert doc["git"]["allow_dirty"] is True and "commit" in doc["git"]
    for k in ("design", "b0_ci", "collapse_ref", "spec", "s1_collapse", "s1_pair_seeds",
              "pilot_choice"):  # fmt: skip
        assert len(doc["inputs"][k]["sha256"]) == 64, k
    assert [Path(r["path"]) for r in doc["inputs"]["runs_roots"]] == [
        work / "part_a" / "s2_main", work / "part_b" / "s2_main"]  # fmt: skip
    # the four parts in their fixed order
    assert doc["order"] == ["collapse", "seed_sd", "estimates", "coverage"]
    assert not FORBIDDEN & set(_keys(doc)), FORBIDDEN & set(_keys(doc))
    assert doc["operationalizations"] and all(isinstance(x, str) for x in
                                              doc["operationalizations"])  # fmt: skip


def test_finished_by_the_cutoff_and_the_source_of_each_time(interim):
    _, doc = interim
    by = {r["run"]: r for r in doc["runs"]["records"]}
    assert by["W+M+S/seed15"]["status"] == "late"
    assert by["W+M+S/seed15"]["finished_at_source"] == "eval_summary.json mtime"
    assert by["W+M+S/seed12"]["status"] == "finished"
    assert by["M+S/seed17"]["status"] == "late"
    assert by["M+S/seed17"]["finished_at_source"] == "eval_summary.json finished_at"
    assert by["M+S/seed17"]["finished_at"] == "2026-12-03T18:30:00-05:00"
    assert by["D1_0.2/seed10"]["status"] == "unfinished"
    assert by["W/seed14"]["root"].endswith(str(Path("part_b") / "s2_main"))
    n = doc["runs"]
    assert n["n_late"] == 4 + 5 + 1 and n["n_unfinished"] == 8
    assert n["n_finished_by_cutoff"] == 18 * 8 - n["n_late"] - n["n_unfinished"]
    assert n["finished_at_sources"]["eval_summary.json finished_at"] == 1


def test_pair_inclusion_by_the_common_finished_seeds(interim):
    _, doc = interim
    p = _pair(doc, ["W", "S"], "M")
    assert p["entered"] is True and p["seeds_used"] == [10, 11, 12, 13]
    p = _pair(doc, ["W", "S", "V4e1.6"], "M")
    assert p["entered"] is False and p["seeds_used"] == [] and p["common_seeds"] == [10, 11, 12]
    p = _pair(doc, ["M"], "S")
    assert p["entered"] is True and p["seeds_used"] == list(range(10, 17))
    # the singleton {j} missing: S and S + j share eight seeds, {j} none; the pair does not enter
    p = _pair(doc, ["S"], "D1_0.2")
    assert p["entered"] is False and p["finished_seeds"]["j"] == []
    assert p["common_seeds_without_singleton"] == list(SEEDS)
    assert "singleton" in p["why"]
    assert _pair(doc, ["W"], "S")["seeds_used"] == list(SEEDS)
    assert sum(p["entered"] for p in doc["pairs"]) == 13


def test_coverage_by_K(interim):
    _, doc = interim
    cov = doc["coverage"]
    assert cov["by_K"]["1"]["total"] == 7 and cov["by_K"]["1"]["entered"] == 6
    assert cov["by_K"]["2"]["total"] == 5 and cov["by_K"]["2"]["entered"] == 5
    assert cov["by_K"]["3"]["total"] == 3 and cov["by_K"]["3"]["entered"] == 2
    assert cov["n_pairs"] == 15 and cov["n_entered"] == 13
    assert cov["by_K"]["2"]["near_entered"] == 2
    assert ["W+S", "M", [10, 11, 12, 13]] in cov["by_K"]["2"]["seeds_used"]
    assert cov["singleton_excluded"] == [["S", "D1_0.2"]]


def test_the_collapse_rate_with_study_1_and_the_pilot(interim):
    _, doc = interim
    c = doc["collapse"]
    s2 = c["study2_interim"]
    assert s2["n_collapsed"] == 1 and s2["n_runs"] == doc["runs"]["n_finished_by_cutoff"]
    assert [r["run"] for r in c["block"]["runs"]] == ["W/seed12"]
    lo, hi = s2["wilson95"]
    assert lo < s2["rate"] < hi
    assert c["study1"]["n_collapsed"] == 39 and c["study1"]["n_runs"] == 396
    assert c["study1"]["wilson95"] == pytest.approx(list(si.wilson(39, 396)))
    pilot = {r["setting"]: r for r in c["pilot"]}
    assert set(pilot) == {"C0", "C1", "C2", "C3"}
    assert pilot["C2"]["chosen"] is True and not pilot["C0"]["chosen"]
    assert (pilot["C0"]["n_collapsed"], pilot["C0"]["n_runs"]) == (3, 24)
    # among the runs of the entered pairs too
    assert c["study2_interim_used"]["n_collapsed"] == 1
    # the Wilson interval's upper end against Study 1's 39/396
    assert s2["wilson95_hi"] == hi and s2["wilson95_lo"] == lo
    a = c["against_study1"]
    assert a["study1_rate"] == pytest.approx(39 / 396) and a["interim_wilson95_hi"] == hi
    assert a["wilson95_entirely_below_study1"] is (hi < 39 / 396)


def test_wilson():
    lo, hi = si.wilson(39, 396)
    z, n, p = 1.959963984540054, 396, 39 / 396
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert (lo, hi) == pytest.approx((c - h, c + h), rel=1e-12)
    assert si.wilson(0, 24)[0] == 0.0 and 0 < si.wilson(0, 24)[1] < 0.2
    assert si.wilson(0, 0) == (None, None)


@pytest.mark.parametrize("n", [1, 7, 20, 24, 380, 396])
def test_wilson_contains_the_rate_at_both_ends(n):
    """0 of n and n of n: the interval holds the rate exactly (no float overshoot past it)."""
    for k in (0, n):
        lo, hi = si.wilson(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0
    assert si.wilson(0, n)[0] == 0.0 and si.wilson(n, n)[1] == 1.0


def _direct_E(work, sets, S, j, seed, part):
    """E_j / R(f_j) of one run, from its tail predictions on fam_j (outside the bootstrap)."""
    from cpfn.eval import bayes_map, prior_exp

    E, _pool, _ = bayes_map.load_sets(sets, families=[j])
    E, design = E[j], json.loads((work / "main_cells" / "design.json").read_text())
    order = {k: i for i, k in enumerate(design["bank"])}
    Pp = sorted([*S, j], key=order.__getitem__)
    rd = work / part / "s2_main" / "+".join(Pp) / f"seed{seed}"
    tau = np.asarray(E["tau"], dtype=float)
    preds = [np.load(p) for p in sorted((rd / "curve").glob(f"pred_fam_{j}_step*.npy"))]
    r_net = float(np.mean([np.mean((x - tau) ** 2) for x in preds]))
    Ep, pool2, _ = bayes_map.load_sets(sets, families=Pp)
    f_pp = prior_exp._reference(Ep[j], pool2, Pp)
    unit = float(np.mean((Ep[j]["f"][:, list(pool2).index(j)] - tau) ** 2))
    return (r_net - float(np.mean((f_pp - tau) ** 2))) / unit


def test_the_seed_sd_of_E_j_and_study_1s(interim, s2_sets):  # noqa: F811
    work, doc = interim
    sd = doc["seed_sd"]
    assert sd["outcome"] == "Qj.G_Pp_over_unit"
    rows = {(r["S"], r["j"]): r for r in sd["pairs"]}
    assert len(rows) == 13
    r = rows[("W", "S")]
    assert set(r["per_seed"]) == {str(s) for s in SEEDS}
    for s, part in ((10, "part_a"), (15, "part_b")):
        assert r["per_seed"][str(s)] == pytest.approx(_direct_E(work, s2_sets, ["W"], "S", s, part),
                                                      rel=1e-9)  # fmt: skip
    assert r["sd"] == pytest.approx(float(np.std(list(r["per_seed"].values()), ddof=1)))
    assert rows[("W+S", "M")]["n_seeds"] == 4
    # pooled: the df-weighted mean of the per-pair variances
    num = sum((x["n_seeds"] - 1) * x["sd"] ** 2 for x in sd["pairs"])
    den = sum(x["n_seeds"] - 1 for x in sd["pairs"])
    assert sd["pooled"]["study2_interim"] == pytest.approx(math.sqrt(num / den))
    # Study 1 where the pair exists (bank order or not), on its Qj rows of seeds 0 to 3
    assert r["s1_sd"] == pytest.approx(float(np.std([0.10, 0.12, 0.11, 0.30], ddof=1)))
    assert r["s1_n_seeds"] == 4
    assert rows[("S+V4e1.6", "W")]["s1_sd"] == pytest.approx(
        float(np.std([0.2, 0.2, 0.25, 0.21], ddof=1)))  # fmt: skip
    assert rows[("S", "V4e1.6")]["s1_sd"] is None
    shared = [x for x in sd["pairs"] if x["s1_sd"] is not None]
    assert sd["pooled"]["n_shared_pairs"] == 2
    num = sum(3 * x["s1_sd"] ** 2 for x in shared)
    assert sd["pooled"]["study1_shared"] == pytest.approx(math.sqrt(num / 6))
    num2 = sum((x["n_seeds"] - 1) * x["sd"] ** 2 for x in shared)
    den2 = sum(x["n_seeds"] - 1 for x in shared)
    assert sd["pooled"]["study2_interim_shared"] == pytest.approx(math.sqrt(num2 / den2))
    # Study 1 without its collapsed runs, beside
    assert sd["pooled"]["study1_shared_without_collapsed"] is not None


def test_h2_and_h3_by_the_registered_estimators_per_seed_over_the_pairs_that_have_it(interim):
    _, doc = interim
    est = doc["estimates"]
    assert est["label"] == "interim (amended, not registered)" and est["level"] == 0.95
    h2 = est["h2"]
    assert set(h2["by_measure"]) == {"Pp", "Qj", "S"}
    q = h2["by_measure"]["Qj"]
    # near pairs entered: (S, V4e1.6) and (S + D1_0.2, V4e1.6) on every seed, (W + S, M) on 10-13
    assert q["n_pairs_per_seed"] == {**{str(s): 3 for s in SEEDS[:4]},
                                     **{str(s): 2 for s in SEEDS[4:]}}  # fmt: skip
    assert q["seeds_used"] == list(SEEDS) and q["df"] == 7
    assert q["point"] == pytest.approx(np.mean(list(q["per_seed"].values())))
    from scipy.stats import t

    half = t.ppf(0.975, 7) * q["se"]
    assert q["ci95"] == pytest.approx([q["point"] - half, q["point"] + half])
    h3 = est["h3"]
    assert h3["coefficient"] == "K" and h3["family_term"] == "singleton"
    assert h3["n_pairs_per_seed"]["10"] == 13
    assert h3["n_pairs_per_seed"]["17"] == 13 - 1 - 2  # (W + S, M); ({M}, S), ({S}, M)
    if h3.get("computed"):
        assert len(h3["ci95"]) == 2 and h3["ci95"][0] < h3["point"] < h3["ci95"][1]
    assert "seed" in est["per_seed_statistic"]


# Refusals ------------------------------------------------------------------------------------


@pytest.fixture
def iwork(pristine_interim, tmp_path):
    work = tmp_path / "w"
    shutil.copytree(pristine_interim, work)
    return work


def test_a_run_in_two_roots_is_refused(iwork, s2_sets):  # noqa: F811
    shutil.copytree(iwork / "part_a" / "s2_main" / "W" / "seed10",
                    iwork / "part_b" / "s2_main" / "W" / "seed10")  # fmt: skip
    with pytest.raises(SystemExit, match="W/seed10.*two"):
        _interim(iwork, s2_sets)


def test_the_cutoff_is_required_and_must_be_the_amendments(iwork, s2_sets):  # noqa: F811
    argv = _argv(iwork, s2_sets)
    i = argv.index("--cutoff")
    with pytest.raises(SystemExit):
        ps.main(argv[:i] + argv[i + 2 :])
    argv[i + 1] = "2026-12-03T21:00:00-05:00"
    with pytest.raises(SystemExit, match="cutoff"):
        ps.main(argv)


def test_a_dirty_tree_is_refused_without_allow_dirty(iwork, s2_sets, monkeypatch):  # noqa: F811
    from cpfn.utils import run_meta

    monkeypatch.setattr(run_meta, "git_state", lambda *a, **k: ("abc", ["M x"]))
    argv = [a for a in _argv(iwork, s2_sets) if a != "--allow-dirty"]
    with pytest.raises(SystemExit, match="allow-dirty"):
        ps.main(argv)


def test_the_interim_is_a_study_2_mode_only(iwork, s2_sets):  # noqa: F811
    argv = _argv(iwork, s2_sets)
    argv[argv.index("s2")] = "b1"
    with pytest.raises(SystemExit, match="--study s2"):
        ps.main(argv)
    with pytest.raises(SystemExit, match="analysis"):
        _interim(iwork, s2_sets, "--analysis", REPO / "configs" / "s2" / "analysis_spec.json")
