"""The collapse diagnostic and its sensitivity analyses, on synthetic data.

A network can collapse to the constant predictor tau_hat = 0 (its readout stops depending on t). A
collapsed curve point has R_net equal to R0 = mean(tau^2) over the set's scored tasks. Rule 1.4's
instability test misses a collapse that spans the tail. The registered rule:
- scripts/collapse_ref.py builds R0(X) for every eval set X (all tasks; with the file's SHA-256);
- a collapsed point is a curve row at step >= 27,500 on one of the run's own family sets with
  |R_net - R0(X)| <= 0.01 R0(X) (the stratified row and out-of-prior sets are not used);
- a collapsed run has at least one collapsed point;
- the diagnostic is reported for every run and never drops a run from the registered analysis;
  prior_summary.py and b2_summary.py add the sensitivity analyses (a) without the collapsed runs
  and (b) without the union of rule 1.4's unstable runs and the collapsed runs, by the mechanics
  of rule 1.4's sensitivity analysis.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import prior_exp
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cr = _load("collapse_ref")
ps = t24.ps
b2s = t24.b2s
S_BUDGET = t24.S_BUDGET
COLLAPSE_PART = ps.COLLAPSE_PART
SHA = "a" * 64


def _write_rows(rd, rows):
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ref(**sets):
    """A reference record as collapse_ref.load returns it: {name: R0}, 60 tasks each."""
    return {"rule": cr.RULE, "band": cr.COLLAPSE_BAND, "first_step": cr.COLLAPSE_FIRST_STEP,
            "sets": {k: {"sha256": SHA, "n_tasks": 60, "R0": v} for k, v in sets.items()}}  # fmt: skip


# 1. The reference ---------------------------------------------------------------------------------


def test_the_registered_constants():
    assert cr.COLLAPSE_BAND == 0.01 and cr.COLLAPSE_FIRST_STEP == 27_500
    assert "a collapsed point" in cr.RULE
    assert len(cr.INTERPRETATION) == 2
    assert "selectively by K" in cr.INTERPRETATION[0] and "H3" in cr.INTERPRETATION[0]
    assert "beside the main analysis" in cr.INTERPRETATION[0]
    assert "itself a result" in cr.INTERPRETATION[1]


def test_set_reference_is_the_mean_of_tau_squared(tmp_path):
    tau = np.array([1.0, -2.0, 3.0, 0.5])
    path = tmp_path / "fam_X.npz"
    np.savez(path, tau=tau, other=np.zeros(4))
    r = cr.set_reference(path)
    assert r["R0"] == float(np.mean(tau**2)) == (1 + 4 + 9 + 0.25) / 4
    assert r["mean_tau"] == float(np.mean(tau)) and r["n_tasks"] == 4
    assert r["R_mean"] == pytest.approx(float(np.mean((tau - tau.mean()) ** 2)), rel=1e-15)
    assert r["sha256"] == run_meta.sha256_file(path) and r["file"].endswith("fam_X.npz")
    assert isinstance(r["R0"], float)


def _pool(root, names, n=5):
    """An eval-set folder with fam_<k>.npz sets and pool_manifest.json as make_evalsets.py --pool
    writes it ("sets" entries with family, file and SHA-256)."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, k in enumerate(names):
        f = root / f"fam_{k}.npz"
        np.savez(f, tau=np.linspace(-1, 1, n) * (i + 1))
        entries.append({"family": k, "index": i, "file": f.name, "sha256": run_meta.sha256_file(f)})
    (root / "pool_manifest.json").write_text(json.dumps({"N": n, "sets": entries}))
    return root


def test_build_lists_every_pool_set_and_the_conf_sets(tmp_path):
    ev = _pool(tmp_path / "evalsets", ["W", "S"])
    extra = tmp_path / "earlier"
    extra.mkdir()
    np.savez(extra / "conf_s00.1_strong.npz", tau=np.array([2.0, 2.0]))
    np.savez(ev / "conf_s00.5_strong.npz", tau=np.array([1.0, 3.0]))
    ref = cr.build(ev, extra_dir=extra, allow_dirty=True)
    assert set(ref["sets"]) == {"fam_W", "fam_S", "conf_s00.1_strong", "conf_s00.5_strong"}
    assert ref["sets"]["conf_s00.1_strong"]["R0"] == 4.0
    assert ref["sets"]["conf_s00.5_strong"]["R0"] == 5.0
    assert ref["band"] == 0.01 and ref["first_step"] == 27_500 and ref["rule"] == cr.RULE
    assert set(ref["git"]) == {"commit", "dirty", "allow_dirty"} and ref["git"]["allow_dirty"]
    # without the conf sets, only the pool's; --sets names them
    ref = cr.build(ev, allow_dirty=True)
    assert set(ref["sets"]) == {"fam_W", "fam_S", "conf_s00.5_strong"}
    ref = cr.build(ev, names=["fam_S"], allow_dirty=True)
    assert set(ref["sets"]) == {"fam_S"}


def test_build_refuses_a_set_that_differs_from_the_manifest(tmp_path):
    ev = _pool(tmp_path / "evalsets", ["W", "S"])
    np.savez(ev / "fam_S.npz", tau=np.ones(5))  # rebuilt after the manifest
    with pytest.raises(SystemExit) as e:
        cr.build(ev, allow_dirty=True)
    assert "fam_S" in str(e.value.code) and "SHA-256" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        cr.build(ev, names=["fam_Q"], allow_dirty=True)
    assert "fam_Q" in str(e.value.code)


def test_build_refuses_a_dirty_tree_unless_allowed(tmp_path, monkeypatch):
    ev = _pool(tmp_path / "evalsets", ["W"])
    monkeypatch.setattr(run_meta, "git_state", lambda: ("abc", [" M scripts/x.py"]))
    with pytest.raises(SystemExit) as e:
        cr.main(["build", "--evalsets", str(ev), "--out", str(tmp_path / "ref.json")])
    assert "uncommitted" in str(e.value.code)
    assert not (tmp_path / "ref.json").exists()
    cr.main(["build", "--evalsets", str(ev), "--out", str(tmp_path / "ref.json"), "--allow-dirty"])
    ref = json.loads((tmp_path / "ref.json").read_text())
    assert ref["git"] == {"commit": "abc", "dirty": True, "allow_dirty": True}


def test_load_validates_the_record(tmp_path):
    ev = _pool(tmp_path / "evalsets", ["W", "S"])
    path = tmp_path / "ref.json"
    cr.main(["build", "--evalsets", str(ev), "--out", str(path), "--allow-dirty"])
    ref = cr.load(path)
    assert set(ref["sets"]) == {"fam_W", "fam_S"}
    for change, match in (({"band": 0.02}, "band"), ({"first_step": 25_000}, "first_step"),
                          ({"sets": {}}, "sets")):  # fmt: skip
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({**ref, **change}))
        with pytest.raises(SystemExit) as e:
            cr.load(bad)
        assert match in str(e.value.code)
    rec = json.loads(path.read_text())
    rec["sets"]["fam_W"]["R0"] = 0.0
    bad.write_text(json.dumps(rec))
    with pytest.raises(SystemExit) as e:
        cr.load(bad)
    assert "fam_W" in str(e.value.code) and "R0" in str(e.value.code)


# 2. Collapsed points ------------------------------------------------------------------------------


def _row(step, name, R_net, **extra):
    return {"step": step, "evalset": name, "evalset_sha256": SHA, "n_tasks": 60, "R_net": R_net,
            "R_bayes": 0.03, "ratio": R_net / 0.03, **extra}  # fmt: skip


def test_collapsed_points_within_one_percent_from_step_27500(tmp_path):
    rd = tmp_path / "run" / "seed0"
    R0 = 2.0
    _write_rows(rd, [
        _row(25_000, "fam_S", R0),  # before the first step: not used
        _row(27_500, "fam_S", R0 * 1.0099),  # within 1%
        _row(30_000, "fam_S", R0 * 1.015),  # 1.5%: not a point
        _row(32_500, "fam_S", R0 * 0.9905),
        _row(32_500, "fam_W", 1.0),  # an out-of-prior set at its R0: not used
        {"step": 32_500, "evalset": "stratified", "R_net": R0, "R_bayes": 0.03, "ratio": 1.0},
        _row(35_000, "fam_S", 0.05),
    ])  # fmt: skip
    pts = cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=R0, fam_W=1.0))
    assert [(p["step"], p["set"]) for p in pts] == [(27_500, "fam_S"), (32_500, "fam_S")]
    assert pts[0]["R0"] == R0 and pts[0]["R_net"] == R0 * 1.0099
    assert pts[0]["rel"] == pytest.approx(0.0099, rel=1e-9)
    # sorted by step, then set
    _write_rows(
        rd, [_row(30_000, "fam_W", 1.0), _row(30_000, "fam_S", R0), _row(27_500, "fam_W", 1.0)]
    )
    pts = cr.collapsed_points(rd, ["fam_W", "fam_S"], _ref(fam_S=R0, fam_W=1.0))
    assert [(p["step"], p["set"]) for p in pts] == [(27_500, "fam_W"), (30_000, "fam_S"),
                                                    (30_000, "fam_W")]  # fmt: skip
    # a step logged twice keeps its last row (run0._curve)
    _write_rows(rd, [_row(30_000, "fam_S", R0), _row(30_000, "fam_S", 0.1)])
    assert cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=R0)) == []


def test_collapsed_points_refuse_a_reference_for_other_files(tmp_path):
    rd = tmp_path / "run" / "seed0"
    _write_rows(rd, [_row(30_000, "fam_S", 2.0, evalset_sha256="b" * 64)])
    with pytest.raises(ValueError, match="SHA-256"):
        cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=2.0))
    _write_rows(rd, [_row(30_000, "fam_S", 2.0, n_tasks=20)])
    with pytest.raises(ValueError, match="n_tasks"):
        cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=2.0))
    _write_rows(rd, [_row(30_000, "fam_S", 2.0)])
    with pytest.raises(ValueError, match="fam_S"):
        cr.collapsed_points(rd, ["fam_S"], _ref(fam_W=2.0))
    # before the first step a row is not read at all
    _write_rows(rd, [_row(25_000, "fam_S", 2.0, evalset_sha256="b" * 64)])
    assert cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=2.0)) == []


def test_a_collapse_spanning_the_tail_is_missed_by_rule_14(tmp_path):
    """R_net = R0 from 97,500 to the final 109,375: the final ratio equals the median of the five
    points before it, so rule 1.4 (final >= 1.2 x that median) does not flag the run; it is a
    collapsed run."""
    rd = tmp_path / "b1" / "S" / "seed0"
    R0, Rb = 1.0, 0.03
    steps = [27_500 + 2_500 * i for i in range(33)] + [S_BUDGET]  # 27,500 to 107,500, then S
    rows = []
    for st in steps:
        r_net = R0 if st >= 97_500 else 1.05 * Rb
        rows.append(_row(st, "fam_S", r_net, R_bayes=Rb, ratio=r_net / Rb))
        rows.append({"step": st, "evalset": "stratified", "ratio": r_net / Rb})
    _write_rows(rd, rows)
    (rd / "eval_summary.json").write_text(json.dumps({
        "steps_done": S_BUDGET,
        "eval": {"fam_S": {"ratio_P": R0 / Rb}, "stratified": {"ratio": R0 / Rb}}}))  # fmt: skip
    st = prior_exp.run_stability(rd, ["S"])
    assert st["unstable"] is False
    pts = cr.collapsed_points(rd, ["fam_S"], _ref(fam_S=R0))
    assert [p["step"] for p in pts] == [97_500, 100_000, 102_500, 105_000, 107_500, S_BUDGET]
    # the run's tail-3 ratio on its own set, from its curve
    tail = cr.tail_ratio(rd, ["fam_S"], steps_done=S_BUDGET)
    assert tail == {"fam_S": pytest.approx(R0 / Rb, rel=1e-12)}
    assert cr.tail_ratio(rd, ["fam_S"], steps=[90_000, 92_500, 95_000]) == {
        "fam_S": pytest.approx(1.05, rel=1e-12)}  # fmt: skip


# 3. The scan of a runs tree (B2 to B4) -----------------------------------------------------------


def _scan_run(root, name, seed, task, collapsed):
    rd = root / name / f"seed{seed}"
    fams = task.get("families") or []
    sets = [f"fam_{k}" for k in fams] or ["conf_s00.1_strong"]
    rows = []
    for st in (30_000, 32_500, 35_000):
        for s in sets:
            rows.append(_row(st, s, 2.0 if (collapsed and st == 32_500) else 0.05))
    _write_rows(rd, rows)
    cfg = {"run_name": name, "task": task, "eval": {"sets": sets}}
    (rd / "config.json").write_text(json.dumps(cfg))
    ev = {s: {"ratio_P": 1.05} for s in sets if s.startswith("fam_")}
    (rd / "eval_summary.json").write_text(json.dumps({"steps_done": 35_000,
                                                      "eval": {**ev, "stratified": {"ratio": 1.05}}}))  # fmt: skip
    return rd


def test_the_scan_cli_on_a_tiny_tree(tmp_path):
    root = tmp_path / "runs"
    _scan_run(root, "b3/traj_W", 0, {"families": ["W"]}, collapsed=True)
    _scan_run(root, "b3/traj_W", 1, {"families": ["W"]}, collapsed=False)
    _scan_run(root, "b4/L4_w128/W+S", 0, {"families": ["W", "S"]}, collapsed=False)
    _scan_run(root, "run0/gate", 1, {"alpha": 0.05}, collapsed=True)  # no task.families
    rec = _ref(fam_W=2.0, fam_S=2.0)
    rec["sets"]["conf_s00.1_strong"] = {"sha256": SHA, "n_tasks": 60, "R0": 2.0}
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(rec))
    out = tmp_path / "scan.json"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "collapse_ref.py"), "scan", "--runs",
                        str(root), "--ref", str(ref), "--out", str(out), "--allow-dirty"],
                       capture_output=True, text=True, check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr
    got = json.loads(out.read_text())
    assert "a collapsed point" in got["rule"]
    assert got["reference"] == {"path": str(ref), "sha256": run_meta.sha256_file(ref)}
    assert got["n_runs"] == 4 and got["n_collapsed"] == 2
    runs = {x["run"]: x for x in got["runs"]}
    assert set(runs) == {"b3/traj_W/seed0", "run0/gate/seed1"}
    assert runs["b3/traj_W/seed0"]["points"][0]["step"] == 32_500
    assert runs["b3/traj_W/seed0"]["unstable"] is False
    assert runs["run0/gate/seed1"]["sets"] == ["conf_s00.1_strong"]
    assert got["by_prior_size"] == {"1": {"runs": 2, "collapsed": 1},
                                    "2": {"runs": 1, "collapsed": 0},
                                    "none": {"runs": 1, "collapsed": 1}}  # fmt: skip
    assert got["by_seed"] == {"0": {"runs": 2, "collapsed": 1}, "1": {"runs": 2, "collapsed": 1}}
    assert got["interpretation"] == list(cr.INTERPRETATION)


# 4. prior_summary.py and b2_summary.py ------------------------------------------------------------


@pytest.fixture(scope="module")
def evalsets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    r = t24._run(REPO / "scripts" / "make_evalsets.py", root / "earlier", t24.NT)
    assert r.returncode == 0, r.stderr
    r = t24._run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", t24.NT, "--pool",
                 "--allow-dirty", "--families", ",".join(t24.BANK), "--earlier-dir",
                 root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root / "evalsets"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, evalsets):
    """tests/test_b2_h4_and_family_term.py's six-pair design with its B1 and B2 runs and ci.csv, and
    the collapse reference of its eval sets."""
    root = tmp_path_factory.mktemp("collapse")
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    cells = t24.write_b2_configs(root / "configs" / "b2")
    t24.write_b2_runs(root / "runs", evalsets, cells)
    t24._ci_csv(root / "ci.csv")
    ref = cr.build(evalsets, extra_dir=evalsets.parent / "earlier", allow_dirty=True)
    (root / "collapse_ref.json").write_text(json.dumps(ref))
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


@pytest.fixture
def b2work(work, evalsets):
    (work.parent / "sets_link").symlink_to(evalsets)  # where t24._b2 reads the sets
    return work


def _collapse(rd, fam, ref_path, steps=None):
    """Sets R_net to R0 (+0.4%) on fam's curve rows at steps (default every step) of a run."""
    R0 = json.loads(Path(ref_path).read_text())["sets"][f"fam_{fam}"]["R0"]
    path = rd / "eval_curve.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        if r["evalset"] == f"fam_{fam}" and (steps is None or r["step"] in steps):
            r["R_net"] = R0 * 1.004
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _unstable(rd):
    p = rd / "eval_summary.json"
    st = p.stat().st_mtime
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    os.utime(p, (st, st))  # B2's deadline reads the file time


def test_without_collapse_ref_the_part_is_missing(work, evalsets):
    spec = {k: v for k, v in t24.SPEC.items() if k != "h4"}
    summ = t24._ps(work, evalsets, spec)
    assert "collapse" not in summ and "sensitivity_excluding_collapsed" not in summ
    assert "sensitivity_excluding_unstable_or_collapsed" not in summ
    rc = summ["registered_complete"]
    assert rc["parts"][COLLAPSE_PART] is False and COLLAPSE_PART in rc["missing"]


def test_prior_summary_collapse_block_and_sensitivity_analyses(b2work, evalsets):
    ref = b2work / "collapse_ref.json"
    runs = b2work / "runs" / "b1"
    _collapse(runs / "S+V4e1.6" / "seed1", "S", ref, steps={100_000})  # one point: collapsed
    for s in t24.B1_SEEDS:  # every seed of W+S: its two pairs leave (a)
        _collapse(runs / "W+S" / f"seed{s}", "W", ref)
    _collapse(runs / "S" / "seed2", "W", ref)  # W is not S's family: not a point
    _unstable(runs / "S+D1_0.2" / "seed3")  # rule 1.4
    t24._b2(b2work, "--collapse-ref", ref)
    b2 = b2work / "b2out" / "b2_summary.json"
    plain = t24._ps(b2work, evalsets, t24.SPEC, "--b2-summary", b2)
    summ = t24._ps(b2work, evalsets, t24.SPEC, "--b2-summary", b2, "--collapse-ref", ref)
    col = summ["collapse"]
    assert (
        "a collapsed point" in col["rule"] and col["band"] == 0.01 and col["first_step"] == 27_500
    )
    assert col["reference"] == {"path": str(ref), "sha256": run_meta.sha256_file(ref)}
    assert col["n_runs"] == summ["inputs"]["n_runs"] == 32 and col["n_collapsed"] == 5
    by = {x["run"]: x for x in col["runs"]}
    assert set(by) == {"S+V4e1.6/seed1", *(f"W+S/seed{s}" for s in t24.B1_SEEDS)}
    one = by["S+V4e1.6/seed1"]
    assert one["prior"] == ["S", "V4e1.6"] and one["n_families"] == 2 and one["seed"] == 1
    assert [(p["step"], p["set"]) for p in one["points"]] == [(100_000, "fam_S")]
    assert one["steps"] == [100_000] and one["sets"] == ["fam_S"] and one["unstable"] is False
    assert set(one["tail3_ratio"]) == {"fam_S", "fam_V4e1.6"}
    assert one["tail3_ratio"]["fam_S"] == pytest.approx(1.05, rel=1e-12)
    assert len(by["W+S/seed0"]["points"]) == len(t24.CURVE_STEPS)
    assert col["by_prior_size"] == {"1": {"runs": 16, "collapsed": 0},
                                    "2": {"runs": 12, "collapsed": 5},
                                    "3": {"runs": 4, "collapsed": 0}}  # fmt: skip
    assert col["by_seed"] == {"0": {"runs": 8, "collapsed": 1}, "1": {"runs": 8, "collapsed": 2},
                              "2": {"runs": 8, "collapsed": 1}, "3": {"runs": 8, "collapsed": 1}}  # fmt: skip
    assert col["interpretation"] == list(cr.INTERPRETATION)
    # the diagnostic drops nothing: the main analysis is the run without --collapse-ref's
    # (the line41 block is the one that reads the collapse diagnostic: it is "not_assessed"
    # without --collapse-ref)
    assert {k: v for k, v in summ["confirmatory"].items() if k != "line41"} == {
        k: v for k, v in plain["confirmatory"].items() if k != "line41"
    }
    assert summ["joint"] == plain["joint"]
    # rule 1.4's sensitivity analysis is byte for byte what it was
    assert json.dumps(summ["sensitivity_excluding_unstable"]) == json.dumps(
        plain["sensitivity_excluding_unstable"])  # fmt: skip
    assert summ["sensitivity_excluding_unstable"]["excluded_runs"] == ["S+D1_0.2/seed3"]
    # (a): the collapsed runs removed; W+S lost every seed, so its two pairs leave
    a = summ["sensitivity_excluding_collapsed"]
    assert "every collapsed run removed" in a["rule"] and "(a)" in a["rule"]
    assert a["excluded_runs"] == ["S+V4e1.6/seed1", *(f"W+S/seed{s}" for s in t24.B1_SEEDS)]
    assert sorted(map(tuple, a["excluded_pairs"])) == [("S", "W"), ("W", "S")]
    assert a["excluded_pairs_by_K"] == {"1": {"excluded": 2, "total": 5, "pairs": [["W", "S"],
                                                                                    ["S", "W"]]},
                                        "2": {"excluded": 0, "total": 1, "pairs": []}}  # fmt: skip
    assert len(a["joint"]["pairs"]) == 4
    assert a["joint"]["seed_groups"]["S+V4e1.6"] == len(t24.B1_SEEDS) - 1
    assert set(a["confirmatory"]) >= {"h2", "h3", "h4", "holm"}
    # (b): the union of rule 1.4's unstable runs and the collapsed runs
    b = summ["sensitivity_excluding_unstable_or_collapsed"]
    assert "(b)" in b["rule"]
    assert b["excluded_runs"] == sorted(["S+D1_0.2/seed3", "S+V4e1.6/seed1",
                                         *(f"W+S/seed{s}" for s in t24.B1_SEEDS)])  # fmt: skip
    assert b["joint"]["seed_groups"]["S+D1_0.2"] == len(t24.B1_SEEDS) - 1
    assert set(a) == set(b) == {"rule", "excluded_runs", "excluded_pairs", "excluded_pairs_by_K",
                                "joint", "confirmatory", "excluded_from_h3_only", "b2_h4_record",
                                "b2_excluded_runs", "h3_coverage"}  # fmt: skip
    # (a) keeps 4 of the 6 design pairs in H3's fit (< 90%): H3 not computable (coverage) there
    assert a["h3_coverage"]["meets"] is False and a["h3_coverage"]["n_in_h3"] == 4
    assert a["confirmatory"]["h3"]["role"].startswith("not computable (coverage)")
    # no collapsed B2 run: H4 in (a) and (b) is B2's main H4, so named
    assert a["confirmatory"]["h4"]["record"] == "b2_summary h4 (no collapsed rep or acc run in B2)"
    assert b["confirmatory"]["h4"]["record"] == ("b2_summary h4 (no unstable or collapsed rep or "
                                                 "acc run in B2)")  # fmt: skip
    rc = summ["registered_complete"]
    assert rc["parts"][COLLAPSE_PART] is True and COLLAPSE_PART not in rc["missing"]


def test_b2_summary_collapse_block_and_h4_sensitivity_analyses(b2work, evalsets):
    ref = b2work / "collapse_ref.json"
    runs = b2work / "runs" / "b2"
    _collapse(runs / "W_add_S" / "rep" / "seed1", "S", ref, steps={100_000})
    _collapse(runs / "S_add_D1_0.2" / "orc" / "seed0", "D1_0.2", ref)  # orc: listed, not dropped
    _unstable(runs / "W_add_S" / "acc" / "seed2")
    plain = t24._b2(b2work)
    out = t24._b2(b2work, "--collapse-ref", ref)
    col = out["collapse"]
    assert col["n_runs"] == 18 and col["n_collapsed"] == 2
    assert {x["run"] for x in col["runs"]} == {"b2/W_add_S/rep/seed1", "b2/S_add_D1_0.2/orc/seed0"}
    rep = next(x for x in col["runs"] if x["run"] == "b2/W_add_S/rep/seed1")
    assert rep["prior"] == ["W", "S"] and rep["n_families"] == 2 and rep["seed"] == 1
    assert rep["points"] == [{"step": 100_000, "set": "fam_S", "R_net": rep["points"][0]["R_net"],
                              "R0": rep["points"][0]["R0"], "rel": rep["points"][0]["rel"]}]  # fmt: skip
    assert set(rep["tail3_ratio"]) == {"fam_W", "fam_S"} and rep["unstable"] is False
    assert col["by_prior_size"] == {"2": {"runs": 18, "collapsed": 2}}
    assert col["by_seed"] == {"0": {"runs": 6, "collapsed": 1}, "1": {"runs": 6, "collapsed": 1},
                              "2": {"runs": 6, "collapsed": 0}}  # fmt: skip
    assert col["interpretation"] == list(cr.INTERPRETATION)
    # H4 and rule 1.4's sensitivity analysis are unchanged
    assert out["h4"] == plain["h4"]
    assert json.dumps(out["sensitivity_excluding_unstable"]) == json.dumps(
        plain["sensitivity_excluding_unstable"])  # fmt: skip
    a = out["sensitivity_excluding_collapsed"]
    assert "(a)" in a["rule"] and "every collapsed run removed" in a["rule"]
    assert a["excluded_runs"] == ["b2/S_add_D1_0.2/orc/seed0", "b2/W_add_S/rep/seed1"]
    assert a["excluded_pairs"] == [] and a["excluded_pairs_by_K"] == {
        "1": {"excluded": 0, "total": 2, "pairs": []}}  # fmt: skip
    assert a["h4"]["r"] != out["h4"]["r"] and a["h4"]["seed_t"]["computed"] is True
    b = out["sensitivity_excluding_unstable_or_collapsed"]
    assert "(b)" in b["rule"]
    assert b["excluded_runs"] == ["b2/S_add_D1_0.2/orc/seed0", "b2/W_add_S/acc/seed2",
                                  "b2/W_add_S/rep/seed1"]  # fmt: skip
    assert b["h4"]["r"] not in (out["h4"]["r"], a["h4"]["r"])
    # prior_summary.py's (a) and (b) read B2's (a) and (b)
    spec = t24.SPEC
    summ = t24._ps(b2work, evalsets, spec, "--b2-summary", b2work / "b2out" / "b2_summary.json",
                   "--collapse-ref", ref)  # fmt: skip
    h4a = summ["sensitivity_excluding_collapsed"]["confirmatory"]["h4"]
    assert h4a["record"] == "b2_summary sensitivity_excluding_collapsed.h4"
    assert h4a["r"] == a["h4"]["r"] and h4a["p"] == a["h4"]["p_by_kind"]["corrected"]
    h4b = summ["sensitivity_excluding_unstable_or_collapsed"]["confirmatory"]["h4"]
    assert h4b["record"] == "b2_summary sensitivity_excluding_unstable_or_collapsed.h4"
    assert h4b["r"] == b["h4"]["r"]
    # no B1 run is collapsed: B1's part of (a) is the main analysis, H4 is B2's (a)
    assert summ["sensitivity_excluding_collapsed"]["excluded_runs"] == []


def test_a_b2_summary_without_the_collapse_block_is_refused(b2work, evalsets):
    t24._b2(b2work)  # without --collapse-ref
    with pytest.raises(SystemExit) as e:
        t24._ps(b2work, evalsets, t24.SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json",
                "--collapse-ref", b2work / "collapse_ref.json")  # fmt: skip
    assert "collapse" in str(e.value.code) and "--collapse-ref" in str(e.value.code)


def test_b2s_collapse_block_must_match_the_reference():
    """prior_summary.check_b2_collapse: B2's collapse block under the registered band and first
    step, and every set both references hold with the same SHA-256, task count and R0 (to a
    relative 1e-12: another machine may sum tau^2 in another order)."""
    ref = _ref(fam_S=2.0)
    used = {"fam_S": {"sha256": SHA, "n_tasks": 60, "R0": 2.0 * (1 + 1e-14)},
            "fam_Q": {"sha256": "c" * 64, "n_tasks": 5, "R0": 9.0}}  # fmt: skip
    block = {"band": 0.01, "first_step": 27_500, "sets_used": used}
    ps.check_b2_collapse({"collapse": block}, ref, "b2.json")  # fam_Q is not in ref: not compared
    for change, match in (({"R0": 2.0001}, "fam_S"), ({"sha256": "d" * 64}, "fam_S"),
                          ({"n_tasks": 59}, "fam_S")):  # fmt: skip
        bad = {**block, "sets_used": {**used, "fam_S": {**used["fam_S"], **change}}}
        with pytest.raises(SystemExit) as e:
            ps.check_b2_collapse({"collapse": bad}, ref, "b2.json")
        assert match in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        ps.check_b2_collapse({"collapse": {**block, "band": 0.02}}, ref, "b2.json")
    assert "band" in str(e.value.code)


def test_a_reference_for_other_files_stops_the_analysis(work, evalsets):
    ref = json.loads((work / "collapse_ref.json").read_text())
    ref["sets"]["fam_S"]["sha256"] = "0" * 64
    (work / "other_ref.json").write_text(json.dumps(ref))
    spec = {k: v for k, v in t24.SPEC.items() if k != "h4"}
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, spec, "--collapse-ref", work / "other_ref.json")
    assert "fam_S" in str(e.value.code) and "collapse diagnostic" in str(e.value.code)
