"""Study 2's registered analysis: scripts/prior_summary.py --study s2, on synthetic data.

- run checks for exp s2 and run names s2_main/<prior>: the cell is B1's gate-derived cell with only
  make_s2_configs.S2_CHANGES changed, its training keys those of the choice file (design.json's
  choice.training) and its curve Study 2's (probe every 2,500 steps on 2,000 tasks, full rows at
  105,000, 107,500, 109,375);
- seeds 10 to 17 (df 7), the two parts' runs under the same run names in one root;
- the spec configs/s2/analysis_spec.json: H2 and H3 only, "inference": "seed_t";
- registered_complete's Study 2 parts (no B2 input, no H4; Holm over H2 and H3), the coverage rule
  with the stated time 2026-12-03T15:00:00-05:00;
- the collapse diagnostic on probe rows (against their own R_zero) and full rows (against R0), the
  sensitivity analyses (a) and (b), rule 1.4 on the sparse curve, line 41.
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import test_b2_h4_and_family_term as t24

REPO = Path(__file__).resolve().parents[1]
ps = t24.ps


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s2c = _load("make_s2_configs")
import s2_synthetic as rs2

NT = 2100  # above the probe's 2,000 tasks, so probe rows and full rows differ
BANK = t24.BANK5
SEEDS = tuple(range(10, 18))
CHOICE = {"chosen": "C1", "training": {"learning_rate": 1e-3, "grad_clip_norm": 1.0}}
S2_SPEC = json.loads((REPO / "configs" / "s2" / "analysis_spec.json").read_text())
FULL = (105_000, 107_500, 109_375)


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True)  # fmt: skip


@pytest.fixture(scope="module")
def s2_sets(tmp_path_factory):
    root = tmp_path_factory.mktemp("s2sets")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", NT)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", NT, "--pool", "--allow-dirty",
             "--families", ",".join(BANK), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root / "evalsets"


def small_b1_cells(out):
    """A configs/b1-like folder for the 15-pair design of tests/test_b2_h4_and_family_term.py: its
    design.json (with analysis_pairs) and one B1 cell per prior."""
    design = t24._design(t24.PAIRS5, BANK)
    design["analysis_pairs"] = [{"S": p["S"], "j": p["j"], "K": p["K"]} for p in design["pairs"]]
    out.mkdir(parents=True)
    (out / "design.json").write_text(json.dumps(design))
    for i, prior in enumerate(design["priors"]):
        (out / f"{i:02d}.json").write_text(json.dumps(t24._b1_cell(design, prior)))
    return out


def small_s2(root, sets, seeds=SEEDS, plants=None):
    """Study 2's cells (make_s2_configs.write_main on the small B1 folder) and its synthetic runs
    under root/runs/s2_main; returns (design.json path, cells folder)."""
    b1 = small_b1_cells(root / "b1cells")
    choice = root / "choice.json"
    choice.write_text(json.dumps(CHOICE))
    cells = root / "main_cells"
    s2c.write_main(cells, choice, cells_dir=b1)
    rs2.write_s2_runs(root / "runs" / "s2_main", sets, rs2.read_cells(cells), seeds,
                      plants=plants or {})  # fmt: skip
    return cells / "design.json", b1


@pytest.fixture(scope="module")
def pristine_s2(tmp_path_factory, s2_sets):
    root = tmp_path_factory.mktemp("s2")
    small_s2(root, s2_sets)
    design = json.loads((root / "main_cells" / "design.json").read_text())
    pairs = [(p["S"], p["j"]) for p in design["analysis_pairs"]]
    t24._ci_csv(root / "ci.csv", pairs, {("S", "V4e1.6"), ("S", "D1_0.2"), ("W+S", "M"),
                                          ("S+D1_0.2", "V4e1.6"), ("W+S+V4e1.6", "M")})  # fmt: skip
    r = _run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
             root / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def committed_s2_repo(root, spec=None):
    """A git repository with configs/s2/analysis_spec.json committed: stands for the checkout's
    committed Study 2 spec; the tests point ps.S2_COMMITTED_SPEC at it."""
    root.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]  # fmt: skip
    subprocess.run([*git, "init", "-q"], check=True)
    f = root / "configs" / "s2" / "analysis_spec.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(spec or S2_SPEC))
    subprocess.run([*git, "add", "configs/s2/analysis_spec.json"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "spec"], check=True)
    return f


@pytest.fixture
def s2work(tmp_path, pristine_s2, monkeypatch):
    work = tmp_path / "w"
    shutil.copytree(pristine_s2, work)
    # the small design stands for the registered subset: its B1 folder and the subset's SHA-256
    monkeypatch.setattr(ps, "S2_B1_DESIGN", work / "b1cells" / "design.json")
    monkeypatch.setattr(ps, "S2_SUBSET_SHA256", ps.s2_subset_sha256(
        json.loads((work / "main_cells" / "design.json").read_text())))  # fmt: skip
    s2_committed = committed_s2_repo(tmp_path / "repo")
    monkeypatch.setattr(ps, "S2_COMMITTED_SPEC", s2_committed)
    return work


def _s2(work, sets, *extra, spec=None, n_boot=40, now=None):
    """prior_summary.py --study s2 with the registered arguments (in process)."""
    path = work / "spec.json"
    path.write_text(json.dumps(spec or S2_SPEC))
    argv = ["--study", "s2", "--runs", str(work / "runs" / "s2_main"),
            "--design", str(work / "main_cells" / "design.json"), "--evalsets", str(sets),
            "--n-boot", str(n_boot), "--out", str(work / "out"), "--analysis", str(path),
            "--b0-ci", str(work / "ci.csv"), "--seed-mode", "independent", "--skip-missing",
            "--collapse-ref", str(work / "collapse_ref.json"), "--allow-dirty",
            "--testing-dirty-ok", *map(str, extra)]  # fmt: skip
    old = ps._now
    if now is not None:
        ps._now = lambda: now
    try:
        ps.main(argv)
    finally:
        ps._now = old
    return json.loads((work / "out" / "prior_summary.json").read_text())


# The registration's constants and the spec ----------------------------------------------------


def test_study_2s_registered_constants():
    assert ps.S2_REGISTERED_SEEDS == SEEDS == tuple(s2c.MAIN_SEEDS)
    assert ps.S2_STATED_TIME == "2026-12-03T15:00:00-05:00"
    # the registered subset's SHA-256
    assert ps.S2_SUBSET_SHA256 == (
        "760f2c66fb017d488eae331ccb5af546a3b63783415159da03aac3729b962835"
    )
    assert ps.S2_COMMITTED_SPEC == REPO / "configs" / "s2" / "analysis_spec.json"
    assert ps.S2_B1_DESIGN == REPO / "configs" / "b1" / "design.json"


def test_the_committed_spec_is_h2_and_h3_on_the_seed_t():
    spec = S2_SPEC
    assert spec["study"] == "s2" and spec["inference"] == "seed_t"
    assert (spec["seed_mode"], spec["ci"]) == ("independent", "corrected")
    assert spec["network_outcome"] == {"kind": "tail3", "final_on_curve": True}
    assert spec["h2"] == {"measures": ["Pp", "Qj", "S"], "margin": 0.1, "combine": "iut",
                          "confirmatory": True}  # fmt: skip
    assert spec["h3"] == ps.REGISTERED_H3
    assert not {"h4", "estimates", "contrasts"} & set(spec)


def test_the_registered_subset_of_b1s_design(tmp_path):
    """make_s2_configs.write_main on configs/b1 gives the registered subset: 48 priors, 18 pairs,
    3 per K, 15 near pairs by B0's ci.csv (3 per K = 2 to 6), the registered SHA-256."""
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps(CHOICE))
    design = s2c.write_main(tmp_path / "cells", choice)
    rec = ps.s2_subset_record(design)
    assert rec["registered"] is True and rec["matches_rule"] is True
    assert rec["sha256"] == ps.S2_SUBSET_SHA256
    assert rec["n_pairs"] == 18 and rec["n_priors"] == 48
    assert rec["pairs_per_K"] == {str(k): 3 for k in range(1, 7)}
    pairs = ps.s2_design_pairs(design)
    assert all(p["Pp"] == [k for k in design["bank"] if k in {*p["S"], p["j"]}] for p in pairs)
    near = ps.near_from_b0(REPO / "results" / "b0" / "stage_b" / "ci.csv", pairs)
    assert sum(near) == 15
    assert sorted(p["K"] for p, n in zip(pairs, near) if n) == sorted([2, 3, 4, 5, 6] * 3)
    # a design that drops a pair is not the registered subset
    other = {**design, "analysis_pairs": design["analysis_pairs"][1:]}
    assert ps.s2_subset_record(other)["registered"] is False


# The registered analysis end to end -----------------------------------------------------------


def test_study_2_end_to_end(s2work, s2_sets):
    summ = _s2(s2work, s2_sets, "--n-boot", "2000")  # the later --n-boot wins
    st = summ["study"]
    assert st["study"] == "s2" and st["exp"] == "s2" and st["run_names"] == "s2_main/<prior>"
    assert st["registered_seeds"] == list(SEEDS)
    assert st["choice"]["training"] == CHOICE["training"]
    assert st["design"]["registered"] is True
    assert summ["seeds"] == list(SEEDS) and summ["n_boot"] == 2000
    assert summ["network_outcome"]["steps"] == list(FULL)
    n_priors = len(json.loads((s2work / "main_cells" / "design.json").read_text())["priors"])
    assert summ["inputs"]["n_runs"] == 8 * n_priors
    assert st["runs_by_part"] == {"part_a": 4 * n_priors, "part_b": 4 * n_priors}
    c = summ["confirmatory"]
    assert c["inference"] == "seed_t" and "h4" not in c
    assert c["h2"]["seed_t"]["df"] == 7 and c["h3"]["seed_t"]["df"] == 7
    assert c["h2"]["confirmatory"] is True and c["h3"]["confirmatory"] is True
    assert set(c["holm"]) == {"H2", "H3"}
    assert c["holm"]["H2"]["p"] == c["h2"]["p"] == c["h2"]["seed_t"]["p"]
    assert c["holm"]["H3"]["p"] == c["h3"]["p"] == c["h3"]["seed_t"]["p"]
    assert set(c["line41"]["by_hypothesis"]) == {"H2", "H3"}
    assert summ["coverage"]["stated_time"] == ps.S2_STATED_TIME
    assert summ["coverage"]["complete"] is True
    assert summ["collapse"]["n_runs"] == 8 * n_priors
    assert {ps.SENS_UNSTABLE, ps.SENS_COLLAPSED, ps.SENS_UNION} <= set(summ)
    rc = summ["registered_complete"]
    assert rc["missing"] == [] and rc["registered_analysis"] is True, rc
    assert summ["analysis_spec"]["registered"] is True
    # no B2 input and no Study 1 record
    assert not {"b2_input", "h2_power", "seed_rule"} & set(summ)


def test_both_parts_runs_read_from_one_root(tmp_path, s2_sets, monkeypatch):
    """Part A's seeds 10 to 13 and part B's 14 to 17 under the same run names: part B's tree
    copied into part A's is one runs root; before the copy every pair lacks seeds 14 to 17 and
    is skipped."""
    small_b1_cells(tmp_path / "b1cells")
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps(CHOICE))
    s2c.write_main(tmp_path / "main_cells", choice, cells_dir=tmp_path / "b1cells")
    cells = rs2.read_cells(tmp_path / "main_cells")
    rs2.write_s2_runs(tmp_path / "part_a" / "s2_main", s2_sets, cells, SEEDS[:4])
    rs2.write_s2_runs(tmp_path / "part_b" / "s2_main", s2_sets, cells, SEEDS[4:], rng_seed=1)
    work = tmp_path / "w"
    work.mkdir()
    shutil.copytree(tmp_path / "main_cells", work / "main_cells")
    (work / "runs").mkdir()
    shutil.copytree(tmp_path / "part_a" / "s2_main", work / "runs" / "s2_main")
    design = json.loads((work / "main_cells" / "design.json").read_text())
    t24._ci_csv(work / "ci.csv", [(p["S"], p["j"]) for p in design["analysis_pairs"]], set())
    r = _run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
             work / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    monkeypatch.setattr(ps, "S2_B1_DESIGN", tmp_path / "b1cells" / "design.json")
    summ = _s2(work, s2_sets)
    assert summ["pairs"] == [] and len(summ["skipped"]) == len(design["analysis_pairs"])
    assert "not the registered seeds" in summ["skipped"][0]["why"]
    shutil.copytree(tmp_path / "part_b" / "s2_main", work / "runs" / "s2_main", dirs_exist_ok=True)
    summ = _s2(work, s2_sets)
    assert summ["skipped"] == [] and summ["seeds"] == list(SEEDS)
    assert summ["study"]["runs_by_part"]["part_b"] == 4 * len(design["priors"])


# The run checks -------------------------------------------------------------------------------


def _edit(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


def _first_run(work):
    return min((work / "runs" / "s2_main").glob("*/seed10"))


def _set(path, value):
    def fn(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        if value is None:
            node.pop(path[-1], None)
        else:
            node[path[-1]] = value

    return fn


@pytest.mark.parametrize(("file", "change", "match"), [
    ("config.json", _set(["exp"], "b1"), "exp 'b1', not 's2'"),
    ("config.json", _set(["run_name"], "b1/x"), "run_name"),
    ("meta.json", _set(["run_name"], "b1/x"), "run_name"),
    ("config.json", _set(["training", "learning_rate"], 3e-4), "training.learning_rate"),
    ("config.json", _set(["training", "grad_clip_norm"], None), "training.grad_clip_norm"),
    ("config.json", _set(["training", "adam_beta2"], 0.95), "training.adam_beta2"),
    ("config.json", _set(["training", "batch_size"], 32), "differs from the gate cell"),
    ("config.json", _set(["model", "n_layer"], 4), "differs from the gate cell"),
    ("config.json", _set(["eval", "curve_tasks"], 20_000), "eval.curve_tasks"),
    ("config.json", _set(["eval", "curve_full_steps"], [107_500, 109_375]), "eval.curve_full_steps"),
    ("config.json", _set(["eval", "curve_predictions"], "all"), "eval.curve_predictions"),
    ("config.json", _set(["training", "eval_every_steps"], 5000), "eval_every_steps"),
])  # fmt: skip
def test_the_run_checks_of_study_2(s2work, s2_sets, file, change, match):
    _edit(_first_run(s2work) / file, change)
    with pytest.raises(SystemExit) as e:
        _s2(s2work, s2_sets)
    assert "run check failed" in str(e.value.code) and match in str(e.value.code)


def test_a_tail_row_scored_on_the_probe_is_refused(s2work, s2_sets):
    rd = _first_run(s2work)
    rows = [json.loads(x) for x in (rd / "eval_curve.jsonl").read_text().splitlines()]
    for r in rows:
        if r["step"] == FULL[0] and r["evalset"] != "stratified":
            r["n_tasks"] = 2000
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit) as e:
        _s2(s2work, s2_sets)
    assert "every task" in str(e.value.code)


def test_study_2_refuses_study_1s_inputs_and_an_h4(s2work, s2_sets):
    for extra in (["--b2-summary", s2work / "ci.csv"], ["--b2-status", s2work / "ci.csv"],
                  ["--h2-power", s2work / "ci.csv"], ["--f12", s2work / "ci.csv"]):  # fmt: skip
        with pytest.raises(SystemExit) as e:
            _s2(s2work, s2_sets, *extra)
        assert "Study 2" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        _s2(s2work, s2_sets, spec={**S2_SPEC, "h4": {"source": "b2_summary"}})
    assert "h4" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        _s2(s2work, s2_sets, spec={k: v for k, v in S2_SPEC.items() if k != "study"})
    assert "study" in str(e.value.code)


def test_study_1_refuses_the_study_2_spec(tmp_path):
    (tmp_path / "spec.json").write_text(json.dumps(S2_SPEC))
    with pytest.raises(SystemExit) as e:
        ps.check_spec(S2_SPEC)
    assert "--study s2" in str(e.value.code)


def test_a_design_other_than_the_registered_subset_is_named_missing(s2work, s2_sets, monkeypatch):
    monkeypatch.setattr(ps, "S2_SUBSET_SHA256", "0" * 64)
    monkeypatch.setattr(ps, "REGISTERED_N_BOOT", 40)  # a test device: 40 resamples count as 2,000
    summ = _s2(s2work, s2_sets)
    assert summ["study"]["design"]["registered"] is False
    assert summ["registered_complete"]["missing"] == [ps.S2_SUBSET_PART]


# The coverage rule and its stated time --------------------------------------------------------


@pytest.mark.parametrize("minutes", [-1, 1])
def test_an_incomplete_study_2_is_registered_only_from_the_stated_time(s2work, s2_sets, minutes,
                                                                        monkeypatch):  # fmt: skip
    monkeypatch.setattr(ps, "REGISTERED_N_BOOT", 40)  # a test device: 40 resamples count as 2,000
    rd = max((s2work / "runs" / "s2_main").glob("*/seed15"))
    (rd / "eval_summary.json").unlink()
    now = datetime.fromisoformat(ps.S2_STATED_TIME) + timedelta(minutes=minutes)
    summ = _s2(s2work, s2_sets, now=now)
    cov, rc = summ["coverage"], summ["registered_complete"]
    assert cov["complete"] is False and f"{rd.parent.name}/seed15" in cov["unfinished_runs"]
    assert cov["at_or_after_stated_time"] is (minutes > 0)
    assert rc["missing"] == [ps.S2_COVERAGE_PART]
    assert rc["registered_analysis"] is (minutes > 0)
    assert ps.S2_STATED_TIME in rc["reading"] or minutes > 0
    # H2 has no power rule in Study 2: its role is the spec's
    assert summ["confirmatory"]["h2"]["confirmatory"] is True
    assert cov["h2_power_realised"]["computed"] is False
    assert "Study 2" in cov["h2_power_realised"]["note"]


# The collapse diagnostic on the sparse curve, (a), (b), rule 1.4 and line 41 ------------------


def test_collapse_on_probe_and_full_rows_rule_1_4_and_line_41(tmp_path, s2_sets, monkeypatch):
    b1 = small_b1_cells(tmp_path / "b1cells")
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps(CHOICE))
    s2c.write_main(tmp_path / "main_cells", choice, cells_dir=b1)
    cells = rs2.read_cells(tmp_path / "main_cells")
    plants = {("S+V4e1.6", 11): "probe_collapse", ("W+S", 15): "tail_collapse",
              ("S", 12): "unstable"}  # fmt: skip
    rs2.write_s2_runs(tmp_path / "runs" / "s2_main", s2_sets, cells, SEEDS, plants=plants)
    design = json.loads((tmp_path / "main_cells" / "design.json").read_text())
    t24._ci_csv(tmp_path / "ci.csv", [(p["S"], p["j"]) for p in design["analysis_pairs"]],
                {("S", "V4e1.6"), ("W", "S")})  # fmt: skip
    r = _run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
             tmp_path / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    monkeypatch.setattr(ps, "S2_B1_DESIGN", b1 / "design.json")
    summ = _s2(tmp_path, s2_sets)
    col = summ["collapse"]
    runs = {r["run"]: r for r in col["runs"]}
    assert sorted(runs) == ["S+V4e1.6/seed11", "W+S/seed15"]
    probe = runs["S+V4e1.6/seed11"]
    assert probe["steps"] == [60_000, 62_500, 65_000]
    assert all(p["R0_source"] == "row" and p["n_tasks"] == 2000 for p in probe["points"])
    tail = runs["W+S/seed15"]
    assert tail["steps"][-3:] == list(FULL) and tail["steps"][0] == 95_000
    assert {p["R0_source"] for p in tail["points"] if p["step"] in FULL} == {"reference"}
    assert {p["R0_source"] for p in tail["points"] if p["step"] not in FULL} == {"row"}
    # rule 1.4 on the sparse curve: the final ratio against the median of the five curve points
    # before it, 97,500 to 107,500 (three probes and two full points); the spike at the final
    # step is flagged, the tail-spanning collapse is not (the reason for line 38)
    unstable = {u["run"] for u in summ["stability"]["unstable"]}
    assert unstable == {"S/seed12"}
    rd = tmp_path / "runs" / "s2_main" / "S" / "seed12"
    rows = {r["step"]: r for r in map(json.loads, (rd / "eval_curve.jsonl").read_text().splitlines())
            if r["evalset"] == "fam_S"}  # fmt: skip
    st = next(s for s in summ["stability"]["runs"] if s["run"] == "S/seed12")["per_set"]["fam_S"]
    assert st["median_previous"] == pytest.approx(float(np.median(
        [rows[s]["ratio"] for s in (97_500, 100_000, 102_500, 105_000, 107_500)])))  # fmt: skip
    assert summ[ps.SENS_COLLAPSED]["excluded_runs"] == ["S+V4e1.6/seed11", "W+S/seed15"]
    assert summ[ps.SENS_UNION]["excluded_runs"] == ["S/seed12", "S+V4e1.6/seed11", "W+S/seed15"]
    l41 = summ["confirmatory"]["line41"]["by_hypothesis"]
    assert set(l41) == {"H2", "H3"}
    assert "S+V4e1.6/seed11" in l41["H2"]["counted_collapsed_runs"]
    assert l41["H2"]["case"] in ("robust", "withheld")
    assert summ["study"]["rule_1_4"]["previous_steps"] == [97_500, 100_000, 102_500, 105_000,
                                                           107_500]  # fmt: skip


def test_the_collapse_scan_reads_the_study_2_tree(tmp_path, s2_sets):
    b1 = small_b1_cells(tmp_path / "b1cells")
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps(CHOICE))
    s2c.write_main(tmp_path / "main_cells", choice, cells_dir=b1)
    rs2.write_s2_runs(tmp_path / "runs" / "s2_main", s2_sets, rs2.read_cells(tmp_path / "main_cells"),
                      SEEDS[:2], plants={("S", 10): "probe_collapse"})  # fmt: skip
    r = _run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", s2_sets, "--out",
             tmp_path / "ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "collapse_ref.py", "scan", "--runs", tmp_path / "runs" / "s2_main",
             "--ref", tmp_path / "ref.json", "--out", tmp_path / "scan.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    scan = json.loads((tmp_path / "scan.json").read_text())
    assert [x["run"] for x in scan["runs"]] == ["S/seed10"]


def test_the_study_2_subset_sha256_is_compact_json():
    """ps.s2_subset_sha256 is the registered definition: SHA-256 of {"pairs": [[S, j, K], ...],
    "priors": [...]} as compact JSON."""
    d = {"analysis_pairs": [{"S": ["W"], "j": "S", "K": 1}], "priors": [["W"], ["W", "S"]]}
    want = hashlib.sha256(json.dumps({"pairs": [[["W"], "S", 1]], "priors": ["W", "W+S"]},
                                     separators=(",", ":")).encode()).hexdigest()  # fmt: skip
    assert ps.s2_subset_sha256(d) == want
