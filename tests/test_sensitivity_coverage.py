"""B2 runs that fail their run checks, and H3's coverage rule in the sensitivity analyses
(synthetic data).

- A final B2 deadline record whose runs failed their run checks, with none missing or incomplete,
  is read by prior_summary.py --b2-status: the failed runs count as unfinished (H4 not computable,
  exploratory, outside Holm) and are listed; b2_summary.py's full analysis writes
  b2_summary.json without H4 and leaves the deadline record as written at the cutoff.
- H2's power rule is not re-evaluated in the sensitivity analyses; H3's coverage rule is
  re-applied in (a), (b) and rule 1.4's; short of it, H3 there is "not computable (coverage)",
  and H3 is withheld when a collapsed run is counted for it.
"""

import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from cpfn.utils import run_meta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24

BEFORE_H4_CUTOFF = t24.BEFORE_H4_CUTOFF

ps, b2s = t24.ps, t24.b2s
SPEC = {k: v for k, v in t24.SPEC.items() if k != "h4"}
SEED_T = {**SPEC, "inference": "seed_t"}
SEED_T_H4 = {**t24.SPEC, "inference": "seed_t"}
H4_PART = "H4 from B2's runs (b2_summary.py)"
REPO = Path(__file__).resolve().parents[1]
FAILED = "b2/W_add_S/acc/seed0"
NAMES_SEED = "names seed 99"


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
    root = tmp_path_factory.mktemp("sens")
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    cells = t24.write_b2_configs(root / "configs" / "b2")
    t24.write_b2_runs(root / "runs", evalsets, cells)
    t24._ci_csv(root / "ci.csv")
    return root


@pytest.fixture
def work(tmp_path, pristine, evalsets):
    shutil.copytree(pristine, tmp_path / "w")
    (tmp_path / "sets_link").symlink_to(evalsets)
    return tmp_path / "w"


def _rd(work, prior, s):
    return work / "runs" / "b1" / prior / f"seed{s}"


def _fail_check(work, run=FAILED):
    """A B2 run that fails its run check (meta.json names another seed); unlike a dirty
    segment, --allow-dirty does not accept it."""
    rd = work / "runs" / run
    meta = json.loads((rd / "meta.json").read_text())
    meta["seed"] = 99
    (rd / "meta.json").write_text(json.dumps(meta))


def _late(work):
    p = work / "runs" / "b2" / "S_add_D1_0.2" / "orc" / "seed2" / "eval_summary.json"
    os.utime(p, (t24.AFTER, t24.AFTER))


def _status(work):
    st = t24._b2(work, "--status-only")
    return st, work / "b2out" / "b2_status.json"


# Failed run checks and nothing missing -----------------------------------------------------------


def test_status_only_records_the_failed_runs_with_their_reasons(work):
    _fail_check(work)
    _late(work)
    st, _ = _status(work)
    assert st["final"] is True
    assert st["deadline"]["failed_checks"] == [FAILED]
    assert st["deadline"]["missing"] == st["deadline"]["incomplete"] == []
    (rec,) = [r for r in st["runs"] if r.get("failed")]
    assert rec["run"] == FAILED and NAMES_SEED in rec["failed"]


def test_b2_status_with_a_failed_check_and_nothing_missing_is_accepted(work, evalsets):
    _fail_check(work)
    _late(work)
    _, path = _status(work)
    summ = t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    c = summ["confirmatory"]
    h4 = c["h4"]
    assert h4["computed"] is False and h4["confirmatory"] is False
    assert h4["role"].startswith("not computable")
    assert "failed their run checks" in h4["role"]
    assert [f["run"] for f in h4["failed_runs"]] == [FAILED]
    assert NAMES_SEED in h4["failed_runs"][0]["why"]
    assert set(c["holm"]) == {"H2", "H3"}
    assert summ["registered_complete"]["parts"][H4_PART] is True
    assert summ["b2_input"]["kind"] == "b2_status"
    assert summ["b2_input"]["sha256"] == run_meta.sha256_file(path)
    assert [f["run"] for f in summ["b2_input"]["failed_runs"]] == [FAILED]
    assert c["line41"]["by_hypothesis"]["H4"]["case"] == "exploratory"
    # the sensitivity analyses carry the same H4 record
    sens = summ["sensitivity_excluding_unstable"]
    assert "not computable" in sens["b2_h4_record"] and "failed" in sens["b2_h4_record"]


def test_b2_status_with_a_failed_check_not_final_is_refused(work, evalsets, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    _fail_check(work)  # no late run, written now (before the cutoff): the record may change
    st, path = _status(work)
    assert st["final"] is False
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    assert "final" in str(e.value.code)


def test_b2_status_of_a_complete_b2_with_every_check_passed_is_refused(work, evalsets):
    _late(work)
    st, path = _status(work)
    assert st["final"] is True and st["deadline"]["failed_checks"] == []
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    assert "--b2-summary" in str(e.value.code)


def test_b2_status_listing_a_failed_run_without_its_reason_is_refused(work, evalsets):
    _fail_check(work)
    _late(work)
    _, path = _status(work)
    rec = json.loads(path.read_text())
    for r in rec["runs"]:
        r.pop("failed", None)
    path.write_text(json.dumps(rec))
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    assert FAILED in str(e.value.code)


def test_b2_summary_does_not_stop_on_failed_checks_and_writes_no_h4(work):
    _fail_check(work)
    _late(work)
    _, path = _status(work)
    before = path.read_bytes()
    out = t24._b2(work, "--status", path)
    assert path.read_bytes() == before  # the deadline record stays as written at the cutoff
    h4 = out["h4"]
    assert h4["computed"] is False and h4["confirmatory"] is False
    assert "not computable" in h4["role"]
    assert [f["run"] for f in out["failed_runs"]] == [FAILED]
    assert NAMES_SEED in out["failed_runs"][0]["why"]
    assert out["deadline"]["failed_checks"] == [FAILED]
    assert out["deadline_record"]["sha256"] == run_meta.sha256_file(path)
    assert "r" not in h4 and "costs" not in out


def test_b2_summary_without_h4_is_refused_by_b2_summary_option(work, evalsets):
    _fail_check(work)
    _late(work)
    _, path = _status(work)
    t24._b2(work, "--status", path)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-summary", work / "b2out" / "b2_summary.json")
    assert "--b2-status" in str(e.value.code)


def test_b2_summary_with_failed_checks_and_a_record_not_final_stops(work, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    _fail_check(work)
    with pytest.raises(SystemExit) as e:
        t24._b2(work)
    msg = str(e.value.code)
    assert "not final" in msg and NAMES_SEED in msg


def test_b2_summary_refuses_a_record_that_does_not_list_the_failed_runs(work):
    _late(work)
    _, path = _status(work)  # every check passed at the cutoff
    _fail_check(work)  # a run fails now
    with pytest.raises(SystemExit) as e:
        t24._b2(work, "--status", path)
    msg = str(e.value.code)
    assert FAILED in msg


# H3's coverage re-applied in the sensitivity analyses ---------------------------------------------


def _unstable(work, prior, *seeds):
    for s in seeds:
        p = _rd(work, prior, s) / "eval_summary.json"
        d = json.loads(p.read_text())
        d["eval"]["stratified"]["ratio"] = 2.0
        p.write_text(json.dumps(d))


def test_h3_coverage_met_is_recorded_in_every_sensitivity_analysis(work, evalsets):
    summ = t24._ps(work, evalsets, SEED_T)
    cov = summ["sensitivity_excluding_unstable"]["h3_coverage"]
    assert cov["meets"] is True and cov["n_in_h3"] == 6 and cov["n_design_pairs"] == 6
    assert cov["by_K"]["1"] == {"in_h3": 5, "total": 5, "share_in_h3": 1.0}
    assert cov["reapplied"]
    assert "not re-evaluated" in cov["h2_power_rule"]


def test_h3_coverage_short_in_a_sensitivity_analysis_makes_h3_not_computable(work, evalsets):
    """Every run of {D1_0.2} unstable: (S, D1_0.2) leaves H3's fit in rule 1.4's analysis, 5 of 6
    design pairs < 90%: H3 there is not computable (coverage) and leaves its Holm; H2 keeps the
    main analysis' status (its power rule is not re-evaluated)."""
    _unstable(work, "D1_0.2", *t24.B1_SEEDS)
    summ = t24._ps(work, evalsets, SEED_T)
    sens = summ["sensitivity_excluding_unstable"]
    cov = sens["h3_coverage"]
    assert cov["meets"] is False and cov["n_in_h3"] == 5
    assert cov["share"] == pytest.approx(5 / 6) and cov["meets_overall"] is False
    assert cov["by_K"]["1"]["in_h3"] == 4
    c = sens["confirmatory"]
    assert c["h3"]["computed"] is False and c["h3"]["confirmatory"] is False
    assert c["h3"]["role"].startswith("not computable (coverage)")
    assert c["h3"]["fit"] is None and c["h3"]["p"] is None
    assert "H3" not in c["holm"] and "H2" in c["holm"]
    assert c["h2"]["confirmatory"] is summ["confirmatory"]["h2"]["confirmatory"] is True
    # H2 and O2 keep the pair
    assert c["estimates"]["O2"]["fit"]["n"] == 6
    # the main analysis is unchanged: every run is used there
    assert summ["confirmatory"]["h3"]["confirmatory"] is True
    assert summ["coverage"]["h3"]["meets"] is True


def test_line41_withholds_h3_when_a_cannot_meet_h3s_coverage(work, evalsets):
    """Every run of the singleton {D1_0.2} collapsed: the runs count for H3 (its offset fit), (a)
    removes them, (S, D1_0.2) leaves H3's fit there (5 of 6 < 90%), so H3 in (a) is not computable
    (coverage) and line 41 withholds H3; H2 counts no collapsed run."""
    ref = t24._collapse_ref(work, evalsets)
    R0 = json.loads(ref.read_text())["sets"]["fam_D1_0.2"]["R0"]
    for s in t24.B1_SEEDS:
        path = _rd(work, "D1_0.2", s) / "eval_curve.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        for r in rows:
            if r["evalset"] == "fam_D1_0.2":
                r["R_net"] = R0 * 1.004
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summ = t24._ps(work, evalsets, SEED_T, "--collapse-ref", ref)
    assert summ["collapse"]["n_collapsed"] == 4
    for key in (ps.SENS_COLLAPSED, ps.SENS_UNION):
        assert summ[key]["h3_coverage"]["meets"] is False
        assert summ[key]["confirmatory"]["h3"]["role"].startswith("not computable (coverage)")
    assert summ[ps.SENS_UNSTABLE]["h3_coverage"]["meets"] is True
    by = summ["confirmatory"]["line41"]["by_hypothesis"]
    assert by["H2"]["case"] == "no_collapsed_run"
    assert by["H3"]["counted_collapsed_runs"] == [f"D1_0.2/seed{s}" for s in t24.B1_SEEDS]
    assert by["H3"]["case"] == "withheld" and by["H3"]["sensitivity_a_conclusion"] is None
    assert "coverage" in by["H3"]["note"]


def test_line41_block_names_coverage_when_a_lacks_h3():
    pairs = [{"features": {"S": ["W"], "j": "S"}, "runs": {"P": "W", "Pp": "W+S"}}]
    conf = {"h3": {"family_term": "singleton", "singletons": ["S"], "confirmatory": True,
                   "p": 0.02},
            "holm": ps.stats.holm({"H3": 0.02})}  # fmt: skip
    sa = {"confirmatory": {"h3": {"computed": False, "confirmatory": False,
                                  "role": ps.H3_SENS_COVERAGE},
                           "holm": ps.stats.holm({})}}  # fmt: skip
    summ = {"pairs": pairs, "confirmatory": conf, "collapse": {"runs": [{"run": "S/seed0"}]},
            ps.SENS_COLLAPSED: sa}  # fmt: skip
    by = ps.line41_block(summ)["by_hypothesis"]
    assert by["H3"]["case"] == "withheld" and "coverage" in by["H3"]["note"]


# the report (analysis/make_report.py) ------------------------------------------------------------


def _mr():
    spec = importlib.util.spec_from_file_location("make_report_sens",
                                                  REPO / "analysis" / "make_report.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_the_report_lists_b2s_failed_runs(work, evalsets, tmp_path):
    _fail_check(work)
    _late(work)
    _, path = _status(work)
    t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    out = tmp_path / "rep"
    _mr().main(["--out", str(out), "--b1", str(work / "out" / "prior_summary.json"),
                "--b2", str(path)])  # fmt: skip
    tex = (out / "b1_h4.tex").read_text()
    assert "not computable" in tex and NAMES_SEED in tex
    (row,) = _csv(out / "b1_h4.csv")
    assert row["failed_runs"] == FAILED
    # the status record's deadline, with each failed run and its reason
    dl = (out / "b2_deadline.tex").read_text()
    assert NAMES_SEED in dl


def test_the_report_shows_h3s_coverage_in_the_sensitivity_table(work, evalsets, tmp_path):
    _unstable(work, "D1_0.2", *t24.B1_SEEDS)
    t24._ps(work, evalsets, SEED_T)
    out = tmp_path / "rep"
    _mr().main(["--out", str(out), "--b1", str(work / "out" / "prior_summary.json")])
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    assert rows["H3 coverage rule met (re-applied)"]["main"] == "True"
    assert rows["H3 coverage rule met (re-applied)"]["sensitivity"] == "False"
    assert rows["pairs in H3's fit over design pairs"]["sensitivity"] == "5 of 6"
    tex = (out / "b1_sensitivity.tex").read_text()
    assert "not computable (coverage)" in tex and "not re-evaluated" in tex
