"""scripts/prior_summary.py under an incomplete B1. Synthetic data only.

- --skip-missing treats a run without eval_summary.json (still training) as missing: its pairs
  are skipped and listed, and the output reports analysed over total pairs, overall and per K;
- H3 stays confirmatory only if at least 90% of the design pairs and 50% in every K are
  analysed; otherwise it is reported in full and leaves the Holm family;
- H2's power rule is recomputed on the realised near set; it can demote H2, never promote it;
- an incomplete B1 is the registered analysis on the complete pairs only at or after B1's cutoff.
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24

ps = t24.ps
# the registered spec without H4 (no B2 tree needed here): Holm over {H2, H3}
SPEC = {k: v for k, v in t24.SPEC.items() if k != "h4"}
COVERAGE_PART = ps.COVERAGE_PART
# around B1's cutoff, the stated time
BEFORE = datetime.fromisoformat("2026-12-02T11:59:00-05:00")
AFTER = datetime.fromisoformat("2026-12-02T12:01:00-05:00")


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
    """tests/test_b2_h4_and_family_term.py's six-pair design (K = 1: five pairs, K = 2: one; near
    pairs (S, V4e1.6), (S, D1_0.2), (S+D1_0.2, V4e1.6)) with every B1 run finished."""
    root = tmp_path_factory.mktemp("coverage")
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    t24._ci_csv(root / "ci.csv")
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


def _unfinish(work, prior, *seeds):
    """A run still training: its directory has no eval_summary.json yet (the trainer writes it
    last, src/cpfn/pfns/train.py)."""
    for s in seeds:
        (work / "runs" / "b1" / prior / f"seed{s}" / "eval_summary.json").unlink()


def _power(work, a_qp, a_s, name):
    out = work / name
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", f"Qj={a_qp}:1", "--sd", f"Pp={a_qp}:1", "--sd", f"S={a_s}:0",
             "--taus", "0,0.1", "--out", str(out)])  # fmt: skip
    return out


def _skipped(summ):
    return {("+".join(s["S"]), s["j"]): s for s in summ["skipped"]}


# --skip-missing and unfinished runs ----------------------------------------------------------


def test_an_unfinished_run_stops_the_analysis_without_skip_missing(work, evalsets):
    _unfinish(work, "S+V4e1.6", 1)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC)
    assert "no eval_summary.json" in str(e.value.code)


def test_skip_missing_treats_an_unfinished_run_as_missing(work, evalsets):
    _unfinish(work, "S+V4e1.6", 1)  # P' of (S, V4e1.6) and of (V4e1.6, S)
    _unfinish(work, "W+S", *t24.B1_SEEDS)  # every run of a prior unfinished: like an absent prior
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    sk = _skipped(summ)
    assert set(sk) == {("S", "V4e1.6"), ("V4e1.6", "S"), ("W", "S"), ("S", "W")}
    assert all(s["K"] == 1 for s in sk.values())
    assert "S+V4e1.6/seed1" in sk["S", "V4e1.6"]["why"] and "unfinished" in sk["S", "V4e1.6"]["why"]
    assert "W+S" in sk["W", "S"]["why"] and "unfinished" in sk["W", "S"]["why"]
    assert len(summ["pairs"]) == 2
    cov = summ["coverage"]
    assert cov["unfinished_runs"] == ["S+V4e1.6/seed1", *(f"W+S/seed{s}" for s in t24.B1_SEEDS)]
    assert cov["skip_missing"] is True
    # the analysed runs exclude the unfinished ones; their finished seeds are not read either
    assert not any(r["run"].startswith(("W+S/", "S+V4e1.6/")) for r in summ["inputs"]["runs"])


def test_coverage_reports_analysed_over_total_overall_and_per_K(work, evalsets):
    _unfinish(work, "S+V4e1.6", 2)
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    cov = summ["coverage"]
    assert cov["n_design_pairs"] == 6 and cov["n_analysed"] == 4 and cov["complete"] is False
    assert cov["share"] == pytest.approx(4 / 6)
    assert {k: (v["analysed"], v["total"]) for k, v in cov["by_K"].items()} == {
        "1": (3, 5), "2": (1, 1)}  # fmt: skip
    assert cov["by_K"]["1"]["skipped"] == ["S + V4e1.6", "V4e1.6 + S"]
    assert cov["by_K"]["2"]["skipped"] == []
    h3 = cov["h3"]
    assert h3["min_share"] == 0.9 and h3["min_share_per_K"] == 0.5
    assert h3["meets_overall"] is False and h3["failing_K"] == [] and h3["meets"] is False
    # the stated time is B1's cutoff; H4 keeps its own, earlier cutoff
    assert cov["stated_time"] == t24.ps.B1_CUTOFF == "2026-12-02T12:00:00-05:00"
    assert t24.prior_exp.H4_CUTOFF == "2026-12-01T12:00:00-05:00"
    assert "B1's cutoff" in cov["stated_time_note"]
    assert cov["rule"] == ps.COVERAGE_RULE


def test_a_complete_b1_has_every_pair_and_keeps_h3_in_holm(work, evalsets):
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    cov = summ["coverage"]
    assert cov["complete"] is True and cov["n_analysed"] == cov["n_design_pairs"] == 6
    assert cov["h3"]["meets"] is True and cov["unfinished_runs"] == []
    c = summ["confirmatory"]
    assert c["h3"]["confirmatory"] is True and "role" not in c["h3"]
    assert set(c["holm"]) == {"H2", "H3"}
    rc = summ["registered_complete"]
    assert rc["parts"][COVERAGE_PART] is True and COVERAGE_PART not in rc["missing"]


# H3's coverage rule (90% overall, 50% in every K) -----------------------------------------------


def test_h3_leaves_holm_below_the_coverage_thresholds(work, evalsets):
    _unfinish(work, "S+V4e1.6", 0)  # 4 of 6 pairs analysed: below 90%
    p = work / "runs" / "b1" / "W+S" / "seed1" / "eval_summary.json"  # one unstable run
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    c = summ["confirmatory"]
    h3 = c["h3"]
    assert h3["confirmatory"] is False and "incomplete-B1 rule" in h3["role"]
    assert "90%" in h3["role"] and "50%" in h3["role"]
    assert "fit" in h3 and h3["p"] == h3["fit"]["p_greater"]["K"]  # reported in full
    assert "H3" not in c["holm"] and set(c["holm"]) == {"H2"}
    # the sensitivity analysis without unstable runs follows the main analysis' H3 role
    sens = summ["sensitivity_excluding_unstable"]["confirmatory"]
    assert sens["h3"]["confirmatory"] is False and "H3" not in sens["holm"]
    rc = summ["registered_complete"]
    assert rc["parts"][COVERAGE_PART] is False and COVERAGE_PART in rc["missing"]
    # the Holm part still holds: Holm over the confirmatory family that remains
    assert rc["parts"]["Holm over {H2, H3} plus H4 when confirmatory"] is True


@pytest.mark.parametrize(("by_K", "meets", "failing"), [
    ({"1": (20, 20), "2": (1, 3)}, False, ["2"]),  # 21/23 = 91% overall, but K = 2 at 33%
    ({"1": (9, 10)}, True, []),  # exactly 90%: "at least"
    ({"1": (18, 18), "2": (1, 2)}, True, []),  # 95% overall, K = 2 at exactly 50%
    ({"1": (8, 10)}, False, []),  # 80% overall
    ({"1": (10, 10), "2": (9, 10), "3": (0, 1)}, False, ["3"]),  # 19/21 = 90.5%, K = 3 at 0%
])  # fmt: skip
def test_the_coverage_rule_thresholds(by_K, meets, failing):
    got = ps.coverage_rule({k: {"analysed": a, "total": t} for k, (a, t) in by_K.items()})
    assert got["meets"] is meets and got["failing_K"] == failing
    a, t = sum(v[0] for v in by_K.values()), sum(v[1] for v in by_K.values())
    assert got["share"] == pytest.approx(a / t) and got["meets_overall"] is (10 * a >= 9 * t)


def test_an_unidentified_h3_is_reported_when_coverage_made_it_exploratory(work, evalsets):
    """Only the K = 2 pair is skipped, so H3 is exploratory and its fit on K is not identified;
    it is reported as not identified (no rank-deficiency stop) and H2 goes on."""
    _unfinish(work, "S+V4e1.6+D1_0.2", 2)  # P' of (S+D1_0.2, V4e1.6), in bank order
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    c = summ["confirmatory"]
    assert summ["coverage"]["n_analysed"] == 5
    assert c["h3"]["fit"]["rank_deficient"] is True and "not identified" in c["h3"]["note"]
    assert c["h3"]["confirmatory"] is False and set(c["holm"]) == {"H2"}


# H2's power rule on the realised near set ----------------------------------------------------


def test_h2_power_is_recomputed_on_the_realised_near_set(work, evalsets):
    # a = 0.035 on Pp and Qj: at the design's near mix K = 1, 1, 2 the seed-t's 90% half-width
    # at four seeds is 0.0961 R (confirmatory); without the K = 1 near pair (S, V4e1.6) the mix is
    # K = 1, 2 and 0.1030 R (the rule decides on t_{3, 0.95}/sqrt(4) at four seeds).
    power = _power(work, 0.035, 0.035, "power.json")
    assert json.loads(power.read_text())["decision"]["h2_exploratory"] is False
    _unfinish(work, "S+V4e1.6", 0)
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing", "--h2-power", power)
    rec = summ["coverage"]["h2_power_realised"]
    assert rec["computed"] is True
    assert sorted(map(tuple, rec["near_pairs"])) == [("S", "D1_0.2"), ("S+D1_0.2", "V4e1.6")]
    assert rec["power"]["K_mix"] == {"1": 1, "2": 1}
    assert rec["power"]["decision"]["h2_exploratory"] is True
    want = 2.3533634348018264 * t24.prior_exp.h2_seed_term([1, 2], 0.035, 1.0, 4)  # t_{3,0.95} SE
    assert rec["power"]["by_measure"]["Qj"]["half_width"]["0"] == pytest.approx(want, rel=1e-12)
    assert want == pytest.approx(0.1030, abs=5e-5)
    assert rec["power"]["deciding"] == "seed_t"
    assert rec["power"]["n_seeds"] == 4 and rec["power"]["df"] == 3
    h2 = summ["confirmatory"]["h2"]
    assert h2["confirmatory"] is False and "realised near set" in h2["role"]
    assert "realised near set" in h2["role"]
    assert set(h2["by_measure"]) == {"Pp", "Qj", "S"}  # reported in full
    assert "H2" not in summ["confirmatory"]["holm"]
    rc = summ["registered_complete"]["parts"]
    assert rc["H2's status under item 11's power rule (in Holm only if confirmatory)"] is True


def test_the_realised_power_rule_never_promotes_a_demoted_h2(work, evalsets):
    # a = 0.04: exploratory at the design's mix (seed-t at four seeds 0.1098 R), confirmatory at
    # K = 1, 1 (0.0941 R), under t_{3, 0.95} at four seeds.
    power = _power(work, 0.04, 0.04, "power.json")
    assert json.loads(power.read_text())["decision"]["h2_exploratory"] is True
    _unfinish(work, "S+V4e1.6+D1_0.2", 1)  # the K = 2 near pair only
    spec = json.loads(json.dumps(SPEC))
    spec["h2"]["confirmatory"] = False
    summ = t24._ps(work, evalsets, spec, "--skip-missing", "--h2-power", power)
    rec = summ["coverage"]["h2_power_realised"]
    assert rec["power"]["decision"]["h2_exploratory"] is False
    assert "never promotes" in rec["applied"]
    h2 = summ["confirmatory"]["h2"]
    assert h2["confirmatory"] is False and h2["role"] == ps.H2_DEMOTED
    assert "H2" not in summ["confirmatory"]["holm"]


def test_without_a_power_record_the_realised_rule_is_not_computed(work, evalsets):
    _unfinish(work, "S+V4e1.6", 0)
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    rec = summ["coverage"]["h2_power_realised"]
    assert rec["computed"] is False and "--h2-power" in rec["note"]
    assert summ["confirmatory"]["h2"]["confirmatory"] is True  # as the spec says


# H3's singleton offset under --skip-missing ----------------------------------------------------


def test_an_unfinished_singleton_keeps_its_pair_outside_h3_under_skip_missing(work, evalsets):
    """{D1_0.2} is in no pair; H3's singleton offset needs it for (S, D1_0.2). Under
    --skip-missing that pair is complete and analysed but leaves H3's offset fit, listed with the
    reason; without --skip-missing the registered analysis refuses by name."""
    _unfinish(work, "D1_0.2", 1)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC)
    assert "D1_0.2" in str(e.value.code)
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    assert _skipped(summ) == {}
    out = {("+".join(x["S"]), x["j"]): x for x in summ["outside_h3"]}
    assert set(out) == {("S", "D1_0.2")} and "singleton" in out["S", "D1_0.2"]["why"]
    assert summ["coverage"]["n_analysed"] == 6 and summ["coverage"]["n_in_h3"] == 5
    assert summ["confirmatory"]["h3"]["singletons"] == ["S", "V4e1.6", "W"]


# The stated time -------------------------------------------------------------------------------


@pytest.mark.parametrize(("now", "after"), [(BEFORE, False), (AFTER, True)])
def test_the_analysis_time_is_read_against_the_stated_time(work, evalsets, monkeypatch, now,
                                                           after):  # fmt: skip
    monkeypatch.setattr(ps, "_now", lambda: now)
    _unfinish(work, "S+V4e1.6", 0)
    summ = t24._ps(work, evalsets, SPEC, "--skip-missing")
    cov = summ["coverage"]
    assert cov["analysis_time"] == now.isoformat() and cov["at_or_after_stated_time"] is after
    rc = summ["registered_complete"]
    assert rc["registered_analysis"] is False  # other registered parts are missing here
    assert ("before the stated time" in cov["reading"]) is not after


def test_the_registered_reading():
    part = COVERAGE_PART
    full = {"complete": True, "at_or_after_stated_time": False}
    partial_after = {"complete": False, "at_or_after_stated_time": True}
    partial_before = {"complete": False, "at_or_after_stated_time": False}
    assert ps.registered_reading([], full)[0] is True
    ok, text = ps.registered_reading([part], partial_after)
    assert ok is True and "complete pairs" in text and "stated time" in text
    ok, text = ps.registered_reading([part], partial_before)
    assert ok is False and "before the stated time" in text
    seed_part = "seed rule from the seed-correlation check (item 13, --f12)"
    ok, _ = ps.registered_reading([part, seed_part], partial_after)
    assert ok is False
    assert ps.registered_reading([seed_part], full)[0] is False
