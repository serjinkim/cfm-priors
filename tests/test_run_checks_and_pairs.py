"""Run checks and pair handling in scripts/prior_summary.py and scripts/b2_summary.py, on
synthetic data: missing or corrupt run files stop the analysis; a lost singleton run leaves its
pair in H2 and O2 and out of H3's fit only; --b2-status, load_b2's checks, the clean-tree part,
the seed-t records, the Bayes-map readings, and the conclusions when a run collapsed.
"""

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from cpfn.eval import prior_exp
from cpfn.utils import run_meta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24

BEFORE_H4_CUTOFF = t24.BEFORE_H4_CUTOFF

ps, b2s = t24.ps, t24.b2s
SPEC = {k: v for k, v in t24.SPEC.items() if k != "h4"}  # Holm over {H2, H3}
SEED_T = {**SPEC, "inference": "seed_t"}
SEED_T_H4 = {**t24.SPEC, "inference": "seed_t"}
AFTER = datetime.fromisoformat("2026-12-02T12:01:00-05:00")  # after B1's cutoff
BEFORE = datetime.fromisoformat("2026-12-02T11:59:00-05:00")
NAMED_PART = "named descriptive contrast (item 4)"
H4_PART = "H4 from B2's runs (b2_summary.py)"
TAIL = (105000, 107500, 109375)
REPO = Path(__file__).resolve().parents[1]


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
    """tests/test_b2_h4_and_family_term.py's six-pair design with every B1 and B2 run finished."""
    root = tmp_path_factory.mktemp("runchecks")
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    cells = t24.write_b2_configs(root / "configs" / "b2")
    t24.write_b2_runs(root / "runs", evalsets, cells)
    t24._ci_csv(root / "ci.csv")
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


@pytest.fixture
def b2work(work, evalsets):
    (work.parent / "sets_link").symlink_to(evalsets)
    return work


def _rd(work, prior, s):
    return work / "runs" / "b1" / prior / f"seed{s}"


def _unfinish(work, prior, *seeds):
    for s in seeds:
        (_rd(work, prior, s) / "eval_summary.json").unlink()


def _make_unstable(work, prior, *seeds):
    for s in seeds:
        p = _rd(work, prior, s) / "eval_summary.json"
        d = json.loads(p.read_text())
        d["eval"]["stratified"]["ratio"] = 2.0
        p.write_text(json.dumps(d))


def _pairs(summ):
    return {("+".join(p["features"]["S"]), p["features"]["j"]) for p in summ["pairs"]}


# A missing prediction file of a finished run -----------------------------------------------------


@pytest.mark.parametrize("skip", [False, True])
def test_a_missing_prediction_of_a_finished_run_stops_the_analysis(work, evalsets, skip):
    f = _rd(work, "S+V4e1.6", 1) / "curve" / f"pred_fam_V4e1.6_step{TAIL[1]}.npy"
    f.unlink()
    extra = ("--skip-missing",) if skip else ()
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC, *extra)
    msg = str(e.value.code)
    assert "run check failed" in msg and "S+V4e1.6/seed1" in msg and f.name in msg


def test_an_unreadable_final_prediction_stops_the_analysis(work, evalsets):
    f = _rd(work, "S", 2) / "pred_fam_S.npy"
    f.write_bytes(b"not a numpy file")
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, {**SPEC, "network_outcome": {"kind": "final"}}, "--skip-missing",
                "--outcome", "final")  # fmt: skip
    msg = str(e.value.code)
    assert "run check failed" in msg and "S/seed2" in msg and "pred_fam_S.npy" in msg


# Corrupt run files ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["eval_summary.json", "config.json", "meta.json"])
def test_a_corrupt_run_file_is_a_run_check_failure(work, evalsets, name):
    (_rd(work, "W+S", 0) / name).write_text("{not json")
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC, "--skip-missing")
    msg = str(e.value.code)
    assert "run check failed" in msg and "W+S/seed0" in msg and name in msg


def test_a_corrupt_eval_curve_is_a_run_check_failure(work, evalsets):
    p = _rd(work, "W+S", 3) / "eval_curve.jsonl"
    p.write_text(p.read_text() + "{broken\n")
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC)
    msg = str(e.value.code)
    assert "run check failed" in msg and "W+S/seed3" in msg and "eval_curve.jsonl" in msg


def test_a_missing_eval_key_is_a_run_check_failure(work, evalsets):
    p = _rd(work, "S", 1) / "eval_summary.json"
    d = json.loads(p.read_text())
    del d["eval"]["fam_V4e1.6"]
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SPEC)
    msg = str(e.value.code)
    assert "run check failed" in msg and "S/seed1" in msg and "fam_V4e1.6" in msg
    assert "eval_summary.json" in msg


# A lost singleton run in the sensitivity analyses ----------------------------------------------


def test_a_lost_singleton_run_leaves_h2_and_o2_in_the_sensitivity_analysis(work, evalsets):
    """{D1_0.2} is no pair's arm, only the singleton of (S, D1_0.2), a near pair. Its seed 1 is
    unstable: in rule 1.4's sensitivity analysis seed 1's H2 statistic keeps (S, D1_0.2); only
    seed 1's H3 fit leaves it out."""
    _make_unstable(work, "D1_0.2", 1)
    summ = t24._ps(work, evalsets, SEED_T)
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_runs"] == ["D1_0.2/seed1"] and sens["excluded_pairs"] == []
    c = sens["confirmatory"]
    q = c["h2"]["seed_t"]["by_measure"]["Qj"]
    assert q["n_pairs_per_seed"] == {"0": 3, "1": 3, "2": 3, "3": 3}
    assert c["seed_t"]["pairs_per_seed"] == {"0": 6, "1": 6, "2": 6, "3": 6}
    assert c["h3"]["seed_t"]["n_pairs_per_seed"] == {"0": 6, "1": 5, "2": 6, "3": 6}


def test_a_singleton_without_runs_leaves_h2_and_o2_in_the_sensitivity_analysis(work, evalsets):
    """Every run of {D1_0.2} unstable: the pair (S, D1_0.2) stays in the sensitivity analysis'
    joint bootstrap, H2 and O2, and leaves H3's offset fit (listed)."""
    _make_unstable(work, "D1_0.2", *t24.B1_SEEDS)
    summ = t24._ps(work, evalsets, SEED_T)
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_pairs"] == []
    assert sens["excluded_from_h3_only"] == [["S", "D1_0.2"]]
    assert len(sens["joint"]["pairs"]) == 6
    c = sens["confirmatory"]
    assert sorted(map(tuple, c["h2"]["near_pairs"])) == sorted(t24.NEAR)
    assert c["estimates"]["O2"]["fit"]["n"] == 6
    # H3's coverage rule is re-applied here: 5 of 6 design pairs in H3's fit (< 90%), so H3 is
    # not computable (coverage) in this analysis (tests/test_sensitivity_coverage.py)
    assert c["h3"]["n_pairs"] == 5 and "D1_0.2" not in c["h3"]["singletons"]
    assert c["h3"]["computed"] is False and sens["h3_coverage"]["n_in_h3"] == 5


# An incomplete singleton under --skip-missing ----------------------------------------------------


def test_an_unfinished_singleton_keeps_its_pair_in_h2_and_o2(work, evalsets, monkeypatch):
    monkeypatch.setattr(ps, "_now", lambda: AFTER)
    _unfinish(work, "D1_0.2", 1)
    summ = t24._ps(work, evalsets, SEED_T, "--skip-missing")
    assert ("S", "D1_0.2") in _pairs(summ) and summ["skipped"] == []
    out = {("+".join(x["S"]), x["j"]): x for x in summ["outside_h3"]}
    assert set(out) == {("S", "D1_0.2")} and "D1_0.2" in out["S", "D1_0.2"]["why"]
    c = summ["confirmatory"]
    assert sorted(map(tuple, c["h2"]["near_pairs"])) == sorted(t24.NEAR)
    assert c["estimates"]["O2"]["fit"]["n"] == 6
    assert c["h3"]["fit"]["n"] == 5 and c["h3"]["singletons"] == ["S", "V4e1.6", "W"]
    assert c["h3"]["seed_t"]["n_pairs_per_seed"] == {str(s): 5 for s in t24.B1_SEEDS}
    cov = summ["coverage"]
    assert cov["n_analysed"] == 6 and cov["n_in_h3"] == 5 and cov["complete"] is False
    assert cov["by_K"]["1"]["in_h3"] == 4 and cov["by_K"]["1"]["outside_h3"] == ["S + D1_0.2"]
    h3 = cov["h3"]
    assert h3["share"] == pytest.approx(5 / 6) and h3["meets"] is False
    assert "pairs in H3's singleton-offset fit" in h3["counted_on"]
    assert c["h3"]["confirmatory"] is False  # 5 of 6 < 90%
    # the realised power rule reads the analysed pairs: every pair is analysed here
    assert cov["unfinished_runs"] == ["D1_0.2/seed1"]


def test_without_skip_missing_an_unfinished_singleton_still_stops(work, evalsets):
    _unfinish(work, "D1_0.2", 1)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T)
    assert "D1_0.2" in str(e.value.code)


# The named contrast under an incomplete B1 ---------------------------------------------------


@pytest.mark.parametrize(("now", "ok"), [(AFTER, True), (BEFORE, False)])
def test_a_named_pair_skipped_as_incomplete_satisfies_the_named_part(work, evalsets, monkeypatch,
                                                                     now, ok):  # fmt: skip
    monkeypatch.setattr(ps, "_now", lambda: now)
    _unfinish(work, "S+V4e1.6", 1)  # P' of both named pairs
    summ = t24._ps(work, evalsets, SEED_T, "--skip-missing")
    nc = summ["descriptive"]["named_contrast"]
    assert nc["status"].startswith("not computed")
    assert sorted(nc["skipped_incomplete"]) == [["S", "V4e1.6"], ["V4e1.6", "S"]]
    rc = summ["registered_complete"]
    assert rc["parts"][NAMED_PART] is ok
    if ok:
        assert any("named" in n and "coverage rule" in n for n in rc["notes"])


def test_a_named_pair_not_analysed_for_another_reason_still_fails_the_part():
    summ = {
        "descriptive": {"named_contrast": {"status": "not computed: S + V4e1.6 not analysed"}},
        "coverage": {"complete": False, "at_or_after_stated_time": True},
    }
    assert ps.registered_complete(SEED_T, summ)["parts"][NAMED_PART] is False


# --b2-status when B2 never finished --------------------------------------------------------------


def _status(b2work, *, remove=True, late=True, written=None):
    run = b2work / "runs" / "b2" / "W_add_S" / "rep" / "seed1"
    if remove:
        shutil.rmtree(run)
    if late:
        p = b2work / "runs" / "b2" / "S_add_D1_0.2" / "orc" / "seed2" / "eval_summary.json"
        os.utime(p, (t24.AFTER, t24.AFTER))
    st = t24._b2(b2work, "--status-only")
    path = b2work / "b2out" / "b2_status.json"
    if written:
        rec = json.loads(path.read_text())
        rec["written_at"] = written
        path.write_text(json.dumps(rec))
        st = rec
    return st, path


def test_b2_status_makes_h4_not_computable_and_holm_over_h2_h3(b2work, evalsets):
    st, path = _status(b2work)
    assert st["final"] is True and st["deadline"]["missing"] == ["b2/W_add_S/rep/seed1"]
    summ = t24._ps(b2work, evalsets, SEED_T_H4, "--b2-status", path)
    c = summ["confirmatory"]
    h4 = c["h4"]
    assert h4["confirmatory"] is False and h4["computed"] is False
    assert h4["role"] == ("not computable: B2 incomplete at the cutoff (deadline missed); "
                          "exploratory, outside Holm")  # fmt: skip
    assert set(c["holm"]) == {"H2", "H3"}
    assert summ["registered_complete"]["parts"][H4_PART] is True
    assert summ["b2_input"]["kind"] == "b2_status"
    assert summ["b2_input"]["sha256"] == run_meta.sha256_file(path)
    # the sensitivity analyses name H4 as not computable too
    assert summ["sensitivity_excluding_unstable"].get("confirmatory") is None or (
        summ["sensitivity_excluding_unstable"]["confirmatory"]["h4"]["confirmatory"] is False
    )


def test_b2_status_written_before_the_cutoff_is_refused_unless_final(b2work, evalsets, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff
    st, path = _status(b2work, late=False)  # missing only, written now (before the cutoff)
    assert st["final"] is False
    with pytest.raises(SystemExit) as e:
        t24._ps(b2work, evalsets, SEED_T_H4, "--b2-status", path)
    assert "final" in str(e.value.code)


def test_b2_status_of_a_complete_b2_is_refused(b2work, evalsets):
    st, path = _status(b2work, remove=False, late=True)  # late only: b2_summary.py can run
    assert st["final"] is True and st["deadline"]["missing"] == []
    with pytest.raises(SystemExit) as e:
        t24._ps(b2work, evalsets, SEED_T_H4, "--b2-status", path)
    assert "--b2-summary" in str(e.value.code)


def test_b2_status_and_b2_summary_together_are_refused(b2work, evalsets):
    _, path = _status(b2work)
    with pytest.raises(SystemExit) as e:
        t24._ps(b2work, evalsets, SEED_T_H4, "--b2-status", path, "--b2-summary", path)
    assert "--b2-status" in str(e.value.code) and "--b2-summary" in str(e.value.code)


# load_b2's further checks --------------------------------------------------------------------


@pytest.mark.parametrize(("change", "match"), [
    ({"h4": {"confirmatory": False}}, "confirmatory"),
    ({"n_boot": 40}, "n_boot"),
    ({"deadline_record": None}, "deadline_record"),
    ({"deadline_record": {"written_at": None}}, "deadline_record"),
    ({"deadline": {"confirmatory": False, "late": []}, "h4": {"confirmatory": False},
      "deadline_record": {"path": "x", "written_at": "2026-11-30T09:00:00-05:00",
                          "sha256": "0"}}, "final"),
    ({"h4": {"ci_by_kind": {"joint": [0.4, 0.9]}}}, "ci"),
])  # fmt: skip
def test_load_b2_refuses_an_inconsistent_b2_summary(work, change, match):
    path = t24._b2_record(work, **change)
    with pytest.raises(SystemExit) as e:
        ps.load_b2(path, t24.SPEC)
    assert match in str(e.value.code)


# A registered analysis only from a clean tree ----------------------------------------------------

CLEAN_PART = ps.CLEAN_PART


@pytest.mark.parametrize(("git", "b2git", "testing", "ok"), [
    ({"dirty": False, "allow_dirty": False}, {"dirty": False, "allow_dirty": False}, False, True),
    ({"dirty": True, "allow_dirty": True}, {"dirty": False, "allow_dirty": False}, False, False),
    ({"dirty": False, "allow_dirty": True}, {"dirty": False, "allow_dirty": False}, False, False),
    ({"dirty": False, "allow_dirty": False}, {"dirty": True, "allow_dirty": True}, False, False),
    ({"dirty": False, "allow_dirty": False}, None, False, True),
    ({"dirty": True, "allow_dirty": True}, {"dirty": True, "allow_dirty": True}, True, True),
])  # fmt: skip
def test_registered_complete_asks_for_a_clean_tree(git, b2git, testing, ok):
    summ = {"git": git, "testing_dirty_ok": testing}
    if b2git is not None:
        summ["b2_input"] = {"git": b2git}
    assert ps.registered_complete(SEED_T, summ)["parts"][CLEAN_PART] is ok


def test_testing_dirty_ok_is_hidden_and_recorded(work, evalsets, capsys):
    with pytest.raises(SystemExit):
        ps.main(["--help"])
    assert "testing-dirty-ok" not in capsys.readouterr().out
    summ = t24._ps(work, evalsets, SEED_T, "--testing-dirty-ok")
    assert summ["testing_dirty_ok"] is True
    assert summ["registered_complete"]["parts"][CLEAN_PART] is True
    summ = t24._ps(work, evalsets, SEED_T)
    assert summ["testing_dirty_ok"] is False
    assert summ["registered_complete"]["parts"][CLEAN_PART] is False  # --allow-dirty


# The B2 input's path and SHA-256 -------------------------------------------------------------


def test_the_b2_summary_read_is_recorded_with_its_sha256(b2work, evalsets):
    t24._b2(b2work)
    path = b2work / "b2out" / "b2_summary.json"
    summ = t24._ps(b2work, evalsets, SEED_T_H4, "--b2-summary", path)
    rec = summ["b2_input"]
    assert rec["path"] == str(path) and rec["kind"] == "b2_summary"
    assert rec["sha256"] == run_meta.sha256_file(path)
    assert rec["git"]["allow_dirty"] is True


# The seed-t records --------------------------------------------------------------------------


def _toy_inputs():
    """Two pairs on four family sets: ({a}, b) scores a and b, ({a}, c) scores a and c; two
    seeds per arm (rows 0, 1)."""
    rng = np.random.default_rng(3)
    N = 50

    def per_set(keys):
        out = {}
        for k in keys:
            tau = rng.normal(size=N)
            out[k] = {"tau": tau, "f_P": tau + 0.1 * rng.normal(size=N),
                      "f_Pp": tau + 0.05 * rng.normal(size=N),
                      "f_Q": tau + 0.04 * rng.normal(size=N),
                      "net_P": tau + 0.2 * rng.normal(size=(2, N)),
                      "net_Pp": tau + 0.15 * rng.normal(size=(2, N))}  # fmt: skip
        return out

    a = per_set(["a"])["a"]
    sets_b, sets_c = per_set(["b"]), per_set(["c"])
    pairs = []
    for j, extra in (("b", sets_b), ("c", sets_c)):
        ps_ = {"a": {**a}, j: extra[j]}
        pairs.append({"S": ("a",), "j": j, "per_set": ps_,
                      "measures": {"Pp": ([("a", 0.5), (j, 0.5)], "Pp"), "Qj": ([(j, 1.0)], "own"),
                                   "S": ([("a", 1.0)], "own")},
                      "seeds": {"P": [0, 1], "Pp": [0, 1]},
                      "groups": {"P": "a", "Pp": f"a+{j}"}})  # fmt: skip
    return pairs


def test_the_seed_t_task_draws_are_shared_across_seeds_when_a_pair_drops():
    """A pair dropped for seed 0 alone (its P' run of seed 0 removed): seed 0's and seed 1's
    task-only draws use the same task indices per family set, so the Bayes-only delta_B draws of
    the kept pair are identical for both seeds."""
    pairs = _toy_inputs()
    dropped = {"a+c": {0}}
    k0, J0 = ps.per_seed_joint(pairs, None, 0, 200, 0, dropped)
    k1, J1 = ps.per_seed_joint(pairs, None, 1, 200, 0, dropped)
    assert k0 == [0] and k1 == [0, 1]
    assert J0["families"] == J1["families"] == ["a", "b", "c"]
    for m in ("Pp", "Qj", "S"):
        np.testing.assert_array_equal(J0["pairs"][0]["joint"][m]["delta_B"],
                                      J1["pairs"][0]["joint"][m]["delta_B"])  # fmt: skip


def test_b2_seed_t_shares_task_draws_when_a_pair_drops():
    pairs = _toy_inputs()
    for p in pairs:
        p["measures"] = {"Qj": p["measures"]["Qj"]}
    st = b2s.h4_seed_t(pairs, [0, 1], 100, 0, dropped={"a+c": {0}})
    assert st["task_draws_shared_across_seeds"] is True


def test_the_seed_t_records_the_df_used_and_every_seeds_rank(work, evalsets):
    """With a seed left without a near pair the df recorded is the one used; H3's seed-t records
    each seed's rank."""
    _make_unstable(work, "S+V4e1.6", 1)
    _make_unstable(work, "S", 1)
    _make_unstable(work, "S+D1_0.2", 1)
    summ = t24._ps(work, evalsets, SEED_T)
    sens = summ["sensitivity_excluding_unstable"]["confirmatory"]
    h2 = sens["h2"]["seed_t"]
    assert h2["by_measure"]["Qj"]["n_pairs_per_seed"]["1"] == 0
    assert h2["df"] == 2 and h2["by_measure"]["Qj"]["df"] == 2
    assert sens["seed_t"]["df_registered"] == 3
    h3 = summ["confirmatory"]["h3"]["seed_t"]
    assert set(h3["rank_by_seed"]) == {"0", "1", "2", "3"} and h3["rank_deficient_seeds"] == []


def test_h4_records_the_mean_of_per_seed_r_as_its_point(b2work, evalsets):
    t24._b2(b2work)
    summ = t24._ps(b2work, evalsets, SEED_T_H4, "--b2-summary",
                   b2work / "b2out" / "b2_summary.json")  # fmt: skip
    h4 = summ["confirmatory"]["h4"]
    assert h4["point"] == h4["seed_t"]["point"]
    assert "mean of the per-seed r" in h4["point_role"] and "pooled" in h4["r_role"]


# A complete B1 and the stated time -----------------------------------------------------------


def test_a_complete_b1_records_that_the_stated_time_does_not_apply(work, evalsets):
    cov = t24._ps(work, evalsets, SEED_T)["coverage"]
    assert cov["complete"] is True and cov["stated_time_applies"] is False
    assert "does not apply" in cov["stated_time_reading"]


# The Bayes-map readings on P' and S ----------------------------------------------------------


def test_the_bayes_map_readings_on_p_prime_and_s(work, evalsets):
    summ = t24._ps(work, evalsets, SEED_T)
    bm = summ["descriptive"]["bayes_map"]
    assert set(bm["by_measure"]) == {"Pp", "S"} and "Spearman" in bm["rule"]
    for m in ("Pp", "S"):
        dN = [p[m]["delta_N"] for p in summ["pairs"]]
        dB = [p[m]["delta_B"] for p in summ["pairs"]]
        g = [p[m]["gap_over_unit"] for p in summ["pairs"]]
        r = bm["by_measure"][m]
        assert r["n_pairs"] == 6
        assert r["spearman"] == pytest.approx(spearmanr(dN, dB).statistic, rel=1e-12)
        assert r["n_abs_gap_below"] == sum(abs(x) < 0.1 for x in g)
        assert r["share_abs_gap_below"] == pytest.approx(r["n_abs_gap_below"] / 6)
    assert prior_exp.H2_MARGIN == bm["threshold"]


# Reading the conclusions when a run collapsed (line41_block) -----------------------------------

L41_PAIRS = [{"features": {"S": ["S"], "j": "V4e1.6"}, "runs": {"P": "S", "Pp": "S+V4e1.6"}},
             {"features": {"S": ["W"], "j": "S"}, "runs": {"P": "W", "Pp": "W+S"}}]  # fmt: skip


def _l41(collapsed=(), sens_p=None, h2_conf=True, h4=None, b2=None, collapse=True):
    """A summary as prior_summary.py writes it, for line41_block: (S, V4e1.6) is H2's near pair,
    both pairs are in H3's fit; main Holm: H2 0.01, H3 0.02 (both rejected)."""
    pv = {"H2": 0.01, "H3": 0.02} if h2_conf else {"H3": 0.02}
    conf = {"h2": {"near_pairs": [["S", "V4e1.6"]], "confirmatory": h2_conf, "p": 0.01},
            "h3": {"family_term": "singleton", "singletons": ["S", "V4e1.6"], "confirmatory": True,
                   "p": 0.02}}  # fmt: skip
    if h4 is not None:
        conf["h4"] = h4
        if h4.get("confirmatory"):
            pv["H4"] = h4["p"]
    conf["holm"] = ps.stats.holm(pv)
    summ = {"pairs": L41_PAIRS, "confirmatory": conf}
    if collapse:
        summ["collapse"] = {"runs": [{"run": r} for r in collapsed]}
        sa = {} if sens_p is None else {"confirmatory": {"holm": ps.stats.holm(sens_p)}}
        summ[ps.SENS_COLLAPSED] = sa
    return ps.line41_block(summ, b2)["by_hypothesis"]


def test_line41_no_collapsed_run_keeps_the_registered_reading():
    by = _l41()
    assert by["H2"]["case"] == by["H3"]["case"] == "no_collapsed_run"
    assert by["H2"]["main_conclusion"] == "equivalent" and by["H3"]["main_conclusion"] == "rejected"


def test_line41_counts_only_the_runs_that_enter_the_hypothesis():
    by = _l41(["W+S/seed1"], sens_p={"H2": 0.01, "H3": 0.02})
    assert by["H2"]["counted_collapsed_runs"] == [] and by["H2"]["case"] == "no_collapsed_run"
    assert by["H3"]["counted_collapsed_runs"] == ["W+S/seed1"]
    # the singleton {V4e1.6} enters H3's offset fit, not H2's near pair
    by = _l41(["V4e1.6/seed0"], sens_p={"H2": 0.01, "H3": 0.02})
    assert by["H2"]["counted_collapsed_runs"] == []
    assert by["H3"]["counted_collapsed_runs"] == ["V4e1.6/seed0"]


def test_line41_robust_when_a_agrees_and_withheld_otherwise():
    by = _l41(["W+S/seed1", "S+V4e1.6/seed2"], sens_p={"H2": 0.01, "H3": 0.02})
    assert by["H2"]["case"] == by["H3"]["case"] == "robust"
    assert by["H3"]["sensitivity_a_conclusion"] == "rejected"
    assert by["H3"]["holm_in_a"]["p_holm"] == pytest.approx(0.02)
    by = _l41(["W+S/seed1", "S+V4e1.6/seed2"], sens_p={"H2": 0.01, "H3": 0.5})
    assert by["H2"]["case"] == "robust" and by["H3"]["case"] == "withheld"
    assert by["H3"]["sensitivity_a_conclusion"] == "not rejected"
    # Holm inside (a) over the same family: H2 at 0.03 with H3 at 0.5 is adjusted to 0.06
    by = _l41(["S+V4e1.6/seed2"], sens_p={"H2": 0.03, "H3": 0.5})
    assert by["H2"]["holm_in_a"]["p_holm"] == pytest.approx(0.06)
    assert by["H2"]["case"] == "withheld"


def test_line41_withheld_when_a_cannot_compute_the_hypothesis():
    by = _l41(["W+S/seed1"], sens_p=None)
    assert by["H3"]["case"] == "withheld" and by["H3"]["sensitivity_a_conclusion"] is None
    by = _l41(["W+S/seed1"], sens_p={"H2": 0.01})  # H3 not in (a)'s Holm (not identified)
    assert by["H3"]["case"] == "withheld"


def test_line41_exploratory_hypotheses_and_h4():
    by = _l41(["S+V4e1.6/seed1"], sens_p={"H3": 0.02}, h2_conf=False)
    assert by["H2"]["case"] == "exploratory"
    # H4 after a missed deadline (or --b2-status): exploratory
    by = _l41(h4={"confirmatory": False, "p": 0.2},
              b2={"kind": "b2_summary", "collapse": {"runs": []}})  # fmt: skip
    assert by["H4"]["case"] == "exploratory"
    # H4 confirmatory: B2's rep and acc runs count, orc runs do not
    b2 = {"kind": "b2_summary", "collapse": {"runs": [{"run": "b2/W_add_S/orc/seed0"}]}}
    sens = {"H2": 0.01, "H3": 0.02, "H4": 0.01}
    by = _l41(h4={"confirmatory": True, "p": 0.01}, b2=b2, sens_p=sens)
    assert by["H4"]["case"] == "no_collapsed_run"
    b2["collapse"]["runs"].append({"run": "b2/W_add_S/acc/seed2"})
    by = _l41(h4={"confirmatory": True, "p": 0.01}, b2=b2, sens_p={**sens, "H4": 0.3})
    assert by["H4"]["counted_collapsed_runs"] == ["b2/W_add_S/acc/seed2"]
    assert by["H4"]["case"] == "withheld"


def test_line41_without_the_collapse_block_is_not_assessed():
    by = _l41(collapse=False)
    assert by["H2"]["case"] == by["H3"]["case"] == "not_assessed"


def test_line41_block_in_prior_summary_with_a_collapsed_run(work, evalsets):
    ref = t24._collapse_ref(work, evalsets)
    R0 = json.loads(ref.read_text())["sets"]["fam_S"]["R0"]
    path = _rd(work, "W+S", 2) / "eval_curve.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        if r["evalset"] == "fam_S":
            r["R_net"] = R0 * 1.004
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summ = t24._ps(work, evalsets, SEED_T, "--collapse-ref", ref)
    by = summ["confirmatory"]["line41"]["by_hypothesis"]
    assert "beside the collapse diagnostic" in summ["confirmatory"]["line41"]["rule"]
    assert by["H2"]["case"] == "no_collapsed_run" and by["H2"]["counted_collapsed_runs"] == []
    assert by["H3"]["counted_collapsed_runs"] == ["W+S/seed2"]
    want = ("robust" if by["H3"]["sensitivity_a_conclusion"] == by["H3"]["main_conclusion"]
            else "withheld")  # fmt: skip
    assert by["H3"]["case"] == want
