"""B2's full analysis stopping on a check only it makes, on synthetic data.

If scripts/b2_summary.py stops on a check the cutoff record b2_status.json does not list (eval set
SHA-256s, the tail's curve points, prediction files), it writes b2_full_failure.json; B1's
analysis proceeds on --b2-status with --b2-failure, and H4 is not computable (exploratory).
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24
from test_sensitivity_coverage import (
    SEED_T_H4,
    _fail_check,
    _late,
    _mr,
    _status,
    evalsets,
    pristine,
    work,
)

ps, b2s = t24.ps, t24.b2s
H4_PART = "H4 from B2's runs (b2_summary.py)"
RUN = "b2/W_add_S/rep/seed0"
FAIL = "b2_full_failure.json"
__all__ = ["evalsets", "pristine", "work"]  # the fixtures, imported


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rd(work, run=RUN):
    return work / "runs" / run


def _drop_pred(work, run=RUN, k="S"):
    """Delete the run's tail prediction of fam_k at its final curve step."""
    rd = _rd(work, run)
    last = max(
        int(f.stem.rsplit("step", 1)[1]) for f in (rd / "curve").glob(f"pred_fam_{k}_step*.npy")
    )
    (rd / "curve" / f"pred_fam_{k}_step{last}.npy").unlink()


def _bad_sha(work, run=RUN, k="S"):
    """eval_summary.json records another SHA-256 for fam_k (its modification time kept)."""
    p = _rd(work, run) / "eval_summary.json"
    st = p.stat()
    d = json.loads(p.read_text())
    d["eval"][f"fam_{k}"]["evalset_sha256"] = "0" * 64
    p.write_text(json.dumps(d))
    os.utime(p, (st.st_atime, st.st_mtime))


def _fullfail(work):
    """The deadline record of a complete B2 (every check passed), then the full analysis, which
    must stop; (status path, failure record, the stop message)."""
    st, path = _status(work)
    assert st["final"] is True and st["deadline"]["failed_checks"] == []
    assert st["deadline"]["missing"] == st["deadline"]["incomplete"] == []
    with pytest.raises(SystemExit) as e:
        t24._b2(work, "--status", path)
    assert e.value.code not in (0, None)
    fpath = work / "b2out" / FAIL
    assert fpath.exists()
    return path, json.loads(fpath.read_text()), str(e.value.code)


# b2_summary.py: the failure record ---------------------------------------------------------------


def test_a_missing_prediction_file_writes_the_failure_record(work, capsys):
    _drop_pred(work)
    path, rec, msg = _fullfail(work)
    assert rec["kind"] == "b2_full_failure"
    assert rec["message"] == msg and "cannot be read" in msg
    assert rec["run"] == RUN and rec["check"] == "prediction file"
    assert rec["status_record"]["sha256"] == _sha(path)
    assert rec["status_record"]["written_at"] == json.loads(path.read_text())["written_at"]
    assert rec["written_at"] and "commit" in rec["git"] and "dirty" in rec["git"]
    assert rec["pairs"] == json.loads(path.read_text())["pairs"]
    assert not (work / "b2out" / "b2_summary.json").exists()
    assert FAIL in capsys.readouterr().err


def test_an_eval_set_sha_against_the_pool_manifest_writes_the_failure_record(work):
    _bad_sha(work)
    _, rec, msg = _fullfail(work)
    assert rec["run"] == RUN and "SHA-256" in rec["check"] and "pool manifest" in rec["check"]
    assert "differs from the manifest" in msg


def test_the_tails_curve_points_write_the_failure_record(work):
    (_rd(work) / "eval_curve.jsonl").unlink()
    _, rec, msg = _fullfail(work)
    assert rec["run"] == RUN and "curve" in rec["check"]
    assert "the curve of fam_" in msg


def test_a_failure_removes_a_stale_summary_and_a_summary_a_stale_failure(work):
    _, path = _status(work)
    t24._b2(work, "--status", path)
    summ = work / "b2out" / "b2_summary.json"
    assert summ.exists()
    old = _sha(summ)
    _drop_pred(work)
    with pytest.raises(SystemExit):
        t24._b2(work, "--status", path)
    assert not summ.exists()
    rec = json.loads((work / "b2out" / FAIL).read_text())
    assert rec["removed_summary"]["sha256"] == old


def test_a_summary_after_a_failure_removes_the_failure_record(work):
    _, path = _status(work)
    rd = _rd(work)
    keep = max(
        (rd / "curve").glob("pred_fam_S_step*.npy"), key=lambda f: int(f.stem.rsplit("step", 1)[1])
    )  # the final curve step
    data = keep.read_bytes()
    keep.unlink()
    with pytest.raises(SystemExit):
        t24._b2(work, "--status", path)
    fsha = _sha(work / "b2out" / FAIL)
    keep.write_bytes(data)
    out = t24._b2(work, "--status", path)
    assert not (work / "b2out" / FAIL).exists()
    assert out["removed_full_failure"]["sha256"] == fsha


def test_status_level_failures_write_no_failure_record(work):
    _fail_check(work)  # a status-level run check: the record lists it
    _late(work)
    _, path = _status(work)
    t24._b2(work, "--status", path)
    assert not (work / "b2out" / FAIL).exists()


# prior_summary.py --b2-status with --b2-failure --------------------------------------------------


def test_b2_status_with_the_failure_record_makes_h4_not_computable(work, evalsets):
    _drop_pred(work)
    path, _, msg = _fullfail(work)
    fpath = work / "b2out" / FAIL
    summ = t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path, "--b2-failure", fpath)
    c = summ["confirmatory"]
    h4 = c["h4"]
    assert h4["computed"] is False and h4["confirmatory"] is False
    assert h4["role"] == (f"not computable: B2's full analysis stopped ({msg}); exploratory, "
                          "outside Holm")  # fmt: skip
    assert h4["full_failure"]["sha256"] == _sha(fpath)
    assert h4["full_failure"]["message"] == msg and h4["full_failure"]["run"] == RUN
    assert h4["full_failure"]["check"] == "prediction file"
    assert h4["failed_runs"] == []
    assert set(c["holm"]) == {"H2", "H3"}
    assert summ["registered_complete"]["parts"][H4_PART] is True
    assert summ["b2_input"]["kind"] == "b2_status" and summ["b2_input"]["sha256"] == _sha(path)
    assert summ["b2_input"]["full_failure"]["sha256"] == _sha(fpath)
    assert c["line41"]["by_hypothesis"]["H4"]["case"] == "exploratory"
    sens = summ["sensitivity_excluding_unstable"]
    assert "full analysis stopped" in sens["b2_h4_record"]


def test_b2_status_of_a_complete_b2_without_the_failure_record_is_still_refused(work, evalsets):
    _drop_pred(work)
    path, _, _ = _fullfail(work)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path)
    assert "--b2-summary" in str(e.value.code) and "--b2-failure" in str(e.value.code)


def test_the_failure_record_of_another_status_record_is_refused(work, evalsets):
    _drop_pred(work)
    path, _, _ = _fullfail(work)
    fpath = work / "b2out" / FAIL
    d = json.loads(path.read_text())
    d["note"] = "rewritten"
    path.write_text(json.dumps(d))  # the status record is no longer the one the failure names
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path, "--b2-failure", fpath)
    assert "SHA-256" in str(e.value.code)


def test_the_failure_record_without_b2_status_or_with_b2_summary_is_refused(work, evalsets):
    _drop_pred(work)
    path, _, _ = _fullfail(work)
    fpath = work / "b2out" / FAIL
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-failure", fpath)
    assert "--b2-status" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, SEED_T_H4, "--b2-summary", path, "--b2-failure", fpath)
    assert "--b2-summary" in str(e.value.code)


def test_the_failure_record_with_a_record_of_unfinished_or_failed_runs_is_refused(work, evalsets):
    _drop_pred(work)
    _fullfail(work)
    fpath = work / "b2out" / FAIL
    _fail_check(work)
    _late(work)
    _, path = _status(work)  # now a record with a failed run: the full analysis never reached
    with pytest.raises(SystemExit) as e:  # a full-analysis check
        t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path, "--b2-failure", fpath)
    assert "--b2-failure" in str(e.value.code)


def test_the_failure_record_is_checked(work):
    _drop_pred(work)
    path, rec, _ = _fullfail(work)
    fpath = work / "b2out" / FAIL
    sha = _sha(path)
    ok = ps.load_b2_failure(fpath, sha, allow_dirty=True)
    assert ok["sha256"] == _sha(fpath) and ok["run"] == RUN
    for change in ({"kind": "other"}, {"message": ""}, {"status_record": {}},
                   {"git": {"commit": "x", "dirty": True, "allow_dirty": False}}):  # fmt: skip
        bad = work / "bad.json"
        bad.write_text(json.dumps({**rec, **change}))
        with pytest.raises(SystemExit):
            ps.load_b2_failure(bad, sha, allow_dirty=False)
    # the clean-tree part reads the failure record's tree too
    assert ps.clean_tree({"git": {"dirty": False, "allow_dirty": False},
                          "b2_input": {"git": {"dirty": False, "allow_dirty": False},
                                       "full_failure": {"git": {"dirty": True,
                                                                "allow_dirty": False}}}}) is False  # fmt: skip


# the report ---------------------------------------------------------------------------------------


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_the_report_shows_the_full_analysis_failure(work, evalsets, tmp_path):
    _drop_pred(work)
    path, _, _ = _fullfail(work)
    t24._ps(work, evalsets, SEED_T_H4, "--b2-status", path, "--b2-failure", work / "b2out" / FAIL)
    out = tmp_path / "rep"
    _mr().main(["--out", str(out), "--b1", str(work / "out" / "prior_summary.json"),
                "--b2", str(path)])  # fmt: skip
    tex = (out / "b1_h4.tex").read_text()
    assert "full analysis stopped" in tex and "prediction file" in tex
    (row,) = _csv(out / "b1_h4.csv")
    assert row["full_failure_check"] == "prediction file" and row["full_failure_run"] == RUN
    dl = (out / "b2_deadline.tex").read_text()
    assert "full analysis stopped" in dl and "prediction file" in dl
    rows = {r["quantity"]: r["value"] for r in _csv(out / "b2_deadline.csv")}
    assert rows["full analysis stopped"].startswith("prediction file")
