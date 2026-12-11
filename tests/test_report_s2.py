"""Study 2's report tables: analysis/make_report.py --s2 formats prior_summary.py --study s2's
output as tables named s2_*, through their own render path (analysis/report/s2.py), never mixed
into Study 1's b1_* tables, each caption tagged as Study 1's are ([registered], [registered,
diagnostic], ...). Synthetic data only."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import test_prior_summary_s2 as ts2
from test_prior_summary_s2 import pristine_s2, s2_sets, s2work  # noqa: F401 (fixtures)

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_report", REPO / "analysis" / "make_report.py")
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)
ps = ts2.ps

EXPECTED = {"s2_provenance", "s2_coverage", "s2_outcomes", "s2_h2_tost", "s2_h2_forest",
            "s2_h3_regression", "s2_h3_family_term", "s2_holm", "s2_line41", "s2_collapse",
            "s2_sensitivity", "s2_sensitivity_collapsed", "s2_sensitivity_unstable_or_collapsed",
            "s2_registered_complete"}  # fmt: skip


@pytest.fixture
def s2_summary(s2work, s2_sets, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ps, "REGISTERED_N_BOOT", 40)  # a test device: the registered reading
    ts2._s2(s2work, s2_sets)
    return s2work / "out" / "prior_summary.json"


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_the_study_2_report_writes_only_s2_tables(s2_summary, tmp_path):
    out = tmp_path / "report"
    man = mr.main(["--s2", str(s2_summary), "--out", str(out)])
    assert man["status"] == "complete"
    names = [o["path"] for o in man["outputs"]]
    assert names and all(n.startswith("s2_") for n in names), names
    assert EXPECTED <= {Path(n).stem for n in names}
    assert not any("B1" in o["caption"] for o in man["outputs"])
    assert man["skipped"] == [] or all(s["block"].startswith("s2_") for s in man["skipped"])
    role = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert role["s2_h2_tost"] == role["s2_holm"] == "confirmatory"
    assert role["s2_collapse"] == "diagnostic" and role["s2_sensitivity_collapsed"] == "sensitivity"
    assert role["s2_provenance"] == "provenance"
    # Holm over H2 and H3 only (no H4, no H1), on the seed-replicate t with 7 df
    holm = _rows(out / "s2_holm.csv")
    assert [r["hypothesis"] for r in holm] == ["H2", "H3"]
    assert {r["test"] for r in holm} == {"seed-replicate t (7 df)"}
    assert all(r["in_holm_family"] == "True" for r in holm)
    tex = (out / "s2_holm.tex").read_text()
    assert "[registered]" in tex and "[confirmatory]" not in tex and "b1_" not in tex
    for n in names:
        if n.endswith(".tex"):
            assert "b1\\_" not in (out / n).read_text(), n
    prov = {r["quantity"]: r["value"] for r in _rows(out / "s2_provenance.csv")}
    assert prov["study"] == "s2" and prov["seeds per prior"].startswith("10; 11")
    assert prov["registered subset"] == "True"


def test_an_unregistered_study_2_run_is_written_as_exploratory(s2work, s2_sets, tmp_path):  # noqa: F811
    ts2._s2(s2work, s2_sets)  # 40 resamples: not the registered analysis
    out = tmp_path / "report"
    man = mr.main(["--s2", str(s2work / "out" / "prior_summary.json"), "--out", str(out)])
    role = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert role["s2_h2_tost"] == role["s2_holm"] == "exploratory"
    tex = (out / "s2_h2_tost.tex").read_text().replace("\\_", "_")
    assert "registered_complete records this run as not the registered analysis" in tex


def test_the_study_2_report_is_never_mixed_with_study_1s(s2_summary, tmp_path):
    for extra in (["--b1", str(s2_summary)], ["--b2", str(s2_summary)],
                  ["--power", str(s2_summary)], ["--seed-rule", str(s2_summary)]):  # fmt: skip
        with pytest.raises(SystemExit) as e:
            mr.main(["--s2", str(s2_summary), *extra, "--out", str(tmp_path / "r")])
        assert "Study 2" in str(e.value.code)


def test_a_study_1_summary_is_refused_as_study_2(s2_summary, tmp_path):
    summ = json.loads(s2_summary.read_text())
    summ.pop("study")
    p = tmp_path / "s1.json"
    p.write_text(json.dumps(summ))
    with pytest.raises(SystemExit) as e:
        mr.main(["--s2", str(p), "--out", str(tmp_path / "r")])
    assert "--study s2" in str(e.value.code)
