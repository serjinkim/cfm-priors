"""Study 2's pilot summary for the report: make_report.py --s2-pilot CHOICE
writes s2_pilot_settings (per setting: runs, finished, collapsed, collapse rate, pooled SD and
median of the tail-3 stratified ratio, eligibility, the chosen one), s2_pilot_priors (per setting
and prior) and the figure s2_pilot.pdf, all read from the selection's choice.json (the registered
rule's input, not a Study 2 outcome). Synthetic data only."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_report", REPO / "analysis" / "make_report.py")
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)

PRIORS = ("W+S", "I0.237+I0.316+I1.78+V4e0.8", "W+I1.78+I2.37+V1e0.8+V4e1.6")
SETTINGS = {"C0": {"learning_rate": 1e-3}, "C1": {"learning_rate": 1e-3, "grad_clip_norm": 1.0},
            "C2": {"learning_rate": 3e-4}, "C3": {"learning_rate": 1e-3, "adam_beta2": 0.95}}  # fmt: skip
COLLAPSED = {("C0", PRIORS[1], 21), ("C0", PRIORS[2], 25), ("C1", PRIORS[1], 22),
             ("C3", PRIORS[2], 20)}  # fmt: skip


def _choice(path):
    table = {}
    for i, (s, training) in enumerate(SETTINGS.items()):
        runs = []
        for j, p in enumerate(PRIORS):
            for seed in range(20, 28):
                col = (s, p, seed) in COLLAPSED
                tail = None if col and s == "C3" else 1.05 + 0.01 * i + 0.02 * j + 0.001 * seed
                runs.append({"prior": p, "seed": seed, "finished": True, "collapsed": col,
                             "collapsed_steps": [62500] if col else [],
                             "tail3_stratified": tail, "nonfinite_tail": tail is None})  # fmt: skip
        table[s] = {"training": training, "n_runs": 24, "n_finished": 24,
                    "n_collapsed": sum((s, p, k) in COLLAPSED for p in PRIORS for k in range(20, 28)),
                    "pooled_sd": 0.01 * (i + 1), "median_tail3": 1.06 + 0.01 * i,
                    "closeness_rank": i, "runs": runs}  # fmt: skip
    doc = {"what": "Study 2's pilot selection", "chosen": "C2", "training": SETTINGS["C2"],
           "reasons": ["C0: ...", "C2: fewest collapsed runs"], "path": "ii", "fallback": None,
           "seeds_read": list(range(20, 28)), "table": table,
           "git": {"commit": "abc", "dirty": False, "allow_dirty": False},
           "written_at": "2026-12-02T14:40:00-05:00"}  # fmt: skip
    path.write_text(json.dumps(doc))
    return doc


def _csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture
def built(tmp_path):
    doc = _choice(tmp_path / "choice.json")
    out = tmp_path / "out"
    mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--out", str(out)])
    return doc, out, json.loads((out / "manifest.json").read_text())


def test_the_settings_table_reads_the_choice(built):
    doc, out, _ = built
    rows = {r["setting"]: r for r in _csv(out / "s2_pilot_settings.csv")}
    assert set(rows) == set(SETTINGS)
    for s, t in doc["table"].items():
        r = rows[s]
        assert int(r["n_runs"]) == 24 and int(r["n_collapsed"]) == t["n_collapsed"]
        assert float(r["collapse_rate"]) == pytest.approx(t["n_collapsed"] / 24)
        assert float(r["pooled_sd"]) == pytest.approx(t["pooled_sd"])
        assert float(r["median_tail3"]) == pytest.approx(t["median_tail3"])
        assert (r["status"] == "chosen") is (s == "C2")
    assert rows["C3"]["adam_beta2"] == "0.95" and rows["C1"]["grad_clip_norm"] == "1.0"


def test_the_prior_table_counts_per_setting_and_prior(built):
    _, out, _ = built
    rows = _csv(out / "s2_pilot_priors.csv")
    assert len(rows) == len(SETTINGS) * len(PRIORS)
    got = {(r["setting"], r["prior"]): int(r["n_collapsed"]) for r in rows}
    for s in SETTINGS:
        for p in PRIORS:
            assert got[s, p] == sum((s, p, k) in COLLAPSED for k in range(20, 28))


def test_the_figure_and_captions(built):
    _, out, man = built
    assert (out / "s2_pilot.pdf").exists()
    caps = {Path(o["path"]).stem: o["caption"] for o in man["outputs"]}
    for name in ("s2_pilot_settings", "s2_pilot_priors", "s2_pilot"):
        assert "selection rule" in caps[name] and "not a Study 2 outcome" in caps[name]
    tex = (out / "s2_pilot_settings.tex").read_text()
    assert "[descriptive]" in tex and "[confirmatory]" not in tex


def test_the_pilot_summary_refuses_study_1_inputs(tmp_path):
    _choice(tmp_path / "choice.json")
    with pytest.raises(SystemExit):
        mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--pilot", "results/pilot",
                 "--out", str(tmp_path / "o")])  # fmt: skip


def test_status_column_marks_eligibility_and_the_chosen_setting(tmp_path):
    doc = _choice(tmp_path / "choice.json")
    doc["table"]["C3"]["n_finished"] = 20
    (tmp_path / "choice.json").write_text(json.dumps(doc))
    out = tmp_path / "out"
    mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--out", str(out)])
    rows = {r["setting"]: r for r in _csv(out / "s2_pilot_settings.csv")}
    assert rows["C2"]["status"] == "chosen"
    assert rows["C0"]["status"] == "eligible"
    assert rows["C3"]["status"] == "not eligible (20 of 24 finished at selection)"


def test_a_status_override_is_written_and_recorded(tmp_path):
    doc = _choice(tmp_path / "choice.json")
    doc["table"]["C3"]["n_finished"] = 20
    (tmp_path / "choice.json").write_text(json.dumps(doc))
    out = tmp_path / "out"
    mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--s2-pilot-status",
             "C3=not eligible, finished after selection", "--out", str(out)])  # fmt: skip
    rows = {r["setting"]: r for r in _csv(out / "s2_pilot_settings.csv")}
    assert rows["C3"]["status"] == "not eligible, finished after selection"
    tex = (out / "s2_pilot_settings.tex").read_text()
    assert "status of C3 given at the report" in tex


def test_a_status_override_needs_a_known_setting(tmp_path):
    _choice(tmp_path / "choice.json")
    with pytest.raises(SystemExit):
        mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--s2-pilot-status", "C9=x",
                 "--out", str(tmp_path / "o")])  # fmt: skip


def test_the_latex_table_shows_one_training_column(built):
    _, out, _ = built
    tex = (out / "s2_pilot_settings.tex").read_text()
    assert "lr $3\\times10^{-4}$" in tex and "$\\beta_2$ 0.95" in tex and "clip 1" in tex
    header = next(ln for ln in tex.splitlines() if ln.startswith("setting &"))
    assert header.split(" & ")[1] == "training" and "rate" not in header


def test_the_status_cell_wraps_in_the_latex_table(built):
    _, out, _ = built
    tex = (out / "s2_pilot_settings.tex").read_text()
    assert "\\parbox[t]{" in tex and "\\raggedright chosen}" in tex


def test_the_collapse_rate_counts_finished_runs_only(tmp_path):
    # collapse is known only for a finished run: C3 with 20 of 24 finished shows 0/20, not 0/24
    doc = _choice(tmp_path / "choice.json")
    doc["table"]["C3"]["n_finished"] = 20
    (tmp_path / "choice.json").write_text(json.dumps(doc))
    out = tmp_path / "out"
    mr.main(["--s2-pilot", str(tmp_path / "choice.json"), "--out", str(out)])
    rows = {r["setting"]: r for r in _csv(out / "s2_pilot_settings.csv")}
    assert float(rows["C3"]["collapse_rate"]) == pytest.approx(1 / 20)
    assert float(rows["C0"]["collapse_rate"]) == pytest.approx(2 / 24)
    assert mr.s2.collapse_label(doc["table"]["C3"]) == "1/20 finished"
    assert mr.s2.collapse_label(doc["table"]["C0"]) == "2/24"
