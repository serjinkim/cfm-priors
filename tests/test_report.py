"""analysis/make_report.py end to end on synthetic data: a tiny B1 and B2 run tree, B0 stage a
and stage b tables, and prior_summary.py, b2_summary.py, --power and --seed-rule run on them.
Every table number must equal its source JSON's number; the same inputs give byte-identical
outputs, and swapping one input changes only the outputs that depend on it.
"""

import csv
import gzip
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24
import test_fig_b0 as tfb

_spec = importlib.util.spec_from_file_location("make_report", REPO / "analysis" / "make_report.py")
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)
fig_b0 = tfb.fig_b0

# the synthetic spec of tests/test_b2_h4_and_family_term.py plus one named contrast
CONTRAST = {"name": "D1_0.2 vs V4e1.6 added to S", "a": {"S": ["S"], "j": "D1_0.2"},
            "b": {"S": ["S"], "j": "V4e1.6"}, "outcome": "Qj.gap_over_unit"}  # fmt: skip
SPEC = {**t24.SPEC, "contrasts": [CONTRAST]}
SEED_T_SPEC = {**SPEC, "inference": "seed_t"}  # the seed-replicate t
UNSTABLE = "S+D1_0.2/seed1"  # one unstable B1 run: rule 1.4's sensitivity analysis is present
# one collapsed B1 run and one collapsed B2 orc run: the collapse diagnostic and the sensitivity
# analyses (a) and (b) are present
COLLAPSED = "W+S/seed2"
COLLAPSED_B2 = "b2/S_add_D1_0.2/orc/seed0"
SEED_CORR = {f"conf_s00.1_mix/L{L}": {"same_seed": 0.3, "different_seed": 0.1} for L in (1, 4, 8)}
SD = ("Qj=0.01:1", "Pp=0.01:1", "S=0.014:0")

B1_TABLES = ("b1_provenance", "b1_outcomes", "b1_h2_tost", "b1_h2_sign_reading", "b1_h2_per_K",
             "b1_h3_regression", "b1_h3_family_term", "b1_estimates", "b1_h4", "b1_holm",
             "b1_contrasts", "b1_named_contrast", "b1_sensitivity", "b1_registered_complete",
             "b1_seed_rule", "b1_h2_power", "b1_collapse", "b1_sensitivity_collapsed",
             "b1_sensitivity_unstable_or_collapsed")  # fmt: skip
B2_TABLES = ("b2_h4_pairs", "b2_deadline", "b2_costs", "b2_collapse")
B1_FIGURES = ("b1_h2_forest", "b1_h3_outcome_vs_K", "b2_h4_share")
B0_TABLES = ("b0_stage_a_status", "b0_stage_b_counts", "b0_stage_b_fit", "b0_p23_p25")
B0_FIGURES = ("b0_stage_a", "b0_stage_b")


# Inputs ----------------------------------------------------------------------------------------


def _b2_summary(root, evalsets, seed):
    """scripts/b2_summary.py: the cutoff record first (--status-only), then H4."""
    out = root / f"b2out{seed}"
    argv = ["--runs", str(root / "runs"), "--configs", str(root / "configs" / "b2"),
            "--evalsets", str(evalsets), "--n-boot", "2000", "--seed", str(seed),
            "--out", str(out), "--allow-dirty"]  # fmt: skip
    # 2,000 resamples: prior_summary.load_b2 reads only the registered n_boot
    t24.b2s.main([*argv, "--status-only"])
    t24.b2s.main([*argv, "--status", str(out / "b2_status.json"), "--collapse-ref",
                  str(root / "collapse_ref.json")])  # fmt: skip
    return out / "b2_summary.json"


def _prior_summary(root, evalsets, out, seed, b2, power, spec="spec.json"):
    t24.ps.main(["--runs", str(root / "runs" / "b1"), "--design", str(root / "design.json"),
                 "--evalsets", str(evalsets), "--n-boot", "40", "--seed", str(seed),
                 "--out", str(out), "--allow-dirty", "--analysis", str(root / spec),
                 "--b0-ci", str(root / "ci.csv"), "--b2-summary", str(b2),
                 "--f12", str(root / "f12.json"), "--h2-power", str(power),
                 "--committed-spec", str(root / spec),
                 "--collapse-ref", str(root / "collapse_ref.json")])  # fmt: skip
    return out / "prior_summary.json"


def _registered_reading(path):
    """Marks a fixture summary as the registered analysis, so the formatting tests see the
    registered roles (test_an_unregistered_summary_is_exploratory checks the summary as written)."""
    summ = json.loads(path.read_text())
    summ["registered_complete"]["registered_analysis"] = True
    path.write_text(json.dumps(summ))
    return path


def _power(root, out, sd=SD):
    argv = ["--power", "--design", str(root / "design.json"), "--b0-ci", str(root / "ci.csv"),
            "--taus", "0,0.1,0.2", "--out", str(out)]  # fmt: skip
    for x in sd:
        argv += ["--sd", x]
    t24.ps.main(argv)
    return out


@pytest.fixture(scope="module")
def b1(tmp_path_factory):
    """The analysis on a tiny synthetic B1 and B2 tree, with the power, seed-rule, demoted and
    seed-t variants."""
    root = tmp_path_factory.mktemp("b1")
    r = t24._run(REPO / "scripts" / "make_evalsets.py", root / "earlier", t24.NT)
    assert r.returncode == 0, r.stderr
    evalsets = root / "evalsets"
    r = t24._run(REPO / "scripts" / "make_evalsets.py", evalsets, t24.NT, "--pool", "--allow-dirty",
                 "--families", ",".join(t24.BANK), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    p = root / "runs" / "b1" / UNSTABLE / "eval_summary.json"
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0  # rule 1.4 flags the run
    p.write_text(json.dumps(d))
    cells = t24.write_b2_configs(root / "configs" / "b2")
    t24.write_b2_runs(root / "runs", evalsets, cells)
    t24._ci_csv(root / "ci.csv")
    # the collapse reference (scripts/collapse_ref.py build) and one collapsed run in B1 and in B2
    r = t24._run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", evalsets, "--out",
                 root / "collapse_ref.json", "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    _collapse(root / "runs" / "b1" / COLLAPSED, "S", root / "collapse_ref.json", 100_000)
    _collapse(root / "runs" / COLLAPSED_B2, "D1_0.2", root / "collapse_ref.json", 212_500)
    (root / "spec.json").write_text(json.dumps(SPEC))
    (root / "f12.json").write_text(json.dumps(SEED_CORR))
    (root / "spec_demoted.json").write_text(
        json.dumps({**SPEC, "h2": {**SPEC["h2"], "confirmatory": False}})
    )
    b2 = _b2_summary(root, evalsets, 0)
    power = _power(root, root / "power.json")
    power_b = _power(root, root / "power_b.json", ("Qj=0.05:1", "Pp=0.01:1", "S=0.014:0"))
    out = {s: _prior_summary(root, evalsets, root / f"out{s}", s, b2, power) for s in (0, 1)}
    demoted = _prior_summary(root, evalsets, root / "out_demoted", 0, b2, power_b,
                             "spec_demoted.json")  # fmt: skip
    (root / "spec_seed_t.json").write_text(json.dumps(SEED_T_SPEC))
    seed_t = _prior_summary(root, evalsets, root / "out_seed_t", 0, b2, power, "spec_seed_t.json")
    shutil.copy(out[0], root / "out0" / "prior_summary_as_written.json")
    for path in (*out.values(), demoted, seed_t):
        _registered_reading(path)
    t24.ps.main(["--seed-rule", str(root / "f12.json"), "--out", str(root / "seed_rule.json")])
    return {**out, "b2": b2, "root": root, "evalsets": evalsets, "power": power,
            "power_b": power_b, "demoted": demoted, "seed_rule": root / "seed_rule.json",
            "seed_t": seed_t}  # fmt: skip


def _collapse(rd, fam, ref_path, step):
    """Sets one curve row of fam to R0 (+0.4%): a collapsed point."""
    R0 = json.loads(Path(ref_path).read_text())["sets"][f"fam_{fam}"]["R0"]
    path = rd / "eval_curve.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        if r["evalset"] == f"fam_{fam}" and r["step"] == step:
            r["R_net"] = R0 * 1.004
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _stage_a_rows(scale=1.0):
    """K = 1 rows of tests/test_fig_b0.py's planted bank with the stage a columns fig_b0 reads;
    scale multiplies every gain (an input swap)."""
    kind = {"W": "anchor", "M": "anchor", "S": "anchor", "I2.37": "scale", "V1e0.4": "direction",
            "V1e0.8": "direction", "D1_0.2": "concentration"}  # fmt: skip
    out = []
    for i, r in enumerate(tfb._rows(kmax=1)):
        g = scale * r["lemma_gain"]
        out.append({**r, "lemma_gain": g, "dB_Pp": 1.01 * g, "dB_Pp_rel": g / r["R_Pp_fPp"],
                    "s_j": tfb.POOL[r["j"]].s, "kind_j": kind[r["j"]], "lemma_ub": 1.2 * g,
                    "lemma_lb": g * (0.5 if i % 3 else -0.5),
                    "label_err": 0.3 * math.exp(-r["novelty_bh"]),
                    "label_floor": 0.25 * math.exp(-r["novelty_bh"]),
                    "bc_data": math.exp(-r["novelty_bh"]), "point_measurable": i % 2 == 0})  # fmt: skip
    return out


def _write_table(path, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture(scope="module")
def b0(tmp_path_factory):
    root = tmp_path_factory.mktemp("b0")
    return {
        "a": _write_table(root / "stage_a.csv.gz", _stage_a_rows()),
        "a_swapped": _write_table(root / "stage_a_swapped.csv.gz", _stage_a_rows(scale=2.0)),
        "b": _write_table(root / "stage_b.csv.gz", tfb._rows(kmax=2)),
        "b_swapped": _write_table(root / "stage_b_swapped.csv.gz", _stage_b_swapped_rows()),
    }


def _stage_b_swapped_rows():
    """Stage b's synthetic rows with the gains perturbed per row, so the descriptive fits differ
    from the original table's (a uniform rescaling would move the intercept only)."""
    rows = tfb._rows(kmax=2)
    for i, r in enumerate(rows):
        f = math.exp(0.2 * math.sin(i))
        r.update(lemma_gain=f * r["lemma_gain"], dB_Pp=f * r["dB_Pp"], U_j=f * r["U_j"])
    return rows


def _report(out, b1_json=None, b0=None, extra=()):
    argv = ["--out", str(out)]
    if b1_json is not None:
        argv += ["--b1", str(b1_json)]
    if b0 is not None:
        argv += ["--b0-a", str(b0["a"]), "--b0-b", str(b0["b"])]
    mr.main([*argv, *map(str, extra)])
    return json.loads((out / "manifest.json").read_text())


def _b1_extra(b1, power=True, seed_rule=True, b2=True):
    extra = []
    if b2:
        extra += ["--b2", b1["b2"]]
    if power:
        extra += ["--power", b1["power"]]
    if seed_rule:
        extra += ["--seed-rule", b1["seed_rule"]]
    return extra


@pytest.fixture(scope="module")
def full(tmp_path_factory, b1, b0):
    out = tmp_path_factory.mktemp("report") / "out"
    return out, _report(out, b1[0], b0, extra=_b1_extra(b1))


@pytest.fixture
def figs(monkeypatch):
    """Records each saved figure's legend texts and y labels, by file stem."""
    import matplotlib.figure

    seen = {}
    orig = matplotlib.figure.Figure.savefig

    def savefig(self, fname, *a, **k):
        legends = [ax.get_legend() for ax in self.axes] + list(self.legends)
        texts = [t.get_text() for leg in legends if leg is not None for t in leg.get_texts()]
        seen[Path(str(fname)).stem] = {"legend": texts,
                                       "ylabel": [ax.get_ylabel() for ax in self.axes],
                                       "axes": [_axes_record(ax) for ax in self.axes]}  # fmt: skip
        return orig(self, fname, *a, **k)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", savefig)
    return seen


def _axes_record(ax):
    """An axes' x limits, its vertical and horizontal reference lines ((x or y, colour, label)),
    its gridline colour, and its texts, for the figure-rule checks."""
    from matplotlib.colors import to_hex

    vlines, hlines = [], []
    for ln in ax.get_lines():
        x, y = ln.get_xdata(), ln.get_ydata()
        if len(x) == 2 and x[0] == x[1] and tuple(y) == (0, 1):
            vlines.append((float(x[0]), to_hex(ln.get_color()), ln.get_label()))
        if len(y) == 2 and y[0] == y[1] and tuple(x) == (0, 1):
            hlines.append((float(y[0]), to_hex(ln.get_color()), ln.get_label()))
    grid = ax.xaxis.get_gridlines()
    return {"xlim": ax.get_xlim(), "vlines": vlines, "hlines": hlines,
            "grid": to_hex(grid[0].get_color()) if grid else None,
            "texts": [t.get_text() for t in ax.texts]}  # fmt: skip


def _csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _num(s):
    return None if s == "" else float(s)


def _summ(b1, seed=0):
    return json.loads(b1[seed].read_text())


def _patched(b1, tmp_path, edit, name="prior_summary.json"):
    summ = _summ(b1)
    edit(summ)
    path = tmp_path / name
    path.write_text(json.dumps(summ))
    return path


# Outputs ----------------------------------------------------------------------------------------


def test_every_expected_table_and_figure_exists(full):
    out, man = full
    for name in B1_TABLES + B2_TABLES + B0_TABLES:
        assert (out / f"{name}.csv").stat().st_size > 0, name
        tex = (out / f"{name}.tex").read_text()
        assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex, name
    for name in B1_FIGURES + B0_FIGURES:
        assert (out / f"{name}.pdf").read_bytes()[:4] == b"%PDF", name
    listed = {Path(o["path"]).name for o in man["outputs"]}
    for name in B1_TABLES + B2_TABLES + B0_TABLES:
        assert {f"{name}.csv", f"{name}.tex"} <= listed
    for name in B1_FIGURES + B0_FIGURES:
        assert f"{name}.pdf" in listed
    assert all((out / o["path"]).exists() for o in man["outputs"])
    # the synthetic bank has no single-twin near pair, so the sign reading's figure is skipped
    # b1_h2_power_realised reads the seed-replicate t, which this summary does not hold
    assert {s["block"] for s in man["skipped"]} == {"b1_h2_sign_reading_figure",
                                                    "b1_h2_power_realised"}  # fmt: skip
    # every block of prior_summary.json is formatted
    assert man["not_formatted"] == []


def test_every_output_carries_its_role(full):
    _, man = full
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h2_tost"] == "confirmatory"
    # the synthetic spec's H3 is K only, not the registered statement (b1_registered_complete):
    # its outputs are exploratory
    assert roles["b1_h3_regression"] == "exploratory"
    assert roles["b1_holm"] == "confirmatory"
    assert roles["b1_h4"] == "confirmatory"  # B2 met the deadline in the synthetic tree
    assert roles["b2_h4_share"] == "confirmatory"
    assert roles["b1_contrasts"] == "descriptive"
    assert roles["b1_named_contrast"] == "descriptive"
    assert roles["b1_h2_sign_reading"] == "descriptive"
    assert roles["b1_h2_per_K"] == "descriptive"
    assert roles["b1_estimates"] == "descriptive"
    assert roles["b1_outcomes"] == "descriptive"  # per-pair CIs; the tests are H2 and H3
    # the family-term table's first rows are the primary fit; rows carry roles (exploratory here,
    # as H3 is not the registered statement)
    assert roles["b1_h3_family_term"] == "exploratory"
    # under the singleton offset the figure's points are E_j, not H3's outcome: descriptive
    assert roles["b1_h3_outcome_vs_K"] == "descriptive"
    assert roles["b1_h2_forest"] == "confirmatory"
    assert roles["b1_sensitivity"] == "sensitivity"
    # the collapse diagnostic and the sensitivity analyses (a), (b)
    assert roles["b1_collapse"] == roles["b2_collapse"] == "diagnostic"
    assert roles["b1_sensitivity_collapsed"] == "sensitivity"
    assert roles["b1_sensitivity_unstable_or_collapsed"] == "sensitivity"
    assert roles["b1_seed_rule"] == "provenance" and roles["b1_h2_power"] == "provenance"
    assert roles["b1_registered_complete"] == "provenance"
    assert roles["b2_h4_pairs"] == "descriptive" and roles["b2_costs"] == "descriptive"
    assert roles["b2_deadline"] == "provenance"
    assert roles["b0_p23_p25"] == "descriptive"
    assert all(o["role"] in mr.ROLES for o in man["outputs"])


def test_h2_table_equals_the_prior_summary_values(full, b1):
    out, _ = full
    h2 = _summ(b1)["confirmatory"]["h2"]
    rows = {r["measure"]: r for r in _csv(out / "b1_h2_tost.csv")}
    assert set(rows) == {"Pp", "Qj", "S", "H2 (all measures)"}
    for m, r in h2["by_measure"].items():
        got = rows[m]
        assert _num(got["point"]) == r["point"]
        assert [_num(got["ci_lo"]), _num(got["ci_hi"])] == r["ci"]
        assert _num(got["p_lower"]) == r["p_lower"] and _num(got["p_upper"]) == r["p_upper"]
        assert _num(got["p"]) == r["p"] and _num(got["margin"]) == r["margin"] == 0.1
        assert got["equivalent"] == str(r["equivalent"])
        assert int(got["n_near_pairs"]) == r["n_pairs"] == 3
        assert got["role"] == "confirmatory" and got["ci_kind"] == "corrected"
    assert _num(rows["H2 (all measures)"]["p"]) == h2["p"]
    tex = (out / "b1_h2_tost.tex").read_text()
    assert "Q_j" in tex and "0.1" in tex


def test_h3_table_is_the_singleton_offset_fit(full, b1):
    out, _ = full
    h3 = _summ(b1)["confirmatory"]["h3"]
    assert h3["family_term"] == "singleton"
    rows = {r["term"]: r for r in _csv(out / "b1_h3_regression.csv")}
    assert set(rows) == {"intercept", "K"}
    for term, r in rows.items():
        assert _num(r["coef"]) == h3["fit"]["coef"][term]
        assert [_num(r["ci_lo"]), _num(r["ci_hi"])] == h3["fit"]["ci"][term]
        assert _num(r["p_greater"]) == h3["fit"]["p_greater"][term]
        assert _num(r["p_less"]) == h3["fit"]["p_less"][term]
        assert [_num(r["cluster_ci_lo"]), _num(r["cluster_ci_hi"])] == h3["cluster"]["ci"][term]
    # K only: not the registered H3 statement, so not labelled confirmatory
    assert rows["K"]["role"] == "exploratory (H3's test, not the registered statement)"
    assert rows["intercept"]["role"] == "model term"
    assert _num(rows["K"]["p_registered"]) == h3["p"]
    tex = (out / "b1_h3_regression.tex").read_text()
    assert "E\\_j(K) - E\\_j(alone)" in tex and "singleton" in tex  # the offset is stated


def test_h3_family_term_table_lists_the_primary_and_both_sensitivities(full, b1):
    out, _ = full
    h3 = _summ(b1)["confirmatory"]["h3"]
    rows = {(r["family_term"], r["term"]): r for r in _csv(out / "b1_h3_family_term.csv")}
    fits = {"singleton": h3["fit"], **h3["sensitivity"]}
    assert {ft for ft, _ in rows} == {"singleton", "fixed_effect", "none"}
    for ft, fit in fits.items():
        for term, coef in fit["coef"].items():
            r = rows[(ft, term)]
            assert (
                _num(r["coef"]) == coef and [_num(r["ci_lo"]), _num(r["ci_hi"])] == fit["ci"][term]
            )
            assert _num(r["p_greater"]) == fit["p_greater"][term]
            assert _num(r["p_less"]) == fit["p_less"][term]
    # per-term roles: H3's test row and the other model terms
    assert rows[("singleton", "K")]["role"] == (
        "exploratory (H3's test, not the registered statement; primary fit)"
    )
    assert rows[("singleton", "intercept")]["role"] == "model term (primary fit)"
    assert rows[("fixed_effect", "K")]["role"] == "sensitivity"
    assert rows[("none", "K")]["role"] == "sensitivity"
    fe = h3["sensitivity"]["fixed_effect"]
    assert int(rows[("fixed_effect", "K")]["rank"]) == fe["rank"]
    assert rows[("fixed_effect", "K")]["reference_family"] == fe["reference_family"]
    tex = (out / "b1_h3_family_term.tex").read_text()
    assert "D1\\_0.2; S; V4e1.6; W" in tex or "D1\\_0.2, S, V4e1.6, W" in tex  # the singletons


def test_estimates_table_holds_o2(full, b1):
    out, _ = full
    est = _summ(b1)["confirmatory"]["estimates"]
    rows = {(r["name"], r["family_term"], r["term"]): r for r in _csv(out / "b1_estimates.csv")}
    o2 = est["O2"]
    for term, coef in o2["fit"]["coef"].items():
        r = rows[("O2", "none", term)]
        assert (
            _num(r["coef"]) == coef
            and [_num(r["ci_lo"]), _num(r["ci_hi"])] == o2["fit"]["ci"][term]
        )
        # the synthetic O2 is K only: registered_complete records it as not the registered O2,
        # so it is not labelled registered
        assert r["outcome"] == "S.gap_over_unit"
        assert r["role"] == "estimate (primary, not the registered O2)"
    fe = o2["sensitivity"]["fixed_effect"]
    assert _num(rows[("O2", "fixed_effect", "K")]["coef"]) == fe["coef"]["K"]
    tex = (out / "b1_estimates.tex").read_text()
    assert "not a test" in tex and "Registered estimates" not in tex
    assert "not the registered O2" in tex


def test_o2_recorded_as_registered_is_labelled_registered(b1, tmp_path):
    """When prior_summary.py's registered_complete records O2 as the registered estimate, the
    table says registered (the judgment is prior_summary.py's, not restated here)."""

    def edit(summ):
        rc = summ["registered_complete"]
        key = next(k for k in rc["parts"] if k.startswith("O2 regression"))
        rc["parts"][key] = True

    out = tmp_path / "o"
    _report(out, _patched(b1, tmp_path, edit))
    rows = [r for r in _csv(out / "b1_estimates.csv") if r["family_term"] == "none"]
    assert rows and all(r["role"] == "registered estimate (primary)" for r in rows)
    assert "Registered estimates" in (out / "b1_estimates.tex").read_text()


def test_sign_reading_tables_without_a_single_twin(full, b1):
    out, _ = full
    sr = _summ(b1)["confirmatory"]["h2"]["sign_reading"]
    assert sr["single_twin_pairs"] == []
    rows = _csv(out / "b1_h2_sign_reading.csv")
    assert {(r["group"], r["measure"]) for r in rows} == {(g, m) for g in ("K=1", "K>=2")
                                                          for m in ("Pp", "Qj", "S")}  # fmt: skip
    assert all(r["n_pairs"] == "0" and r["point"] == "" for r in rows)
    tex = (out / "b1_h2_sign_reading.tex").read_text()
    assert "jointly covered" in tex and "S + V4e1.6" in tex and "novelty" in tex
    per_k = {r["K"]: _num(r["Qj_gap_over_unit"]) for r in _csv(out / "b1_h2_per_K.csv")}
    assert per_k == {k: v for k, v in sr["per_K_Qj_all_near"].items()}


def test_sign_reading_with_a_single_twin(b1, tmp_path, figs):
    """The synthetic bank has no near pair with novelty_bh < 0.2; the formatting of a single
    twin is checked on a patched copy of the JSON (the report formats what it is given)."""

    def edit(summ):
        sr = summ["confirmatory"]["h2"]["sign_reading"]
        sr["single_twin_pairs"] = [["S", "V4e1.6"]]
        sr["jointly_covered_pairs"] = sr["jointly_covered_pairs"][1:]
        for m, v, ci in (("Pp", 0.01, [-0.04, 0.06]), ("Qj", -0.02, [-0.07, 0.03]),
                         ("S", 0.03, [-0.02, 0.08])):  # fmt: skip
            sr["by_group"]["K=1"][m] = {"n_pairs": 1, "point": v, "ci": ci,
                                        "predictions": {"shared": 0.0, "separate": -0.0428},
                                        "inside_ci": {"shared": True, "separate": m != "S"}}  # fmt: skip

    path = _patched(b1, tmp_path, edit)
    man = _report(tmp_path / "o", path)
    rows = {(r["group"], r["measure"]): r for r in _csv(tmp_path / "o" / "b1_h2_sign_reading.csv")}
    r = rows[("K=1", "Qj")]
    assert _num(r["point"]) == -0.02 and [_num(r["ci_lo"]), _num(r["ci_hi"])] == [-0.07, 0.03]
    assert _num(r["pred_shared"]) == 0.0 and _num(r["pred_separate"]) == -0.0428
    assert r["shared_inside_ci"] == "True" and rows[("K=1", "S")]["separate_inside_ci"] == "False"
    assert (tmp_path / "o" / "b1_h2_sign_reading_figure.pdf").read_bytes()[:4] == b"%PDF"
    assert any("zero" in t for t in figs["b1_h2_sign_reading_figure"]["legend"])
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h2_sign_reading_figure"] == "descriptive"


def test_named_contrast_table_and_its_place_outside_holm(full, b1):
    out, _ = full
    nc = _summ(b1)["descriptive"]["named_contrast"]
    assert nc["status"] == "computed"
    rows = {r["outcome"]: r for r in _csv(out / "b1_named_contrast.csv")}
    assert set(rows) == set(nc["by_outcome"])
    for o, c in nc["by_outcome"].items():
        r = rows[o]
        assert _num(r["point"]) == c["point"] and [_num(r["ci_lo"]), _num(r["ci_hi"])] == c["ci"]
        assert _num(r["p_greater"]) == c["p_greater"] and _num(r["p_less"]) == c["p_less"]
        assert r["a"] == "S + V4e1.6" and r["b"] == "V4e1.6 + S"
    assert "not in the Holm family" in (out / "b1_named_contrast.tex").read_text()
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm[nc["name"]]["in_holm_family"] == "False"
    assert holm[nc["name"]]["role"] == "descriptive"


def test_a_named_contrast_not_computed_is_listed(b1, tmp_path):
    def edit(summ):
        summ["descriptive"]["named_contrast"] = {
            "status": "not computed: V4e1.6 + S not analysed",
            "source": "design.json",
        }

    man = _report(tmp_path / "o", _patched(b1, tmp_path, edit))
    skipped = {s["block"]: s["reason"] for s in man["skipped"]}
    assert "V4e1.6 + S not analysed" in skipped["b1_named_contrast"]
    assert not (tmp_path / "o" / "b1_named_contrast.csv").exists()


def test_holm_table_lists_the_family_and_what_is_outside_it(full, b1):
    out, _ = full
    c = _summ(b1)["confirmatory"]
    rows = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert set(c["holm"]) == {"H2", "H3", "H4"}
    for h, r in c["holm"].items():
        assert rows[h]["in_holm_family"] == "True"
        assert _num(rows[h]["p"]) == r["p"] and _num(rows[h]["p_holm"]) == r["p_holm"]
        assert rows[h]["reject"] == str(r["reject"])
        # the synthetic H3 (K only) is in prior_summary.py's family as given, but it is not the
        # registered statement, so it is not labelled confirmatory
        assert rows[h]["role"] == ("exploratory" if h == "H3" else "confirmatory")
    assert rows["H1"]["in_holm_family"] == "False" and rows["H1"]["role"] == "descriptive"
    assert rows[CONTRAST["name"]]["in_holm_family"] == "False"
    assert rows["O2"]["in_holm_family"] == "False" and rows["O2"]["role"] == "descriptive"


def test_h4_table_is_prior_summarys_h4_from_b2(full, b1):
    out, _ = full
    h4 = _summ(b1)["confirmatory"]["h4"]
    (row,) = _csv(out / "b1_h4.csv")
    assert _num(row["r"]) == h4["r"] and [_num(row["ci_lo"]), _num(row["ci_hi"])] == h4["ci"]
    assert _num(row["p"]) == h4["p"] and _num(row["threshold"]) == h4["null"] == 0.5
    assert row["in_holm_family"] == "True" and row["confirmatory"] == "True"
    assert row["record"] == h4["record"] and row["deadline_met"] == "True"
    b2 = json.loads(b1["b2"].read_text())
    assert _num(row["p"]) == b2["h4"]["p_by_kind"]["corrected"]


def test_b2_tables_equal_the_b2_summary(full, b1):
    out, man = full
    b2 = json.loads(b1["b2"].read_text())
    rows = {(r["S"], r["j"]): r for r in _csv(out / "b2_h4_pairs.csv")}
    assert len(rows) == len(b2["h4"]["pairs"]) == 2
    for p in b2["h4"]["pairs"]:
        r = rows[tuple(p["pair"])]
        for k in ("E_rep", "E_acc", "c_stat", "share_removed"):
            assert _num(r[k]) == p[k]
        assert [_num(r["c_stat_ci_lo"]), _num(r["c_stat_ci_hi"])] == p["c_stat_ci"]
    dl = {r["quantity"]: r["value"] for r in _csv(out / "b2_deadline.csv")}
    assert dl["cutoff"] == b2["deadline"]["cutoff"] and dl["confirmatory"] == "True"
    assert int(dl["runs expected"]) == b2["deadline"]["n_expected"]
    assert dl["record written at"] == b2["deadline_record"]["written_at"]
    assert dl["seed mode"] == b2["seed_mode"]
    costs = {(r["S"], r["j"], r["set"]): r for r in _csv(out / "b2_costs.csv")}
    for c in b2["costs"]:
        for k, v in c["by_set"].items():
            r = costs[(*c["pair"], k)]
            assert _num(r["c_gate"]) == v["c_gate"] and _num(r["c_comp"]) == v["c_comp"]
    tex = (out / "b2_costs.tex").read_text()
    assert "point estimates only" in tex  # b2_summary's missing list: no CIs for the split
    assert man["inputs"]["b2"]["sha256"] == mr.sha256(b1["b2"])


def test_a_b2_summary_other_than_the_one_prior_summary_read_is_refused(b1, tmp_path):
    b2 = json.loads(b1["b2"].read_text())
    b2["h4"]["r"] += 0.01
    other = tmp_path / "b2_summary.json"
    other.write_text(json.dumps(b2))
    with pytest.raises(SystemExit) as e:
        _report(tmp_path / "o", b1[0], extra=("--b2", other))
    assert "b2_summary" in str(e.value.code) and "H4" in str(e.value.code)


def test_h4_slot_from_a_b2_summary_alone(b1, tmp_path):
    """Before B1 is analysed, --b2 alone gives H4's tables (the deadline decides the role)."""
    man = _report(tmp_path / "o", extra=("--b2", b1["b2"]))
    b2 = json.loads(b1["b2"].read_text())
    (row,) = _csv(tmp_path / "o" / "b1_h4.csv")
    # H4's deciding p is the seed-replicate t's (b2_summary's h4.seed_t); the bootstrap p of --ci
    # is beside it, descriptive
    assert _num(row["r"]) == b2["h4"]["r"] and _num(row["p"]) == b2["h4"]["seed_t"]["p"]
    assert _num(row["p_bootstrap"]) == b2["h4"]["p"]
    assert row["ci_kind"] == b2["h4"]["ci_kind"]
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h4"] == "confirmatory" and "b2_h4_pairs" in roles
    # a B2 summary the report cannot read is listed, never guessed
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"arms": {}}))
    man = _report(tmp_path / "o2", extra=("--b2", bad))
    assert any(s["block"] == "b2" and "no 'h4'" in s["reason"] for s in man["skipped"])


def test_h4_exploratory_when_b2_missed_the_deadline(b1, tmp_path):
    def edit(summ):
        h4 = summ["confirmatory"]["h4"]
        h4.update(confirmatory=False, role="exploratory: B2 missed the deadline rule")
        h4["deadline"]["confirmatory"] = False
        summ["confirmatory"]["holm"].pop("H4")

    man = _report(tmp_path / "o", _patched(b1, tmp_path, edit))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h4"] == "exploratory"
    rows = {r["hypothesis"]: r for r in _csv(tmp_path / "o" / "b1_holm.csv")}
    assert rows["H4"]["in_holm_family"] == "False" and rows["H4"]["role"] == "exploratory"
    assert "missed the deadline" in rows["H4"]["note"]


def test_seed_rule_table(full, b1):
    out, man = full
    rule = _summ(b1)["seed_rule"]
    # the seed rule sets the seed mode, not the number of seeds: the caption names no seed count
    caps = {Path(o["path"]).stem: o["caption"] for o in man["outputs"]}
    assert caps["b1_seed_rule"].startswith("[registered] Seed inference")
    assert not {"seeds", "three", "four"} & set(caps["b1_seed_rule"].split())
    rows = {r["quantity"]: r["value"] for r in _csv(out / "b1_seed_rule.csv")}
    assert rows["seed mode"] == rule["seed_mode"] == "shared"
    assert rows["CI kind"] == rule["ci"] == "corrected"
    assert _num(rows["median same - different"]) == rule["median_diff"]
    assert _num(rows["threshold"]) == rule["threshold"] == 0.05
    assert rows["synthetic coverage"] == rule["coverage"]
    assert "operationalization" in rows["threshold label"]
    # the --seed-rule file and the summary's rule must agree
    other = json.loads(b1["seed_rule"].read_text())
    other["seed_mode"] = "independent"
    path = b1["root"] / "seed_rule_other.json"
    path.write_text(json.dumps(other))
    with pytest.raises(SystemExit) as e:
        _report(b1["root"] / "o_rule", b1[0],
                extra=("--seed-rule", path))  # fmt: skip
    assert "seed rule" in str(e.value.code)


def test_power_table(full, b1):
    out, _ = full
    pw = json.loads(b1["power"].read_text())
    rows = {(r["measure"], r["tau"]): r for r in _csv(out / "b1_h2_power.csv")}
    for m, b in pw["by_measure"].items():
        for tau, hw in b["half_width"].items():
            r = rows[(m, tau)]
            assert _num(r["half_width"]) == hw and r["exceeds_margin"] == str(
                b["exceeds_margin"][tau]
            )
            assert _num(r["seed_term"]) == b["seed_term"]
            assert r["decision_tau"] == str(tau == pw["decision"]["tau"])
    tex = (out / "b1_h2_power.tex").read_text()
    assert "before any B1 data" in tex
    assert f"exploratory: {'yes' if pw['decision']['h2_exploratory'] else 'no'}" in tex
    # the table names the deciding quantile, the seed-replicate t's t_{3, 0.95} at B1's four
    # seeds, and shows the earlier z_0.95 half-width beside it
    assert pw["deciding"] == "seed_t" and pw["n_seeds"] == 4
    assert "Deciding quantile: t on 3 df at 0.95" in tex
    assert "$t_{3}$ 0.95" in tex
    for (m, tau), r in rows.items():
        assert _num(r["hw_z_nov24"]) == pw["z_nov24"]["by_measure"][m]["half_width"][tau]


def test_registered_complete_table(full, b1):
    out, _ = full
    rc = _summ(b1)["registered_complete"]
    rows = {r["part"]: r["present"] for r in _csv(out / "b1_registered_complete.csv")}
    assert rows == {k: str(v) for k, v in rc["parts"].items()}
    # the fixture runs the registered command; missing are the registered H3 and O2 statements
    # (the six-pair design cannot fit the registered covariates), the 2,000 resamples (it runs
    # 40), the committed spec (a temporary file), the seed-replicate t (the "seed_t" run has it)
    # and the clean tree (the fixtures run with --allow-dirty)
    assert len(rc["missing"]) == 6
    assert all(m.startswith(("H3 is the registered statement", "O2 regression", "2,000 bootstrap",
                             "the analysis spec is configs/b1", "seed-replicate t on 3 df",
                             "a clean tree"))
               for m in rc["missing"])  # fmt: skip
    st = json.loads(b1["seed_t"].read_text())["registered_complete"]
    assert len(st["missing"]) == 5 and not any(
        m.startswith("seed-replicate") for m in st["missing"]
    )


def test_contrast_and_sensitivity_tables(full, b1):
    out, _ = full
    summ = _summ(b1)
    (c,) = summ["confirmatory"]["contrasts"]
    (row,) = _csv(out / "b1_contrasts.csv")
    assert row["name"] == c["name"] and row["a"] == "S + D1_0.2" and row["b"] == "S + V4e1.6"
    assert _num(row["point"]) == c["point"] and [_num(row["ci_lo"]), _num(row["ci_hi"])] == c["ci"]
    assert _num(row["p_greater"]) == c["p_greater"] and _num(row["p_less"]) == c["p_less"]
    sens = summ["sensitivity_excluding_unstable"]
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    assert _num(rows["H2 p"]["main"]) == summ["confirmatory"]["h2"]["p"]
    assert _num(rows["H2 p"]["sensitivity"]) == sens["confirmatory"]["h2"]["p"]
    assert _num(rows["H3 b_K"]["sensitivity"]) == sens["confirmatory"]["h3"]["fit"]["coef"]["K"]
    assert _num(rows["H4 p"]["sensitivity"]) == sens["confirmatory"]["h4"]["p"]
    assert rows["H4 record"]["sensitivity"] == sens["confirmatory"]["h4"]["record"]
    assert rows["excluded runs"]["sensitivity"] == UNSTABLE


def test_outcome_table_equals_the_joint_bootstrap(full, b1):
    out, _ = full
    J = _summ(b1)["joint"]
    rows = _csv(out / "b1_outcomes.csv")
    assert len(rows) == len(J["pairs"]) == 6
    for r, o in zip(rows, J["pairs"]):
        assert r["S"] == "+".join(o["S"]) and r["j"] == o["j"]
        assert _num(r["E_j"]) == o["point"]["Qj"]["G_Pp"]
        assert [_num(r["E_j_ci_lo"]), _num(r["E_j_ci_hi"])] == o["ci_seed_corrected"]["Qj"]["G_Pp"]
        assert _num(r["E_j_over_unit"]) == o["point"]["Qj"]["G_Pp"] / o["unit"]["Qj"]
        assert _num(r["S_gap"]) == o["point"]["S"]["gap"]
        assert _num(r["S_change"]) == o["point"]["S"]["delta_N"]


def test_b0_tables_are_fig_b0s_readings(full, b0):
    out, _ = full
    status = fig_b0.stage_a_status(fig_b0.read(b0["a"]))
    rows = {r["quantity"]: r for r in _csv(out / "b0_stage_a_status.csv")}
    assert int(float(rows["C2 bound negative"]["value"])) == status["C2_negative"]["all"][0]
    assert int(float(rows["C2 bound negative"]["n"])) == status["C2_negative"]["all"][1]
    assert _num(rows["rho median"]["value"]) == status["rho"]["median"]
    assert _num(rows["log gain split: log U_j"]["value"]) == status["log_gain_split"]["log_U_j"]
    desc = fig_b0.descriptive(fig_b0.read(b0["b"]), tfb.POOL)
    rows = {(r["reading"], r["outcome"], r["quantity"]): r for r in _csv(out / "b0_p23_p25.csv")}
    assert _num(rows[("P25", "log_gain_k1", "d_rel")]["value"]) == desc["P25"]["d_rel"]
    assert _num(rows[("P24", "log_gain_k1", "K")]["value"]) == desc["P24"]["K"]
    p23 = desc["P23"]["log_gain_k1"]["spread_slope_in"]
    assert _num(rows[("P23", "log_gain_k1", "spread_slope_in")]["value"]) == p23
    fit = {(r["outcome"], r["term"]): _num(r["coef"]) for r in _csv(out / "b0_stage_b_fit.csv")}
    assert fit[("log_U_j", "K")] == desc["fit"]["log_U_j"]["K"]
    counts = {r["K"]: r for r in _csv(out / "b0_stage_b_counts.csv")}
    assert set(counts) == {"1", "2"}


def test_stage_b_counts_are_fig_b0s_own_count(b0, tmp_path, monkeypatch):
    """fig_b0.counts_by_K is the one count per K: stage_b's panel titles and
    b0_stage_b_counts both call it."""
    rows = fig_b0.read(b0["b"])
    counts = fig_b0.counts_by_K(rows)
    flag = "measurable" if "measurable" in rows[0] else "point_measurable"
    want = []
    for K in sorted({int(r["K"]) for r in rows}):
        sel = [r for r in rows if int(r["K"]) == K]
        want.append((K, len(sel), sum(1 for r in sel if bool(r[flag])), flag))
    assert counts == want
    out = tmp_path / "o"
    _report(out, b0=b0)
    got = [(int(r["K"]), int(r["pairs"]), int(r["measurable"]), r["rule"])
           for r in _csv(out / "b0_stage_b_counts.csv")]  # fmt: skip
    assert got == counts
    # the report's fig_b0 module: a changed rule in counts_by_K reaches the table and the figure
    fb = mr.tables.load_analysis("fig_b0")
    seen = []

    def fake(rows):
        seen.append(len(rows))
        return [(K, n, 0, flag) for K, n, _, flag in fb.__dict__["_orig_counts"](rows)]

    monkeypatch.setitem(fb.__dict__, "_orig_counts", fb.counts_by_K)
    monkeypatch.setattr(fb, "counts_by_K", fake)
    out2 = tmp_path / "o2"
    _report(out2, b0=b0)
    assert len(seen) == 2  # once for stage_b's titles, once for the table
    rows2 = _csv(out2 / "b0_stage_b_counts.csv")
    assert {r["measurable"] for r in rows2} == {"0"} and {r["rule"] for r in rows2} == {flag}


def test_a_stage_b_summary_file_is_used_as_given(b0, tmp_path):
    """With the table and its own summary, the readings are the summary's (the report does not
    refit), and the summary's SHA-256 is in the manifest."""
    desc = fig_b0.descriptive(fig_b0.read(b0["b"]), tfb.POOL)
    summ = tmp_path / "stage_b_summary.json"
    summ.write_text(json.dumps(desc))
    out = tmp_path / "o"
    man = _report(out, b0=b0, extra=("--b0-b-summary", summ))
    rows = {(r["reading"], r["outcome"], r["quantity"]): r for r in _csv(out / "b0_p23_p25.csv")}
    assert _num(rows[("P25", "log_gain_k1", "d_rel")]["value"]) == desc["P25"]["d_rel"]
    assert man["inputs"]["b0_b_summary"]["sha256"] == mr.sha256(summ)
    assert man["warnings"] == []


def test_a_stage_b_summary_from_another_table_is_refused(b0, tmp_path):
    """With both --b0-b and --b0-b-summary, the summary must be fig_b0.descriptive's on that
    table; a swapped table or an edited summary is refused."""
    desc = fig_b0.descriptive(fig_b0.read(b0["b"]), tfb.POOL)
    summ = tmp_path / "descriptive_p23_p25.json"
    summ.write_text(json.dumps(desc))
    swapped = {**b0, "b": b0["b_swapped"]}
    with pytest.raises(SystemExit, match="--b0-b-summary"):
        _report(tmp_path / "o", b0=swapped, extra=("--b0-b-summary", summ))
    assert not (tmp_path / "o" / "b0_p23_p25.csv").exists()
    edited = json.loads(summ.read_text())
    edited["P25"]["d_rel"] = 123.0
    summ2 = tmp_path / "edited.json"
    summ2.write_text(json.dumps(edited))
    with pytest.raises(SystemExit, match="P25"):
        _report(tmp_path / "o2", b0=b0, extra=("--b0-b-summary", summ2))
    # the swapped table alone is accepted and gives other readings than the original table
    _report(tmp_path / "o3", b0=b0)
    _report(tmp_path / "o4", b0=swapped)
    for name in ("b0_stage_b_fit.csv", "b0_p23_p25.csv"):
        assert (tmp_path / "o3" / name).read_bytes() != (tmp_path / "o4" / name).read_bytes()


def test_stage_b_readings_from_the_synced_summary_alone(b0, tmp_path):
    """Stage b's readings from its summary JSON alone, without the table."""
    desc = fig_b0.descriptive(fig_b0.read(b0["b"]), tfb.POOL)
    summ = tmp_path / "descriptive_p23_p25.json"
    summ.write_text(json.dumps(desc))
    out = tmp_path / "o"
    man = _report(out, extra=("--b0-b-summary", summ))
    rows = {(r["reading"], r["outcome"], r["quantity"]): r for r in _csv(out / "b0_p23_p25.csv")}
    assert _num(rows[("P25", "log_gain_k1", "d_rel")]["value"]) == desc["P25"]["d_rel"]
    skipped = {s["block"]: s["reason"] for s in man["skipped"]}
    assert "b0_b" not in skipped
    assert "--b0-b" in skipped["b0_stage_b"] and "b0_stage_b_counts" in skipped
    assert not (out / "b0_stage_b.pdf").exists()


@pytest.mark.git
def test_manifest_records_inputs_git_and_outputs(full, b1, b0):
    out, man = full
    assert man["git"]["commit"] and isinstance(man["git"]["dirty"], bool)
    assert man["inputs"]["b1"] == {"path": str(b1[0]), "sha256": mr.sha256(b1[0])}
    assert man["inputs"]["b0_a"]["sha256"] == mr.sha256(b0["a"])
    for k in ("b2", "power", "seed_rule"):
        assert man["inputs"][k] == {"path": str(b1[k]), "sha256": mr.sha256(b1[k])}
    for o in man["outputs"]:
        assert o["sha256"] == mr.sha256(out / o["path"])
    import matplotlib

    # matplotlib renders every PDF: the byte-for-byte claim depends on its version
    assert man["versions"]["matplotlib"] == matplotlib.__version__
    assert man["status"] == "complete" and man["stale"] == []


def test_missing_inputs_skip_their_blocks_and_are_listed(tmp_path):
    man = _report(tmp_path / "o")
    blocks = {s["block"] for s in man["skipped"]}
    assert blocks == {"b0_a", "b0_b", "b1", "b2", "power", "seed_rule"} == set(mr.BLOCKS)
    assert all(s["reason"] == "input not given" for s in man["skipped"])
    assert man["outputs"] == []
    assert not (tmp_path / "o" / "b1_h2_tost.csv").exists()


def test_inputs_not_formatted_are_listed(b1, tmp_path):
    """An output block of prior_summary.py the report does not format is listed in the manifest,
    never silently dropped; every current block is formatted."""

    def edit(summ):
        summ["confirmatory"]["h5"] = {"note": "a later block"}
        summ["descriptive"]["later"] = {}
        summ["confirmatory"]["h3"]["later"] = 1
        summ["later_top"] = {}

    man = _report(tmp_path / "o", _patched(b1, tmp_path, edit))
    assert set(man["not_formatted"]) == {"confirmatory.h5", "descriptive.later",
                                         "confirmatory.h3.later", "later_top"}  # fmt: skip
    man = _report(tmp_path / "o2", b1[0])
    assert man["not_formatted"] == []


def test_h2_without_near_pairs_reports_the_note(b1, tmp_path):
    summ = _summ(b1)
    summ["confirmatory"]["h2"] = {"near_pairs": [], "margin": 0.1, "combine": "iut",
                                  "by_measure": {}, "p": 1.0,
                                  "note": "no near pair in the analysis set: H2 is not tested "
                                          "(p = 1)"}  # fmt: skip
    path = tmp_path / "prior_summary.json"
    path.write_text(json.dumps(summ))
    man = _report(tmp_path / "o", path)
    (row,) = _csv(tmp_path / "o" / "b1_h2_tost.csv")
    assert row["measure"] == "H2 (all measures)" and _num(row["p"]) == 1.0
    assert "no near pair" in row["note"]
    assert any(s["block"] == "b1_h2_forest" for s in man["skipped"])


def test_same_inputs_give_identical_tables_and_swapped_inputs_change_them(tmp_path, b1, b0):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _report(a, b1[0], b0, extra=_b1_extra(b1))
    _report(b, b1[0], b0, extra=_b1_extra(b1))
    for f in sorted(a.glob("*.csv")) + sorted(a.glob("*.tex")) + sorted(a.glob("*.pdf")):
        assert f.read_bytes() == (b / f.name).read_bytes(), f.name  # PDFs: SOURCE_DATE_EPOCH
    # swap B1's summary (bootstrap seed 1): B1's inferential tables change, B0's do not
    c = tmp_path / "c"
    _report(c, b1[1], b0, extra=_b1_extra(b1))
    # (Holm's p-values are 1/41 multiples at 40 resamples and may coincide across the seeds)
    for name in ("b1_h2_tost", "b1_h3_regression", "b1_h3_family_term", "b1_named_contrast"):
        assert (a / f"{name}.csv").read_bytes() != (c / f"{name}.csv").read_bytes(), name
    for name in B0_TABLES + B2_TABLES + ("b1_h2_power", "b1_seed_rule"):
        assert (a / f"{name}.csv").read_bytes() == (c / f"{name}.csv").read_bytes(), name
    # swap stage a's table: stage a's readings change, B1's do not
    d = tmp_path / "d"
    _report(d, b1[0], {**b0, "a": b0["a_swapped"]}, extra=_b1_extra(b1))
    assert (a / "b0_stage_a_status.csv").read_bytes() != (d / "b0_stage_a_status.csv").read_bytes()
    for name in B1_TABLES + B2_TABLES:
        assert (a / f"{name}.csv").read_bytes() == (d / f"{name}.csv").read_bytes(), name
    # swap to the run demoted by the power rule (h2.confirmatory false, --h2-power with other
    # per-run SDs; same bootstrap seed): the power table and the tables that follow the rule
    # (H2's role, the Holm family and the sensitivity table's Holm rows) change, nothing else
    e = tmp_path / "e"
    _report(e, b1["demoted"], b0,
            extra=[*_b1_extra(b1, power=False), "--power", b1["power_b"]])  # fmt: skip
    follow = ("b1_h2_power", "b1_h2_tost", "b1_holm", "b1_sensitivity", "b1_sensitivity_collapsed",
              "b1_sensitivity_unstable_or_collapsed")  # fmt: skip
    for name in follow:
        assert (a / f"{name}.csv").read_bytes() != (e / f"{name}.csv").read_bytes(), name
    for name in [n for n in B1_TABLES + B2_TABLES + B0_TABLES if n not in follow]:
        assert (a / f"{name}.csv").read_bytes() == (e / f"{name}.csv").read_bytes(), name


def test_default_out_is_outside_the_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(tmp_path / "data"))
    args = mr.parse_args([])
    assert Path(args.out) == tmp_path / "data" / "report"
    assert REPO not in Path(args.out).parents


def test_latex_escapes_names():
    assert mr.tables.tex_escape("fam_D1_0.2 & 50%") == r"fam\_D1\_0.2 \& 50\%"
    # novelty_bh < 0.2 in a note: OT1 text mode would print < and > as other glyphs
    assert mr.tables.tex_escape("a < b > c") == r"a \textless{} b \textgreater{} c"
    assert mr.tables.fmt(None) == "--"
    assert mr.tables.fmt(-0.0123456) == "$-0.01235$"
    assert mr.tables.fmt(3.2e-5) == r"$3.200\times10^{-5}$"  # trailing zeros kept
    assert mr.tables.fmt(0.5) == "$0.5000$" and mr.tables.fmt(2.0) == "$2.000$"
    assert (
        mr.tables.fmt(1.0484, 5) == "$1.0484$" and mr.tables.fmt(12345.0, 2) == r"$1.2\times10^{4}$"
    )
    assert mr.tables.fmt(True) == "yes"


@pytest.mark.git
def test_the_report_writes_nothing_into_the_checkout(tmp_path, b0):
    def status():
        r = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                            "--untracked-files=all"], capture_output=True, text=True, check=True)  # fmt: skip
        return set(r.stdout.splitlines())

    before = status()
    _report(tmp_path / "o", b0=b0)
    assert status() == before


def _without_power_record(summ):
    """A prior_summary.json run without --h2-power (registered_complete lists it as missing)."""
    del summ["h2_power"]


def test_power_rule_exploratory_without_the_summarys_record_is_refused(b1, tmp_path):
    """A --power that demotes H2 next to a summary run without --h2-power is refused:
    the report never applies Holm itself."""
    pw = json.loads(b1["power_b"].read_text())
    assert pw["decision"]["h2_exploratory"] is True  # a = 0.05 on Q_j: half-width above 0.1 R
    out = tmp_path / "o"
    with pytest.raises(SystemExit) as e:
        _report(out, _patched(b1, tmp_path, _without_power_record),
                extra=("--power", b1["power_b"], "--b2", b1["b2"]))  # fmt: skip
    msg = str(e.value.code)
    assert "--h2-power" in msg and "prior_summary.py" in msg and "exploratory" in msg
    assert not out.exists() or not list(out.glob("b1_*"))
    # the power rule not met: the summary is formatted as given, with H2 in its Holm family
    holm = _summ(b1)["confirmatory"]["holm"]
    man = _report(tmp_path / "o2", _patched(b1, tmp_path, _without_power_record), extra=("--power", b1["power"]))  # fmt: skip
    assert man["warnings"] == []
    rows = {r["hypothesis"]: r for r in _csv(tmp_path / "o2" / "b1_holm.csv")}
    assert "p_holm_summary" not in rows["H2"]  # no second Holm, so no column for one
    for h, r in holm.items():
        assert rows[h]["in_holm_family"] == "True" and _num(rows[h]["p_holm"]) == r["p_holm"]
    sens = {r["quantity"]: r for r in _csv(tmp_path / "o2" / "b1_sensitivity.csv")}
    assert _num(sens["Holm p H2"]["main"]) == holm["H2"]["p_holm"]


def test_h2_demoted_by_prior_summary_is_formatted_as_recorded(b1, tmp_path):
    """A summary that demoted H2 (--h2-power) is formatted as recorded: H2 exploratory,
    Holm as given, the power table from its h2_power record."""
    summ = json.loads(b1["demoted"].read_text())
    c = summ["confirmatory"]
    assert c["h2"]["confirmatory"] is False and set(c["holm"]) == {"H3", "H4"}
    out = tmp_path / "o"
    man = _report(out, b1["demoted"], extra=("--b2", b1["b2"]))
    assert man["warnings"] == [] and man["not_formatted"] == []
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h2_tost"] == "exploratory" and roles["b1_h2_forest"] == "exploratory"
    assert roles["b1_holm"] == "confirmatory" and roles["b1_h2_power"] == "provenance"
    assert all(r["role"] == "exploratory" for r in _csv(out / "b1_h2_tost.csv"))
    assert "power rule" in (out / "b1_h2_tost.tex").read_text()
    rows = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert rows["H2"]["in_holm_family"] == "False" and rows["H2"]["role"] == "exploratory"
    assert _num(rows["H2"]["p"]) == c["h2"]["p"] and rows["H2"]["p_holm"] == ""
    assert rows["H2"]["note"] == c["h2"]["role"]
    for h, r in c["holm"].items():
        assert rows[h]["in_holm_family"] == "True" and _num(rows[h]["p_holm"]) == r["p_holm"]
        assert "p_holm_summary" not in rows[h]  # the summary's own Holm: nothing recomputed
    sens = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    assert "Holm p H2" not in sens and _num(sens["Holm p H3"]["main"]) == c["holm"]["H3"]["p_holm"]
    pw = summ["h2_power"]
    prow = {(r["measure"], r["tau"]): r for r in _csv(out / "b1_h2_power.csv")}
    for m, b in pw["by_measure"].items():
        for tau, hw in b["half_width"].items():
            assert _num(prow[(m, tau)]["half_width"]) == hw


def test_the_power_table_comes_from_the_summarys_record(b1, tmp_path):
    """The power table is the summary's h2_power record; a different --power file is
    refused (SHA-256)."""
    out = tmp_path / "o"
    man = _report(out, b1[0])
    (o,) = [o for o in man["outputs"] if o["path"] == "b1_h2_power.csv"]
    assert o["source"] == "prior_summary.json"
    pw = _summ(b1)["h2_power"]
    assert pw["sha256"] == mr.sha256(b1["power"])
    rows = {(r["measure"], r["tau"]): r for r in _csv(out / "b1_h2_power.csv")}
    assert len(rows) == sum(len(b["half_width"]) for b in pw["by_measure"].values())
    for m, b in pw["by_measure"].items():
        for tau, hw in b["half_width"].items():
            assert _num(rows[(m, tau)]["half_width"]) == hw
    with pytest.raises(SystemExit) as e:
        _report(tmp_path / "o2", b1[0], extra=("--power", b1["power_b"]))
    assert "--power" in str(e.value.code) and "h2_power" in str(e.value.code)


def test_h3_rank_is_reported_and_a_sensitivity_fit_not_identified_is_named(b1, tmp_path):
    """The regression table carries the fit's rank, and a rank-deficient H3 fit in rule
    1.4's sensitivity analysis is named."""
    out = tmp_path / "o"
    _report(out, b1[0])
    fit = _summ(b1)["confirmatory"]["h3"]["fit"]
    for r in _csv(out / "b1_h3_regression.csv"):
        assert int(r["rank"]) == fit["rank"] and int(r["n_params"]) == fit["n_params"]
    assert f"rank {fit['rank']} of {fit['n_params']}" in (out / "b1_h3_regression.tex").read_text()

    def edit(summ):
        a3 = summ["sensitivity_excluding_unstable"]["confirmatory"]["h3"]
        a3["fit"]["rank_deficient"] = True
        a3["fit"]["rank"] = a3["fit"]["n_params"] - 1
        a3["note"] = (
            "not identified in this sensitivity analysis (rank 1 of 2): left out of its Holm"
        )
        summ["sensitivity_excluding_unstable"]["confirmatory"]["holm"].pop("H3", None)

    out = tmp_path / "o2"
    man = _report(out, _patched(b1, tmp_path, edit))
    assert man["not_formatted"] == []
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    assert (
        rows["H3 identified"]["main"] == "True" and rows["H3 identified"]["sensitivity"] == "False"
    )
    assert "not identified" in (out / "b1_sensitivity.tex").read_text()


def test_h3_figure_is_labelled_as_what_it_shows(b1, tmp_path, figs):
    """Under the singleton offset the points are E_j per pair, not H3's outcome: the y label says
    so, the zero line and the CI kind are named in the legend."""
    _report(tmp_path / "o", b1[0])
    h3 = figs["b1_h3_outcome_vs_K"]
    assert any("not offset" in y for y in h3["ylabel"])
    assert "Qj.G_Pp_over_unit" not in h3["ylabel"]
    assert any("zero" in t for t in h3["legend"])
    ci = _summ(b1)["confirmatory"]["ci"]
    assert any(ci in t for t in figs["b1_h2_forest"]["legend"])


def test_h2_forest_reference_lines_are_distinct_and_labelled(b1, tmp_path, figs):
    """The zero line is not in the gridline colour, the TOST margin is named in R(f_Q) units,
    and both margin lines lie inside the x limits."""
    _report(tmp_path / "o", b1[0])
    fig = figs["b1_h2_forest"]
    margin = _summ(b1)["confirmatory"]["h2"]["margin"]
    assert any("TOST margin" in t and "R(f_Q)" in t for t in fig["legend"])
    assert any("zero gap" in t for t in fig["legend"])
    for ax in fig["axes"]:
        zero = [v for v in ax["vlines"] if v[0] == 0]
        assert zero and all(color != ax["grid"] for _, color, _ in zero)
        lo, hi = ax["xlim"]
        width = hi - lo
        for x in (-margin, margin):
            assert any(abs(v[0] - x) < 1e-12 for v in ax["vlines"])
            assert lo + 0.02 * width < x < hi - 0.02 * width
        assert not any(t.strip().endswith(" R") for t in ax["texts"])


# Re-runs into one --out ---------------------------------------------------------------------------


def _report_files(out):
    return {p.name for p in out.iterdir() if p.suffix in (".csv", ".tex", ".pdf")}


def test_a_rerun_into_the_same_out_removes_the_earlier_outputs(tmp_path, b0):
    out = tmp_path / "o"
    first = _report(out, b0=b0)
    assert {"b0_stage_a_status.csv", "b0_stage_a.pdf"} <= {o["path"] for o in first["outputs"]}
    man = _report(out)
    assert not (out / "b0_stage_a_status.csv").exists() and not (out / "b0_stage_a.pdf").exists()
    assert _report_files(out) == {o["path"] for o in man["outputs"]}
    assert man["stale"] == [] and man["status"] == "complete"
    assert "b0_stage_a_status.tex" in man["cleared"]


def test_report_files_no_manifest_lists_are_refused_unless_clean(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "old_table.tex").write_text("% hand-made")
    (out / "notes.txt").write_text("kept")
    with pytest.raises(SystemExit) as e:
        _report(out)
    assert "--clean" in str(e.value.code) and "old_table.tex" in str(e.value.code)
    man = _report(out, extra=("--clean",))
    assert not (out / "old_table.tex").exists() and (out / "notes.txt").exists()
    assert "old_table.tex" in man["cleared"]


def test_finish_flags_and_refuses_stale_files(tmp_path):
    from report.tables import Col, Report

    out = tmp_path / "o"
    rep = Report(out)
    rep.table("t", [Col("a")], [{"a": 1}], caption="c", role="descriptive", source="s")
    (out / "late.pdf").write_bytes(b"%PDF")  # e.g. a file another process wrote
    with pytest.raises(SystemExit) as e:
        rep.finish({})
    assert "late.pdf" in str(e.value.code)
    man = json.loads((out / "manifest.json").read_text())
    assert man["stale"] == ["late.pdf"] and man["status"] == "stale"


def test_a_failed_run_leaves_a_manifest_the_next_run_clears(b1, tmp_path):
    b2 = json.loads(b1["b2"].read_text())
    b2["h4"]["r"] += 0.01
    other = tmp_path / "b2_summary.json"
    other.write_text(json.dumps(b2))
    out = tmp_path / "o"
    with pytest.raises(SystemExit):
        _report(out, b1[0], extra=("--b2", other))
    man = json.loads((out / "manifest.json").read_text())
    assert man["status"] == "failed" and "H4" in man["error"]
    assert _report_files(out) == {o["path"] for o in man["outputs"]}
    man = _report(out)
    assert man["status"] == "complete"
    assert _report_files(out) == {o["path"] for o in man["outputs"]} == set()


# H3's registration label and the covariate names -------------------------------------------------

H3_PART = "H3 is the registered statement"


def _registered_h3(summ):
    """The summary's H3 turned into the registered statement: the registered covariates in the
    fit (synthetic numbers) and prior_summary.py's registered_complete part set to True."""
    from cpfn.eval import prior_exp

    h3 = summ["confirmatory"]["h3"]
    h3["covariates"] = list(prior_exp.REGISTERED_COVARIATES)
    fit, cl = h3["fit"], h3["cluster"]
    for i, t in enumerate(prior_exp.REGISTERED_COVARIATES):
        if t not in fit["coef"]:
            fit["coef"][t] = 0.01 * (i + 1)
            fit["ci"][t] = [0.01 * i - 0.02, 0.01 * i + 0.04]
            fit["p_greater"][t], fit["p_less"][t] = 0.2, 0.8
            cl["ci"][t] = [0.01 * i - 0.03, 0.01 * i + 0.05]
    rc = summ["registered_complete"]
    key = next(k for k in rc["parts"] if k.startswith(H3_PART))
    rc["parts"][key] = True
    rc["missing"] = [k for k in rc["missing"] if k != key]


def test_h3_with_the_registered_covariates_is_confirmatory_and_named(b1, tmp_path):
    """With the registered H3 statement, H3's outputs are confirmatory and the covariates
    carry their registered names."""
    out = tmp_path / "o"
    man = _report(out, _patched(b1, tmp_path, _registered_h3))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h3_regression"] == "confirmatory"
    assert roles["b1_h3_family_term"] == "confirmatory"
    tex = (out / "b1_h3_regression.tex").read_text()
    assert "registered regression" in tex and "\\caption{[registered] " in tex
    for label in (
        "log novelty",
        r"$d_\mathrm{rel}$",
        r"spread ($K\geq2$)",
        r"inside range ($K\geq2$)",
        r"spread $\times$ inside",
    ):
        assert label in tex, label
    for code in ("log\\_novelty", "spread\\_k2", "in\\_range\\_k2", "spread\\_x\\_in\\_k2"):
        assert code not in tex, code
    rows = {r["term"]: r for r in _csv(out / "b1_h3_regression.csv")}
    assert rows["K"]["role"] == "confirmatory (H3, one-sided greater)"
    assert rows["d_rel"]["role"] == "registered model term"
    fam = {(r["family_term"], r["term"]): r for r in _csv(out / "b1_h3_family_term.csv")}
    assert fam[("singleton", "K")]["role"] == "confirmatory (H3, one-sided greater)"
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H3"]["role"] == "confirmatory"


def test_h3_not_the_registered_statement_is_not_labelled_confirmatory(full, b1, tmp_path):
    """H3 that is not the registered statement (or has other covariates) is never
    labelled registered or confirmatory."""
    out, man = full
    rc = _summ(b1)["registered_complete"]["parts"]
    assert not next(v for k, v in rc.items() if k.startswith(H3_PART))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    caps = {Path(o["path"]).stem: o["caption"] for o in man["outputs"]}
    for name in ("b1_h3_regression", "b1_h3_family_term", "b1_h3_outcome_vs_K"):
        assert roles[name] != "confirmatory", name
        cap = caps[name].replace("not the registered H3 statement (b1_registered_complete)", "")
        assert "registered" not in cap.replace("not the registered", ""), name
    for name in ("b1_h3_regression", "b1_h3_family_term"):
        tex = (out / f"{name}.tex").read_text()
        assert "\\caption{[descriptive] " in tex and "not the registered H3 statement" in tex, name
        assert "b1\\_registered\\_complete" in tex, name
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H3"]["role"] != "confirmatory"
    assert "not the registered H3 statement" in holm["H3"]["note"]

    def edit(summ):
        _registered_h3(summ)
        summ["confirmatory"]["h3"]["covariates"] = ["K", "log_novelty"]

    o2 = tmp_path / "o2"
    man = _report(o2, _patched(b1, tmp_path, edit))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h3_regression"] == "exploratory"
    assert "not the registered H3 statement" in (o2 / "b1_h3_regression.tex").read_text()


# B0 figures: the threshold line is labelled -------------------------------------------------------


def test_b0_threshold_line_is_labelled(b0, tmp_path, figs):
    """The Delta_B = 0.1 R_P'(f_P') line of fig_b0._ratio_axes carries a label that the legends of
    b0_stage_a's first panel and of b0_stage_b show."""
    _report(tmp_path / "o", b0=b0)
    for name in ("b0_stage_a", "b0_stage_b"):
        fig = figs[name]
        assert any("0.1" in t and "threshold" in t for t in fig["legend"]), (name, fig["legend"])
    first = figs["b0_stage_a"]["axes"][0]
    assert any(abs(y - fig_b0.THRESHOLD) < 1e-12 and "threshold" in lab
               for y, _, lab in first["hlines"])  # fmt: skip
    for ax in figs["b0_stage_b"]["axes"]:
        assert any(abs(y - fig_b0.THRESHOLD) < 1e-12 for y, _, _ in ax["hlines"])


# H2, H3 and H4 labels follow registered_complete ---------------------------------------------------

H2_PART = "H2 TOST per measure"


def _h2_not_registered(summ):
    """H2 as prior_summary.py writes it when the registered statement is incomplete: by_measure
    holds Q_j only, so registered_complete records the part "H2 TOST per measure ..." as False."""
    h2 = summ["confirmatory"]["h2"]
    h2["by_measure"] = {"Qj": h2["by_measure"]["Qj"]}
    rc = summ["registered_complete"]
    key = next(k for k in rc["parts"] if k.startswith(H2_PART))
    rc["parts"][key] = False
    rc["missing"] = [*rc["missing"], key]


def test_h2_not_the_registered_statement_is_not_labelled_confirmatory(b1, tmp_path):
    """H2 is confirmatory only when registered_complete records its TOST part; otherwise
    its outputs are exploratory."""
    assert next(v for k, v in _summ(b1)["registered_complete"]["parts"].items()
                if k.startswith(H2_PART))  # fmt: skip
    out = tmp_path / "o"
    man = _report(out, _patched(b1, tmp_path, _h2_not_registered))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h2_tost"] == "exploratory" and roles["b1_h2_forest"] == "exploratory"
    rows = _csv(out / "b1_h2_tost.csv")
    assert rows and all(r["role"].startswith("exploratory") for r in rows)
    assert all("not the registered H2 statement" in r["role"] for r in rows)
    tex = (out / "b1_h2_tost.tex").read_text()
    assert "\\caption{[descriptive] " in tex and "b1\\_registered\\_complete" in tex
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H2"]["role"] == "exploratory"
    assert "not the registered H2 statement" in holm["H2"]["note"]


def test_h2_without_a_registered_complete_record_is_not_labelled_confirmatory(b1, tmp_path):
    """A summary without registered_complete is not labelled registered (as for H3)."""
    out = tmp_path / "o"
    man = _report(out, _patched(b1, tmp_path, lambda s: s.pop("registered_complete")))  # fmt: skip
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h2_tost"] == "exploratory" and roles["b1_h2_forest"] == "exploratory"
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H2"]["role"] == "exploratory"


def test_family_term_table_marks_only_h3s_coefficient_confirmatory(b1, tmp_path):
    """In b1_h3_family_term only the primary fit's H3 coefficient row is confirmatory."""
    out = tmp_path / "o"
    _report(out, _patched(b1, tmp_path, _registered_h3))
    rows = _csv(out / "b1_h3_family_term.csv")
    conf = [r for r in rows if r["role"].startswith("confirmatory")]
    assert len(conf) == 1
    assert (conf[0]["family_term"], conf[0]["term"]) == ("singleton", "K")
    assert conf[0]["role"] == "confirmatory (H3, one-sided greater)"
    reg = {r["role"] for r in rows if r["family_term"] == "singleton" and r["term"] != "K"}
    assert reg == {"registered model term (primary fit)"}
    out2 = tmp_path / "o2"
    _report(out2, b1[0])
    assert not any(r["role"].startswith("confirmatory")
                   for r in _csv(out2 / "b1_h3_family_term.csv"))  # fmt: skip


def test_h4_role_agrees_between_b1_h4_and_holm(b1, tmp_path):
    """A summary without confirmatory.h4 (H4 not in its Holm family) next to a --b2 file
    whose H4 says confirmatory: b1_h4 and the b1_holm H4 row give the same role."""

    def edit(summ):
        summ["confirmatory"].pop("h4")
        summ["confirmatory"]["holm"].pop("H4")

    b2 = json.loads(b1["b2"].read_text())
    assert b2["h4"]["confirmatory"] is True
    out = tmp_path / "o"
    man = _report(out, _patched(b1, tmp_path, edit),
                  extra=("--b2", b1["b2"]))  # fmt: skip
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert roles["b1_h4"] == holm["H4"]["role"] == "exploratory"
    (row,) = _csv(out / "b1_h4.csv")
    assert row["confirmatory"] == "True"  # the B2 record's flag stays in its column


def test_help_shows_the_whole_first_paragraph(monkeypatch, capsys):
    """--help's description is the docstring's whole first paragraph."""
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit):
        mr.parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    first = " ".join(mr.__doc__.split("\n\n")[0].split())
    assert first and first in text


# An incomplete B1 at the analysis: the coverage rule

COVERAGE_PART = t24.ps.COVERAGE_PART


def test_coverage_table_lists_analysed_over_total_per_K(full, b1):
    """b1_coverage: prior_summary.py's coverage record as given, one row per K and one for all
    pairs (analysed, total, share, the threshold of H3's coverage rule and whether it is met)."""
    out, man = full
    cov = _summ(b1)["coverage"]
    rows = {r["K"]: r for r in _csv(out / "b1_coverage.csv")}
    assert set(rows) == {*cov["by_K"], "all"}
    for k, v in cov["by_K"].items():
        r = rows[k]
        assert (int(r["analysed"]), int(r["total"])) == (v["analysed"], v["total"])
        assert _num(r["share"]) == v["share"] and _num(r["min_share"]) == 0.5
        assert r["meets"] == str(k not in cov["h3"]["failing_K"])
    r = rows["all"]
    assert (int(r["analysed"]), int(r["total"])) == (cov["n_analysed"], cov["n_design_pairs"])
    assert _num(r["share"]) == cov["share"] and _num(r["min_share"]) == 0.9
    assert r["meets"] == str(cov["h3"]["meets_overall"])
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_coverage"] == "provenance"
    tex = (out / "b1_coverage.tex").read_text()
    # the stated time is B1's cutoff
    assert mr.tables.tex_escape(cov["stated_time_note"]) in tex


def test_an_incomplete_b1_is_formatted_as_prior_summary_recorded_it(b1, tmp_path):
    """An incomplete B1 (one run unfinished, 4 of 6 pairs): coverage, H3 exploratory and
    outside Holm, all as prior_summary.py recorded it."""
    root = b1["root"]
    runs = tmp_path / "runs_b1"
    shutil.copytree(root / "runs" / "b1", runs)
    (runs / "W+S" / "seed1" / "eval_summary.json").unlink()
    out = tmp_path / "ps"
    t24.ps.main(["--runs", str(runs), "--design", str(root / "design.json"),
                 "--evalsets", str(b1["evalsets"]), "--n-boot", "40", "--out", str(out),
                 "--allow-dirty", "--analysis", str(root / "spec.json"),
                 "--b0-ci", str(root / "ci.csv"), "--b2-summary", str(b1["b2"]),
                 "--f12", str(root / "f12.json"), "--h2-power", str(b1["power"]),
                 "--committed-spec", str(root / "spec.json"), "--skip-missing"])  # fmt: skip
    summ = json.loads((out / "prior_summary.json").read_text())
    c, cov = summ["confirmatory"], summ["coverage"]
    assert cov["n_analysed"] == 4 and c["h3"]["confirmatory"] is False and "H3" not in c["holm"]
    rep = tmp_path / "o"
    man = _report(rep, out / "prior_summary.json",
                  extra=("--b2", b1["b2"]))  # fmt: skip
    assert man["not_formatted"] == []
    rows = {r["K"]: r for r in _csv(rep / "b1_coverage.csv")}
    assert (rows["1"]["analysed"], rows["1"]["total"]) == ("3", "5")
    assert (rows["all"]["analysed"], rows["all"]["total"]) == ("4", "6")
    assert rows["all"]["meets"] == "False"
    assert rows["1"]["skipped"] == "W + S; S + W"
    tex = (rep / "b1_coverage.tex").read_text()
    assert "H3 confirmatory under the coverage rule: no" in tex
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h3_regression"] == "exploratory"
    assert roles["b1_h3_family_term"] == "exploratory"
    assert "B1 incomplete" in (rep / "b1_h3_regression.tex").read_text()
    assert not any(r["role"].startswith("confirmatory")
                   for r in _csv(rep / "b1_h3_family_term.csv"))  # fmt: skip
    holm = {r["hypothesis"]: r for r in _csv(rep / "b1_holm.csv")}
    assert holm["H3"]["in_holm_family"] == "False" and holm["H3"]["role"] == "exploratory"
    assert holm["H3"]["note"] == c["h3"]["role"] and holm["H3"]["p_holm"] == ""
    assert holm["H2"]["in_holm_family"] == "True"
    parts = {r["part"]: r["present"] for r in _csv(rep / "b1_registered_complete.csv")}
    assert parts[COVERAGE_PART] == "False"
    reading = summ["registered_complete"]["reading"]
    assert mr.tables.tex_escape(reading) in (rep / "b1_registered_complete.tex").read_text()


def test_a_registered_h3_below_the_coverage_rule_is_exploratory(b1, tmp_path):
    """A registered H3 demoted by the coverage rule: its tables are exploratory and no
    family-term row is confirmatory."""
    role = "exploratory: the incomplete-B1 rule ..."

    def edit(summ):
        _registered_h3(summ)
        summ["confirmatory"]["h3"].update(confirmatory=False, role=role)
        summ["confirmatory"]["holm"].pop("H3")

    out = tmp_path / "o"
    man = _report(out, _patched(b1, tmp_path, edit))
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert roles["b1_h3_regression"] == roles["b1_h3_family_term"] == "exploratory"
    rows = {r["term"]: r for r in _csv(out / "b1_h3_regression.csv")}
    assert rows["K"]["role"].startswith("exploratory") and "B1 incomplete" in rows["K"]["role"]
    assert rows["d_rel"]["role"] == "registered model term"
    assert "coverage thresholds" in (out / "b1_h3_regression.tex").read_text()
    assert not any(r["role"].startswith("confirmatory")
                   for r in _csv(out / "b1_h3_family_term.csv"))  # fmt: skip
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H3"]["in_holm_family"] == "False" and holm["H3"]["note"] == role


def test_an_older_summary_without_coverage_skips_the_table(b1, tmp_path):
    def edit(summ):
        summ.pop("coverage")

    man = _report(tmp_path / "o", _patched(b1, tmp_path, edit))
    assert any(s["block"] == "b1_coverage" for s in man["skipped"])


# The seed-replicate t and the power rule's half-widths beside the deciding one


def test_the_seed_t_summary_is_formatted_as_the_deciding_test(b1, tmp_path):
    """Under the seed-replicate t, the tables carry its statistics as the deciding test
    and the joint bootstrap's beside them as descriptive."""
    summ = json.loads(b1["seed_t"].read_text())
    c = summ["confirmatory"]
    assert c["inference"] == "seed_t"
    out = tmp_path / "o"
    man = _report(out, b1["seed_t"],
                  extra=("--b2", b1["b2"], "--power", b1["power"]))  # fmt: skip
    assert man["not_formatted"] == []
    # H2: per measure the seed-t TOST (deciding) and the bootstrap's (descriptive)
    rows = {r["measure"]: r for r in _csv(out / "b1_h2_tost.csv")}
    for m, t in c["h2"]["seed_t"]["by_measure"].items():
        r, b = rows[m], c["h2"]["by_measure"][m]
        assert _num(r["point"]) == t["point"] and _num(r["se"]) == t["se"]
        assert int(r["df"]) == t["df"] == 3 and _num(r["p"]) == t["p"]  # B1's four seeds
        assert [_num(r["ci_lo"]), _num(r["ci_hi"])] == t["ci"]
        assert _num(r["t_lower"]) == t["t_lower"] and _num(r["t_upper"]) == t["t_upper"]
        assert _num(r["p_lower"]) == t["p_lower"] and _num(r["p_upper"]) == t["p_upper"]
        assert r["equivalent"] == str(t["equivalent"])
        assert r["per_seed"] == "; ".join(repr(v) for v in t["per_seed"])
        assert [_num(r["boot_ci_lo"]), _num(r["boot_ci_hi"])] == b["ci"]
        assert _num(r["p_bootstrap"]) == b["p"] and r["ci_kind"] == "seed_t"
    assert _num(rows["H2 (all measures)"]["p"]) == c["h2"]["p"] == c["h2"]["seed_t"]["p"]
    assert _num(rows["H2 (all measures)"]["p_bootstrap"]) == c["h2"]["p_bootstrap"]
    tex = (out / "b1_h2_tost.tex").read_text()
    assert "seed-replicate t" in tex and "descriptive" in tex
    # H3: the tested coefficient's seed-t; the bootstrap's interval and p descriptive
    rows = {r["term"]: r for r in _csv(out / "b1_h3_regression.csv")}
    st = c["h3"]["seed_t"]
    k = rows["K"]
    assert _num(k["seed_t_point"]) == st["point"] and _num(k["seed_t_se"]) == st["se"]
    assert _num(k["seed_t_t"]) == st["t"] and int(k["seed_t_df"]) == 3
    assert _num(k["p_registered"]) == c["h3"]["p"] == st["p"]
    assert _num(k["p_greater"]) == c["h3"]["fit"]["p_greater"]["K"] == c["h3"]["p_bootstrap"]
    assert k["per_seed"] == "; ".join(repr(v) for v in st["per_seed"])
    assert rows["intercept"]["seed_t_se"] == ""  # only H3's coefficient is tested
    tex = (out / "b1_h3_regression.tex").read_text()
    assert "seed-replicate t" in tex and "descriptive" in tex
    # H4: the seed-t of the per-seed r (from b2_summary.py) decides; the pooled r and its
    # bootstrap interval are descriptive
    (row,) = _csv(out / "b1_h4.csv")
    s4 = c["h4"]["seed_t"]
    assert _num(row["p"]) == c["holm"]["H4"]["p"] == s4["p"]
    assert _num(row["seed_t_point"]) == s4["point"] and _num(row["seed_t_se"]) == s4["se"]
    assert _num(row["seed_t_t"]) == s4["t"] and int(row["seed_t_df"]) == 2  # B2's three seeds
    assert row["test"] == "seed-replicate t (2 df)"
    assert _num(row["p_bootstrap"]) == c["h4"]["p_bootstrap"]
    assert _num(row["r"]) == c["h4"]["r"]
    assert [_num(row["ci_lo"]), _num(row["ci_hi"])] == c["h4"]["ci"]
    assert "seed-replicate t" in (out / "b1_h4.tex").read_text()
    # Holm: the family and its adjusted p-values as prior_summary.py gives them, on the seed-t p
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    # each test with its own df: H2 and H3 on B1's four seeds, H4 on B2's three
    for h, key, df in (("H2", "h2", 3), ("H3", "h3", 3), ("H4", "h4", 2)):
        assert _num(holm[h]["p"]) == c["holm"][h]["p"] == c[key]["seed_t"]["p"]
        assert _num(holm[h]["p_holm"]) == c["holm"][h]["p_holm"]
        assert holm[h]["test"] == f"seed-replicate t ({df} df)" and c[key]["seed_t"]["df"] == df
        assert _num(holm[h]["p_bootstrap"]) == c[key]["p_bootstrap"]
    assert "seed-replicate t" in (out / "b1_holm.tex").read_text()


def test_the_test_label_reads_each_blocks_df(b1, tmp_path):
    """The "test" label carries each hypothesis' own seed-t df."""
    summ = json.loads(b1["seed_t"].read_text())
    summ["confirmatory"]["h3"]["seed_t"]["df"] = 5
    path = tmp_path / "prior_summary.json"
    path.write_text(json.dumps(summ))
    out = tmp_path / "o"
    _report(out, path, extra=("--b2", b1["b2"]))
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H2"]["test"] == "seed-replicate t (3 df)"
    assert holm["H3"]["test"] == "seed-replicate t (5 df)"
    assert holm["H4"]["test"] == "seed-replicate t (2 df)"
    (row,) = _csv(out / "b1_h4.csv")
    assert row["test"] == "seed-replicate t (2 df)"


def test_a_summary_before_the_seed_t_reads_as_the_joint_bootstrap(full, b1):
    out, _ = full
    c = _summ(b1)["confirmatory"]
    assert c["inference"] == t24.ps.PRE_SEED_T == mr.b1.PRE_SEED_T
    assert c["inference"].startswith("joint bootstrap")
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert all(holm[h]["test"] == c["inference"] for h in c["holm"])
    rows = {r["measure"]: r for r in _csv(out / "b1_h2_tost.csv")}
    assert "se" not in rows["Qj"] and rows["Qj"]["ci_kind"] == "corrected"


def test_a_b2_summary_with_another_seed_t_is_refused(b1, tmp_path):
    b2 = json.loads(b1["b2"].read_text())
    b2["h4"]["seed_t"]["p"] /= 2
    other = tmp_path / "b2_summary.json"
    other.write_text(json.dumps(b2))
    with pytest.raises(SystemExit) as e:
        _report(tmp_path / "o", b1["seed_t"], extra=("--b2", other))
    assert "b2_summary" in str(e.value.code) and "seed" in str(e.value.code)


def test_the_b2_tables_name_the_seed_t_as_deciding(b1, tmp_path):
    out = tmp_path / "o"
    _report(out, extra=("--b2", b1["b2"]))
    b2 = json.loads(b1["b2"].read_text())
    st = b2["h4"]["seed_t"]
    tex = (out / "b2_h4_pairs.tex").read_text()
    assert "seed-replicate t" in tex and f"{st['p']:.4g}" in tex and "descriptive" in tex
    (row,) = _csv(out / "b1_h4.csv")  # --b2 alone: H4's slot from B2's record
    assert _num(row["p"]) == st["p"] and _num(row["p_bootstrap"]) == b2["h4"]["p"]


def test_the_power_table_reports_the_beside_half_widths(full, b1):
    out, _ = full
    pw = _summ(b1)["h2_power"]
    bes = pw["beside"]
    rows = {(r["measure"], r["tau"]): r for r in _csv(out / "b1_h2_power.csv")}
    for m, b in pw["by_measure"].items():
        for tau in b["half_width"]:
            r = rows[(m, tau)]
            assert _num(r["hw_z_0.975"]) == bes["by_measure"][m]["z_0.975"][tau]
            # t on 3 df at B1's four seeds
            assert _num(r["hw_t3_0.95"]) == bes["by_measure"][m]["t3_0.95"][tau]
            assert _num(r["hw_t3_0.975"]) == bes["by_measure"][m]["t3_0.975"][tau]
    tex = (out / "b1_h2_power.tex").read_text()
    assert "not deciding" in tex


# The collapse diagnostic and the sensitivity analyses (a) and (b)


def test_the_collapse_table_shows_the_distribution_and_the_interpretation(full, b1):
    """b1_collapse: the distribution by prior size and seed, each collapsed run, and the
    interpretation sentences, as prior_summary.py records them."""
    out, man = full
    col = _summ(b1)["collapse"]
    assert col["n_collapsed"] == 1 and col["runs"][0]["run"] == COLLAPSED
    rows = _csv(out / "b1_collapse.csv")
    size = {r["key"]: r for r in rows if r["group"] == "prior size"}
    assert set(size) == set(col["by_prior_size"])
    for k, v in col["by_prior_size"].items():
        assert (int(size[k]["runs"]), int(size[k]["collapsed"])) == (v["runs"], v["collapsed"])
    seed = {r["key"]: r for r in rows if r["group"] == "seed"}
    assert {k: (int(r["runs"]), int(r["collapsed"])) for k, r in seed.items()} == {
        k: (v["runs"], v["collapsed"]) for k, v in col["by_seed"].items()}  # fmt: skip
    (run,) = [r for r in rows if r["group"] == "collapsed run"]
    rec = col["runs"][0]
    assert run["key"] == COLLAPSED and run["steps"] == "100000" and run["sets"] == "fam_S"
    assert run["unstable_rule_1_4"] == "False"
    for k, v in rec["tail3_ratio"].items():
        assert f"{k} {v}" in run["tail3_ratio"]
    tex = (out / "b1_collapse.tex").read_text()
    for sentence in col["interpretation"]:
        assert mr.tables.tex_escape(sentence) in tex
    caps = {Path(o["path"]).stem: o["caption"] for o in man["outputs"]}
    assert "collapse" in caps["b1_collapse"].lower()


def test_the_collapse_sensitivity_tables(full, b1):
    out, man = full
    summ = _summ(b1)
    a = summ["sensitivity_excluding_collapsed"]
    b = summ["sensitivity_excluding_unstable_or_collapsed"]
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity_collapsed.csv")}
    assert rows["excluded runs"]["sensitivity"] == COLLAPSED
    assert _num(rows["H2 p"]["sensitivity"]) == a["confirmatory"]["h2"]["p"]
    assert _num(rows["H2 p"]["main"]) == summ["confirmatory"]["h2"]["p"]
    assert _num(rows["H3 b_K"]["sensitivity"]) == a["confirmatory"]["h3"]["fit"]["coef"]["K"]
    assert rows["H4 record"]["sensitivity"] == a["confirmatory"]["h4"]["record"]
    for k, v in a["excluded_pairs_by_K"].items():
        assert rows[f"excluded pairs, K = {k}"]["sensitivity"] == f"{v['excluded']} of {v['total']}"
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity_unstable_or_collapsed.csv")}
    assert rows["excluded runs"]["sensitivity"] == "; ".join(sorted([UNSTABLE, COLLAPSED]))
    assert _num(rows["H2 p"]["sensitivity"]) == b["confirmatory"]["h2"]["p"]
    caps = {Path(o["path"]).stem: o["caption"] for o in man["outputs"]}
    assert "(a)" in caps["b1_sensitivity_collapsed"]
    assert "(b)" in caps["b1_sensitivity_unstable_or_collapsed"]
    for name in ("b1_sensitivity_collapsed", "b1_sensitivity_unstable_or_collapsed"):
        tex = (out / f"{name}.tex").read_text()
        assert mr.tables.tex_escape(summ["collapse"]["interpretation"][0]) in tex


def test_b1_sensitivity_is_unchanged_and_the_new_blocks_skip_without_them(full, b1, tmp_path):
    """A summary without the collapse blocks (prior_summary.py without --collapse-ref) gives the
    same b1_sensitivity byte for byte; b1_collapse and (a), (b) are skipped with a reason."""
    out, _ = full

    def edit(summ):
        for k in ("collapse", "sensitivity_excluding_collapsed",
                  "sensitivity_excluding_unstable_or_collapsed"):  # fmt: skip
            summ.pop(k)

    o = tmp_path / "o"
    man = _report(o, _patched(b1, tmp_path, edit))
    for ext in ("csv", "tex"):
        want = (out / f"b1_sensitivity.{ext}").read_bytes()
        assert (o / f"b1_sensitivity.{ext}").read_bytes() == want, ext
    skipped = {s["block"]: s["reason"] for s in man["skipped"]}
    for block in (
        "b1_collapse",
        "b1_sensitivity_collapsed",
        "b1_sensitivity_unstable_or_collapsed",
    ):
        assert "--collapse-ref" in skipped[block], block
    assert man["not_formatted"] == []


def test_the_b2_collapse_table(full, b1):
    out, _ = full
    col = json.loads(b1["b2"].read_text())["collapse"]
    assert [x["run"] for x in col["runs"]] == [COLLAPSED_B2]
    rows = _csv(out / "b2_collapse.csv")
    (run,) = [r for r in rows if r["group"] == "collapsed run"]
    assert run["key"] == COLLAPSED_B2 and run["sets"] == "fam_D1_0.2"
    size = {r["key"]: r for r in rows if r["group"] == "prior size"}
    assert (int(size["2"]["runs"]), int(size["2"]["collapsed"])) == (18, 1)
    tex = (out / "b2_collapse.tex").read_text()
    assert all(mr.tables.tex_escape(x) in tex for x in col["interpretation"])


# Registration labels, input checks and B2 per-run items ------------------------------------------

P10 = "P10 not converged within S"


def _roles(man):
    return {Path(o["path"]).stem: o["role"] for o in man["outputs"]}


def test_an_unregistered_summary_is_exploratory(b1, tmp_path):
    """A summary that is not the registered analysis has every hypothesis output
    written as exploratory."""
    path = b1["root"] / "out0" / "prior_summary_as_written.json"
    rc = json.loads(path.read_text())["registered_complete"]
    assert rc["registered_analysis"] is False
    out = tmp_path / "rep"
    man = _report(out, path, extra=_b1_extra(b1))
    roles = _roles(man)
    for name in ("b1_h2_tost", "b1_h2_forest", "b1_holm", "b1_h4", "b1_line41"):
        assert roles[name] == "exploratory", name
    tex = (out / "b1_h2_tost.tex").read_text()
    assert "not the registered analysis" in tex and "2,000 bootstrap resamples" in tex
    assert not any(r["role"].startswith("confirmatory") for r in _csv(out / "b1_holm.csv"))


def test_a_b2_file_other_than_the_one_read_is_refused_by_its_sha256(b1, tmp_path):
    """The same H4 numbers in another file (a byte-different copy) are refused."""
    other = tmp_path / "b2_summary.json"
    other.write_text(b1["b2"].read_text() + "\n")
    with pytest.raises(SystemExit) as e:
        _report(tmp_path / "rep", b1[0], extra=["--b2", other])
    assert "SHA-256" in str(e.value.code)


def test_h2_demoted_on_the_realised_near_set_names_that_reason(b1, tmp_path):
    """An H2 demoted by the realised power rule is not 'exploratory before any B1 data'."""

    def edit(summ):
        c = summ["confirmatory"]
        c["h2"].update(confirmatory=False, role=t24.ps.H2_REALISED_DEMOTED)
        c["holm"] = t24.ps.stats.holm({h: r["p"] for h, r in c["holm"].items() if h != "H2"})

    out = tmp_path / "rep"
    _report(out, _patched(b1, tmp_path, edit), extra=_b1_extra(b1, power=False))  # fmt: skip
    tex = (out / "b1_h2_tost.tex").read_text()
    assert "realised near set" in tex and "before any B1 data" not in tex


def test_the_seed_t_sensitivity_rows_pair_the_deciding_point_and_p(b1, tmp_path):
    """Under the seed-replicate t the sensitivity tables show its point and p together,
    labelled deciding, and the joint bootstrap's labelled descriptive."""
    out = tmp_path / "rep"
    _report(out, b1["seed_t"], extra=_b1_extra(b1))
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    summ = json.loads(b1["seed_t"].read_text())
    st = summ["confirmatory"]["h3"]["seed_t"]
    key = "H3 b_K (seed-replicate t: mean of per-seed fits, deciding)"
    assert _num(rows[key]["main"]) == pytest.approx(st["point"])
    assert _num(rows["H3 p (seed-replicate t, deciding)"]["main"]) == pytest.approx(st["p"])
    assert "H3 b_K (joint bootstrap, descriptive)" in rows
    assert (
        "H2 p (seed-replicate t, deciding)" in rows and "H4 p (seed-replicate t, deciding)" in rows
    )
    # every seed's rank in H3's table; H4's point is the mean of the per-seed r_s
    assert "rank of" in (out / "b1_h3_regression.tex").read_text()
    assert "mean of the per-seed r" in (out / "b1_h4.tex").read_text()


def test_only_b2s_removed_runs_are_named_in_the_sensitivity_notes(b1, tmp_path):
    """With no B1 run removed and B2's H4 changed, the note does not call the sensitivity
    analysis the main analysis, and B2's excluded runs are listed."""

    def edit(summ):
        s = summ["sensitivity_excluding_unstable"]
        s.update(excluded_runs=[], excluded_pairs=[], b2_excluded_runs=["b2/W_add_S/acc/seed1"],
                 b2_h4_record="b2_summary sensitivity_excluding_unstable.h4")  # fmt: skip

    out = tmp_path / "rep"
    _report(out, _patched(b1, tmp_path, edit), extra=_b1_extra(b1, b2=False))  # fmt: skip
    rows = {r["quantity"]: r for r in _csv(out / "b1_sensitivity.csv")}
    assert rows["excluded B2 runs (H4)"]["sensitivity"] == "b2/W_add_S/acc/seed1"
    tex = (out / "b1_sensitivity.tex").read_text()
    assert (
        "No unstable B1 run" in tex and "the sensitivity analysis is the main analysis" not in tex
    )


def test_a_complete_b1_says_the_stated_time_does_not_apply(full):
    out, _ = full
    tex = (out / "b1_coverage.tex").read_text()
    assert "stated time does not apply" in tex


def test_every_b2_output_carries_the_p10_note(full):
    out, man = full
    for name in (
        "b2_h4_pairs",
        "b2_deadline",
        "b2_costs",
        "b2_collapse",
        "b2_runs",
        "b2_full_context",
        "b2_h4_sensitivity",
        "b1_h4",
    ):
        assert P10 in (out / f"{name}.tex").read_text(), name
    caps = {Path(o["path"]).stem: o.get("caption", "") for o in man["outputs"]}
    assert P10 in caps["b2_h4_share"]


def test_the_b2_per_run_items_are_reported(full, b1):
    """Per-run rule 1.4 flags, the flat rule and last-quarter slope, full-context steps per arm,
    and H4's sensitivity analyses, from b2_summary.json's keys."""
    out, _ = full
    doc = json.loads(b1["b2"].read_text())
    runs = {r["run"]: r for r in _csv(out / "b2_runs.csv")}
    assert set(runs) == {d["run"] for d in doc["diagnostics"]}
    d0 = doc["diagnostics"][0]
    assert _num(runs[d0["run"]]["last_quarter_slope"]) == pytest.approx(
        d0["last_quarter_slope"]["slope"])  # fmt: skip
    fc = _csv(out / "b2_full_context.csv")
    assert {r["arm"] for r in fc} == {"rep", "acc", "orc"}
    sens = {r["analysis"]: r for r in _csv(out / "b2_h4_sensitivity.csv")}
    assert _num(sens["main"]["r"]) == pytest.approx(doc["h4"]["r"])
    assert len(sens) == 4


def test_line41_bayes_map_and_ai_split_tables(full, b1):
    out, man = full
    roles = _roles(man)
    assert roles["b1_line41"] == "confirmatory" and roles["b1_bayes_map"] == "descriptive"
    assert roles["b1_h3_ai_split"] == "descriptive"
    summ = _summ(b1)
    l41 = {r["hypothesis"]: r for r in _csv(out / "b1_line41.csv")}
    for h, rec in summ["confirmatory"]["line41"]["by_hypothesis"].items():
        assert l41[h]["case"] == rec["case"]
    holm = {r["hypothesis"]: r for r in _csv(out / "b1_holm.csv")}
    assert holm["H2"]["line41"] == summ["confirmatory"]["line41"]["by_hypothesis"]["H2"]["case"]
    assert "Collapse check" in (out / "b1_h2_tost.tex").read_text()
    bm = {r["measure"]: r for r in _csv(out / "b1_bayes_map.csv")}
    want = summ["descriptive"]["bayes_map"]["by_measure"]
    assert _num(bm["Pp"]["share_abs_gap_below"]) == pytest.approx(want["Pp"]["share_abs_gap_below"])
    ai = _csv(out / "b1_h3_ai_split.csv")
    p0 = summ["pairs"][0]
    row = next(r for r in ai if r["j"] == p0["features"]["j"]
               and r["S"] == "+".join(p0["features"]["S"]))  # fmt: skip
    assert _num(row["A_j"]) == pytest.approx(p0["Qj"]["A_Pp"])
    assert _num(row["I_j"]) == pytest.approx(p0["Qj"]["I_Pp"])
    assert "A/I split" in (out / "b1_h3_regression.tex").read_text()


# Appendix tables (display only: nothing in prior_summary.json is recomputed or changed)


def test_the_collapse_by_pair_K_table(full, b1):
    """b1_collapse_by_K: per K, the distinct P' and P runs of the design pairs and how
    many collapsed, plus an "all" row."""
    out, man = full
    summ = _summ(b1)
    collapsed = {r["run"] for r in summ["collapse"]["runs"]}
    want, every = {}, {"Pp": set(), "P": set(), "pairs": 0, "hit": 0}
    for p in summ["pairs"]:
        k = str(p["features"]["K"])
        w = want.setdefault(k, {"Pp": set(), "P": set(), "pairs": 0, "hit": 0})
        runs = {role: {f"{p['runs'][role]}/seed{s}" for s in p["seeds"][role]}
                for role in ("Pp", "P")}  # fmt: skip
        hit = bool((runs["Pp"] | runs["P"]) & collapsed)
        for d in (w, every):
            d["Pp"] |= runs["Pp"]
            d["P"] |= runs["P"]
            d["pairs"] += 1
            d["hit"] += hit
    want["all"] = every
    rows = {r["K"]: r for r in _csv(out / "b1_collapse_by_K.csv")}
    assert set(rows) == set(want)
    for k, w in want.items():
        r = rows[k]
        assert int(r["pairs"]) == w["pairs"]
        assert int(r["Pp_runs"]) == len(w["Pp"])
        assert int(r["Pp_collapsed"]) == len(w["Pp"] & collapsed)
        assert int(r["P_runs"]) == len(w["P"])
        assert int(r["P_collapsed"]) == len(w["P"] & collapsed)
        assert int(r["pairs_with_collapsed"]) == w["hit"]
    assert int(rows["1"]["Pp_collapsed"]) >= 1  # the fixture's collapsed run is W+S's P'
    roles = _roles(man)
    assert roles["b1_collapse_by_K"] == "diagnostic"
    tex = (out / "b1_collapse_by_K.tex").read_text()
    assert "display only" in tex


def test_the_ai_split_by_K_table(full, b1):
    """b1_h3_ai_split_by_K: per K and pooled, the medians of E_j/R, A_j/R, I_j/R and the I
    share, and the pairs with I_j < 0."""
    import numpy as np

    out, man = full
    summ = _summ(b1)
    by = {}
    for p in summ["pairs"]:
        q = p["Qj"]
        u = q["unit"]
        rec = (q["G_Pp"] / u, q["A_Pp"] / u, q["I_Pp"] / u, q["I_Pp"] / (q["A_Pp"] + q["I_Pp"]))
        by.setdefault(str(p["features"]["K"]), []).append(rec)
        by.setdefault("all", []).append(rec)
    rows = {r["K"]: r for r in _csv(out / "b1_h3_ai_split_by_K.csv")}
    assert set(rows) == set(by)
    for k, recs in by.items():
        a = np.array(recs)
        r = rows[k]
        assert int(r["pairs"]) == len(recs)
        for i, col in enumerate(("E_j_over_unit", "A_j_over_unit", "I_j_over_unit", "I_share")):
            assert _num(r[f"median_{col}"]) == pytest.approx(float(np.median(a[:, i])))
        assert int(r["I_negative"]) == int((a[:, 2] < 0).sum())
    assert _roles(man)["b1_h3_ai_split_by_K"] == "descriptive"
    assert "display only" in (out / "b1_h3_ai_split_by_K.tex").read_text()


# Caption tags (analysis/report/tables.py)


def test_every_caption_of_the_synthetic_report_carries_a_tag(full):
    """Every caption, and its LaTeX caption, starts with the tag of its role."""
    out, man = full
    tags = ("[registered]", "[registered, sensitivity]", "[registered, diagnostic]",
            "[registered, estimate]", "[descriptive]")  # fmt: skip
    for o in man["outputs"]:
        assert o["caption"].startswith(tags), o["path"]
        assert (
            mr.tables.caption_tag(Path(o["path"]).stem, o["role"])
            == o["caption"].split("]")[0] + "]"
        )
        if o["path"].endswith(".tex"):
            tex = (out / o["path"]).read_text()
            assert f"[{o['role']}]}}" not in tex, o["path"]
    assert mr.tables.caption_tag("b1_h2_tost", "exploratory") == "[descriptive]"
    assert mr.tables.caption_tag("b1_estimates", "exploratory") == "[descriptive]"
    assert mr.tables.caption_tag("b1_estimates", "descriptive") == "[registered, estimate]"
    assert mr.tables.caption_tag("b1_provenance", "provenance") == "[descriptive]"
    assert mr.tables.caption_tag("b2_deadline", "provenance") == "[registered]"
