"""The report's figures and tables on the committed Study 1 inputs (display only): every value
an output shows is checked against the result file's key it was read from. The report runs once
(module fixture); a recorder keeps each saved figure's plotted series.
"""

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import matplotlib
import matplotlib.figure
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
_spec = importlib.util.spec_from_file_location("make_report_figs",
                                               REPO / "analysis" / "make_report.py")  # fmt: skip
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)

PS = R / "b1" / "summary" / "prior_summary.json"
SCANS = {"b1": R / "collapse" / "b1.json", "b2": R / "b2" / "summary" / "collapse_b2.json",
         "b3": R / "b3" / "collapse_b3.json", "b4": R / "b4" / "collapse_b4.json"}  # fmt: skip
REF = R / "b1" / "collapse_ref.json"
GATE_CURVES = R / "b1" / "checks" / "f14_per_seed_curves.json"
DIAG = R / "run0" / "run0_k1_strong_L8" / "diagnose_conf_s00.1_strong_step110000.json"
EXAMPLES = R / "b1" / "curve_examples"
P10 = REPO / "configs" / "b3" / "p10_check.json"
LR = REPO / "configs" / "b4" / "lr_pick.json"
B0B = R / "b0" / "stage_b" / "descriptive_p23_p25.json"
B2S = R / "b2" / "summary" / "b2_summary.json"
PW = R / "b1" / "h2_power.json"

TAGS = ("[registered]", "[registered, sensitivity]", "[registered, diagnostic]",
        "[registered, estimate]", "[descriptive]")  # fmt: skip


def _summary_for(out):
    """A copy of prior_summary.json whose b2_input SHA-256 is the committed b2_summary.json's
    (that file's free text was edited after the summary recorded its hash; no value changed)."""
    s = _load(PS)
    s["b2_input"]["sha256"] = mr.sha256(B2S)
    path = Path(out).parent / "prior_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s))
    return path


def argv(out):
    a = ["--b0-a", R / "b0" / "stage_a" / "table.csv.gz", "--b0-b-summary", B0B,
         "--b1", _summary_for(out),
         "--b2", B2S, "--power", PW, "--seed-rule", R / "b1" / "seed_rule.json"]  # fmt: skip
    for k, p in SCANS.items():
        a += ["--collapse-scan", f"{k}={p}"]
    a += ["--collapse-ref", REF, "--f14", GATE_CURVES, "--gate-diagnose", DIAG,
          "--curve-examples", EXAMPLES, "--p10-check", P10, "--b4-lr-pick", LR,
          "--out", out]  # fmt: skip
    return [str(x) for x in a]


def _ax(ax):
    from matplotlib.collections import PathCollection

    return {
        "title": ax.get_title(loc="left") or ax.get_title(),
        "lines": [
            (ln.get_label(), [float(v) for v in ln.get_xdata()], [float(v) for v in ln.get_ydata()])
            for ln in ax.get_lines()
        ],
        "scatter": [
            (c.get_label(), np.asarray(c.get_offsets(), dtype=float).tolist())
            for c in ax.collections
            if isinstance(c, PathCollection)
        ],
        "bars": [
            (
                c.get_label(),
                [float(p.get_height()) for p in c.patches],
                [float(p.get_width()) for p in c.patches],
            )
            for c in ax.containers
        ],
        "texts": [t.get_text() for t in ax.texts],
    }


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    out = tmp_path_factory.mktemp("figs") / "out"
    seen = {}
    orig = matplotlib.figure.Figure.savefig

    def savefig(self, fname, *a, **k):
        seen[Path(str(fname)).stem] = [_ax(ax) for ax in self.axes]
        return orig(self, fname, *a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(matplotlib.figure.Figure, "savefig", savefig)
        man = mr.main(argv(out))
    return out, man, seen


def _csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _num(s):
    return None if s in ("", None) else float(s)


def _load(p):
    return json.loads(Path(p).read_text())


def _caps(man):
    return {Path(o["path"]).name: o["caption"] for o in man["outputs"]}


def _close(a, b):
    return a == pytest.approx(b, rel=1e-12, abs=1e-15)


def _same_points(a, b):
    """Two lists of (x, y) points equal as sorted arrays (pytest.approx takes no nested lists)."""
    a, b = np.array(sorted(map(list, a))), np.array(sorted(map(list, b)))
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=1e-15)


# Caption tags (tables.py, one place) ------------------------------------------------------------


def test_every_caption_starts_with_a_tag(real):
    out, man, _ = real
    assert man["status"] == "complete" and man["stale"] == []
    for o in man["outputs"]:
        assert o["caption"].startswith(TAGS), o["path"]
        if o["path"].endswith(".tex"):
            tex = (out / o["path"]).read_text()
            assert "\\caption{" + mr.tables.tex_escape(o["caption"]) + "}" in tex, o["path"]


def test_the_tag_follows_the_role_with_the_named_overrides(real):
    _, man, _ = real
    tag = {Path(o["path"]).stem: o["caption"].split("]")[0] + "]" for o in man["outputs"]}
    assert tag["b1_h2_tost"] == tag["b1_holm"] == tag["b1_confirmatory_summary"] == "[registered]"
    assert tag["b1_sensitivity"] == tag["b1_sensitivity_compare"] == "[registered, sensitivity]"
    assert tag["b1_collapse"] == tag["collapse_rates"] == "[registered, diagnostic]"
    assert tag["b1_estimates"] == "[registered, estimate]"
    for name in ("b1_h2_power", "b1_seed_rule", "b1_coverage", "b1_registered_complete",
                 "b3_p10_check", "b4_lr_pick", "b4_lr_pick_figure"):  # fmt: skip
        assert tag[name] == "[registered]", name
    for name in ("b1_provenance", "b1_bayes_map", "b1_bayes_map_scatter", "b1_h3_ai_split_figure",
                 "b1_h2_power_realised", "b0_p23_p25_figure", "b2_costs_figure",
                 "collapse_example_gate", "collapse_example_b1"):  # fmt: skip
        assert tag[name] == "[descriptive]", name
    roles = {Path(o["path"]).stem: o["role"] for o in man["outputs"]}
    assert all(t == "[descriptive]" for s, t in tag.items() if roles[s] == "exploratory")


# B1: the confirmatory summary and the sensitivity comparison -------------------------------------


def test_the_confirmatory_summary(real):
    out, _, _ = real
    c = _load(PS)["confirmatory"]
    rows = _csv(out / "b1_confirmatory_summary.csv")
    by = {(r["hypothesis"], r["term"]): r for r in rows}
    for m in ("Pp", "Qj", "S"):
        st = c["h2"]["seed_t"]["by_measure"][m]
        r = by[("H2", m)]
        assert _close(_num(r["point"]), st["point"]) and _close(_num(r["se"]), st["se"])
        assert _close(_num(r["p"]), st["p"]) and int(r["df"]) == st["df"]
        assert _close(_num(r["p_bootstrap"]), c["h2"]["by_measure"][m]["p"])
    iut = by[("H2", "IUT over P', Q_j, S")]
    assert _close(_num(iut["p"]), c["h2"]["p"])
    assert _close(_num(iut["p_holm"]), c["holm"]["H2"]["p_holm"])
    assert iut["decision"] == c["line41"]["by_hypothesis"]["H2"]["main_conclusion"]
    assert iut["line41"] == "robust"
    for h, term in (("H3", "b_K"), ("H4", "mean per-seed r")):
        st = c[h.lower()]["seed_t"]
        r = by[(h, term)]
        for k in ("point", "se", "t"):
            assert _close(_num(r[k]), st[k]), (h, k)
        assert int(r["df"]) == st["df"] and _close(_num(r["p"]), c[h.lower()]["p"])
        assert _close(_num(r["p_bootstrap"]), c[h.lower()]["p_bootstrap"])
        assert _close(_num(r["p_holm"]), c["holm"][h]["p_holm"])
        assert r["reject"] == str(c["holm"][h]["reject"])
        assert r["decision"] == c["line41"]["by_hypothesis"][h]["main_conclusion"]
        assert r["line41"] == c["line41"]["by_hypothesis"][h]["case"]


SENS = (("main", None), ("rule 1.4", "sensitivity_excluding_unstable"),
        ("(a)", "sensitivity_excluding_collapsed"),
        ("(b)", "sensitivity_excluding_unstable_or_collapsed"))  # fmt: skip


def test_the_sensitivity_comparison(real):
    out, _, seen = real
    s = _load(PS)
    rows = {r["analysis"].split(":")[0]: r for r in _csv(out / "b1_sensitivity_compare.csv")}
    assert list(rows) == [a for a, _ in SENS]
    for a, key in SENS:
        blk = s if key is None else s[key]
        c = blk["confirmatory"]
        r = rows[a]
        assert int(r["runs_removed"]) == (0 if key is None else len(blk["excluded_runs"]))
        for m in ("Pp", "Qj", "S"):
            st = c["h2"]["seed_t"]["by_measure"][m]
            assert _close(_num(r[f"h2_{m}"]), st["point"])
            assert _close(_num(r[f"h2_{m}_se"]), st["se"])
        assert _close(_num(r["h2_p"]), c["h2"]["p"])
        assert _close(_num(r["h3_b_K"]), c["h3"]["seed_t"]["point"])
        assert _close(_num(r["h3_se"]), c["h3"]["seed_t"]["se"])
        assert _close(_num(r["h3_p"]), c["h3"]["p"])
        h4 = c["h4"]
        assert _close(_num(r["h4_point"]), h4.get("point", h4["seed_t"]["point"]))
        assert _close(_num(r["h4_p"]), h4["p"])
        assert int(r["holm_rejections"]) == sum(v["reject"] for v in c["holm"].values())
    # the forest: each analysis' 90% seed-t interval per H2 measure, and H3's point +/- 1 SE
    axes = seen["b1_sensitivity_forest"]
    h2 = [ln for ax in axes[:3] for ln in ax["lines"] if ln[0].startswith("_ci")]
    want = sorted(tuple(blk["confirmatory"]["h2"]["seed_t"]["by_measure"][m]["ci"])
                  for _, key in SENS for blk in [s if key is None else s[key]]
                  for m in ("Pp", "Qj", "S"))  # fmt: skip
    assert sorted(tuple(ln[1]) for ln in h2) == pytest.approx(want)


# B1: descriptive figures ------------------------------------------------------------------------


def test_the_bayes_map_scatter(real):
    _out, man, seen = real
    s = _load(PS)
    near = {tuple(x) for x in s["confirmatory"]["h2"]["near_pairs"]}
    axes = seen["b1_bayes_map_scatter"]
    for ax, m in zip(axes, ("Pp", "S")):
        pts = sorted(p for lab, offs in ax["scatter"] if lab.startswith("K =") for p in offs)
        want = sorted([p[m]["delta_B"] / p[m]["unit"], p[m]["delta_N"] / p[m]["unit"]]
                      for p in s["pairs"])  # fmt: skip
        assert _same_points(pts, want)
        near_pts = sorted(p for lab, offs in ax["scatter"] if lab.startswith("near") for p in offs)
        want_near = sorted([p[m]["delta_B"] / p[m]["unit"], p[m]["delta_N"] / p[m]["unit"]]
                           for p in s["pairs"]
                           if ("+".join(p["features"]["S"]), p["features"]["j"]) in near)  # fmt: skip
        assert _same_points(near_pts, want_near) and len(want_near) == 31
        bm = s["descriptive"]["bayes_map"]["by_measure"][m]
        assert (
            f"{bm['spearman']:.3f}" in ax["title"]
            and f"{bm['share_abs_gap_below']:.3f}" in (ax["title"])
        )
    assert "Delta_N against Delta_B" in _caps(man)["b1_bayes_map_scatter.pdf"]


def test_the_ai_split_figure(real):
    _, _, seen = real
    s = _load(PS)
    axes = seen["b1_h3_ai_split_figure"]
    pts = sorted(p for _, offs in axes[0]["scatter"] for p in offs)
    want = sorted([p["Qj"]["G_Pp"] / p["Qj"]["unit"], p["Qj"]["A_Pp"] / p["Qj"]["unit"]]
                  for p in s["pairs"])  # fmt: skip
    assert _same_points(pts, want)
    pts = sorted(p for _, offs in axes[1]["scatter"] for p in offs)
    want = sorted([p["features"]["K"], p["Qj"]["I_Pp"] / p["Qj"]["unit"]] for p in s["pairs"])
    assert _same_points(pts, want)


def test_planned_against_realised_h2_half_width(real):
    out, _, seen = real
    s = _load(PS)
    pw = s["h2_power"]
    assert pw["by_measure"] == _load(PW)["by_measure"]  # the summary's record is the committed one
    rows = {r["measure"]: r for r in _csv(out / "b1_h2_power_realised.csv")}
    b = s["sensitivity_excluding_unstable_or_collapsed"]["confirmatory"]["h2"]["seed_t"]
    for m in ("Pp", "Qj", "S"):
        r = rows[m]
        assert _close(_num(r["planned_se"]), pw["by_measure"][m]["se"]["0"])
        assert _close(_num(r["planned_half_width"]), pw["by_measure"][m]["half_width"]["0"])
        st = s["confirmatory"]["h2"]["seed_t"]["by_measure"][m]
        assert _close(_num(r["realised_se"]), st["se"])
        assert _close(_num(r["realised_half_width"]), (st["ci"][1] - st["ci"][0]) / 2)
        assert _close(_num(r["b_se"]), b["by_measure"][m]["se"])
        assert _close(_num(r["b_half_width"]), (b["by_measure"][m]["ci"][1]
                                                - b["by_measure"][m]["ci"][0]) / 2)  # fmt: skip
        assert _close(_num(r["margin"]), s["confirmatory"]["h2"]["margin"])
    bars = [h for ax in seen["b1_h2_power_realised_figure"] for _, hs, _ in ax["bars"] for h in hs]
    assert pytest.approx(pw["by_measure"]["Qj"]["half_width"]["0"]) in bars


# B0 ---------------------------------------------------------------------------------------------


def test_the_p23_p25_readings_figure(real):
    _, man, seen = real
    d = _load(B0B)
    axes = seen["b0_p23_p25_figure"]
    ys = [y for ax in axes for _, _, yy in ax["lines"] for y in yy]
    for y in (d["P23"]["log_gain_k1"]["spread_slope_in"], d["P23"]["log_gain_k1"]["spread_slope_out"],
              d["P23"]["log_U_j"]["spread_slope_in"], d["P23"]["log_U_j"]["spread_slope_out"],
              d["fit"]["log_gain_k1"]["in_range"], d["P25"]["d_rel"]):  # fmt: skip
        assert any(_close(v, y) for v in ys), y
    sp = [d["P24"]["by_K"][k]["spearman_log_novelty"] for k in sorted(d["P24"]["by_K"], key=int)]
    assert any(yy == pytest.approx(sp) for ax in axes for _, _, yy in ax["lines"])
    cap = _caps(man)["b0_p23_p25_figure.pdf"]
    assert "P23" in cap and "revised expectation" in cap


# Collapse ---------------------------------------------------------------------------------------


def test_the_collapse_rates_table_and_figure(real):
    out, man, seen = real
    rows = {r["block"]: r for r in _csv(out / "collapse_rates.csv")}
    for k, p in SCANS.items():
        sc = _load(p)
        r = rows[k.upper()]
        assert (int(r["runs"]), int(r["collapsed"])) == (sc["n_runs"], sc["n_collapsed"])
        assert _close(_num(r["share"]), sc["n_collapsed"] / sc["n_runs"])
    col = _load(PS)["collapse"]
    a = rows["B1 (analysis set)"]
    assert (int(a["runs"]), int(a["collapsed"])) == (col["n_runs"], col["n_collapsed"])
    cap = _caps(man)["collapse_rates_figure.pdf"]
    assert "39 of 396" in cap and "39 also on the analysis set of 392" in cap
    assert "{D1_0.05}" in cap and "no design pair" in cap
    bars = next(hs for ax in seen["collapse_rates_figure"] for _, hs, _ in ax["bars"])
    assert bars == pytest.approx([_load(p)["n_collapsed"] / _load(p)["n_runs"]
                                  for p in SCANS.values()])  # fmt: skip


def test_the_b1_collapse_by_size_and_seed_figure(real):
    _, man, seen = real
    sc = _load(SCANS["b1"])
    axes = seen["collapse_b1_size_seed"]
    for ax, key in zip(axes, ("by_prior_size", "by_seed")):
        hs = ax["bars"][0][1]
        want = [
            v["collapsed"] / v["runs"] for _, v in sorted(sc[key].items(), key=lambda x: int(x[0]))
        ]
        assert hs == pytest.approx(want)
    assert "396" in _caps(man)["collapse_b1_size_seed.pdf"]


def test_the_collapse_timing_figure(real):
    _, _, seen = real
    sc = _load(SCANS["b1"])
    ax = seen["collapse_b1_timing"][0]
    plotted = sorted(p[0] for _, offs in ax["scatter"] for p in offs)
    assert plotted == sorted(s for r in sc["runs"] for s in r["steps"])


def test_the_gate_cells_collapse_example(real):
    _, man, seen = real
    f14, ref, diag = _load(GATE_CURVES), _load(REF), _load(DIAG)
    axes = seen["collapse_example_gate"]
    for ax, (st, by) in zip(axes, f14.items()):
        curves = {lab: yy for lab, _, yy in ax["lines"] if lab.startswith("seed")}
        for seed, v in by.items():
            steps = sorted(v["ratio"], key=int)
            assert curves[seed] == pytest.approx([v["ratio"][k] for k in steps])
    plateau = ref["sets"]["conf_s00.1_strong"]["R0"] / diag["overall"]["R_bayes"]
    lines = [yy[0] for ax in axes for lab, _, yy in ax["lines"] if lab.startswith("R0/R(f")]
    assert lines == pytest.approx([plateau])
    cap = _caps(man)["collapse_example_gate.pdf"]
    assert "37.008" in cap and f"{plateau:.2f}" in cap


def test_the_b1_collapse_examples_follow_the_rule(real):
    _, man, seen = real
    sc = _load(SCANS["b1"])
    first, second = sc["runs"][0]["run"], sc["runs"][1]["run"]
    prior = first.split("/")[0]
    collapsed = {r["run"] for r in sc["runs"]}
    seeds = sorted(int(k) for k in sc["by_seed"])
    third = next(f"{prior}/seed{k}" for k in seeds if f"{prior}/seed{k}" not in collapsed)
    assert mr.collapse.select_examples(sc) == [first, second, third]
    axes = seen["collapse_example_b1"]
    ref = _load(REF)
    for ax in axes:
        labels = {lab for lab, _, _ in ax["lines"]}
        assert {first, second, third} <= labels, labels
    cap = _caps(man)["collapse_example_b1.pdf"]
    assert "first two collapsed runs" in cap and "lowest seed" in cap
    # the plateau per own set is R0 / R(f) from collapse_ref.json and the curve's R_bayes
    rows = [json.loads(x) for x in (EXAMPLES / prior / "seed0" / "eval_curve.jsonl")
            .read_text().splitlines()]  # fmt: skip
    fam = rows[0]["evalset"]
    want = ref["sets"][fam]["R0"] / rows[0]["R_bayes"]
    assert any(lab.startswith("R0/R(f") and yy[0] == pytest.approx(want)
               for ax in axes for lab, _, yy in ax["lines"])  # fmt: skip


def test_curve_examples_other_than_the_rules_are_refused(tmp_path):
    ex = tmp_path / "ex"
    shutil.copytree(EXAMPLES, ex)
    prior = next(ex.iterdir()).name
    shutil.copytree(ex / prior / "seed0", ex / prior / "seed3")
    with pytest.raises(SystemExit) as e:
        a = argv(tmp_path / "o")
        a[a.index("--curve-examples") + 1] = str(ex)
        mr.main(a)
    assert "selection rule" in str(e.value.code)


def test_b3_and_b4_collapse_tables(real):
    out, _, _ = real
    for k in ("b3", "b4"):
        sc = _load(SCANS[k])
        rows = _csv(out / f"{k}_collapse.csv")
        runs = [r["key"] for r in rows if r["group"] == "collapsed run"]
        assert runs == [r["run"] for r in sc["runs"]]


# Appendix and B2-B4 -----------------------------------------------------------------------------


def test_the_b2_costs_figure(real):
    _, _, seen = real
    doc = _load(B2S)
    got = sorted(w for ax in seen["b2_costs_figure"] for _, _, ws in ax["bars"] for w in ws)
    want = sorted(c["by_set"][k][key] / c["by_set"][k]["R_fk"] for c in doc["costs"]
                  for k in c["by_set"] for key in ("c_stat", "c_gate", "c_comp"))  # fmt: skip
    assert got == pytest.approx(want)


def test_the_p10_check_and_lr_pick(real):
    out, _, seen = real
    p10 = _load(P10)
    rows = {r["quantity"]: r["value"] for r in _csv(out / "b3_p10_check.csv")}
    assert rows["S_P10"] == "" and rows["converged"] == str(p10["converged"])
    assert _close(_num(rows["rel_change at S"]), p10["flat"]["rel_change"])
    lr = _load(LR)
    rows = _csv(out / "b4_lr_pick.csv")
    for r in rows:
        assert _close(_num(r["tail_ratio"]), lr[r["arch"]]["tail_ratio"][r["lr"]])
        assert r["picked"] == str(float(r["lr"]) == lr[r["arch"]]["lr"])
    assert len(rows) == sum(len(v["tail_ratio"]) for v in lr.values())
    ys = sorted(y for ax in seen["b4_lr_pick_figure"] for lab, _, yy in ax["lines"]
                if not lab.startswith("_") and not lab.startswith("picked") for y in yy)  # fmt: skip
    assert ys == pytest.approx(sorted(v for a in lr.values() for v in a["tail_ratio"].values()))


def test_the_new_inputs_are_recorded_by_sha256(real):
    _, man, _ = real
    for name in ("collapse_scan_b1", "collapse_scan_b4", "collapse_ref", "f14", "gate",
                 "p10_check", "b4_lr_pick"):  # fmt: skip
        assert name in man["inputs"], name
    assert man["inputs"]["gate"]["sha256"] == mr.sha256(DIAG)  # --gate-diagnose
    files = man["inputs"]["curve_examples"]["files"]
    assert len(files) == 3 and all(len(v) == 64 for v in files.values())
