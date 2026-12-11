"""The descriptive B0 readings (predictions P23 to P25, registered before B0 stage b was read):
analysis/fig_b0.py.

Small synthetic tables only (no B0 output is read): the families and their distances are
the pool's, the risks and gains are planted so the fits must recover known coefficients."""

import csv
import gzip
import importlib.util
import json
import math
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cpfn.priors.families import candidate_pool, novelty, spread

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fig_b0", REPO / "analysis" / "fig_b0.py")
fig_b0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig_b0)

POOL = candidate_pool()
BANK = ["W", "M", "S", "I2.37", "V1e0.4", "V1e0.8", "D1_0.2"]
BASE = {k: 0.01 + 0.004 * i for i, k in enumerate(BANK)}  # R_Qk(f_k), planted


def _parent_risk(names):
    return float(np.mean([BASE[k] for k in names]))


def _rows(kmax=2):
    """Every (S, j) of BANK with |S| <= kmax, in the table's column names, with planted
    gains: log((K+1) lemma_gain) = -3 + 0.2 K + 1.5 log nov + 1.1 d_rel
    - 0.8 spread [in range] + 0.3 spread [K >= 2], and log U_j the same with other numbers."""
    rows = []
    for m in range(1, kmax + 1):
        for S in combinations(BANK, m):
            fams = [POOL[k] for k in S]
            for j in BANK:
                if j in S:
                    continue
                Pp = [k for k in BANK if k in S or k == j]
                nov = novelty(POOL[j], fams)
                sp = spread(fams)
                d = math.log(BASE[j]) - math.log(_parent_risk(S))
                inside = fig_b0.in_range(S, j, POOL)
                lg = -3 + 0.2 * m + 1.5 * math.log(nov) + 1.1 * d
                lu = -1 + 0.1 * m + 1.2 * math.log(nov) + 0.5 * d
                if m >= 2:
                    lg += -0.8 * sp * inside + 0.3 * sp
                    lu += -0.4 * sp * inside + 0.0 * sp
                gain = math.exp(lg) / (m + 1)
                rows.append({
                    "K": float(m), "S": "+".join(S), "j": j, "novelty_bh": nov,
                    "spread_S_bh": sp, "R_Pp_fPp": _parent_risk(Pp), "R_Qj_fj": BASE[j],
                    "lemma_gain": gain, "dB_Pp": 1.01 * gain, "U_j": math.exp(lu),
                    "dB_Pp_rel": gain / _parent_risk(Pp), "point_measurable": False,
                })  # fmt: skip
    return rows


def test_in_range_is_the_box_of_the_parent_beta_variances():
    assert fig_b0.in_range(["W", "S"], "M", POOL)  # isotropic: 0.1 <= 0.5 <= 1
    assert not fig_b0.in_range(["W", "S"], "I2.37", POOL)
    assert not fig_b0.in_range(["M", "S"], "W", POOL)
    assert not fig_b0.in_range(["S"], "W", POOL)  # K = 1: the box is a point
    assert fig_b0.in_range(["S", "V1e0.8"], "V1e0.4", POOL)  # the v1 path, coordinate-wise
    assert not fig_b0.in_range(["S", "V1e0.4"], "V1e0.8", POOL)
    assert fig_b0.in_range(["W", "I2.37"], "D1_0.2", POOL)  # 0.01 <= 0.2, 4.2 <= 5.62
    assert not fig_b0.in_range(["M", "S"], "D1_0.2", POOL)  # 4.2 > 1 on coordinate 1
    assert fig_b0.in_range(["S", "W"], "S", POOL)  # a member is inside


def test_relative_difficulty_reads_risk_columns_only():
    rows = _rows()
    out = fig_b0.derived(rows, POOL)
    for r in out:
        S = r["S"].split("+")
        assert r["d_rel"] == pytest.approx(math.log(BASE[r["j"]]) - math.log(_parent_risk(S)))
    # blanking every gain column leaves d_rel and in_range unchanged
    blank = [{**r, "lemma_gain": float("nan"), "dB_Pp": float("nan"), "U_j": float("nan"),
              "dB_Pp_rel": float("nan")} for r in rows]  # fmt: skip
    again = fig_b0.derived(blank, POOL)
    assert [r["d_rel"] for r in again] == [r["d_rel"] for r in out]
    assert [r["in_range"] for r in again] == [r["in_range"] for r in out]


def test_relative_difficulty_is_missing_without_the_parent_risk():
    rows = [r for r in _rows() if r["j"] != "W"]  # no row gives R_W
    out = fig_b0.derived(rows, POOL)
    miss = [r for r in out if r["S"] == "W"]
    assert miss and all(math.isnan(r["d_rel"]) for r in miss)


def test_h1_outcome_is_k_plus_one_times_the_gain():
    for r in fig_b0.derived(_rows(), POOL):
        assert r["gain_k1"] == pytest.approx((r["K"] + 1) * r["lemma_gain"])
        assert r["dB_k1"] == pytest.approx((r["K"] + 1) * r["dB_Pp"])


def test_descriptive_fits_recover_the_planted_coefficients():
    s = fig_b0.descriptive(_rows(), POOL)
    g, u = s["fit"]["log_gain_k1"], s["fit"]["log_U_j"]
    assert g["K"] == pytest.approx(0.2, abs=1e-8)
    assert g["log_novelty"] == pytest.approx(1.5, abs=1e-8)
    assert g["d_rel"] == pytest.approx(1.1, abs=1e-8)
    assert u["K"] == pytest.approx(0.1, abs=1e-8)
    p23 = s["P23"]
    assert p23["log_gain_k1"]["spread_slope_in"] == pytest.approx(-0.5, abs=1e-8)
    assert p23["log_gain_k1"]["spread_slope_out"] == pytest.approx(0.3, abs=1e-8)
    assert p23["log_U_j"]["spread_slope_in"] == pytest.approx(-0.4, abs=1e-8)
    assert p23["log_U_j"]["spread_slope_out"] == pytest.approx(0.0, abs=1e-8)
    assert p23["n_in"] > 0 and p23["n_out"] > 0
    assert s["P24"]["K"] == pytest.approx(0.2, abs=1e-8)
    assert s["P24"]["log_novelty"] == pytest.approx(1.5, abs=1e-8)
    assert set(s["P24"]["by_K"]) == {"1", "2"}
    assert s["P24"]["by_K"]["1"]["spearman_log_novelty"] > 0
    assert s["P25"]["d_rel"] == pytest.approx(1.1, abs=1e-8)


def test_descriptive_without_k2_has_no_spread_or_k_reading():
    s = fig_b0.descriptive(_rows(kmax=1), POOL)
    assert s["P23"] is None
    assert s["P24"]["K"] is None
    assert s["P24"]["log_novelty"] == pytest.approx(1.5, abs=1e-8)
    assert s["P25"]["d_rel"] == pytest.approx(1.1, abs=1e-8)


def test_descriptive_counts_rows_left_out_of_the_log_fits():
    rows = _rows()
    rows[0] = {**rows[0], "lemma_gain": 0.0}
    s = fig_b0.descriptive(rows, POOL)
    assert s["P24"]["excluded"] == 1


def test_script_writes_the_summary(tmp_path):
    rows = _rows()
    table = tmp_path / "table.csv.gz"
    with gzip.open(table, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out, summ = tmp_path / "b.pdf", tmp_path / "b.json"
    r = subprocess.run([sys.executable, str(REPO / "analysis" / "fig_b0.py"), "--stage", "b",
                        "--table", str(table), "--out", str(out), "--summary", str(summ)],
                       check=False, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    got = json.loads(summ.read_text())
    assert set(got) >= {"P23", "P24", "P25", "registered"}
    assert got["P23"]["log_gain_k1"]["spread_slope_in"] == pytest.approx(-0.5, abs=1e-6)


# Stage a's P9 panel and status readings -------------------------------------------------------
# Synthetic stage a rows: lemma_gain is planted as c * novelty**p on each path from the parent,
# and dB_Pp carries planted noise (some negative), so a reading that used dB_Pp would fail.


def _stage_a_rows(slope=1.0, noise=True):
    rng = np.random.default_rng(0)
    rows = []
    for parent in ("S", "W"):
        for j, fam in POOL.items():
            if j == parent or not (j.startswith(("V", "I")) or j in ("W", "M", "S")):
                continue
            nov = novelty(fam, [POOL[parent]])
            gain = 0.003 * nov**slope
            ub = gain / 0.8
            u = 2 * ub
            err = 0.5 * math.exp(-nov)
            db = gain + (rng.normal(0, 0.003) if noise else 0.0)
            kind = "direction" if j.startswith("V") else ("anchor" if j in "WMS" else "scale")
            rows.append({
                "K": 1.0, "S": parent, "j": j, "s_j": fam.s, "kind_j": kind,
                "novelty_bh": nov, "lemma_gain": gain, "lemma_ub": ub,
                "lemma_lb": ub - math.sqrt(0.5 * err) * u, "U_j": u, "dB_Pp": db,
                "dB_Pp_rel": db / 0.02, "label_err": err, "label_floor": 0.9 * err,
                "bc_data": 2 * err, "point_measurable": gain / 0.02 >= 0.1,
                "R_Qj_fj": 0.02, "R_Pp_fPp": 0.02,
            })  # fmt: skip
    return rows


def test_near_paths_read_lemma_gain_not_db_pp():
    paths = fig_b0.near_paths(_stage_a_rows(slope=1.0), parent="S")
    assert set(paths) >= {"V1", "V2", "V3", "V4", "iso_up", "iso_down"}
    for v in ("V1", "V2", "V3", "V4"):
        p = paths[v]
        assert p["delta"] == sorted(p["delta"]) and p["delta"][0] == 0.05
        assert p["slope"] == pytest.approx(1.0, abs=1e-9)  # over the near end, delta <= 0.4
        assert len(p["near"]) == 4
    # the same reading with the noise removed from dB_Pp is unchanged: dB_Pp is never used
    quiet = fig_b0.near_paths(_stage_a_rows(slope=1.0, noise=False), parent="S")
    assert [paths[v]["slope"] for v in paths] == [quiet[v]["slope"] for v in quiet]


def test_near_paths_recover_a_planted_slope_and_order_the_isotropic_grid():
    paths = fig_b0.near_paths(_stage_a_rows(slope=1.5), parent="S")
    assert paths["V2"]["slope"] == pytest.approx(1.5, abs=1e-9)
    up, down = paths["iso_up"], paths["iso_down"]
    assert all(s > 1 for s in up["s_j"]) and all(s < 1 for s in down["s_j"])
    assert up["novelty"] == sorted(up["novelty"]) and down["novelty"] == sorted(down["novelty"])
    assert up["slope"] == pytest.approx(1.5, abs=1e-9)
    assert len(up["near"]) == 3  # the three grid points nearest the parent


def test_near_paths_flag_a_negative_db_pp():
    rows = _stage_a_rows()
    for r in rows:
        if r["S"] == "S" and r["j"] == "V4e0.05":
            r["dB_Pp"] = -1e-6
    p = fig_b0.near_paths(rows, parent="S")["V4"]
    assert p["dB_Pp_negative"] >= 1
    assert p["slope_dB_Pp"] is None  # no log slope through a negative estimate


def test_stage_a_status_counts_c2_by_label_error_band():
    rows = _stage_a_rows()
    s = fig_b0.stage_a_status(rows)
    neg = [r["lemma_lb"] < 0 for r in rows]
    assert s["C2_negative"]["all"] == [sum(neg), len(rows)]
    bands = s["C2_negative"]["by_label_err"]
    assert set(bands) == {"<0.05", "0.05-0.15", ">=0.15"}
    assert sum(b[1] for b in bands.values()) == len(rows)
    assert sum(b[0] for b in bands.values()) == sum(neg)
    hi = [r for r in rows if r["label_err"] >= 0.15]
    assert bands[">=0.15"] == [sum(r["lemma_lb"] < 0 for r in hi), len(hi)]


def test_stage_a_status_splits_log_gain_into_weight_coverage_and_rho():
    rows = _stage_a_rows()
    s = fig_b0.stage_a_status(rows)
    assert s["rho"]["median"] == pytest.approx(0.8)  # planted lemma_gain / lemma_ub
    split = s["log_gain_split"]
    assert split["log_w"] + split["log_U_j"] + split["log_rho"] == pytest.approx(1.0)
    assert split["log_rho"] == pytest.approx(0.0, abs=1e-9)  # rho is constant here
    assert s["ub_over_gain_median"]["all"] == pytest.approx(1.25)
    assert set(s["spearman_novelty"]) == {"label_err", "label_floor", "bc_data"}
    assert s["spearman_novelty"]["label_err"] == pytest.approx(-1.0)


def test_stage_a_figure_has_the_near_path_panel(tmp_path):
    fig = fig_b0.stage_a(_stage_a_rows(), tmp_path / "a.pdf")
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert any("near" in t for t in titles)
    assert (tmp_path / "a.pdf").stat().st_size > 0


def test_script_writes_the_stage_a_status(tmp_path):
    rows = _stage_a_rows()
    table = tmp_path / "table.csv.gz"
    with gzip.open(table, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out, summ = tmp_path / "a.pdf", tmp_path / "a.json"
    r = subprocess.run([sys.executable, str(REPO / "analysis" / "fig_b0.py"), "--stage", "a",
                        "--table", str(table), "--out", str(out), "--summary", str(summ)],
                       check=False, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    got = json.loads(summ.read_text())
    assert set(got) >= {"C2_negative", "rho", "log_gain_split", "P9"}
    assert got["P9"]["V1"]["slope"] == pytest.approx(1.0, abs=1e-6)


# Stage b's figure at the real counts ----------------------------------------------------------

REAL_STAGE_B_COUNTS = [(1, 380, 262), (2, 3420, 1349), (3, 19380, 4022), (4, 77520, 6873),
                       (5, 232560, 9290), (6, 542640, 9166)]  # fmt: skip


def test_stage_b_panel_titles_fit_at_the_real_counts(tmp_path, monkeypatch):
    """At stage b's real counts (K = 1 to 6, up to 542,640 pairs; results/b0/stage_b/summary.json)
    every panel title must lie inside the figure, no two may overlap, and there is one axis per K
    (no empty axis)."""
    monkeypatch.setattr(fig_b0, "counts_by_K",
                        lambda rows: [(K, n, m, "point_measurable") for K, n, m in REAL_STAGE_B_COUNTS])  # fmt: skip
    fig = fig_b0.stage_b(_rows(kmax=6), tmp_path / "b.pdf")
    assert len(fig.axes) == len(REAL_STAGE_B_COUNTS)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax._left_title.get_window_extent(renderer) for ax in fig.axes]
    assert [ax.get_title(loc="left") for ax in fig.axes] == [
        f"K = {K}: {m} of {n} measurable" for K, n, m in REAL_STAGE_B_COUNTS
    ]
    for b in boxes:
        assert b.x0 >= fig.bbox.x0 and b.x1 <= fig.bbox.x1 and b.y1 <= fig.bbox.y1, b
    for a, b in combinations(boxes, 2):
        assert not a.overlaps(b), (a, b)
    assert (tmp_path / "b.pdf").stat().st_size > 0
