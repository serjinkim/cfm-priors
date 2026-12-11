"""analysis/explore/fig1.py: Figure 1, B0's exact Bayes map on log novelty x d_rel with B1's 45
design pairs on top. Synthetic tables check the binning; the design points
are checked against the registered pairs.csv and prior_summary.json."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from explore import fig1


def _table(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    K = rng.integers(1, 4, n).astype(np.int8)
    ln = rng.uniform(-3, 1, n)
    dr = rng.uniform(-1, 2, n)
    R = rng.uniform(0.5, 1.5, n)
    ratio = np.exp(ln + 0.5 * dr - 4)
    ratio[:7] = -1e-4  # a few non-positive gains
    return {"K": K, "log_novelty": ln, "d_rel": dr, "R_Pp_fPp": R, "dB_Pp": ratio * R}


def test_bins_hold_the_median_ratio_and_counts():
    T = _table()
    edges = (np.linspace(-3, 1, 5), np.linspace(-1, 2, 4))
    rows = fig1.bin_map(T, edges, min_n=1)
    assert sum(r["n"] for r in rows if r["K"] == "all") == len(T["K"])
    ratio = T["dB_Pp"] / T["R_Pp_fPp"]
    for r in rows:
        s = ((T["log_novelty"] >= r["x_lo"]) & (T["log_novelty"] < r["x_hi"])
             & (T["d_rel"] >= r["y_lo"]) & (T["d_rel"] < r["y_hi"]))  # fmt: skip
        if r["K"] != "all":
            s &= T["K"] == r["K"]
        assert r["n"] == int(s.sum())
        assert math.isclose(r["median_ratio"], float(np.median(ratio[s])), rel_tol=1e-12)
        assert r["n_nonpositive"] == int((ratio[s] <= 0).sum())
    assert {r["K"] for r in rows} == {"all", 1, 2, 3}


def test_sparse_bins_are_left_blank():
    T = _table(n=3000)
    edges = (np.linspace(-3, 1, 21), np.linspace(-1, 2, 21))
    rows = fig1.bin_map(T, edges, min_n=5)
    assert rows and all(r["n"] >= 5 for r in rows)
    M = fig1.grid(rows, edges, K="all")
    assert M.shape == (20, 20) and np.isnan(M).any()


def test_design_points_are_the_registered_pair_values():
    P = fig1.design_points()
    assert len(P) == 45 and sum(p["near"] for p in P) == 31
    near = json.loads(fig1.PRIOR_SUMMARY.read_text())["confirmatory"]["h2"]["near_pairs"]
    assert {(p["S"], p["j"]) for p in P if p["near"]} == {tuple(x) for x in near}
    with open(fig1.PAIRS, newline="") as f:
        pp = {(r["S"], r["j"]): r for r in csv.DictReader(f) if r["measure"] == "Pp"}
    for p in P:
        r = pp[(p["S"], p["j"])]
        assert math.isclose(p["gap_over_unit"], float(r["gap_over_unit"]), rel_tol=1e-12)
        assert math.isclose(p["dN_over_unit"], float(r["delta_N"]) / float(r["unit"]),
                            rel_tol=1e-12)  # fmt: skip
        assert math.isclose(p["dB_over_unit"], float(r["delta_B"]) / float(r["unit"]),
                            rel_tol=1e-12)  # fmt: skip
        assert p["K"] == int(r["K"]) and math.isclose(p["log_novelty"], float(r["log_novelty"]))


def test_make_writes_the_figures_tables_and_captions(tmp_path):
    T = _table()
    out = fig1.make(T, tmp_path, nbins=12, min_n=3)
    for name in ("fig1_b0_map_b1.pdf", "fig1_b0_map_b1_talk.pdf", "fig1_b0_map_b1_talk.png",
                 "fig1_b0_map_b1_dN.pdf", "fig1_b0_map_b1_byK.pdf", "fig1_bins.csv",
                 "fig1_points.csv", "fig1_captions.json"):  # fmt: skip
        assert (tmp_path / name).stat().st_size > 0, name
    caps = json.loads((tmp_path / "fig1_captions.json").read_text())
    assert all(c.startswith("[descriptive]") for c in caps.values())
    assert "registered pair estimates" in caps["fig1_b0_map_b1.pdf"]
    assert out["n_points"] == 45 and out["n_near"] == 31
    with open(tmp_path / "fig1_points.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 45


def _s2_files(tmp_path):
    """A synthetic Study 2-like pairs.csv (3 pairs) and prior_summary.json (1 near pair)."""
    pairs = tmp_path / "s2_pairs.csv"
    cols = ["S", "j", "K", "log_novelty", "d_rel", "measure", "gap_over_unit", "delta_N",
            "delta_B", "unit"]  # fmt: skip
    rows = [("W", "S", 1, -0.5, 0.4, 0.2), ("W+M", "I0.75", 2, -2.0, 0.1, 0.01),
            ("S+M", "V1e0.4", 2, -2.5, -0.2, 0.03)]  # fmt: skip
    with open(pairs, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for S, j, K, ln, dr, g in rows:
            for m in ("Pp", "Qj", "S"):
                w.writerow([S, j, K, ln, dr, m, g, 1.0 + g, 1.0, 1.0])
    ps = tmp_path / "s2_prior_summary.json"
    ps.write_text(json.dumps({"confirmatory": {"h2": {"near_pairs": [["W+M", "I0.75"],
                                                                     ["S+M", "V1e0.4"]]}}}))  # fmt: skip
    return pairs, ps


def test_study2_points_come_from_the_files_given(tmp_path):
    pairs, ps = _s2_files(tmp_path)
    P = fig1.design_points(pairs, ps)
    assert len(P) == 3 and sum(p["near"] for p in P) == 2
    assert [p["gap_over_unit"] for p in P] == [0.2, 0.01, 0.03]


def test_make_for_study2_writes_its_own_names_and_caption(tmp_path):
    pairs, ps = _s2_files(tmp_path)
    out_dir = tmp_path / "out"
    out = fig1.make(_table(), out_dir, nbins=12, min_n=3, study="s2",
                    points=fig1.design_points(pairs, ps))  # fmt: skip
    for name in ("fig1_b0_map_s2.pdf", "fig1_b0_map_s2_dN.pdf", "fig1_b0_map_s2_talk.pdf",
                 "fig1_b0_map_s2_byK.pdf", "fig1_s2_points.csv", "fig1_s2_captions.json"):  # fmt: skip
        assert (out_dir / name).stat().st_size > 0, name
    assert not (out_dir / "fig1_b0_map_b1.pdf").exists()
    cap = json.loads((out_dir / "fig1_s2_captions.json").read_text())["fig1_b0_map_s2.pdf"]
    assert "Study 2's 3 pairs" in cap and "eight seeds" in cap and "the 2 near additions" in cap
    assert "B1" not in cap
    assert out["n_points"] == 3 and out["n_near"] == 2


def _s2b_summary(tmp_path, near_far=False):
    """A synthetic s2b_summary.json: one Study 2 pair and two Study 2b far pairs in main.per_pair
    (the structure scripts/s2b_summary.py writes)."""

    def rec(block, S, j, K, ln, dr, g, near=False):
        m = {"gap_over_unit": {"point": g, "ci": [g - 0.1, g + 0.1]},
             "delta_N_over_unit": {"point": 0.5 + g}, "delta_B_over_unit": 0.5}  # fmt: skip
        return {"block": block, "S": S, "j": j, "K": K, "near": near, "Pp": f"{S}+{j}",
                "seeds": list(range(10, 18)),
                "features": {"K": float(K), "log_novelty": ln, "d_rel": dr, "near": float(near)},
                "measures": {"Pp": m, "Qj": m, "S": m}}  # fmt: skip

    per = [rec("s2", "W+M", "I0.75", 2, -2.0, 0.1, 0.01, near=True),
           rec("s2b", "W+I0.237", "I2.37", 2, 0.3, 0.8, 0.4, near=near_far),
           rec("s2b", "I0.316+V1e1.6", "I1.78", 2, 0.1, -0.3, -0.05)]  # fmt: skip
    p = tmp_path / "s2b_summary.json"
    p.write_text(json.dumps({"main": {"per_pair": per}}))
    return p


def test_study2b_points_are_the_far_pairs_of_its_summary(tmp_path):
    P = fig1.s2b_points(_s2b_summary(tmp_path))
    assert [(p["S"], p["j"]) for p in P] == [("W+I0.237", "I2.37"), ("I0.316+V1e1.6", "I1.78")]
    assert all(p["block"] == "s2b" and p["near"] is False for p in P)
    assert [p["gap_over_unit"] for p in P] == [0.4, -0.05]
    assert [p["dN_over_unit"] for p in P] == [0.9, 0.45]
    assert [p["dB_over_unit"] for p in P] == [0.5, 0.5]
    assert [(p["log_novelty"], p["d_rel"], p["K"]) for p in P] == [(0.3, 0.8, 2), (0.1, -0.3, 2)]


def test_study2b_points_refuse_a_near_pair(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="near"):
        fig1.s2b_points(_s2b_summary(tmp_path, near_far=True))


def test_make_for_study2b_draws_both_blocks_and_labels_the_far_pairs(tmp_path):
    pairs, ps = _s2_files(tmp_path)
    pts = [{**p, "block": "s2"} for p in fig1.design_points(pairs, ps)]
    pts += fig1.s2b_points(_s2b_summary(tmp_path))
    out_dir = tmp_path / "out"
    out = fig1.make(_table(), out_dir, nbins=12, min_n=3, study="s2b", points=pts)
    for name in ("fig1_b0_map_s2b.pdf", "fig1_b0_map_s2b_dN.pdf", "fig1_b0_map_s2b_talk.pdf",
                 "fig1_b0_map_s2b_byK.pdf", "fig1_s2b_points.csv", "fig1_s2b_captions.json"):  # fmt: skip
        assert (out_dir / name).stat().st_size > 0, name
    caps = json.loads((out_dir / "fig1_s2b_captions.json").read_text())
    cap = caps["fig1_b0_map_s2b.pdf"]
    assert (
        "3 main-experiment additions and 2 far-addition extensions" in cap and "eight seeds" in cap
    )
    assert "specified before their networks were trained" in cap
    assert "The main-experiment points are confirmatory pair estimates" in cap
    assert "The points are registered pair estimates" not in cap
    assert out["n_points"] == 5 and out["n_near"] == 2
    with open(out_dir / "fig1_s2b_points.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["block"] for r in rows] == ["s2", "s2", "s2", "s2b", "s2b"]


def test_study2b_needs_its_summary(tmp_path, capsys):
    import pytest

    pairs, ps = _s2_files(tmp_path)
    with pytest.raises(SystemExit):
        fig1.main(["--study", "s2b", "--pairs", str(pairs), "--prior-summary", str(ps),
                   "--out", str(tmp_path / "o")])  # fmt: skip
    assert "--study s2b needs --s2b-summary" in capsys.readouterr().err
