"""Tests of analysis/explore/common.py: BH and BY q-values, the two-sided bootstrap p, the
strength labels, the two-way (j cluster x seed draw), prior-cluster and family-multiplier
bootstraps, the output and manifest writers, and the clean-tree guard. Synthetic data only.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from cpfn.eval import prior_exp, stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from explore import common as cm

# ---------------------------------------------------------------------------------------------
# BH and BY


def test_bh_matches_scipy_and_is_monotone():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = cm.bh(p)
    assert np.allclose(q, sps.false_discovery_control(p, method="bh"))
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-15)
    assert np.all(q >= p) and np.all(q <= 1)


def test_by_matches_scipy():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=13) ** 3
    assert np.allclose(cm.by(p), sps.false_discovery_control(p, method="by"))


def test_bh_hand_example():
    # m = 4: sorted p 0.01, 0.02, 0.03, 0.5 -> 0.04, 0.04, 0.04, 0.5
    assert np.allclose(cm.bh([0.03, 0.5, 0.01, 0.02]), [0.04, 0.5, 0.04, 0.04])


def test_bh_ignores_missing_p_and_keeps_dict_keys():
    q = cm.bh({"a": 0.01, "b": float("nan"), "c": 0.04})
    assert set(q) == {"a", "b", "c"}
    assert np.isnan(q["b"])
    assert q["a"] == pytest.approx(0.02) and q["c"] == pytest.approx(0.04)  # m = 2, not 3
    assert cm.bh([]).size == 0


def test_bh_refuses_p_outside_unit_interval():
    with pytest.raises(ValueError):
        cm.bh([0.1, 1.2])


# ---------------------------------------------------------------------------------------------
# two-sided p: min(1, 2 min(P(draw <= 0), P(draw >= 0)))


def test_two_sided_p_formula():
    d = np.array([-1.0, 0.5, 1.0, 2.0, 3.0])
    assert cm.two_sided_p(d) == pytest.approx(2 * 1 / 5)
    assert cm.two_sided_p(np.ones(10)) == 0.0
    assert cm.two_sided_p(np.r_[-np.ones(5), np.ones(5)]) == 1.0
    assert cm.two_sided_p(d, null=1.0) == pytest.approx(min(1, 2 * min(3 / 5, 3 / 5)))
    # ties at the null count on both sides
    assert cm.two_sided_p(np.zeros(4)) == 1.0


def test_two_sided_p_per_column():
    d = np.c_[np.ones(10), np.r_[-np.ones(5), np.ones(5)]]
    assert np.allclose(cm.two_sided_p(d), [0.0, 1.0])


# ---------------------------------------------------------------------------------------------
# Strength labels


def _r(estimate, p, q):
    return {"estimate": estimate, "p": p, "q": q}


def test_strong_needs_q_below_005_and_the_r_unit_minimum():
    assert cm.strength(_r(0.05, 0.001, 0.049), r_units=True)["label"] == "strong"
    assert cm.strength(_r(-0.08, 0.001, 0.01), r_units=True)["label"] == "strong"
    # below the 0.05 R minimum: not strong, but q < 0.2 makes it weak
    assert cm.strength(_r(0.0499, 0.001, 0.01), r_units=True)["label"] == "weak"
    # q = 0.05 is not < 0.05
    assert cm.strength(_r(0.3, 0.001, 0.05), r_units=True)["label"] == "weak"


def test_the_minimum_applies_only_to_r_units():
    assert cm.strength(_r(1e-4, 0.001, 0.01), r_units=False)["label"] == "strong"


def test_an_explicit_effect_replaces_the_estimate_for_the_minimum():
    # a coefficient per K step with its effect over K = 1..6 given in R units
    lab = cm.strength(_r(0.012, 0.001, 0.01), r_units=True, effect=0.06)
    assert lab["label"] == "strong"
    assert cm.strength(_r(0.2, 0.001, 0.01), r_units=True, effect=0.04)["label"] == "weak"


def test_weak_by_q_below_02():
    assert cm.strength(_r(0.3, 0.03, 0.19), r_units=True)["label"] == "weak"
    assert cm.strength(_r(0.3, 0.03, 0.2), r_units=True)["label"] == "no evidence"


def test_weak_by_nominal_p_in_both_versions_with_the_same_direction():
    main = _r(0.3, 0.04, 0.4)
    assert cm.strength(main, _r(0.2, 0.03, 0.5), r_units=True)["label"] == "weak"
    # opposite direction
    lab = cm.strength(main, _r(-0.2, 0.03, 0.5), r_units=True)
    assert lab["label"] == "no evidence" and lab["sign_unstable"]
    # (b)'s p not below 0.05
    assert cm.strength(main, _r(0.2, 0.06, 0.5), r_units=True)["label"] == "no evidence"
    # main's p not below 0.05
    assert cm.strength(_r(0.3, 0.05, 0.4), _r(0.2, 0.01, 0.5), r_units=True)["label"] == (
        "no evidence"
    )
    # no check given (B0 without a replication fit): the p route is closed
    assert cm.strength(main, None, r_units=True)["label"] == "no evidence"


def test_strength_ignores_the_check_for_strong_and_handles_missing():
    # strong is decided on main; the check is reported beside it
    lab = cm.strength(_r(0.3, 0.001, 0.01), _r(-0.1, 0.5, 0.9), r_units=True)
    assert lab["label"] == "strong" and lab["sign_unstable"]
    assert cm.strength(_r(float("nan"), float("nan"), float("nan")), r_units=True)["label"] == (
        "no evidence"
    )
    assert cm.strength(_r(0.3, 0.001, None), r_units=False)["label"] == "no evidence"


def test_label_rows_applies_bh_per_family_and_labels_each_row():
    rows = [
        {"id": "a", "family": "F1", "main": _r(0.3, 0.001, None), "b": _r(0.3, 0.001, None)},
        {"id": "b", "family": "F1", "main": _r(0.3, 0.04, None), "b": _r(0.3, 0.01, None)},
        {"id": "c", "family": "F2", "main": _r(0.3, 0.04, None), "b": _r(0.3, 0.2, None)},
    ]
    out = cm.label_rows(rows, r_units=True)
    assert out[0]["main"]["q"] == pytest.approx(0.002)
    assert out[1]["main"]["q"] == pytest.approx(0.04)
    assert out[2]["main"]["q"] == pytest.approx(0.04)  # its own family, m = 1
    assert out[1]["b"]["q"] == pytest.approx(0.01)  # (b) corrected separately
    assert [r["strength"] for r in out] == ["strong", "strong", "strong"]
    assert all(r["by_q"] >= r["main"]["q"] for r in out)


# ---------------------------------------------------------------------------------------------
# Cluster weights and stats


def test_cluster_weight_matrix_equals_the_registered_draws():
    clusters = [f"j{i % 19}" for i in range(45)]
    w = cm.cluster_weight_matrix(clusters, 60, 0)
    ref = np.array(list(stats.cluster_weights(clusters, 60, 0))).T
    assert w.shape == (45, 60)
    assert np.array_equal(w, ref)


def test_wls_stat_matches_lstsq():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(30), rng.normal(size=(30, 2))]
    y = rng.normal(size=30)
    w = rng.integers(0, 3, size=30).astype(float)
    sw = np.sqrt(w)
    ref = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    got = cm.wls_stat(X)(y[:, None], w[:, None])
    assert got.shape == (1, 3)
    assert np.allclose(got[0], ref)


def test_weighted_mean_stat():
    v = np.array([[1.0, 2.0], [3.0, 4.0]])
    w = np.array([[1.0, 0.0], [1.0, 2.0]])
    assert np.allclose(cm.weighted_mean_stat(v, w), [2.0, 4.0])


# ---------------------------------------------------------------------------------------------
# The two-way bootstrap


def _design(n_seeds=4):
    K = np.repeat([1, 2, 3, 4, 5, 6], [8, 8, 8, 7, 7, 7]).astype(float)
    j = [f"j{i % 19}" for i in range(45)]
    X = np.c_[np.ones(45), K]
    return K, j, X


def test_two_way_without_seed_noise_is_the_cluster_bootstrap():
    K, j, X = _design()
    rng = np.random.default_rng(0)
    y = 0.1 * K + rng.normal(size=45)
    per_seed = np.repeat(y[:, None], 4, axis=1)
    r = cm.two_way(per_seed, j, cm.wls_stat(X), names=["a", "bK"], n_boot=300)
    assert np.allclose(r["seed_only"], r["point"])
    assert np.allclose(r["draws"], r["cluster_only"])
    # the j-only part is the registered cluster_regression on seed means
    rows = [{"y": float(v), "K": float(k), "j": jj} for v, k, jj in zip(y, K, j, strict=True)]
    reg = prior_exp.cluster_regression(rows, "y", ["K"], n_boot=300, seed=0)
    assert np.allclose(r["est"]["bK"]["j_only"]["ci"], reg["ci"]["K"])
    assert r["est"]["bK"]["estimate"] == pytest.approx(reg["coef"]["K"])


def test_two_way_without_pair_variation_is_the_corrected_seed_bootstrap():
    _, j, _ = _design()
    seed_effect = np.array([0.3, -0.1, 0.2, -0.4])
    per_seed = 1.0 + seed_effect[None, :] * np.ones((45, 1))
    r = cm.two_way(per_seed, j, cm.weighted_mean_stat, n_boot=400)
    assert np.allclose(r["cluster_only"], r["point"])
    c = np.sqrt(4 / 3)
    assert np.allclose(r["draws"], r["point"] + c * (r["seed_only"] - r["point"]))
    # seed draws: each resample's mean of 4 drawn seeds
    sd = np.std(r["seed_only"])
    assert sd == pytest.approx(np.std(seed_effect) / 2, rel=0.15)


def test_two_way_main_and_b_share_the_draws_and_b_uses_kept_seed_means():
    K, j, X = _design()
    rng = np.random.default_rng(2)
    per_seed = rng.normal(size=(45, 4)) + 0.1 * K[:, None]
    b = per_seed.copy()
    b[0, 1] = np.nan
    b[3, :] = np.nan  # a pair with no kept seed drops out
    m = cm.two_way(per_seed, j, cm.wls_stat(X), n_boot=200)
    rb = cm.two_way(b, j, cm.wls_stat(X), n_boot=200)
    assert np.array_equal(m["weights_cluster"], rb["weights_cluster"])
    assert np.array_equal(m["seed_counts"], rb["seed_counts"])
    assert rb["n_pairs"] == 44
    keep = np.ones(45, bool)
    keep[3] = False
    means = np.nanmean(b[keep], axis=1)
    ref = np.linalg.lstsq(X[keep], means, rcond=None)[0]
    assert np.allclose(rb["point"], ref)


def test_two_way_recovers_a_planted_slope_and_not_a_null_one():
    K, j, X = _design()
    rng = np.random.default_rng(5)
    fam = {f"j{i}": rng.normal(scale=0.05) for i in range(19)}
    base = np.array([fam[x] for x in j]) + rng.normal(scale=0.02, size=45)
    seeds = rng.normal(scale=0.01, size=4)
    noise = rng.normal(scale=0.01, size=(45, 4))
    planted = 0.05 * K[:, None] + base[:, None] + seeds[None, :] * (K[:, None] + 1) + noise
    r = cm.two_way(planted, j, cm.wls_stat(X), names=["a", "bK"], n_boot=1000)
    e = r["est"]["bK"]
    assert e["ci"][0] > 0 and e["p"] < 0.01
    assert e["ci"][0] < 0.05 < e["ci"][1]
    null = base[:, None] + seeds[None, :] * (K[:, None] + 1) + noise
    r0 = cm.two_way(null, j, cm.wls_stat(X), names=["a", "bK"], n_boot=1000)
    assert r0["est"]["bK"]["ci"][0] < 0 < r0["est"]["bK"]["ci"][1]


def test_seed_t_and_satterthwaite_parts():
    K, j, X = _design()
    rng = np.random.default_rng(7)
    per_seed = rng.normal(size=(45, 4)) + 0.2 * K[:, None]
    r = cm.two_way(per_seed, j, cm.wls_stat(X), names=["a", "bK"], n_boot=300)
    slopes = [np.linalg.lstsq(X, per_seed[:, s], rcond=None)[0][1] for s in range(4)]
    st = r["est"]["bK"]["seed_t"]
    assert st["per_seed"] == pytest.approx(slopes)
    assert st["estimate"] == pytest.approx(np.mean(slopes))
    assert st["se"] == pytest.approx(np.std(slopes, ddof=1) / 2)
    assert st["df"] == 3
    tq = sps.t.ppf(0.975, 3)
    assert st["ci"] == pytest.approx(
        [st["estimate"] - tq * st["se"], st["estimate"] + tq * st["se"]]
    )
    sa = r["est"]["bK"]["satterthwaite"]
    v_s, v_c = st["se"] ** 2, np.var(r["cluster_only"][:, 1], ddof=1)
    assert sa["se"] == pytest.approx(np.sqrt(v_s + v_c))
    assert sa["df"] == pytest.approx((v_s + v_c) ** 2 / (v_s**2 / 3 + v_c**2 / 18))


def test_two_way_is_reproducible_and_needs_two_seeds():
    _, j, _ = _design()
    v = np.random.default_rng(0).normal(size=(45, 4))
    a = cm.two_way(v, j, cm.weighted_mean_stat, n_boot=50, seed=3)
    b = cm.two_way(v, j, cm.weighted_mean_stat, n_boot=50, seed=3)
    assert np.array_equal(a["draws"], b["draws"])
    with pytest.raises(ValueError):
        cm.two_way(v[:, :1], j, cm.weighted_mean_stat, n_boot=50)
    with pytest.raises(ValueError):
        cm.two_way(v, j[:-1], cm.weighted_mean_stat, n_boot=50)


def test_seed_and_cluster_streams_are_not_the_same_numbers():
    j = [f"j{i}" for i in range(4)]
    v = np.random.default_rng(0).normal(size=(4, 4))
    r = cm.two_way(v, j, cm.weighted_mean_stat, n_boot=500)
    # with 4 clusters and 4 seeds an identical stream would give identical count patterns
    assert not np.array_equal(r["weights_cluster"].T, r["seed_counts"])


# ---------------------------------------------------------------------------------------------
# Prior-cluster and family-multiplier bootstraps


def test_prior_cluster_moves_a_prior_with_its_seeds():
    priors = np.repeat([f"P{i}" for i in range(10)], 4)
    y = np.repeat(np.arange(10.0), 4)
    r = cm.cluster_bootstrap(y, priors, cm.weighted_mean_stat, n_boot=200)
    w = r["weights"]
    assert np.all(w.reshape(10, 4, -1).std(axis=1) == 0)
    assert r["est"]["stat"]["estimate"] == pytest.approx(4.5)
    assert r["n_clusters"] == 10
    assert cm.prior_cluster_bootstrap is not None


def test_prior_cluster_recovers_a_planted_difference():
    rng = np.random.default_rng(4)
    priors = np.repeat([f"P{i}" for i in range(60)], 4)
    big = np.repeat(rng.uniform(size=60) < 0.5, 4).astype(float)
    y = 0.5 * big + np.repeat(rng.normal(scale=0.3, size=60), 4) + rng.normal(size=240) * 0.1
    X = np.c_[np.ones(240), big]
    r = cm.prior_cluster_bootstrap(y, priors, cm.wls_stat(X), names=["a", "b"], n_boot=500)
    assert r["est"]["b"]["ci"][0] > 0.2


def test_family_multiplier_weights():
    fams = [["W", "S"], ["S"], ["W", "M", "S"]]
    r = cm.family_multiplier_bootstrap(np.array([1.0, 2.0, 3.0]), fams, cm.weighted_mean_stat,
                                       n_boot=300, seed=0)  # fmt: skip
    g = r["family_weights"]  # {family: (B,)}
    w = r["weights"]
    assert np.allclose(w[0], (g["W"] + g["S"]) / 2)
    assert np.allclose(w[1], g["S"])
    assert np.allclose(w[2], (g["W"] + g["M"] + g["S"]) / 3)
    assert np.mean(g["S"]) == pytest.approx(1.0, abs=0.15)
    again = cm.family_multiplier_bootstrap(np.array([1.0, 2.0, 3.0]), fams,
                                           cm.weighted_mean_stat, n_boot=300, seed=0)  # fmt: skip
    assert np.array_equal(again["weights"], w)


# ---------------------------------------------------------------------------------------------
# Writers and guards


def test_write_table_writes_csv_json_and_booktabs(tmp_path):
    rows = [{"id": "B0-1", "estimate": 0.123456789, "ci": [0.1, 0.2], "label": "weak"},
            {"id": "B0-2", "estimate": float("nan"), "ci": None, "label": "no evidence"}]  # fmt: skip
    paths = cm.write_table(tmp_path, "t1", rows, caption="Slopes by K", notes=["a note"])
    names = sorted(p.name for p in paths)
    assert names == ["t1.csv", "t1.json", "t1.tex"]
    with open(tmp_path / "t1.csv") as f:
        got = list(csv.DictReader(f))
    assert float(got[0]["estimate"]) == 0.123456789
    js = json.loads((tmp_path / "t1.json").read_text())
    assert js["caption"].startswith("[descriptive, exploratory]")
    assert js["rows"][1]["estimate"] is None  # NaN as null
    tex = (tmp_path / "t1.tex").read_text()
    assert "\\toprule" in tex and "\\bottomrule" in tex
    assert "\\caption{[descriptive, exploratory] Slopes by K}" in tex


def test_write_table_keeps_an_existing_prefix(tmp_path):
    cm.write_table(tmp_path, "t", [{"a": 1}], caption="[descriptive, exploratory] X")
    js = json.loads((tmp_path / "t.json").read_text())
    assert js["caption"] == "[descriptive, exploratory] X"


def test_writers_refuse_registered_folders():
    for bad in ("results/b1/summary", "results/b0", "results/collapse", "configs/b1", "src/cpfn"):
        with pytest.raises(SystemExit):
            cm.check_out_dir(REPO / bad)
    cm.check_out_dir(REPO / "results" / "explore" / "std")
    cm.check_out_dir(REPO / "outputs" / "std")
    cm.check_out_dir(Path("/tmp/somewhere/out"))


def test_manifest_records_inputs_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "git_record", lambda allow_dirty: {"commit": "abc", "dirty": False,
                                                               "allow_dirty": allow_dirty})  # fmt: skip
    inp = tmp_path / "in.txt"
    inp.write_text("x")
    out = tmp_path / "out"
    cm.write_table(out, "t", [{"a": 1}], caption="c")
    man = cm.write_manifest(out, ids=["STD-8"], inputs={"design": inp},
                            params={"n_boot": 1000}, allow_dirty=False)  # fmt: skip
    disk = json.loads((out / "manifest.json").read_text())
    assert disk == man
    assert not any(k.startswith("plan_") for k in man)
    assert man["inputs"]["design"]["sha256"] == hashlib.sha256(b"x").hexdigest()
    assert {o["path"] for o in man["outputs"]} == {"t.csv", "t.json", "t.tex"}
    assert all(o["size"] > 0 and len(o["sha256"]) == 64 for o in man["outputs"])
    assert man["stream"] == "ANALYSIS_TAG" and man["ids"] == ["STD-8"]
    assert man["added_after_results"] is None


def test_clean_tree_guard(monkeypatch):
    monkeypatch.setattr(cm, "_git", lambda *a: {"rev-parse": "abc", "status": " M x"}[a[0]])
    with pytest.raises(SystemExit):
        cm.git_record(allow_dirty=False)
    rec = cm.git_record(allow_dirty=True)
    assert rec == {"commit": "abc", "dirty": True, "allow_dirty": True}
    monkeypatch.setattr(cm, "_git", lambda *a: {"rev-parse": "abc", "status": ""}[a[0]])
    assert cm.git_record(allow_dirty=False)["dirty"] is False


def test_out_dirs():
    scratch, repo = cm.out_dirs("std")
    assert scratch.parts[-3:] == ("explore", "out", "std")
    assert repo == REPO / "results" / "explore" / "std"


def test_excluded_runs_b_are_the_48_registered():
    ex = cm.excluded_runs_b()
    assert len(ex) == 48
    assert all("/seed" in r for r in ex)
