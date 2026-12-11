"""B1's registered analysis in eval/prior_exp.py, on synthetic data.

1. The network outcome is the mean risk over the last three eval-curve points (a checkpoint
   axis, (S, C, N)); a group with one seed warns.
2. Outcomes are labelled by role: primary E_j (G_Pp on Q_j) and the change on S; descriptive the
   raw gap and capture; exploratory G_P(Q_j).
3. Non-uniform weights, the oracle arm against the family experts f_k, regression() errors.
4. The pair's covariates: K, log novelty, d_rel, spread and the in-range indicator for K >= 2.
5. The joint bootstrap conditional on the bank and the design: shared task indices per family
   set, shared seed draws; equal to a brute-force loop; coverage on synthetic data.
6. Regression on the joint draws, the cluster alternative, H2's pooled TOST, Holm.
7. Rule 1.4's instability check for family runs (each own set and the stratified risk), the tail
   steps, the seed correlation and per-seed curve helpers.
"""

import importlib.util
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import bayes_map, prior_exp, stats
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool, mix_experts, novelty, spread

REPO = Path(__file__).resolve().parents[1]
FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237", "W")


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 300).items() if x in keep}
        for k in FAMS
    }


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    w = np.full(len(prior), 1 / len(prior))
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]


def _preds(sets, pool, prior, needed, noise, S, seed, C=None):
    rng = np.random.default_rng(seed)
    shape = (S,) if C is None else (S, C)
    return {k: _fP(sets[k], pool, prior) + noise * rng.normal(size=(*shape, len(sets[k]["tau"])))
            for k in needed}  # fmt: skip


def _one_set(S_P=2, S_Pp=3, C=None, N=400):
    rng = np.random.default_rng(3)
    tau = rng.normal(size=N)
    fQ = tau + 0.3 * rng.normal(size=N)
    fPp = fQ + 0.05 * rng.normal(size=N)
    fP = fQ + 0.6 * rng.normal(size=N)
    shape = (lambda s: (s, N)) if C is None else (lambda s: (s, C, N))
    return {"tau": tau, "f_P": fP, "f_Pp": fPp, "f_Q": fQ,
            "net_P": fP + 0.1 * rng.normal(size=shape(S_P)),
            "net_Pp": fPp + 0.1 * rng.normal(size=shape(S_Pp))}  # fmt: skip


# 1. Tail mean and single seeds -------------------------------------------------------------


def test_checkpoint_axis_is_the_mean_risk_over_the_tail():
    d = _one_set(C=3)
    out = prior_exp.pair_summary({"Q": d}, {"Q": ([("Q", 1.0)], "own")}, n_boot=100, seed=0)["Q"]
    tau = d["tau"]
    tail_risk = np.mean([np.mean((d["net_P"][:, c] - tau) ** 2) for c in range(3)])
    assert out["R_net_P"] == pytest.approx(tail_risk, rel=1e-13)
    assert out["A_P"] == pytest.approx(np.mean((d["net_P"] - d["f_P"]) ** 2), rel=1e-13)
    assert out["I_Pp"] == pytest.approx(np.mean(2 * (d["net_Pp"] - d["f_Pp"]) * (d["f_Pp"] - d["f_Q"])),
                                        rel=1e-12)  # fmt: skip
    assert out["G_P"] == pytest.approx(tail_risk - np.mean((d["f_P"] - tau) ** 2), rel=1e-12)
    # one checkpoint is the (S, N) case exactly, CIs included
    d1 = _one_set()
    one = {**d1, "net_P": d1["net_P"][:, None], "net_Pp": d1["net_Pp"][:, None]}
    a = prior_exp.pair_summary({"Q": d1}, {"Q": ([("Q", 1.0)], "own")}, n_boot=100, seed=0)["Q"]
    b = prior_exp.pair_summary({"Q": one}, {"Q": ([("Q", 1.0)], "own")}, n_boot=100, seed=0)["Q"]
    for key in ("delta_N", "delta_N_ci", "gap_ci", "A_P", "I_Pp", "G_Pp_ci"):
        assert a[key] == b[key], key


def test_mismatched_checkpoints_are_refused():
    d = _one_set(C=3)
    d["net_Pp"] = d["net_Pp"][:, :2]
    with pytest.raises(ValueError, match="checkpoint"):
        prior_exp.pair_summary({"Q": d}, {"Q": ([("Q", 1.0)], "own")}, n_boot=10)


def test_a_group_with_one_seed_warns():
    d = _one_set(S_P=1)
    with pytest.warns(UserWarning, match="one seed"):
        out = prior_exp.pair_summary({"Q": d}, {"Q": ([("Q", 1.0)], "own")}, n_boot=50)["Q"]
    assert any("one seed" in w for w in out["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = prior_exp.pair_summary({"Q": _one_set()}, {"Q": ([("Q", 1.0)], "own")}, n_boot=50)
    assert out["Q"]["warnings"] == []


# 2. Outcome roles ---------------------------------------------------------------------------


def test_outcomes_are_labelled_by_role(sets, pool):
    S, j = ("S", "D1_0.2"), "V2e0.4"
    Pp = S + (j,)
    preds = {
        "P": _preds(sets, pool, S, Pp, 0.05, 3, 0),
        "Pp": _preds(sets, pool, Pp, Pp, 0.08, 3, 1),
    }
    res = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=200, seed=0)
    out = res["outcomes"]
    assert set(out) == {"primary", "descriptive", "exploratory"}
    E = out["primary"]["E_j"]
    assert (E["measure"], E["key"]) == ("Qj", "G_Pp")
    assert E["point"] == res["Qj"]["G_Pp"] and E["ci"] == res["Qj"]["G_Pp_ci"]
    assert E["over_unit"] == pytest.approx(res["Qj"]["G_Pp"] / res["Qj"]["unit"])
    assert (out["primary"]["S_change"]["measure"], out["primary"]["S_change"]["key"]) == (
        "S",
        "delta_N",
    )
    assert (out["primary"]["S_gap"]["measure"], out["primary"]["S_gap"]["key"]) == ("S", "gap")
    assert {"gap_Pp", "gap_Qj", "gap_S", "capture_Pp"} <= set(out["descriptive"])
    assert (out["exploratory"]["G_P_Qj"]["measure"], out["exploratory"]["G_P_Qj"]["key"]) == (
        "Qj",
        "G_P",
    )
    for m in ("Pp", "Qj", "S"):
        r = res[m]
        assert r["G_Pp_over_unit"] == pytest.approx(r["G_Pp"] / r["unit"])
        assert r["gap_over_unit"] == pytest.approx(r["gap"] / r["unit"])
        lo, hi = r["G_Pp_ci"]
        assert lo <= r["G_Pp"] <= hi
        lo, hi = r["G_P_ci"]
        assert lo <= r["G_P"] <= hi
    # S's gap is the change of the network's excess on the existing families
    assert res["S"]["gap"] == pytest.approx(
        res["S"]["G_P"] - res["S"]["G_Pp"], rel=1e-10, abs=1e-15
    )


# 3. Weights, oracle, regression -----------------------------------------------------------------


def test_weights_are_accepted_and_malformed_weights_refused(sets, pool):
    # non-uniform weights are analysed (B3; tests/test_prior_summary_weights.py has the values)
    S, j = ("S",), "D1_0.2"
    Pp = S + (j,)
    preds = {
        "P": _preds(sets, pool, S, Pp, 0.05, 2, 0),
        "Pp": _preds(sets, pool, Pp, Pp, 0.05, 2, 1),
    }
    a = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0)
    b = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0,
                              weights={"S": 0.5, "D1_0.2": 0.5})  # fmt: skip
    assert a["Pp"]["delta_N"] == b["Pp"]["delta_N"]
    c = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0,
                              weights={"S": 0.7, "D1_0.2": 0.3})  # fmt: skip
    assert c["Pp"]["delta_B"] != a["Pp"]["delta_B"]
    with pytest.raises(ValueError, match="weights"):
        prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, weights={"S": 1.0})


def test_oracle_measure_is_against_the_family_experts(sets, pool):
    S, j = ("S", "I0.237"), "D1_0.2"
    Pp = S + (j,)
    preds = {
        "P": _preds(sets, pool, S, Pp, 0.05, 2, 0),
        "Pp": _preds(sets, pool, Pp, Pp, 0.05, 2, 1),
    }
    expert = {k: np.repeat(sets[k]["f"][:, list(pool).index(k)][None], 2, axis=0) for k in Pp}
    res = prior_exp.family_pair(sets, pool, S, j, {**preds, "oracle": expert}, n_boot=50, seed=0)
    for m in ("Pp", "Qj", "S"):
        assert res[m]["G_orc"] == pytest.approx(0.0, abs=1e-14)
        assert res[m]["A_orc"] == 0.0
    rng = np.random.default_rng(5)
    noisy = {k: v + 0.1 * rng.normal(size=v.shape) for k, v in expert.items()}
    res = prior_exp.family_pair(sets, pool, S, j, {**preds, "oracle": noisy}, n_boot=50, seed=0)
    k_err = np.mean((noisy[j] - sets[j]["tau"]) ** 2)
    f_err = np.mean((expert[j][0] - sets[j]["tau"]) ** 2)
    assert res["Qj"]["G_orc"] == pytest.approx(k_err - f_err, rel=1e-12)
    assert res["Qj"]["A_orc"] == pytest.approx(np.mean((noisy[j] - expert[j]) ** 2), rel=1e-12)
    lo, hi = res["Qj"]["G_orc_ci"]
    assert lo <= res["Qj"]["G_orc"] <= hi
    assert "G_orc" not in prior_exp.family_pair(sets, pool, S, j, preds, n_boot=10)["Qj"]


def test_regression_names_the_unusable_row():
    rows = [
        {"S": "S", "j": "W", "K": 1, "capture": 1.1},
        {"S": "S", "j": "M", "K": 1, "capture": None},
    ]
    with pytest.raises(ValueError, match=r"row 1 \(S \+ M\).*capture.*None"):
        prior_exp.regression(rows, outcome="capture", covariates=["K"])
    rows[1]["capture"] = float("nan")
    with pytest.raises(ValueError, match="capture"):
        prior_exp.regression(rows, outcome="capture", covariates=["K"])
    rows[1]["capture"] = 1.0
    rows[0]["K"] = None
    with pytest.raises(ValueError, match=r"row 0 .*K"):
        prior_exp.regression(rows, outcome="capture", covariates=["K"])


# 4. Covariates -------------------------------------------------------------------------------


def test_pair_features_hold_the_registered_covariates(sets, pool):
    spec = importlib.util.spec_from_file_location("fig_b0", REPO / "analysis" / "fig_b0.py")
    fig_b0 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig_b0)
    for S, j in ((("S",), "D1_0.2"), (("W", "S"), "I0.237"), (("S", "D1_0.2"), "V2e0.4")):
        Pp = S + (j,)
        preds = {
            "P": _preds(sets, pool, S, Pp, 0.0, 2, 0),
            "Pp": _preds(sets, pool, Pp, Pp, 0.0, 2, 1),
        }
        f = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=10, seed=0)["features"]
        row = bayes_map.pair_row(sets, pool, S, j)
        R_P = np.mean([np.mean((_fP(sets[k], pool, S) - sets[k]["tau"]) ** 2) for k in S])
        assert f["d_rel"] == pytest.approx(math.log(row["R_Qj_fj"]) - math.log(R_P), rel=1e-12)
        assert f["log_novelty"] == pytest.approx(math.log(novelty(pool[j], [pool[k] for k in S])))
        K = len(S)
        assert f["K"] == K and f["K_ge2"] == float(K >= 2)
        sp = spread([pool[k] for k in S])
        inside = fig_b0.in_range(list(S), j, pool)
        assert f["in_range"] == inside
        assert f["spread_k2"] == pytest.approx(sp if K >= 2 else 0.0)
        assert f["in_range_k2"] == float(inside and K >= 2)
        assert f["spread_x_in_k2"] == pytest.approx(f["spread_k2"] * f["in_range_k2"])


# 5. Joint bootstrap ----------------------------------------------------------------------------

SEEDS = [0, 1, 2]
PAIRS = ((("S",), "D1_0.2"), (("S",), "I0.237"), (("S", "D1_0.2"), "I0.237"))


def _joint_pairs(sets, pool, C=None, seeds=SEEDS):
    cache = {}

    def arm(prior, k, noise):
        if (prior, k) not in cache:
            rng = np.random.default_rng(len(cache))
            shape = (len(seeds),) if C is None else (len(seeds), C)
            cache[prior, k] = _fP(sets[k], pool, prior) + noise * rng.normal(size=(*shape, 300))
        return cache[prior, k]

    out = []
    for S, j in PAIRS:
        Pp = S + (j,)
        preds = {"P": {k: arm(S, k, 0.05) for k in Pp}, "Pp": {k: arm(Pp, k, 0.08) for k in Pp}}
        per_set, measures = prior_exp.pair_inputs(sets, pool, S, j, preds)
        out.append({"S": S, "j": j, "per_set": per_set, "measures": measures,
                    "seeds": {"P": list(seeds), "Pp": list(seeds)}})  # fmt: skip
    return out


def _brute(pairs, seeds, n_boot, seed):
    fams = sorted({k for p in pairs for k in p["per_set"]})
    n_tasks = {
        k: len(next(p["per_set"][k]["tau"] for p in pairs if k in p["per_set"])) for k in fams
    }
    out = [{m: {key: [] for key in prior_exp.JOINT_KEYS} for m in p["measures"]} for p in pairs]
    for tasks, sd in stats.seed_task_resamples(n_tasks, {"seeds": len(seeds)}, n_boot, seed):
        s = sd["seeds"]
        for p, o in zip(pairs, out):
            for m, (items, _) in p["measures"].items():
                R = dict.fromkeys(prior_exp.ESTIMATORS, 0.0)
                for k, w in items:
                    d, t = p["per_set"][k], tasks[k]
                    for e in ("f_P", "f_Pp"):
                        R[e] += w * np.mean((d[e] - d["tau"])[t] ** 2)
                    for e in ("net_P", "net_Pp"):
                        err = (d[e] - d["tau"]) ** 2
                        err = err.mean(axis=1) if err.ndim == 3 else err
                        R[e] += w * err[s][:, t].mean()
                o[m]["delta_B"].append(R["f_P"] - R["f_Pp"])
                o[m]["delta_N"].append(R["net_P"] - R["net_Pp"])
                o[m]["gap"].append(R["net_P"] - R["net_Pp"] - R["f_P"] + R["f_Pp"])
                o[m]["G_P"].append(R["net_P"] - R["f_P"])
                o[m]["G_Pp"].append(R["net_Pp"] - R["f_Pp"])
    return out


@pytest.mark.parametrize("C", [None, 3])
def test_joint_bootstrap_equals_the_brute_force_loop(sets, pool, C):
    pairs = _joint_pairs(sets, pool, C=C)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=25, seed=3, chunk=7)
    want = _brute(pairs, SEEDS, 25, 3)
    assert J["families"] == sorted({k for p in pairs for k in p["per_set"]}) and J["n_boot"] == 25
    for p, jp, w in zip(pairs, J["pairs"], want):
        assert (tuple(jp["S"]), jp["j"]) == (p["S"], p["j"])
        point = prior_exp.pair_summary(p["per_set"], p["measures"], n_boot=1, seed=0)
        for m in p["measures"]:
            for key in prior_exp.JOINT_KEYS:
                np.testing.assert_allclose(jp["joint"][m][key], w[m][key], rtol=1e-10, atol=1e-15)
                assert jp["point"][m][key] == pytest.approx(point[m][key], rel=1e-10, abs=1e-15)
            assert jp["unit"][m] == pytest.approx(point[m]["unit"], rel=1e-12)


def test_joint_bootstrap_seed_corrected_draws(sets, pool):
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=30, seed=1)
    fams = J["families"]
    n_tasks = {k: 300 for k in fams}
    p, jp = pairs[0], J["pairs"][0]
    d = p["per_set"]["D1_0.2"]
    seed_only, task_only = [], []
    for tasks, sd in stats.seed_task_resamples(n_tasks, {"seeds": 3}, 30, 1):
        t, s = tasks["D1_0.2"], sd["seeds"]
        e_net, e_f = (d["net_Pp"] - d["tau"]) ** 2, (d["f_Pp"] - d["tau"]) ** 2
        seed_only.append(e_net[s].mean() - e_f.mean())
        task_only.append(e_net[:, t].mean() - e_f[t].mean())
    point = jp["point"]["Qj"]["G_Pp"]
    want = stats.seed_corrected(point, np.array(seed_only), np.array(task_only), n_seeds=3)
    np.testing.assert_allclose(jp["corrected"]["Qj"]["G_Pp"], want, rtol=1e-10)


def test_joint_bootstrap_refuses_inconsistent_inputs(sets, pool):
    pairs = _joint_pairs(sets, pool)
    bad = [dict(p) for p in pairs]
    bad[1] = {**bad[1], "seeds": {"P": [0, 1, 2], "Pp": [0, 1, 3]}}
    with pytest.raises(ValueError, match="seed"):
        prior_exp.joint_bootstrap(bad, SEEDS, n_boot=5)
    bad = [dict(p) for p in pairs]
    ps = {k: dict(v) for k, v in bad[2]["per_set"].items()}
    ps["S"]["tau"] = ps["S"]["tau"][::-1].copy()
    bad[2] = {**bad[2], "per_set": ps}
    with pytest.raises(ValueError, match="tasks"):
        prior_exp.joint_bootstrap(bad, SEEDS, n_boot=5)
    with pytest.raises(ValueError, match="at least two seeds"):
        prior_exp.joint_bootstrap(_joint_pairs(sets, pool, seeds=[0]), [0], n_boot=5)


def _brute_dropped(pairs, seeds, n_boot, seed, groups, rows):
    """The joint draws with runs removed, by hand: groups {name: size} in draw order; rows
    {prior: (stable seed positions, its group)}."""
    fams = sorted({k for p in pairs for k in p["per_set"]})
    n_tasks = {k: 300 for k in fams}
    out = [{m: {key: [] for key in prior_exp.JOINT_KEYS} for m in p["measures"]} for p in pairs]
    for tasks, sd in stats.seed_task_resamples(n_tasks, groups, n_boot, seed):
        for p, o in zip(pairs, out):
            arms = {"net_P": tuple(p["S"]), "net_Pp": (*p["S"], p["j"])}
            for m, (items, _) in p["measures"].items():
                R = dict.fromkeys(prior_exp.ESTIMATORS, 0.0)
                for k, w in items:
                    d, t = p["per_set"][k], tasks[k]
                    for e in ("f_P", "f_Pp"):
                        R[e] += w * np.mean((d[e] - d["tau"])[t] ** 2)
                    for e, prior in arms.items():
                        keep, g = rows.get(prior, (list(range(len(seeds))), "seeds"))
                        err = ((d[e] - d["tau"]) ** 2)[keep]
                        R[e] += w * err[sd[g]][:, t].mean()
                for key, v in prior_exp._risk_keys(R).items():
                    o[m][key].append(v)
    return out


def test_dropping_no_runs_is_the_default_exactly(sets, pool):
    pairs = _joint_pairs(sets, pool)
    a = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=5)
    b = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=5, drop_runs=())
    for pa, pb in zip(a["pairs"], b["pairs"]):
        for kind in ("joint", "corrected"):
            for m in pa[kind]:
                for key in prior_exp.JOINT_KEYS:
                    np.testing.assert_array_equal(pa[kind][m][key], pb[kind][m][key])
    assert b["dropped_runs"] == [] and b["seed_groups"] == {"seeds": 3}


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_dropped_runs_leave_the_priors_stable_seeds(sets, pool, mode):
    # S's seed 1 is unstable: S keeps seeds 0 and 2 in pairs 0 and 1 (arm P) and is its own
    # seed group; every other prior keeps its three seeds (one shared group in shared mode)
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=25, seed=3, seed_mode=mode,
                                  drop_runs=[(("S",), 1)])  # fmt: skip
    assert J["dropped_runs"] == ["S/seed1"]
    if mode == "shared":
        groups = {"seeds": 3, "S": 2}
        rows = {("S",): ([0, 2], "S")}
    else:
        names = ["S", "S+D1_0.2", "S+I0.237", "S+D1_0.2+I0.237"]
        groups = {g: (2 if g == "S" else 3) for g in names}
        rows = {tuple(g.split("+")): ([0, 2] if g == "S" else [0, 1, 2], g) for g in names}
    assert J["seed_groups"] == groups
    want = _brute_dropped(pairs, SEEDS, 25, 3, groups, rows)
    for p, jp, w in zip(pairs, J["pairs"], want):
        for m in p["measures"]:
            for key in prior_exp.JOINT_KEYS:
                np.testing.assert_allclose(jp["joint"][m][key], w[m][key], rtol=1e-10, atol=1e-15)
    # the point uses the stable runs only
    d = pairs[0]["per_set"]["D1_0.2"]
    err = (d["net_P"] - d["tau"]) ** 2
    want_G = err[[0, 2]].mean() - np.mean((d["f_P"] - d["tau"]) ** 2)
    assert J["pairs"][0]["point"]["Qj"]["G_P"] == pytest.approx(want_G, rel=1e-12)
    # pair 2 does not use S: its point is unchanged
    full = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=2, seed=3, seed_mode=mode)
    assert J["pairs"][2]["point"] == full["pairs"][2]["point"]


def test_a_prior_left_with_one_seed_has_no_seed_correction(sets, pool):
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=1,
                                  drop_runs=[(("S",), 0), ("S", 2)])  # fmt: skip
    assert J["seed_groups"]["S"] == 1 and J["single_seed_priors"] == ["S"]
    jp = J["pairs"][0]
    # S's seed term vanishes; the corrected draw of G_P on Qj is its task-only draw
    d = pairs[0]["per_set"]["D1_0.2"]
    task_only = []
    for tasks, _ in stats.seed_task_resamples({k: 300 for k in J["families"]},
                                              J["seed_groups"], 20, 1):  # fmt: skip
        t = tasks["D1_0.2"]
        task_only.append(((d["net_P"][1] - d["tau"]) ** 2)[t].mean()
                         - ((d["f_P"] - d["tau"]) ** 2)[t].mean())  # fmt: skip
    np.testing.assert_allclose(jp["corrected"]["Qj"]["G_P"], task_only, rtol=1e-10)
    np.testing.assert_allclose(jp["joint"]["Qj"]["G_P"], task_only, rtol=1e-10)


def test_dropping_every_run_of_a_prior_or_an_unknown_seed_is_refused(sets, pool):
    pairs = _joint_pairs(sets, pool)
    with pytest.raises(ValueError, match="no run left"):
        prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=5, drop_runs=[("S", s) for s in SEEDS])
    with pytest.raises(ValueError, match="seed 7"):
        prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=5, drop_runs=[("S", 7)])


def test_joint_draws_share_tasks_and_seeds_across_pairs(sets, pool):
    # pairs 0 and 1 share the prior S (their net_P arms are the same networks on the same set)
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=400, seed=2)
    a = J["pairs"][0]["joint"]["S"]["G_P"]
    b = J["pairs"][1]["joint"]["S"]["G_P"]
    np.testing.assert_allclose(a, b, rtol=1e-12)  # same estimand: S's net on S's set


def _synthetic_coverage(n_rep, n_boot, rng_seed, n_seeds, shared_seed_effects, mode):
    """Coverage of the joint bootstrap's 95% CI for a regression slope on synthetic pairs with
    B1's sharing: priors shared by pairs, family sets shared (common task effects), seed numbers
    shared (with shared_seed_effects, a seed number moves every prior's network on a set the
    same way, the strongest form of same-seed correlation). The target is the
    population slope (infinite tasks and seeds), conditional on the fixed pairs (the design)."""
    fams = ["a", "b", "c", "d", "e", "f"]
    pairs = [((k,), j) for k in fams for j in fams if j != k]  # every K = 1 pair
    pairs += [(("a", "b"), "c"), (("a", "b"), "d"), (("c", "d"), "e"), (("b", "e"), "f")]
    priors = sorted({p for S, j in pairs for p in (S, (*S, j))})
    seeds = list(range(n_seeds))
    N = 150
    fixed = np.random.default_rng(1000)
    coef = {(p, k): fixed.normal(0.5, 0.3, size=4) for p in priors for k in fams}
    x = fixed.uniform(0, 2, size=len(pairs))  # one covariate per pair
    X = np.column_stack([np.ones(len(pairs)), x])

    def true_risk(p, k, net):
        mu, b, c, e = coef[p, k]
        return mu**2 + b**2 + e**2 + (c**2 if net else 0.0)

    truth = np.array([true_risk(S + (j,), j, True) - true_risk(S + (j,), j, False)
                      for S, j in pairs])  # fmt: skip
    slope = np.linalg.lstsq(X, truth, rcond=None)[0][1]
    rng = np.random.default_rng(rng_seed)
    hits = {"joint": 0, "corrected": 0}
    for _ in range(n_rep):
        z = {k: rng.normal(size=N) for k in fams}
        shared = {k: rng.normal(size=len(seeds)) for k in fams}
        w = {
            (p, k): shared[k] if shared_seed_effects else rng.normal(size=len(seeds))
            for p in priors
            for k in fams
        }
        tau = {k: np.zeros(N) for k in fams}
        arr = {}
        for p in priors:
            for k in fams:
                mu, b, c, e = coef[p, k]
                arr[p, k, "f"] = mu + b * z[k] + e * rng.normal(size=N)
                arr[p, k, "net"] = (
                    (mu + b * z[k])[None]
                    + c * w[p, k][:, None]
                    + e * rng.normal(size=(len(seeds), N))
                )
        inputs = []
        for S, j in pairs:
            Pp = S + (j,)
            per_set = {k: {"tau": tau[k], "f_P": arr[S, k, "f"], "f_Pp": arr[Pp, k, "f"],
                           "f_Q": arr[(k,), k, "f"] if ((k,), k, "f") in arr else arr[Pp, k, "f"],
                           "net_P": arr[S, k, "net"], "net_Pp": arr[Pp, k, "net"]}
                       for k in Pp}  # fmt: skip
            measures = {"Qj": ([(j, 1.0)], "own")}
            inputs.append({"S": S, "j": j, "per_set": per_set, "measures": measures,
                           "seeds": {"P": seeds, "Pp": seeds}})  # fmt: skip
        J = prior_exp.joint_bootstrap(
            inputs, seeds, n_boot=n_boot, seed=int(rng.integers(1 << 30)), seed_mode=mode
        )
        rows = [{"x": float(xi)} for xi in x]
        for kind in hits:
            pts, draws = prior_exp.outcome_draws(J, "Qj.G_Pp", kind=kind)
            for r, v in zip(rows, pts):
                r["y"] = v
            fit = prior_exp.joint_regression(rows, "y", ["x"], draws)
            lo, hi = fit["ci"]["x"]
            hits[kind] += lo <= slope <= hi
    return {k: v / n_rep for k, v in hits.items()}


@pytest.mark.parametrize(
    ("n_seeds", "shared", "mode", "floor"),
    [(30, True, "shared", 0.87), (3, False, "independent", 0.85)],
)
def test_joint_bootstrap_covers_on_synthetic_shared_data(n_seeds, shared, mode, floor):
    cov = _synthetic_coverage(100, 120, 12, n_seeds, shared, mode)
    # Nominal 0.95; Monte Carlo SE about 0.022 at 100 replications. Measured (200 replications,
    # replication seeds 12 and 13): 30 seeds, matching mode 0.925 to 0.93; 3 seeds, independent
    # seed effects, independent mode 0.92 and 0.895 corrected (0.875 and 0.83 plain).
    # The shared mode at 3 seeds undercovers: test_shared_seed_mode_undercovers_at_three_seeds.
    assert cov["corrected"] >= floor, cov
    assert cov["joint"] >= floor - 0.06, cov


# 6. Regression on joint draws, cluster bootstrap, TOST, Holm --------------------------------------


def test_joint_regression_point_ci_and_p(sets, pool):
    rng = np.random.default_rng(0)
    n, B = 40, 500
    rows = [
        {"K": int(K), "nov": float(v)} for K, v in zip(rng.integers(1, 7, n), rng.uniform(0, 2, n))
    ]
    y = np.array([0.1 + 0.02 * r["K"] - 0.01 * r["nov"] for r in rows])
    for r, v in zip(rows, y):
        r["y"] = float(v)
    draws = y[:, None] + 0.001 * rng.normal(size=(n, B))
    fit = prior_exp.joint_regression(rows, "y", ["K", "nov"], draws)
    ols = prior_exp.regression(rows, "y", ["K", "nov"])
    for c in ("intercept", "K", "nov"):
        assert fit["coef"][c] == pytest.approx(ols["coef"][c], rel=1e-10, abs=1e-14)
        lo, hi = fit["ci"][c]
        assert lo <= fit["coef"][c] <= hi
    X = np.column_stack([np.ones(n), [r["K"] for r in rows], [r["nov"] for r in rows]])
    bK = (np.linalg.pinv(X) @ draws)[1]
    assert fit["p_greater"]["K"] == stats.one_sided_p(bK, side="greater")
    assert fit["p_greater"]["K"] < 0.01 and fit["p_less"]["nov"] < 0.01
    assert fit["n"] == n and fit["n_boot"] == B
    with pytest.raises(ValueError, match="rows"):
        prior_exp.joint_regression(rows, "y", ["K"], draws[:-1])


def test_cluster_regression_resamples_added_families():
    rng = np.random.default_rng(1)
    rows = []
    for j, eff in zip("abcdefgh", rng.normal(size=8)):
        for _ in range(4):
            K = int(rng.integers(1, 5))
            rows.append({"j": j, "K": K, "y": 0.5 * K + eff})
    fit = prior_exp.cluster_regression(rows, "y", ["K"], cluster="j", n_boot=300, seed=0)
    ols = prior_exp.regression(rows, "y", ["K"])
    assert fit["coef"]["K"] == pytest.approx(ols["coef"]["K"], rel=1e-10)
    assert fit["n_clusters"] == 8 and fit["cluster"] == "j"
    lo, hi = fit["ci"]["intercept"]
    assert hi - lo > 0.5  # the family effects (sd 1) dominate the intercept's uncertainty


def test_pooled_tost_over_selected_pairs(sets, pool):
    pairs = _joint_pairs(sets, pool)
    # a network equal to its Bayes estimator: gap 0 in every resample
    for p in pairs:
        for d in p["per_set"].values():
            d["net_P"] = np.repeat(d["f_P"][None], 3, axis=0)
            d["net_Pp"] = np.repeat(d["f_Pp"][None], 3, axis=0)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=50, seed=0)
    r = prior_exp.pooled_tost(J, "Qj.gap", [True, False, True], margin=0.1)
    assert r["n_pairs"] == 2 and r["point"] == pytest.approx(0.0, abs=1e-12)
    assert r["equivalent"] and r["margin"] == 0.1 and r["outcome"] == "Qj.gap_over_unit"
    with pytest.raises(ValueError, match="no pair"):
        prior_exp.pooled_tost(J, "Qj.gap", [False] * 3, margin=0.1)


def test_outcome_draws_scale_by_the_point_unit(sets, pool):
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=0)
    pts, draws = prior_exp.outcome_draws(J, "Qj.G_Pp")
    ptsu, drawsu = prior_exp.outcome_draws(J, "Qj.G_Pp_over_unit")
    units = np.array([jp["unit"]["Qj"] for jp in J["pairs"]])
    np.testing.assert_allclose(ptsu, pts / units)
    np.testing.assert_allclose(drawsu, draws / units[:, None])
    with pytest.raises(ValueError, match="outcome"):
        prior_exp.outcome_draws(J, "Qj.capture")


# 7. Rule 1.4 for family runs, tail steps, seed helpers -------------------------------------------


def _fake_run(rd, families, ratios, final, strat_ratios, strat_final, steps_done=10000, extra=()):
    rd.mkdir(parents=True)
    steps = [1000 * (i + 1) for i in range(len(ratios))]
    lines = []
    for st, r, s in zip(steps, ratios, strat_ratios):
        for k in families:
            lines.append({"step": st, "evalset": f"fam_{k}", "ratio": r})
        for k in extra:
            lines.append({"step": st, "evalset": f"fam_{k}", "ratio": 50.0})
        lines.append({"step": st, "evalset": "stratified", "ratio": s})
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    ev = {f"fam_{k}": {"ratio_P": final} for k in families}
    ev.update({f"fam_{k}": {"ratio_P": 99.0} for k in extra})
    ev["stratified"] = {"ratio": strat_final}
    (rd / "eval_summary.json").write_text(json.dumps({"steps_done": steps_done, "eval": ev}))


def test_family_run_stability_checks_own_sets_and_the_stratified_risk(tmp_path):
    curve = [1.10, 1.06, 1.05, 1.04, 1.05, 1.06]
    _fake_run(tmp_path / "ok", ["S", "W"], curve, 1.07, curve, 1.07, extra=("I2.37",))
    st = prior_exp.run_stability(tmp_path / "ok", ["S", "W"])
    assert set(st["per_set"]) == {"fam_S", "fam_W", "stratified"}  # out-of-prior sets not checked
    assert not st["unstable"] and st["flags"] == []
    assert st["per_set"]["fam_S"]["median_previous"] == pytest.approx(1.05)
    _fake_run(tmp_path / "bad", ["S"], curve, 1.30, curve, 1.30)
    st = prior_exp.run_stability(tmp_path / "bad", ["S"])
    assert st["unstable"] and len(st["flags"]) == 2  # fam_S and stratified
    _fake_run(tmp_path / "short", ["S"], curve[:4], 2.0, curve[:4], 2.0)
    st = prior_exp.run_stability(tmp_path / "short", ["S"])
    assert st["per_set"]["fam_S"] is None and not st["unstable"]


def test_stability_keeps_the_last_row_of_a_repeated_step(tmp_path):
    curve = [1.0] * 6
    rd = tmp_path / "r"
    _fake_run(rd, ["S"], curve, 1.25, curve, 1.25)
    with open(rd / "eval_curve.jsonl", "a") as f:  # a resume repeats steps 4000 to 6000
        f.writelines(
            json.dumps({"step": step, "evalset": ev, "ratio": 1.2}) + "\n"
            for step in (4000, 5000, 6000)
            for ev in ("fam_S", "stratified")
        )
    st = prior_exp.run_stability(rd, ["S"])
    # last row per step: previous five 1.0, 1.0, 1.2, 1.2, 1.2 -> median 1.2; 1.25 < 1.44
    assert st["per_set"]["fam_S"]["median_previous"] == pytest.approx(1.2)
    assert not st["unstable"]


def test_tail_steps():
    rows = {s: {"step": s} for s in (2500, 5000, 7500, 10000, 12500)}
    assert prior_exp.tail_steps(rows, steps_done=12500, eval_every=2500) == [7500, 10000, 12500]
    assert prior_exp.tail_steps(rows, steps_done=13000, eval_every=2500) == [7500, 10000, 12500]
    with pytest.raises(ValueError, match="last curve point"):
        prior_exp.tail_steps(rows, steps_done=16000, eval_every=2500)
    with pytest.raises(ValueError, match="three"):
        prior_exp.tail_steps({2500: {}, 5000: {}}, steps_done=5000, eval_every=2500)


def test_seed_correlation_detects_shared_seed_effects():
    rng = np.random.default_rng(0)
    N, S = 2000, 4
    f_P, f_Pp = rng.normal(size=N), rng.normal(size=N)
    common = rng.normal(size=(S, N))  # same seed: same init and base draws
    net_P = f_P + 0.1 * (common + 0.5 * rng.normal(size=(S, N)))
    net_Pp = f_Pp + 0.1 * (common + 0.5 * rng.normal(size=(S, N)))
    r = prior_exp.seed_correlation(net_P, net_Pp, f_P, f_Pp, tau=np.zeros(N))
    assert r["same_seed"] > 0.6 and abs(r["different_seed"]) < 0.1
    assert len(r["risk_P"]) == S and len(r["risk_Pp"]) == S
    assert -1 <= r["final_risk_corr"] <= 1


def test_per_seed_curves(tmp_path):
    for s, spike in ((0, False), (1, True)):
        rd = tmp_path / f"seed{s}"
        rd.mkdir()
        ratios = [1.1, 1.08, 1.06, 1.05, 1.05, 1.04, 13.0 if spike else 1.04, 1.04]
        rows = [{"step": 2500 * (i + 1), "evalset": "x", "ratio": r} for i, r in enumerate(ratios)]
        (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = prior_exp.per_seed_curves(tmp_path, "x")
    assert set(out) == {"seed0", "seed1"}
    assert out["seed1"]["spikes"] == [17500] and out["seed0"]["spikes"] == []
    assert out["seed0"]["tail3_mean"] == pytest.approx(np.mean([1.04, 1.04, 1.04]))
    assert out["seed1"]["final"] == 1.04 and out["seed1"]["ratio"]["17500"] == 13.0


# 8. The final tail step, the shared seed mode, pair contrasts ----------------------------------


def test_tail_steps_can_require_the_final_step_on_the_curve():
    # The registered reading: with eval.curve_sets the trainer adds
    # the final step to the curve, so the tail is 105,000, 107,500 and 109,375 in B1.
    rows = {s: {"step": s} for s in (102500, 105000, 107500, 109375)}
    assert prior_exp.tail_steps(rows, 109375, 2500, require_final=True) == [105000, 107500, 109375]
    old = {s: {"step": s} for s in (100000, 102500, 105000, 107500)}  # trainer without the contract
    assert prior_exp.tail_steps(old, 109375, 2500) == [102500, 105000, 107500]
    with pytest.raises(ValueError, match="final step 109375 is not a curve point"):
        prior_exp.tail_steps(old, 109375, 2500, require_final=True)


@pytest.mark.parametrize("shared_effects", [True, False])
def test_shared_seed_mode_undercovers_at_three_seeds(shared_effects):
    # With three seeds and one seed draw shared by every prior, the seed component of every
    # statistic rests on three seed numbers, and the 95% CIs undercover on synthetic data whether
    # the seed effects are shared by the priors or independent. Measured (200 replications,
    # replication seeds 12 and 13): corrected 0.82 (shared effects) and 0.805 (independent
    # effects). This is why the registered tests use the seed-replicate t.
    cov = _synthetic_coverage(100, 120, 12, 3, shared_effects, "shared")
    assert 0.65 <= cov["corrected"] <= 0.90, cov
    assert cov["joint"] <= cov["corrected"] + 0.02, cov


def test_pair_contrast_on_the_joint_draws(sets, pool):
    # the named contrast of two design pairs, e.g. (S, V4e1.6) against (V4e1.6, S), on the
    # same joint resamples (so shared sets and priors enter both sides).
    pairs = _joint_pairs(sets, pool)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=60, seed=4)
    a, b = (tuple(pairs[0]["S"]), pairs[0]["j"]), (tuple(pairs[1]["S"]), pairs[1]["j"])
    c = prior_exp.pair_contrast(J, a, b, "Qj.gap_over_unit")
    pts, draws = prior_exp.outcome_draws(J, "Qj.gap_over_unit")
    assert c["point"] == pytest.approx(pts[0] - pts[1], rel=1e-12)
    d = draws[0] - draws[1]
    assert c["ci"] == stats.percentile_ci(d)
    assert c["p_greater"] == stats.one_sided_p(d, side="greater")
    assert c["p_less"] == stats.one_sided_p(d, side="less")
    assert c["a"] == ["+".join(a[0]), a[1]] and c["outcome"] == "Qj.gap_over_unit"
    with pytest.raises(ValueError, match="not in the analysed pairs"):
        prior_exp.pair_contrast(J, (("W",), "S"), b, "Qj.gap")
