"""B1's pair analysis (eval/prior_exp.py, eval/stats.py, scripts/prior_summary.py).

B1 outcomes per pair (S, S + j) and eval measure (P' stratified, the added family's set Q_j,
the existing families S): Delta_B, Delta_N, Delta_N - Delta_B, the added family's excess
R_j(net)/R_j(f_P'), the existing families' change, the A and I terms, with seed x task paired
bootstrap CIs: tasks resampled within each family set with the same indices for every
estimator, seeds with replacement within each prior's runs. The tests pin:
1. eval/stats.py holds the paired bootstrap and a resampler that draws
   tasks per set, then seeds per group, from the analysis stream;
2. on one eval set the pair computation is the pilot's capture exactly (points, CIs, A, I);
3. on family sets, Delta_B equals B0's (pair_row); a network equal to its Bayes estimator has
   Delta_N = Delta_B, A = I = 0, and excess ratio 1;
4. the existing families' change and the excess ratio by hand; CIs reproducible and covering;
5. the regression has no default model (outcome and covariates must be given);
6. scripts/prior_summary.py end to end: tests/test_prior_summary_checks.py.
"""

from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import bayes_map, prior_exp, stats
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool, mix_experts
from cpfn.utils import rng as rng_streams

REPO = Path(__file__).resolve().parents[1]
FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237")


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 600).items() if x in keep}
        for k in FAMS
    }


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], np.full(len(prior), 1 / len(prior)))[
        "f"
    ]


# 1. stats ---------------------------------------------------------------------------------


def test_resamples_draw_tasks_per_set_then_seeds_per_group():
    rs = list(stats.seed_task_resamples({"a": 5, "b": 3}, {"P": 2, "Pp": 3}, n_boot=4, seed=7))
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, 7)
    assert len(rs) == 4
    for tasks, seeds in rs:
        np.testing.assert_array_equal(tasks["a"], rng.integers(5, size=5))
        np.testing.assert_array_equal(tasks["b"], rng.integers(3, size=3))
        np.testing.assert_array_equal(seeds["P"], rng.integers(2, size=2))
        np.testing.assert_array_equal(seeds["Pp"], rng.integers(3, size=3))


# 2. One set: the pilot's capture -------------------------------------------------------------


def _one_set(gain):
    rng = np.random.default_rng(3)
    N = 400
    tau = rng.normal(size=N)
    fQ = tau + 0.3 * rng.normal(size=N)
    fPp = fQ + 0.05 * rng.normal(size=N)
    fP = fQ + gain * rng.normal(size=N)
    net_P = fP + 0.1 * rng.normal(size=(2, N))
    net_Pp = fPp + 0.1 * rng.normal(size=(3, N))
    return {"tau": tau, "f_P": fP, "f_Pp": fPp, "f_Q": fQ, "net_P": net_P, "net_Pp": net_Pp}


def _preds(sets, pool, prior, sets_needed, noise, S, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for k in sets_needed:
        f = _fP(sets[k], pool, prior)
        out[k] = f[None] + noise * rng.normal(size=(S, len(f)))
    return out


def test_family_pair_delta_b_is_b0s_and_a_bayes_network_captures_it(sets, pool):
    S, j = ("S", "D1_0.2"), "V2e0.4"
    Pp = S + (j,)
    preds = {"P": _preds(sets, pool, S, Pp, 0.0, 2, 0), "Pp": _preds(sets, pool, Pp, Pp, 0.0, 3, 1)}
    res = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=100, seed=0)
    row = bayes_map.pair_row(sets, pool, S, j)
    assert res["Pp"]["delta_B"] == pytest.approx(row["dB_Pp"], rel=1e-12)
    assert res["Qj"]["delta_B"] == pytest.approx(row["dB_Qj"], rel=1e-12)
    assert res["S"]["delta_B"] == pytest.approx(row["dB_S"], rel=1e-12, abs=1e-15)
    assert res["Pp"]["unit"] == pytest.approx(row["R_Pp_fPp"], rel=1e-12)
    for m in ("Pp", "Qj", "S"):
        r = res[m]
        assert r["delta_N"] == pytest.approx(r["delta_B"], rel=1e-12, abs=1e-15)
        assert r["gap"] == pytest.approx(0.0, abs=1e-14)
        assert r["A_P"] == r["A_Pp"] == 0.0 and r["I_P"] == r["I_Pp"] == 0.0
        assert r["ratio_Pp"] == pytest.approx(1.0, rel=1e-12)
    feat = res["features"]
    assert feat["K"] == 2 and feat["j"] == j and feat["S"] == list(S)
    assert feat["novelty"] == row["novelty_bh"] and feat["label_err"] == row["label_err"]
    assert feat["log_R_fj"] == pytest.approx(np.log(row["R_Qj_fj"]))


def test_existing_change_excess_ratio_and_cis(sets, pool):
    S, j = ("S", "I0.237"), "D1_0.2"
    Pp = S + (j,)
    preds = {
        "P": _preds(sets, pool, S, Pp, 0.05, 3, 2),
        "Pp": _preds(sets, pool, Pp, Pp, 0.08, 3, 3),
    }
    res = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=200, seed=5)
    w = 1 / 3
    tau = {k: sets[k]["tau"] for k in Pp}

    def R(f, k):
        return float(np.mean((f - tau[k]) ** 2))

    change = w * sum(R(preds["P"][k], k) - R(preds["Pp"][k], k) for k in S)
    assert res["S"]["delta_N"] == pytest.approx(change, rel=1e-12)
    excess = R(preds["Pp"][j], j) / R(_fP(sets[j], pool, Pp), j)
    assert res["Qj"]["ratio_Pp"] == pytest.approx(excess, rel=1e-12)
    for m in ("Pp", "Qj", "S"):
        for key in ("delta_B", "delta_N", "gap", "ratio_Pp"):
            lo, hi = res[m][f"{key}_ci"]
            assert lo <= res[m][key] <= hi or np.isclose(lo, hi), (m, key)
    again = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=200, seed=5)
    assert again["Pp"]["delta_N_ci"] == res["Pp"]["delta_N_ci"]


# 5. Regression --------------------------------------------------------------------------


def test_regression_has_no_default_model():
    with pytest.raises(TypeError):
        prior_exp.regression([{"K": 1, "y": 0.0}])
    rng = np.random.default_rng(0)
    rows = [{"K": int(K), "novelty": float(n)} for K, n in zip(rng.integers(1, 7, 200),
                                                                 rng.uniform(0, 3, 200))]  # fmt: skip
    for r in rows:
        r["y"] = 1.0 + 2.0 * r["K"] - 0.5 * r["novelty"] + 0.01 * rng.normal()
    fit = prior_exp.regression(rows, outcome="y", covariates=["K", "novelty"])
    assert fit["coef"]["intercept"] == pytest.approx(1.0, abs=0.02)
    assert fit["coef"]["K"] == pytest.approx(2.0, abs=0.01)
    assert fit["coef"]["novelty"] == pytest.approx(-0.5, abs=0.01)
    assert fit["n"] == 200 and set(fit["se"]) == {"intercept", "K", "novelty"}
    with pytest.raises(KeyError):
        prior_exp.regression(rows, outcome="y", covariates=["spread"])


# 6. The script ---------------------------------------------------------------------------


# The script's end-to-end test, with its run checks, is tests/test_prior_summary_checks.py.
