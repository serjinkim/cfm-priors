"""Non-uniform prior weights in B0's pair_row and in prior_exp's pair functions.

B3's runs train on P' = (parent, S) with weights (1 - alpha, alpha). The pair functions take
weights={family: alpha'_k} for P'; P's weights are P' restricted to S and renormalized, so P' on
S is proportional to P (Lemma 1's condition). Every column is checked against an independent
implementation written from the definitions, with the weights in the
softmax, in the stratified sums, and wherever alpha'_j enters a bound. Uniform weights given
explicitly reproduce the default call exactly, and malformed weights are refused.
"""

import math

import numpy as np
import pytest

from cpfn.eval import bayes_map, prior_exp
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool

FAMS = ("S", "D1_0.2", "I0.237", "V2e0.4")
RTOL, ATOL = 1e-12, 1e-15
CASES = [
    (("S",), "D1_0.2", {"S": 0.8, "D1_0.2": 0.2}),
    (("D1_0.2",), "S", {"D1_0.2": 0.95, "S": 0.05}),
    (("S", "I0.237"), "D1_0.2", {"S": 0.5, "I0.237": 0.3, "D1_0.2": 0.2}),
    (("V2e0.4", "D1_0.2", "I0.237"), "S", {"V2e0.4": 0.1, "D1_0.2": 0.2, "I0.237": 0.3, "S": 0.4}),
]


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


# Independent implementation ------------------------------------------------------------------


def _softmax(lp):
    lp = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def _lse(lp):
    m = lp.max(axis=1)
    return m + np.log(np.exp(lp - m[:, None]).sum(axis=1))


def _log_normal(beta, var):
    return np.sum(-0.5 * beta**2 / var - 0.5 * np.log(2 * np.pi * var), axis=1)


def _weights(S, j, wd):
    Pp = (*S, j)
    a = np.array([wd[k] for k in Pp], dtype=float)
    return Pp, a, a[:-1] / a[:-1].sum()


def _on_set(E, pool, S, j, wd):
    _, a, b = _weights(S, j, wd)
    names = list(pool)
    cS = [names.index(k) for k in S]
    cP = cS + [names.index(j)]
    pS = _softmax(E["logm"][:, cS] + np.log(b))
    pP = _softmax(E["logm"][:, cP] + np.log(a))
    return {
        "f_S": np.sum(pS * E["f"][:, cS], axis=1),
        "f_Pp": np.sum(pP * E["f"][:, cP], axis=1),
        "f_j": E["f"][:, cP[-1]],
        "pi": pP[:, -1],
        "lS": _lse(E["logm"][:, cS] + np.log(b)),
        "lj": E["logm"][:, cP[-1]],
    }


def _expected(sets, pool, S, j, wd):
    Pp, a, b = _weights(S, j, wd)
    al = dict(zip(Pp, a))
    wj = al[j]
    T = {k: _on_set(sets[k], pool, S, j, wd) for k in Pp}
    eps, eps_b, bc, d, c3, N, RS, RP = {}, {}, {}, {}, {}, {}, {}, {}
    for k, t in T.items():
        tau = sets[k]["tau"]
        N[k] = len(tau)
        eps[k] = np.minimum(t["pi"], 1 - t["pi"])
        lb = np.stack([_log_normal(sets[k]["beta"], pool[x].beta_var) for x in Pp], axis=1)
        pb = _softmax(lb + np.log(a))[:, -1]
        eps_b[k] = np.mean(np.minimum(pb, 1 - pb))
        half = 0.5 * (t["lS"] - t["lj"]) if k == j else 0.5 * (t["lj"] - t["lS"])
        bc[k] = np.mean(np.exp(half))
        RS[k] = np.mean((t["f_S"] - tau) ** 2)
        RP[k] = np.mean((t["f_Pp"] - tau) ** 2)
        d[k] = (t["f_S"] - tau) ** 2 - (t["f_Pp"] - tau) ** 2
        c3[k] = np.mean(eps[k] * (t["f_S"] - t["f_j"]) ** 2)
    tj = T[j]
    aj = tj["f_S"] - tj["f_j"]
    pi = tj["pi"]
    U, A4 = np.mean(aj**2), np.mean(aj**4)
    label_err = sum(al[k] * np.mean(eps[k]) for k in Pp)
    bc_data = 0.5 * sum(bk * bc[k] for k, bk in zip(S, b)) + 0.5 * bc[j]
    rest = sum(al[k] ** 2 * np.var(d[k]) / N[k] for k in S)
    out = {
        "R_Pp_fPp": sum(al[k] * RP[k] for k in Pp),
        "dB_Pp": sum(al[k] * np.mean(d[k]) for k in Pp),
        "dB_Qj": np.mean(d[j]),
        "dB_S": sum(al[k] * np.mean(d[k]) for k in S),
        "label_err": label_err,
        "label_floor": sum(al[k] * eps_b[k] for k in Pp),
        "bc_data": bc_data,
        "U_j": U,
        "lemma_gain": wj * np.mean(pi * aj**2),
        "lemma_Qj": np.mean((2 * pi - pi**2) * aj**2),
        "lemma_S": -wj * np.mean(pi * (1 - pi) * aj**2),
        "lemma_ub": wj * U,
        "lemma_lb": wj * U - math.sqrt(wj * label_err) * math.sqrt(A4),
        "label_bound": math.sqrt(wj * (1 - wj)) * bc_data,
        "A4_j": A4,
        "c3_ub": sum(al[k] * c3[k] for k in Pp),
        "label_lb": 0.5 * (1 - math.sqrt(max(0.0, 1 - 4 * wj * (1 - wj) * bc_data**2))),
        "label_err_se": math.sqrt(sum(al[k] ** 2 * np.var(eps[k]) / N[k] for k in Pp)),
        "dB_Pp_se": math.sqrt(sum(al[k] ** 2 * np.var(d[k]) / N[k] for k in Pp)),
        "dB_Qj_se": math.sqrt(np.var(d[j]) / N[j]),
        "dB_S_se": math.sqrt(rest),
        "lemma_gain_se": math.sqrt(wj**2 * np.var(d[j] - pi * aj**2) / N[j] + rest),
        "lemma_Qj_se": math.sqrt(np.var(d[j] - (2 * pi - pi**2) * aj**2) / N[j]),
        "lemma_S_se": math.sqrt(wj**2 * np.var(pi * (1 - pi) * aj**2) / N[j] + rest),
    }
    out["dB_Pp_rel"] = out["dB_Pp"] / out["R_Pp_fPp"]
    out["R_P_fP"] = sum(bk * RS[k] for k, bk in zip(S, b))
    return out, T


# 1. B0's pair_row ---------------------------------------------------------------------------


@pytest.mark.parametrize("S, j, wd", CASES)
def test_pair_row_with_weights_equals_the_definitions(sets, pool, S, j, wd):
    row = bayes_map.pair_row(sets, pool, S, j, weights=wd)
    want, _ = _expected(sets, pool, S, j, wd)
    for c, v in want.items():
        if c == "R_P_fP":
            continue
        assert row[c] == pytest.approx(v, rel=RTOL, abs=ATOL), c
    assert row["lemma_resid"] < 1e-10  # Lemma 1 holds per task under any weights
    assert "weights" not in row  # no new column in B0's tables


@pytest.mark.parametrize("S, j, wd", CASES[:2])
def test_weights_change_the_row(sets, pool, S, j, wd):
    a = bayes_map.pair_row(sets, pool, S, j)
    b = bayes_map.pair_row(sets, pool, S, j, weights=wd)
    for c in ("dB_Pp", "label_err", "label_floor", "lemma_ub", "label_bound"):
        assert abs(a[c] - b[c]) > 1e-6 * max(abs(a[c]), 1e-12), c


@pytest.mark.parametrize("S, j", [(("S",), "D1_0.2"), (("S", "I0.237"), "D1_0.2")])
def test_explicit_uniform_weights_reproduce_the_default_exactly(sets, pool, S, j):
    Pp = (*S, j)
    a = bayes_map.pair_row(sets, pool, S, j)
    b = bayes_map.pair_row(sets, pool, S, j, weights={k: 1 / len(Pp) for k in Pp})
    assert a == b


def test_pair_row_with_weights_does_not_depend_on_the_order_of_S(sets, pool):
    S, j, wd = CASES[2]
    a = bayes_map.pair_row(sets, pool, S, j, weights=wd)
    b = bayes_map.pair_row(sets, pool, S[::-1], j, weights=wd)
    for c, v in a.items():
        if c in ("S", "lemma_resid"):
            continue
        if isinstance(v, float):
            assert b[c] == pytest.approx(v, rel=1e-10, abs=1e-14), c


@pytest.mark.parametrize(
    "wd, match",
    [
        ({"S": 0.8}, "name exactly"),
        ({"S": 0.8, "D1_0.2": 0.2, "W": 0.0}, "name exactly"),
        ({"S": 0.7, "D1_0.2": 0.2}, "sum to 1"),
        ({"S": 1.0, "D1_0.2": 0.0}, "positive"),
        ({"S": 1.2, "D1_0.2": -0.2}, "positive"),
        ({"S": float("nan"), "D1_0.2": 0.5}, "positive"),
    ],
)
def test_malformed_weights_are_refused(sets, pool, wd, match):
    with pytest.raises(ValueError, match=match):
        bayes_map.pair_row(sets, pool, ("S",), "D1_0.2", weights=wd)
    with pytest.raises(ValueError, match=match):
        prior_exp.pair_inputs(sets, pool, ("S",), "D1_0.2", {"P": {}, "Pp": {}}, weights=wd)


# 2. prior_exp ---------------------------------------------------------------------------------


def _preds(T, Pp, seeds=3, noise=0.05):
    rng = np.random.default_rng(7)
    return {
        "P": {k: T[k]["f_S"] + noise * rng.normal(size=(seeds, len(T[k]["f_S"]))) for k in Pp},
        "Pp": {k: T[k]["f_Pp"] + noise * rng.normal(size=(seeds, len(T[k]["f_S"]))) for k in Pp},
    }


@pytest.mark.parametrize("S, j, wd", CASES[:3])
def test_pair_inputs_use_the_weights(sets, pool, S, j, wd):
    _, T = _expected(sets, pool, S, j, wd)
    Pp = (*S, j)
    per_set, measures = prior_exp.pair_inputs(sets, pool, S, j, _preds(T, Pp), weights=wd)
    for k in Pp:
        np.testing.assert_allclose(per_set[k]["f_P"], T[k]["f_S"], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(per_set[k]["f_Pp"], T[k]["f_Pp"], rtol=1e-12, atol=1e-15)
    assert measures["Pp"][0] == [(k, pytest.approx(wd[k], rel=1e-15)) for k in Pp]
    assert measures["S"][0] == [(k, pytest.approx(wd[k], rel=1e-15)) for k in S]
    assert measures["Qj"][0] == [(j, 1.0)]


@pytest.mark.parametrize("S, j, wd", CASES[:3])
def test_family_pair_with_weights_matches_b0(sets, pool, S, j, wd):
    want, T = _expected(sets, pool, S, j, wd)
    Pp = (*S, j)
    res = prior_exp.family_pair(sets, pool, S, j, _preds(T, Pp), n_boot=20, seed=0, weights=wd)
    for m, col in (("Pp", "dB_Pp"), ("Qj", "dB_Qj"), ("S", "dB_S")):
        assert res[m]["delta_B"] == pytest.approx(want[col], rel=1e-10, abs=1e-15), m
    assert res["Pp"]["unit"] == pytest.approx(want["R_Pp_fPp"], rel=1e-12)
    f = res["features"]
    assert f["label_err"] == pytest.approx(want["label_err"], rel=RTOL)
    assert f["R_P_fP"] == pytest.approx(want["R_P_fP"], rel=RTOL)
    assert f["d_rel"] == pytest.approx(
        math.log(bayes_map.pair_row(sets, pool, S, j)["R_Qj_fj"]) - math.log(want["R_P_fP"]),
        rel=1e-12,
    )


def test_explicit_uniform_weights_reproduce_family_pair_exactly(sets, pool):
    S, j = ("S", "I0.237"), "D1_0.2"
    Pp = (*S, j)
    _, T = _expected(sets, pool, S, j, {k: 1 / 3 for k in Pp})
    preds = _preds(T, Pp)
    a = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0)
    b = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0,
                              weights={k: 1 / 3 for k in Pp})  # fmt: skip
    for m in ("Pp", "Qj", "S"):
        assert a[m] == b[m], m
    assert a["features"] == b["features"]


def test_joint_bootstrap_runs_on_weighted_pairs(sets, pool):
    S, j, wd = CASES[0]
    want, T = _expected(sets, pool, S, j, wd)
    per_set, measures = prior_exp.pair_inputs(sets, pool, S, j, _preds(T, (*S, j)), weights=wd)
    J = prior_exp.joint_bootstrap(
        [{"S": S, "j": j, "per_set": per_set, "measures": measures,
          "seeds": {"P": [0, 1, 2], "Pp": [0, 1, 2]}}], [0, 1, 2], n_boot=10, seed=0,
    )  # fmt: skip
    assert J["pairs"][0]["point"]["Pp"]["delta_B"] == pytest.approx(want["dB_Pp"], rel=1e-10)
