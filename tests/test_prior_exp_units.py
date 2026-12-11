"""The units, the capture threshold, and the A and I terms of eval/prior_exp.py on every
measure, by hand, so that a regression cannot reach pairs.csv unnoticed. The mistakes they
catch: f_Q swapped on "Qj" or "S", the threshold
removed (`if False:`), and the threshold read against R(f_P') instead of the measure's unit.

1. On family sets: each measure's unit is R(f_Q) with f_Q = f_P' on "Pp", f_j on "Qj", and
   sum_{k in S} alpha'_k R_k(f_k) on "S"; delta_B_over_unit is Delta_B over that unit.
2. With noisy networks: A, I, G and the risk ratios of both arms on every measure, where
   I = 2 E(net - f_train)(f_train - f_Q) with that measure's f_Q (I_Pp = 0 on "Pp").
3. The threshold alone decides capture: every per-task difference of the Bayes risks is
   positive, so the lower CI limit is above 0 under any task resampling, and capture is
   undefined only because Delta_B < 0.1 R(f_Q). The same set gives capture on the own-expert
   unit and none on the f_P' unit.

Only point quantities and the capture rule are pinned; the bootstrap itself is tested in
tests/test_stats.py, so no CI value is compared here.
"""

import numpy as np
import pytest

from cpfn.eval import prior_exp
from cpfn.eval.curves import DELTA_B_MIN
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool, mix_experts

FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237")


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 500).items() if x in keep}
        for k in FAMS
    }


def _f(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], np.full(len(prior), 1 / len(prior)))[
        "f"
    ]


def _R(f, tau):
    return float(np.mean((f - tau) ** 2))


def _noisy(sets, pool, S, j, seed):
    Pp = tuple(S) + (j,)
    rng = np.random.default_rng(seed)
    preds = {"P": {}, "Pp": {}}
    for k in Pp:
        E = sets[k]
        preds["P"][k] = _f(E, pool, S)[None] + 0.07 * rng.normal(size=(3, len(E["tau"]))) + 0.02
        preds["Pp"][k] = _f(E, pool, Pp)[None] + 0.05 * rng.normal(size=(2, len(E["tau"])))
    return preds


@pytest.mark.parametrize("S, j", [(("S",), "D1_0.2"), (("S", "I0.237"), "V2e0.4")])
def test_units_and_delta_b_over_unit_by_hand(sets, pool, S, j):
    Pp = tuple(S) + (j,)
    w = 1.0 / len(Pp)
    res = prior_exp.family_pair(sets, pool, S, j, _noisy(sets, pool, S, j, 0), n_boot=20, seed=0)
    names = list(pool)
    tau = {k: sets[k]["tau"] for k in Pp}
    own = {k: sets[k]["f"][:, names.index(k)] for k in Pp}
    fS = {k: _f(sets[k], pool, S) for k in Pp}
    fP = {k: _f(sets[k], pool, Pp) for k in Pp}
    unit = {
        "Pp": w * sum(_R(fP[k], tau[k]) for k in Pp),
        "Qj": _R(own[j], tau[j]),
        "S": w * sum(_R(own[k], tau[k]) for k in S),
    }
    dB = {
        "Pp": w * sum(_R(fS[k], tau[k]) - _R(fP[k], tau[k]) for k in Pp),
        "Qj": _R(fS[j], tau[j]) - _R(fP[j], tau[j]),
        "S": w * sum(_R(fS[k], tau[k]) - _R(fP[k], tau[k]) for k in S),
    }
    for m in ("Pp", "Qj", "S"):
        assert res[m]["unit"] == pytest.approx(unit[m], rel=1e-12), m
        assert res[m]["delta_B"] == pytest.approx(dB[m], rel=1e-10, abs=1e-15), m
        assert res[m]["delta_B_over_unit"] == pytest.approx(dB[m] / unit[m], rel=1e-10), m
    # f_j is not f_P' on Q_j, and the own experts are not f_P' on S: the units differ
    assert abs(unit["Qj"] - _R(fP[j], tau[j])) > 1e-6
    assert abs(unit["S"] - w * sum(_R(fP[k], tau[k]) for k in S)) > 1e-6


@pytest.mark.parametrize("S, j", [(("S",), "D1_0.2"), (("S", "I0.237"), "V2e0.4")])
def test_a_and_i_terms_on_every_measure_with_noisy_networks(sets, pool, S, j):
    Pp = tuple(S) + (j,)
    w = 1.0 / len(Pp)
    preds = _noisy(sets, pool, S, j, 1)
    res = prior_exp.family_pair(sets, pool, S, j, preds, n_boot=20, seed=0)
    names = list(pool)
    ref = {"P": {k: _f(sets[k], pool, S) for k in Pp}, "Pp": {k: _f(sets[k], pool, Pp) for k in Pp}}
    measures = {"Pp": ([(k, w) for k in Pp], "Pp"), "Qj": ([(j, 1.0)], "own"),
                "S": ([(k, w) for k in S], "own")}  # fmt: skip
    for m, (items, fq) in measures.items():
        for arm in ("P", "Pp"):
            A = I = Rn = Rf = 0.0
            for k, wk in items:
                tau = sets[k]["tau"]
                f_q = ref["Pp"][k] if fq == "Pp" else sets[k]["f"][:, names.index(k)]
                gap = preds[arm][k] - ref[arm][k]
                A += wk * np.mean(gap**2)
                I += wk * np.mean(2 * gap * (ref[arm][k] - f_q))
                Rn += wk * np.mean((preds[arm][k] - tau) ** 2)
                Rf += wk * np.mean((ref[arm][k] - tau) ** 2)
            r = res[m]
            assert r[f"A_{arm}"] == pytest.approx(A, rel=1e-10), (m, arm)
            assert r[f"I_{arm}"] == pytest.approx(I, rel=1e-10, abs=1e-15), (m, arm)
            assert r[f"G_{arm}"] == pytest.approx(Rn - Rf, rel=1e-10, abs=1e-15), (m, arm)
            assert r[f"ratio_{arm}"] == pytest.approx(Rn / Rf, rel=1e-10), (m, arm)
        assert res[m]["gap"] == pytest.approx(res[m]["delta_N"] - res[m]["delta_B"], abs=1e-15)
    assert res["Pp"]["I_Pp"] == 0.0  # f_Q = f_P' on "Pp"
    assert abs(res["Qj"]["I_P"]) > 1e-6
    if len(S) == 1:  # f_P is S's own expert on S's set
        assert res["S"]["I_P"] == 0.0
    else:
        assert abs(res["S"]["I_P"]) > 1e-6


def _threshold_set(scale, own_noise):
    """One set where f_P = tau + scale (f_P' - tau): every task's Bayes-risk difference is
    (scale^2 - 1)(f_P' - tau)^2 > 0."""
    rng = np.random.default_rng(11)
    N = 600
    tau = rng.normal(size=N)
    f_Q = tau + own_noise * rng.normal(size=N)
    f_Pp = tau + 0.3 * rng.normal(size=N)
    f_P = tau + scale * (f_Pp - tau)
    return {
        "tau": tau, "f_P": f_P, "f_Pp": f_Pp, "f_Q": f_Q,
        "net_P": f_P + 0.05 * rng.normal(size=(2, N)),
        "net_Pp": f_Pp + 0.05 * rng.normal(size=(2, N)),
    }  # fmt: skip


def test_the_threshold_alone_leaves_capture_undefined():
    d = _threshold_set(scale=1.02, own_noise=0.3)  # Delta_B ~ 0.04 R(f_Q)
    d["f_Q"] = d["f_Pp"]
    out = prior_exp.pair_summary({"Q": d}, {"Q": ([("Q", 1.0)], "own")}, n_boot=200, seed=0)["Q"]
    assert out["delta_B_ci"][0] > 0  # every per-task difference is positive
    assert 0 < out["delta_B_over_unit"] < DELTA_B_MIN
    assert out["capture"] is None and out["capture_ci"] is None
    assert f"below {DELTA_B_MIN}" in out["reason"] and "lower 95%" not in out["reason"]
    d = _threshold_set(scale=1.2, own_noise=0.3)  # Delta_B ~ 0.44 R(f_Q): defined
    d["f_Q"] = d["f_Pp"]
    out = prior_exp.pair_summary({"Q": d}, {"Q": ([("Q", 1.0)], "own")}, n_boot=200, seed=0)["Q"]
    assert out["reason"] is None
    assert out["capture"] == pytest.approx(out["delta_N"] / out["delta_B"], rel=1e-12)


def test_the_threshold_reads_the_measures_own_unit():
    """R(f_Q) = 0.01 against R(f_P') = 0.09: Delta_B is 0.55 of the first, 0.06 of the second."""
    d = _threshold_set(scale=1.03, own_noise=0.1)
    out = prior_exp.pair_summary(
        {"Q": d}, {"own": ([("Q", 1.0)], "own"), "pp": ([("Q", 1.0)], "Pp")}, n_boot=200, seed=0
    )
    assert out["own"]["delta_B"] == out["pp"]["delta_B"] and out["own"]["delta_B_ci"][0] > 0
    assert out["own"]["delta_B_over_unit"] >= DELTA_B_MIN and out["own"]["capture"] is not None
    assert out["pp"]["delta_B_over_unit"] < DELTA_B_MIN and out["pp"]["capture"] is None
