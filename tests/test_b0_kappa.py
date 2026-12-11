"""The kappa column of B0 and its overlap lower bound on the gain.

With w = alpha'_j, p the parent's mixture density and q family j's,

    kappa = int sqrt(p q) a^2 dD = E_j[sqrt(p / q) a^2],
    max(0, w U_j - sqrt(w (1 - w)) kappa / 2) <= Delta_B(P') <= w U_j,

and the penalty equals (w / 2) E_j[sqrt((1 - pi) / pi) a^2], so it needs only pi and a on Q_j's
set. rho_j = Delta_B(P') / (w U_j) = lemma_gain / lemma_ub lies in [0, 1].

Small in-memory sets only. The expected values are recomputed with an independent
implementation (softmax over the log marginal likelihoods), not through bayes_map's helpers.

1. kappa equals E_j[sqrt(p_P / p_j) a^2] and the pi form of the penalty, at K = 1 to 3, with
   uniform and with non-uniform weights.
2. lemma_lb_kappa = max(0, lemma_ub - sqrt(w (1 - w)) kappa / 2), and it is at most lemma_gain
   on every sample, not only in the population: (1 - w) p + w q >= 2 sqrt(w (1 - w) p q) holds
   task by task.
3. rho = lemma_gain / lemma_ub, in [0, 1].
4. Stage a's summary carries kappa_check (the pairs where the kappa bound is positive, where it
   is above C2's lemma_lb, where it exceeds dB_Pp in SE units, and rho's quantiles).
"""

import json
import math

import numpy as np
import pytest

from cpfn.eval import bayes_map
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool

FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237", "W")
PAIRS = [(("S",), "V2e0.4"), (("W",), "S"), (("S", "D1_0.2"), "I0.237"),
         (("V2e0.4", "D1_0.2", "I0.237"), "S")]  # fmt: skip


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = bayes_map.SET_KEYS
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 1500).items() if x in keep}
        for k in FAMS
    }


def _lse(x):
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def _kappa_parts(sets, pool, S, j, weights=None):
    """(w, U, kappa, pi form of the penalty, E_j[pi a^2]) on j's set, computed directly."""
    names = list(pool)
    Pp = (*S, j)
    a_w = np.full(len(Pp), 1 / len(Pp)) if weights is None else np.array([weights[k] for k in Pp])
    w = a_w[-1]
    wS = a_w[:-1] / a_w[:-1].sum()
    E = sets[j]
    cS = [names.index(k) for k in S]
    lS = E["logm"][:, cS] + np.log(wS)
    pS = np.exp(lS - lS.max(axis=1, keepdims=True))
    pS /= pS.sum(axis=1, keepdims=True)
    f_S = np.sum(pS * E["f"][:, cS], axis=1)
    lp = _lse(lS)  # log p_P
    lq = E["logm"][:, names.index(j)]  # log p_j
    f_j = E["f"][:, names.index(j)]
    a = f_S - f_j
    pi = w * np.exp(lq) / (w * np.exp(lq) + (1 - w) * np.exp(lp))
    kappa = np.mean(np.exp(0.5 * (lp - lq)) * a**2)
    pen_pi = 0.5 * w * np.mean(np.sqrt((1 - pi) / pi) * a**2)
    return w, np.mean(a**2), kappa, pen_pi, np.mean(pi * a**2)


@pytest.mark.parametrize("S, j", PAIRS)
def test_kappa_is_the_overlap_integral_and_its_pi_form(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    w, _, kappa, pen_pi, gain = _kappa_parts(sets, pool, S, j)
    assert row["kappa"] == pytest.approx(kappa, rel=1e-10)
    # the penalty from pi and a alone
    assert 0.5 * math.sqrt(w * (1 - w)) * row["kappa"] == pytest.approx(pen_pi, rel=1e-8)
    assert row["lemma_gain"] == pytest.approx(w * gain, rel=1e-10)


def test_kappa_with_non_uniform_weights(sets, pool):
    """B3's (1 - alpha, alpha): w = alpha'_j and the parent density mixes with P's weights."""
    S, j = ("S", "D1_0.2"), "I0.237"
    weights = {"S": 0.6, "D1_0.2": 0.3, "I0.237": 0.1}
    row = bayes_map.pair_row(sets, pool, S, j, weights=weights)
    w, U, kappa, _, _ = _kappa_parts(sets, pool, S, j, weights)
    assert w == pytest.approx(0.1)
    assert row["kappa"] == pytest.approx(kappa, rel=1e-10)
    lb = max(0.0, w * U - 0.5 * math.sqrt(w * (1 - w)) * kappa)
    assert row["lemma_lb_kappa"] == pytest.approx(lb, rel=1e-10, abs=1e-15)


@pytest.mark.parametrize("S, j", PAIRS)
def test_kappa_bound_is_below_the_gain_on_every_sample(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    w = 1 / (len(S) + 1)
    lb = max(0.0, row["lemma_ub"] - 0.5 * math.sqrt(w * (1 - w)) * row["kappa"])
    assert row["lemma_lb_kappa"] == pytest.approx(lb, rel=1e-12, abs=1e-15)
    assert 0.0 <= row["lemma_lb_kappa"] <= row["lemma_gain"] * (1 + 1e-12)
    assert row["lemma_gain"] <= row["lemma_ub"] * (1 + 1e-12)


@pytest.mark.parametrize("S, j", PAIRS)
def test_rho_is_the_gain_over_its_cap(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    assert row["rho"] == pytest.approx(row["lemma_gain"] / row["lemma_ub"], rel=1e-12)
    assert 0.0 <= row["rho"] <= 1.0


def test_stage_a_rows_carry_the_columns(sets, pool):
    rows = bayes_map.pairs_table(sets, pool)
    assert all({"kappa", "lemma_lb_kappa", "rho"} <= set(r) for r in rows)
    assert all(r["kappa"] > 0 for r in rows)


def _krow(**kw):
    base = {"lemma_lb_kappa": 0.0, "lemma_lb": -1.0, "dB_Pp": 1.0, "dB_Pp_se": 0.1, "rho": 0.5}
    return {**base, **kw}


def test_kappa_check_counts():
    rows = [
        _krow(),                                  # kappa bound 0, C2 negative
        _krow(lemma_lb_kappa=0.5, lemma_lb=0.2),  # positive, above C2
        _krow(lemma_lb_kappa=0.5, lemma_lb=0.7),  # positive, below C2
        _krow(lemma_lb_kappa=1.2, rho=0.9),       # above dB_Pp by 2 SE
        _krow(lemma_lb_kappa=1.4, rho=0.1),       # above dB_Pp by 4 SE
    ]  # fmt: skip
    out = bayes_map.kappa_check(rows)
    assert out["pairs"] == 5
    assert out["lemma_lb_kappa_positive"] == 4
    assert out["lemma_lb_kappa_above_lemma_lb"] == 4
    assert out["lemma_lb_kappa_above_dB_Pp"] == {"se": "dB_Pp_se", "raw": 2, "over_3se": 1,
                                                 "over_5se": 0}  # fmt: skip
    assert out["rho"] == {"min": 0.1, "median": 0.5, "max": 0.9}
    json.dumps(out)


def test_stage_a_summary_carries_the_kappa_check():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts" / "b0_map.py").read_text()
    assert 'summary["kappa_check"] = bayes_map.kappa_check(rows)' in src
