"""B0's beta-known label floor against Prop. 3(c)'s closed form.

Pins the closed form at three isotropic pairs and checks that bayes_map.pair_row's label_floor
(the mean over P''s sets of min(pi_beta, 1 - pi_beta), with pi_beta = P'(K = j | beta)) agrees
with it within Monte Carlo error.

Prop. 3(c): an isotropic pair at K = 1, uniform weights, s_k < s_j, d coefficients:
    eps_beta = 1/2 [P(chi2_d > r*/s_k^2) + P(chi2_d < r*/s_j^2)],
    r* = 2 d log(s_j/s_k) / (1/s_k^2 - 1/s_j^2).

The sets are fabricated: label_floor reads only each set's beta, so tau, f and logm are
arbitrary finite numbers here, and the pool holds only the three families (pair_row indexes
columns by the pool's order).
"""

import numpy as np
import pytest
from scipy.stats import chi2

from cpfn.eval import bayes_map
from cpfn.priors.families import candidate_pool

D = 5
N_TASKS = 200_000
# the closed form's recorded values at d = 5
RECORDED = {("W", "S"): 0.000789, ("M", "S"): 0.147534, ("W", "M"): 0.010212}


def closed_form(s_k, s_j, d=D):
    """Prop. 3(c), written independently of bayes_map."""
    lo, hi = sorted((s_k, s_j))
    r = 2 * d * np.log(hi / lo) / (1 / lo**2 - 1 / hi**2)
    return 0.5 * (chi2.sf(r / lo**2, d) + chi2.cdf(r / hi**2, d))


@pytest.fixture(scope="module")
def pool():
    full = candidate_pool()
    return {k: full[k] for k in ("W", "M", "S")}


@pytest.fixture(scope="module")
def sets(pool):
    rng = np.random.default_rng(20261124)
    m = len(pool)
    out = {}
    for k, fam in pool.items():
        assert fam.w == (1.0,) * D  # isotropic, d = 5
        beta = rng.normal(size=(N_TASKS, D)) * np.sqrt(fam.beta_var)
        out[k] = {
            "tau": rng.normal(size=N_TASKS),
            "f": rng.normal(size=(N_TASKS, m)),
            "logm": rng.normal(size=(N_TASKS, m)),
            "beta": beta,
        }
    return out


@pytest.mark.parametrize("pair", sorted(RECORDED))
def test_closed_form_reproduces_the_recorded_values(pool, pair):
    k, j = pair
    assert closed_form(pool[k].s, pool[j].s) == pytest.approx(RECORDED[pair], abs=5e-7)


def _floor_se(sets, pool, k, j):
    """The Monte Carlo SE of the floor estimate, from an independent posterior computation."""
    var = []
    for fam in (k, j):
        b = sets[fam]["beta"]
        r = np.sum(b**2, axis=1)
        lp = {g: -0.5 * r / pool[g].s ** 2 - D * np.log(pool[g].s) for g in (k, j)}
        pi = 1.0 / (1.0 + np.exp(lp[k] - lp[j]))
        var.append(np.var(np.minimum(pi, 1 - pi)) / len(pi))
    return 0.5 * np.sqrt(sum(var))


@pytest.mark.parametrize("pair", sorted(RECORDED))
def test_b0_label_floor_matches_the_closed_form(sets, pool, pair):
    k, j = pair
    row = bayes_map.pair_row(sets, pool, (k,), j)
    want = closed_form(pool[k].s, pool[j].s)
    se = _floor_se(sets, pool, k, j)
    assert se > 0
    assert abs(row["label_floor"] - want) < 5 * se, (row["label_floor"], want, se)


def test_label_floor_is_symmetric_in_the_pair(sets, pool):
    """eps_beta does not depend on which family is the added one (uniform weights)."""
    a = bayes_map.pair_row(sets, pool, ("M",), "S")["label_floor"]
    b = bayes_map.pair_row(sets, pool, ("S",), "M")["label_floor"]
    assert a == pytest.approx(b, rel=1e-12)
