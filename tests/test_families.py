"""The family bank (cpfn.priors.families).

A family is a prior on beta, beta | K = k ~ N(0, s_k^2 diag(w_k)); the design (X, T) and tau
are shared by all families (the ancillary-design case). The tests pin:

1. DesignSpec's defaults are ConfoundingSpec's, field by field.
2. Two isotropic families W (s0) and S (s1) with weights (1 - alpha, alpha) reproduce
   sample_confounding draw for draw: n, K, tau, ZZ, ZY, YY, raw, beta, gamma are equal byte
   for byte under the same seed. With the candidate bank's W, M, S this holds for the six
   existing sets: conf_s00.1_* are the W + S pair and conf_s00.5_* the M + S pair.
3. The exact K-family Bayes estimator equals confounding_mixture for that pair (f, pi, the
   experts, the log Bayes factor; 1e-10) and a dense per-task computation for anisotropic
   families (1e-10). label_error is the two-family label_bayes_error, and for three
   families the MAP error rate (Z_TOL standard errors).
4. The sampler's moments for anisotropic families and K = 3 (Z_TOL standard errors).
5. The distances (Bhattacharyya, symmetric KL) against closed forms and 1-D quadrature;
   spread and novelty; the candidate pool; input validation.
"""

from dataclasses import fields

import numpy as np
import pytest
from scipy import integrate, stats

from cpfn.priors import bayes, earlier_sets
from cpfn.priors.families import (
    DesignSpec,
    FamilyPrior,
    FamilySpec,
    bhattacharyya,
    candidate_pool,
    family_experts,
    family_mixture,
    isotropic,
    label_error,
    novelty,
    sample_families,
    spread,
    sym_kl,
)
from cpfn.priors.linear import ConfoundingSpec, sample_confounding

Z_TOL = 5.0
CS = ConfoundingSpec()


def _ws_prior(alpha, design=None):
    """W (s0) and S (s1) from ConfoundingSpec's defaults, in that order."""
    design = design or DesignSpec()
    W = isotropic("W", CS.s0, design.d)
    S = isotropic("S", CS.s1, design.d)
    return FamilyPrior((W, S), (1.0 - alpha, alpha), design)


def _same_bytes(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# 1. DesignSpec ------------------------------------------------------------------------


def test_design_spec_defaults_are_confounding_spec_defaults():
    ds = DesignSpec()
    names = {f.name for f in fields(DesignSpec)}
    assert names == {"d", "s_tau", "s_gamma", "sig_T", "sig_Y", "n_min", "n_max"}
    for name in names - {"s_gamma"}:
        assert getattr(ds, name) == getattr(CS, name), name
    assert ds.s_gamma == CS.s_gamma0 == CS.s_gamma1


# 2. Draw for draw with sample_confounding ---------------------------------------------

GOLDEN_KEYS = ("n", "K", "tau", "ZZ", "ZY", "YY", "raw", "beta", "gamma")


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5, 1.0])
@pytest.mark.parametrize("n", [None, 37])
def test_two_isotropic_families_reproduce_sample_confounding(alpha, n):
    seed, N = 7001, 300
    old = sample_confounding(
        CS, alpha, N, np.random.default_rng(seed), n=n, keep_raw=True, return_params=True
    )
    new = sample_families(
        _ws_prior(alpha), N, np.random.default_rng(seed), n=n, keep_raw=True, return_params=True
    )
    assert set(new) == set(old)
    for key in GOLDEN_KEYS:
        assert _same_bytes(new[key], old[key]), key


@pytest.mark.parametrize("family", [0, 1])
def test_a_fixed_family_reproduces_sample_confounding(family):
    seed, N = 11, 200
    old = sample_confounding(
        CS, 0.3, N, np.random.default_rng(seed), family=family, keep_raw=True, return_params=True
    )
    new = sample_families(
        _ws_prior(0.3), N, np.random.default_rng(seed), family=family, keep_raw=True,
        return_params=True,
    )  # fmt: skip
    for key in GOLDEN_KEYS:
        assert _same_bytes(new[key], old[key]), key
    assert np.all(new["K"] == family)


def test_a_non_default_design_reproduces_sample_confounding():
    """No default is hard-coded: every shared field passes through."""
    spec = ConfoundingSpec(
        d=3, s0=0.2, s1=1.7, s_tau=0.8, s_gamma0=1.3, s_gamma1=1.3, sig_T=0.6, sig_Y=1.4,
        n_min=5, n_max=40,
    )  # fmt: skip
    design = DesignSpec(d=3, s_tau=0.8, s_gamma=1.3, sig_T=0.6, sig_Y=1.4, n_min=5, n_max=40)
    prior = FamilyPrior((isotropic("W", 0.2, 3), isotropic("S", 1.7, 3)), (0.6, 0.4), design)
    old = sample_confounding(
        spec, 0.4, 250, np.random.default_rng(3), keep_raw=True, return_params=True
    )
    new = sample_families(prior, 250, np.random.default_rng(3), keep_raw=True, return_params=True)
    for key in GOLDEN_KEYS:
        assert _same_bytes(new[key], old[key]), key


@pytest.mark.parametrize("name, s0, q_alpha, seed", earlier_sets.confounding_sets())
def test_pool_pairs_reproduce_the_existing_confounding_sets(name, s0, q_alpha, seed):
    """conf_s00.1_* are W + S and conf_s00.5_* are M + S: the
    candidate pool's families with weights (1 - q_alpha, q_alpha) draw the set's tasks."""
    pool = candidate_pool()
    low = next(k for k in ("W", "M") if pool[k].s == s0)
    prior = FamilyPrior((pool[low], pool["S"]), (1.0 - q_alpha, q_alpha))
    N = 1000
    old = sample_confounding(
        ConfoundingSpec(s0=s0), q_alpha, N, np.random.default_rng(seed), keep_raw=True,
        return_params=True,
    )  # fmt: skip
    new = sample_families(prior, N, np.random.default_rng(seed), keep_raw=True, return_params=True)
    for key in GOLDEN_KEYS:
        assert _same_bytes(new[key], old[key]), (name, key)


def test_family_order_rule_for_k_equals_one():
    """K = 1 exactly when u < alpha, the old rule, including u == alpha."""
    from cpfn.priors.families import _draw_family

    alpha = 0.25
    u = np.array([0.0, 0.1, 0.2499999, 0.25, 0.3, 0.9999999])
    K = _draw_family(u, (1 - alpha, alpha))
    assert K.tolist() == (u < alpha).astype(int).tolist()


# 3. Exact Bayes ------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5, 1.0])
def test_mixture_equals_confounding_mixture_for_two_isotropic_families(alpha):
    D = sample_confounding(CS, 0.3, 400, np.random.default_rng(5))
    ref = bayes.confounding_mixture(D, CS, alpha)
    out = family_mixture(D, _ws_prior(alpha))
    np.testing.assert_allclose(out["f"], ref["f"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["pi"][:, 1], ref["w"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["f_k"][:, 0], ref["f0"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["f_k"][:, 1], ref["f1"], rtol=0, atol=1e-10)
    logbf = out["logm"][:, 1] - out["logm"][:, 0]
    np.testing.assert_allclose(logbf, ref["logbf"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["pi"].sum(1), 1.0, rtol=0, atol=1e-12)


def _dense(Z, y, var, sig2):
    """Posterior mean of theta[0] and log N(y; 0, sig2 I + Z V Z') for one task."""
    V = np.diag(var)
    P = Z.T @ Z / sig2 + np.diag(1.0 / var)
    post = np.linalg.solve(P, Z.T @ y / sig2)
    C = sig2 * np.eye(len(y)) + Z @ V @ Z.T
    return post[0], stats.multivariate_normal(mean=np.zeros(len(y)), cov=C).logpdf(y)


def _anisotropic_prior(design):
    d = design.d
    A = FamilySpec("A", 0.7, tuple(np.linspace(0.4, 1.6, d)))
    B = FamilySpec("B", 1.2, tuple(np.linspace(1.8, 0.2, d)))
    C = isotropic("C", 0.3, d)
    return FamilyPrior((A, B, C), (0.2, 0.3, 0.5), design)


def test_experts_and_mixture_match_a_dense_computation():
    design = DesignSpec()
    prior = _anisotropic_prior(design)
    D = sample_families(prior, 25, np.random.default_rng(8), keep_raw=True)
    d = design.d
    raw = D["raw"].astype(np.float64)
    st = {"ZZ": [], "ZY": [], "YY": [], "n": D["n"]}
    for i, n in enumerate(D["n"]):
        Z = np.concatenate([raw[i, :n, d : d + 1], raw[i, :n, :d]], axis=1)  # [T, X]
        y = raw[i, :n, d + 1]
        st["ZZ"].append(Z.T @ Z)
        st["ZY"].append(Z.T @ y)
        st["YY"].append(y @ y)
    st = {k: np.asarray(v) for k, v in st.items()}
    f_k, logm = family_experts(st, prior)
    mix = family_mixture(st, prior)
    for i, n in enumerate(D["n"]):
        Z = np.concatenate([raw[i, :n, d : d + 1], raw[i, :n, :d]], axis=1)
        y = raw[i, :n, d + 1]
        dense_f, dense_l = [], []
        for k, fam in enumerate(prior.families):
            var = np.concatenate([[design.s_tau**2], fam.s**2 * np.asarray(fam.w)])
            f, lm = _dense(Z, y, var, design.sig_Y**2)
            dense_f.append(f)
            dense_l.append(lm)
        np.testing.assert_allclose(f_k[i], dense_f, rtol=0, atol=1e-10)
        np.testing.assert_allclose(logm[i], dense_l, rtol=0, atol=1e-10)  # |logm| up to ~150
        a = np.log(prior.weights) + np.asarray(dense_l)
        pi = np.exp(a - a.max())
        pi /= pi.sum()
        np.testing.assert_allclose(mix["pi"][i], pi, rtol=0, atol=1e-10)
        np.testing.assert_allclose(mix["f"][i], pi @ np.asarray(dense_f), rtol=0, atol=1e-10)


def test_label_error_equals_the_two_family_version():
    D = sample_confounding(CS, 0.5, 400, np.random.default_rng(9))
    w = bayes.confounding_mixture(D, CS, 0.5)["w"]
    pi = family_mixture(D, _ws_prior(0.5))["pi"]
    assert label_error(pi) == pytest.approx(bayes.label_bayes_error(w), abs=1e-12)


def test_label_error_is_the_map_error_for_three_anisotropic_families():
    """On tasks from the prior, E[1 - max_k pi_k] = P(argmax_k pi_k != K), and the mean of
    pi_k is the frequency of K = k (the posterior is calibrated)."""
    prior = _anisotropic_prior(DesignSpec())
    N = 20000
    D = sample_families(prior, N, np.random.default_rng(21))
    pi = family_mixture(D, prior)["pi"]
    err = label_error(pi)
    miss = np.mean(np.argmax(pi, axis=1) != D["K"])
    assert abs(miss - err) <= Z_TOL * np.sqrt(err * (1 - err) / N)
    for k, p in enumerate(prior.weights):
        assert abs(pi[:, k].mean() - np.mean(D["K"] == k)) <= Z_TOL * np.sqrt(p * (1 - p) / N), k


# 4. Sampler moments ---------------------------------------------------------------------


def _check_mean_var(x, mean, var):
    m = len(x)
    assert abs(x.mean() - mean) <= Z_TOL * np.sqrt(var / m)
    assert abs(x.var(ddof=1) - var) <= Z_TOL * var * np.sqrt(2 / (m - 1))


def test_sampler_moments_for_anisotropic_families():
    design = DesignSpec(s_tau=0.8, s_gamma=1.3)
    prior = _anisotropic_prior(design)
    N = 20000
    D = sample_families(prior, N, np.random.default_rng(12), return_params=True)
    counts = np.bincount(D["K"], minlength=3)
    for k, p in enumerate(prior.weights):
        assert abs(counts[k] - N * p) <= Z_TOL * np.sqrt(N * p * (1 - p)), k
    _check_mean_var(D["tau"], 0.0, design.s_tau**2)
    for j in range(design.d):
        _check_mean_var(D["gamma"][:, j], 0.0, design.s_gamma**2)
    for k, fam in enumerate(prior.families):
        beta = D["beta"][D["K"] == k]
        for j in range(design.d):
            _check_mean_var(beta[:, j], 0.0, fam.s**2 * fam.w[j])
    assert D["n"].min() >= design.n_min and D["n"].max() <= design.n_max


# 5. Distances, bank, validation ---------------------------------------------------------


def test_bhattacharyya_closed_form_and_quadrature():
    a = FamilySpec("a", 0.8, (0.5, 1.5))
    b = FamilySpec("b", 1.1, (1.2, 0.8))
    assert bhattacharyya(a, a) == 0.0
    assert bhattacharyya(a, b) == pytest.approx(bhattacharyya(b, a), abs=1e-15)
    va, vb = 0.8**2 * np.array([0.5, 1.5]), 1.1**2 * np.array([1.2, 0.8])
    total = 0.0
    for x, y in zip(va, vb):  # coordinates are independent: the distance adds up
        bc, _ = integrate.quad(
            lambda t, x=x, y=y: np.sqrt(
                stats.norm.pdf(t, 0, np.sqrt(x)) * stats.norm.pdf(t, 0, np.sqrt(y))
            ),
            -np.inf,
            np.inf,
        )
        total += -np.log(bc)
    assert bhattacharyya(a, b) == pytest.approx(total, rel=1e-8)


def test_symmetric_kl_closed_form_and_quadrature():
    a = FamilySpec("a", 0.8, (0.5, 1.5))
    b = FamilySpec("b", 1.1, (1.2, 0.8))
    assert sym_kl(a, a) == 0.0
    assert sym_kl(a, b) == pytest.approx(sym_kl(b, a), abs=1e-15)
    va, vb = 0.8**2 * np.array([0.5, 1.5]), 1.1**2 * np.array([1.2, 0.8])

    def kl(x, y):
        p, q = stats.norm(0, np.sqrt(x)), stats.norm(0, np.sqrt(y))
        return integrate.quad(lambda t: p.pdf(t) * (p.logpdf(t) - q.logpdf(t)), -np.inf, np.inf)[0]

    total = sum(kl(x, y) + kl(y, x) for x, y in zip(va, vb))
    assert sym_kl(a, b) == pytest.approx(total, rel=1e-8)


def test_spread_and_novelty():
    A, B, C = isotropic("A", 0.1, 5), isotropic("B", 0.5, 5), isotropic("C", 1.0, 5)
    assert spread([A]) == 0.0
    pairs = [bhattacharyya(A, B), bhattacharyya(A, C), bhattacharyya(B, C)]
    assert spread([A, B, C]) == pytest.approx(np.mean(pairs))
    assert novelty(C, [A, B]) == pytest.approx(min(bhattacharyya(C, A), bhattacharyya(C, B)))
    assert novelty(A, [A, B]) == 0.0
    assert spread([A, B, C], distance=sym_kl) == pytest.approx(
        np.mean([sym_kl(A, B), sym_kl(A, C), sym_kl(B, C)])
    )


def test_pool_concentrations_differ_from_s_in_direction():
    pool = candidate_pool(DesignSpec())
    assert pool["W"].s == CS.s0 and pool["S"].s == CS.s1
    for name, fam in pool.items():
        assert len(fam.w) == CS.d and sum(fam.w) == pytest.approx(CS.d), name
    # D families share S's difficulty and differ in direction: D1 is nearer S than D2
    D1, D2 = pool["D1_0.2"], pool["D2_0.2"]
    assert D1.s == D2.s == CS.s1
    assert bhattacharyya(D1, pool["S"]) < bhattacharyya(D1, D2)


@pytest.mark.parametrize(
    "make",
    [
        lambda: FamilySpec("x", 1.0, (1.25, 1.25, 1.25, 1.25, 0.0)),  # a zero weight
        lambda: FamilySpec("x", 1.0, (2.0, 1.0, 1.0, 1.0, 1.0)),  # does not sum to d
        lambda: FamilySpec("x", -1.0, (1.0,) * 5),  # negative scale
        lambda: FamilySpec("x", np.inf, (1.0,) * 5),  # infinite scale
        lambda: DesignSpec(d=0),
        lambda: DesignSpec(d=2.5),
        lambda: DesignSpec(s_tau=-1.0),
        lambda: DesignSpec(sig_Y=0.0),  # the references divide by s_tau^2 and sig_Y^2
        lambda: DesignSpec(sig_T=-0.5),
        lambda: DesignSpec(s_gamma=np.nan),
        lambda: DesignSpec(n_min=50, n_max=20),
        lambda: sample_families(_ws_prior(0.5), 10, np.random.default_rng(0), family=2),
        lambda: sample_families(_ws_prior(0.5), 10, np.random.default_rng(0), family=-1),
        lambda: FamilyPrior((isotropic("a", 1, 5),), (0.9,)),  # weights do not sum to 1
        lambda: FamilyPrior((isotropic("a", 1, 5), isotropic("b", 2, 5)), (1.2, -0.2)),
        lambda: FamilyPrior((isotropic("a", 1, 5), isotropic("a", 2, 5)), (0.5, 0.5)),
        lambda: FamilyPrior((isotropic("a", 1, 4),), (1.0,)),  # w length != design.d
        lambda: FamilyPrior((isotropic("a", 1, 5),), (0.5, 0.5)),  # one weight per family
    ],
)
def test_invalid_inputs_are_refused(make):
    with pytest.raises(ValueError):
        make()
