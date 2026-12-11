"""On tasks drawn from the prior, the exact Bayes estimator beats OLS and fixed ridge.

Under squared loss the posterior mean has the smallest risk of any estimator, so on tasks
drawn from the same P_alpha it must beat ordinary least squares and ridge with any fixed
penalty. If it does not, the sampler and the evaluator disagree about the prior (or the
evaluator is wrong), and every "share of the Bayes improvement" later would be meaningless.

Estimators of tau, all from the sufficient statistics ZZ = Z'Z, ZY = Z'Y with Z = [T, X]:
    Bayes:  bayes.confounding_mixture(D, spec, alpha)["f"]  (effect arm: effect_mixture)
    OLS:    first coordinate of (Z'Z)^{-1} Z'Y
    ridge:  first coordinate of (Z'Z + lam I)^{-1} Z'Y, lam in RIDGE_LAMS

The comparison is paired (same tasks). The check is that the mean of
err_alt - err_bayes is positive by more than Z_TOL standard errors. One pair is the same
estimator: at alpha = 1 with s1 = s_tau = sig_Y = 1, Bayes is ridge with lam = 1; there
the risks must be equal instead.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cpfn.priors import bayes
from cpfn.priors.linear import ConfoundingSpec, EffectSpec, sample_confounding, sample_effect

Z_TOL = 3.0
N_TASKS = 20000
RIDGE_LAMS = (0.1, 1.0, 10.0)
CALIBRATION = json.loads(
    (Path(__file__).resolve().parents[1] / "scripts" / "effect_calibration.json").read_text()
)


def ols(D):
    return np.linalg.solve(D["ZZ"], D["ZY"][..., None])[:, 0, 0]


def ridge(D, lam):
    p = D["ZY"].shape[1]
    return np.linalg.solve(D["ZZ"] + lam * np.eye(p), D["ZY"][..., None])[:, 0, 0]


def check_beats(f_bayes, f_alt, tau, name):
    err_b, err_a = (f_bayes - tau) ** 2, (f_alt - tau) ** 2
    if np.allclose(f_alt, f_bayes, rtol=0, atol=1e-9):
        # the same estimator (e.g. ridge with lam = sig_Y^2 / s^2 under a single Gaussian)
        assert err_a.mean() == pytest.approx(err_b.mean(), rel=1e-9), name
        return
    diff = err_a - err_b
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    z = diff.mean() / se
    assert z > Z_TOL, (
        f"{name}: R(Bayes) = {err_b.mean():.5f}, R(alt) = {err_a.mean():.5f}, "
        f"paired z = {z:.1f} (need > {Z_TOL})"
    )


def alternatives(D):
    yield "OLS", ols(D)
    for lam in RIDGE_LAMS:
        yield f"ridge(lam={lam:g})", ridge(D, lam)


@pytest.mark.parametrize("s0", [0.1, 0.5])
@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5, 1.0])
def test_bayes_beats_ols_and_ridge_confounding(s0, alpha):
    spec = ConfoundingSpec(s0=s0)
    D = sample_confounding(spec, alpha, N_TASKS, np.random.default_rng(100 + int(1000 * alpha)))
    f = bayes.confounding_mixture(D, spec, alpha)["f"]
    for name, g in alternatives(D):
        check_beats(f, g, D["tau"], f"s0={s0}, alpha={alpha}, {name}")


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5])
def test_bayes_beats_ols_and_ridge_effect(alpha):
    spec = EffectSpec(s=CALIBRATION["s"], mu=CALIBRATION["calibration"]["0.015"])
    D = sample_effect(spec, alpha, N_TASKS, np.random.default_rng(200 + int(1000 * alpha)))
    f = bayes.effect_mixture(D, spec, alpha)["f"]
    for name, g in alternatives(D):
        check_beats(f, g, D["tau"], f"effect arm, alpha={alpha}, {name}")


def test_bayes_risk_is_lowest_on_its_own_prior():
    """The mixture-Bayes estimator for P_alpha beats the Bayes estimators of the wrong alpha.

    This is the case the decomposition relies on: f_P is optimal only on P's own tasks.
    """
    spec = ConfoundingSpec(s0=0.1)
    alpha = 0.5
    D = sample_confounding(spec, alpha, N_TASKS, np.random.default_rng(7))
    f = bayes.confounding_mixture(D, spec, alpha)["f"]
    for wrong in (0.0, 1.0):
        g = bayes.confounding_mixture(D, spec, wrong)["f"]
        check_beats(f, g, D["tau"], f"Bayes(alpha={alpha}) vs Bayes(alpha={wrong})")
