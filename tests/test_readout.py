"""Two-query readout: exact for a predictor linear in t."""

import numpy as np
import pytest
import torch

from cpfn.pfns.readout import query_points, tau_hat
from cpfn.priors import bayes
from cpfn.priors.linear import ConfoundingSpec, sample_confounding

D = 5


class LinearInT(torch.nn.Module):
    """f(x-token) = c_b + tau_b t + w'x: linear in t with slope tau_b for task b."""

    def __init__(self, tau, c, w):
        super().__init__()
        self.tau, self.c, self.w = tau, c, w

    def forward(self, xs, ys):
        return self.c[:, None] + self.tau[:, None] * xs[..., -1] + xs[..., :-1] @ self.w


def _context(binary=False, B=32, L=60):
    g = torch.Generator().manual_seed(0)
    xs = torch.randn(B, L, D + 1, generator=g, dtype=torch.float64)
    if binary:
        xs[..., -1] = (torch.rand(B, L, generator=g, dtype=torch.float64) < 0.4).double()
    ys = torch.randn(B, L, generator=g, dtype=torch.float64)
    n = torch.randint(10, L + 1, (B,), generator=g)
    tau = torch.randn(B, generator=g, dtype=torch.float64)
    c = torch.randn(B, generator=g, dtype=torch.float64)
    w = torch.randn(D, generator=g, dtype=torch.float64)
    return xs, ys, n, LinearInT(tau, c, w)


def test_readout_recovers_tau_exactly_for_linear_predictor():
    xs, ys, n, model = _context()
    assert torch.allclose(tau_hat(model, xs, ys, n), model.tau, rtol=0, atol=1e-12)


def test_readout_binary_treatment_uses_t_0_and_1():
    xs, ys, n, model = _context(binary=True)
    _, t_minus, t_plus = query_points(xs, n, binary=True)
    assert torch.equal(t_minus, torch.zeros_like(t_minus))
    assert torch.equal(t_plus, torch.ones_like(t_plus))
    assert torch.allclose(tau_hat(model, xs, ys, n, binary=True), model.tau, rtol=0, atol=1e-12)


def test_query_points_are_context_mean_and_sd():
    xs, _, n, _ = _context()
    x_bar, t_minus, t_plus = query_points(xs, n)
    for b in (0, 5, 31):
        ctx = xs[b, : n[b]].numpy()
        np.testing.assert_allclose(x_bar[b].numpy(), ctx[:, :-1].mean(0), rtol=1e-12)
        t_bar, s_T = ctx[:, -1].mean(), ctx[:, -1].std()
        np.testing.assert_allclose([t_minus[b], t_plus[b]], [t_bar - s_T, t_bar + s_T], rtol=1e-12)


class ExactBayes(torch.nn.Module):
    """Bayes predictor of the noise-free target tau t + beta'x under one family's prior.

    At x-token i: the posterior mean of (tau, beta) given the first i pairs (dense
    conjugate algebra, written independently of priors/bayes.py), dotted with [t_i, x_i].
    """

    def __init__(self, spec, s_beta):
        super().__init__()
        self.prior_var = torch.tensor([spec.s_tau**2] + [s_beta**2] * spec.d, dtype=torch.float64)
        self.sig2 = spec.sig_Y**2

    def forward(self, xs, ys):
        Z = torch.cat([xs[..., -1:], xs[..., :-1]], dim=-1)  # [t, x], the evaluator's Z = [T, X]
        out = torch.zeros(ys.shape, dtype=torch.float64)
        for i in range(xs.shape[1]):
            Zi, yi = Z[:, :i], ys[:, :i]
            P = Zi.transpose(1, 2) @ Zi / self.sig2 + torch.diag(1 / self.prior_var)
            m = torch.linalg.solve(P, (Zi.transpose(1, 2) @ yi[..., None])[..., 0] / self.sig2)
            out[:, i] = (Z[:, i] * m).sum(-1)
        return out


@pytest.mark.parametrize("alpha, family_scale", [(1.0, "s1"), (0.0, "s0")])
def test_readout_of_the_bayes_predictor_is_the_evaluators_target(alpha, family_scale):
    """The two-query slope of the exact Bayes predictor equals bayes.confounding_mixture's f,
    the reference the go/no-go compares against (single-family priors: alpha = 1 and 0)."""
    spec = ConfoundingSpec(n_min=10, n_max=30)
    D = sample_confounding(spec, alpha, 16, np.random.default_rng(3), keep_raw=True)
    raw, n, d = D["raw"].astype(np.float64), D["n"], spec.d
    # statistics of the float32 data the model sees, so both sides use the same numbers
    Z = np.concatenate([raw[..., d : d + 1], raw[..., :d]], axis=-1)
    Y = raw[..., d + 1]
    stats = {
        "ZZ": np.einsum("bni,bnj->bij", Z, Z),
        "ZY": np.einsum("bni,bn->bi", Z, Y),
        "YY": np.einsum("bn,bn->b", Y, Y),
        "n": n,
    }
    f = bayes.confounding_mixture(stats, spec, alpha)["f"]
    model = ExactBayes(spec, getattr(spec, family_scale))
    xs, ys = torch.from_numpy(raw[..., : d + 1]), torch.from_numpy(Y)
    np.testing.assert_allclose(
        tau_hat(model, xs, ys, torch.from_numpy(n)).numpy(), f, rtol=1e-9, atol=1e-11
    )


class ExactMixtureBayes(torch.nn.Module):
    """Bayes predictor of tau t + beta'x under the two-family mixture P_alpha (shared gamma).

    At x-token i: sum over families k of P(K = k | first i pairs) times family k's posterior
    mean dotted with [t_i, x_i]. The family weights use each family's marginal likelihood of
    the outcomes y_1..y_{i-1} given Z (dense Gaussian densities, independent of
    priors/bayes.py); with shared gamma, T | X carries no family information.
    """

    def __init__(self, spec, alpha):
        super().__init__()
        self.experts = [ExactBayes(spec, spec.s0), ExactBayes(spec, spec.s1)]
        self.log_odds = float(np.log(alpha) - np.log1p(-alpha))

    def _loglik(self, expert, Zi, yi):
        n = Zi.shape[1]
        if n == 0:
            return torch.zeros(Zi.shape[0], dtype=torch.float64)
        cov = Zi @ torch.diag(expert.prior_var) @ Zi.transpose(1, 2)
        cov = cov + expert.sig2 * torch.eye(n, dtype=torch.float64)
        dist = torch.distributions.MultivariateNormal(torch.zeros(n, dtype=torch.float64), cov)
        return dist.log_prob(yi)

    def forward(self, xs, ys):
        Z = torch.cat([xs[..., -1:], xs[..., :-1]], dim=-1)
        f = [e(xs, ys) for e in self.experts]
        out = torch.zeros(ys.shape, dtype=torch.float64)
        for i in range(xs.shape[1]):
            l0, l1 = (self._loglik(e, Z[:, :i], ys[:, :i]) for e in self.experts)
            w = torch.sigmoid(self.log_odds + l1 - l0)
            out[:, i] = (1 - w) * f[0][:, i] + w * f[1][:, i]
        return out


def test_readout_of_the_mixture_bayes_predictor_is_the_evaluators_target():
    """At alpha = 0.5 with shared gamma, the two-query slope of the exact
    mixture predictor equals confounding_mixture's f: the family gate does not move with t."""
    spec, alpha = ConfoundingSpec(n_min=10, n_max=25), 0.5
    D = sample_confounding(spec, alpha, 12, np.random.default_rng(11), keep_raw=True)
    raw, n, d = D["raw"].astype(np.float64), D["n"], spec.d
    Z = np.concatenate([raw[..., d : d + 1], raw[..., :d]], axis=-1)
    Y = raw[..., d + 1]
    stats = {
        "ZZ": np.einsum("bni,bnj->bij", Z, Z),
        "ZY": np.einsum("bni,bn->bi", Z, Y),
        "YY": np.einsum("bn,bn->b", Y, Y),
        "n": n,
    }
    f = bayes.confounding_mixture(stats, spec, alpha)["f"]
    xs, ys = torch.from_numpy(raw[..., : d + 1]), torch.from_numpy(Y)
    got = tau_hat(ExactMixtureBayes(spec, alpha), xs, ys, torch.from_numpy(n)).numpy()
    np.testing.assert_allclose(got, f, rtol=1e-8, atol=1e-10)


def test_causal_tasks_refuse_family_specific_gamma():
    from cpfn.pfns.tasks import CausalLinear

    with pytest.raises(ValueError, match="s_gamma0 == s_gamma1"):
        CausalLinear(ConfoundingSpec(s_gamma1=2.0), 0.5)


class LastContextY(torch.nn.Module):
    """A predictor that reads only the y just before each x-token: order-dependent."""

    def forward(self, xs, ys):
        prev = torch.cat([torch.zeros_like(ys[:, :1]), ys[:, :-1]], dim=1)
        return prev + xs[..., -1] * prev


def test_order_variance_is_zero_for_an_order_free_predictor_and_not_otherwise():
    from cpfn.pfns.readout import order_variance

    xs, ys, n, model = _context()
    gen = torch.Generator().manual_seed(0)
    assert torch.allclose(
        order_variance(model, xs, ys, n, gen), torch.zeros(len(n), dtype=xs.dtype)
    )
    var = order_variance(LastContextY(), xs, ys, n, gen)
    assert var.shape == (len(n),) and (var > 0).float().mean() > 0.9
