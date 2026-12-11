"""Leakage tests for the in-context model.

Corrupting the query's y slot must leave the prediction exactly unchanged: the causal
mask hides the y-token that follows an x-token. Context-shuffle sensitivity is measured
and logged only, since a causal model is not order-invariant by construction.
"""

import numpy as np
import torch

from cpfn.models.gpt2 import TransformerModel
from cpfn.pfns.readout import _with_query, query_points, shuffle_sensitivity, tau_hat
from cpfn.pfns.tasks import CausalLinear
from cpfn.priors.linear import ConfoundingSpec

D = 5


def _setup(n_points=30, batch=16):
    torch.manual_seed(0)
    model = TransformerModel(D + 1, 101, n_embd=32, n_layer=2, n_head=2).eval()
    task = CausalLinear(ConfoundingSpec(), 0.05)
    b = task.sample(n_points, batch, np.random.default_rng(0))
    n = torch.from_numpy(np.random.default_rng(1).integers(10, n_points + 1, batch))
    return model, torch.from_numpy(b["xs"]), torch.from_numpy(b["ys"]), n


@torch.no_grad()
def test_query_y_slot_does_not_leak():
    model, xs, ys, n = _setup()
    x_q, _, t_plus = query_points(xs, n)
    xq, yq = _with_query(xs, ys, n, x_q, t_plus)
    rows = torch.arange(len(n))
    base = model(xq, yq)[rows, n]
    for fill in (1e3, -7.5, float(torch.randn(1))):
        corrupted = yq.clone()
        corrupted[rows, n] = fill
        assert torch.equal(model(xq, corrupted)[rows, n], base)


@torch.no_grad()
def test_no_position_sees_its_own_or_later_y():
    model, xs, ys, _ = _setup()
    base = model(xs, ys)
    for i in (0, 7, 29):
        corrupted = ys.clone()
        corrupted[:, i:] = torch.randn_like(corrupted[:, i:]) * 100
        assert torch.equal(model(xs, corrupted)[:, : i + 1], base[:, : i + 1])


@torch.no_grad()
def test_tau_hat_ignores_tokens_after_the_context():
    model, xs, ys, n = _setup()
    base = tau_hat(model, xs, ys, n)
    noisy_xs, noisy_ys = xs.clone(), ys.clone()
    for b, nb in enumerate(n.tolist()):
        noisy_xs[b, nb:] = 99.0
        noisy_ys[b, nb:] = -99.0
    assert torch.equal(tau_hat(model, noisy_xs, noisy_ys, n), base)


@torch.no_grad()
def test_context_shuffle_sensitivity_is_logged(record_property):
    model, xs, ys, n = _setup()
    value = shuffle_sensitivity(model, xs, ys, n, torch.Generator().manual_seed(0))
    record_property("shuffle_sensitivity_untrained", value)
    print(f"context-shuffle sensitivity (untrained, mean |d tau_hat| / sd): {value:.4f}")
    assert np.isfinite(value)
