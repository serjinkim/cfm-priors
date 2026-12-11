"""The projected gate curve's comparison line uses the same d^2-weighted projection as
w_hat, so the exact Bayes estimator lies on it in every bin."""

import warnings

import numpy as np
from scipy.special import expit

from cpfn.eval import decompose
from cpfn.pfns import evaluate
from cpfn.priors.evalsets import build_confounding

EDGES = np.linspace(-8, 8, 17)


def _mixed_set():
    """A real sampler draw at alpha = 0.5 (both families present, the gate far from 0 and 1)."""
    return build_confounding(0.1, 0.5, 3000, 4242)


def test_exact_bayes_estimator_matches_the_exact_line_in_every_bin():
    E = _mixed_set()
    f0, f1, lo = E["f0"], E["f1"], E["logodds_0.5"]
    c, w_hat, w_exact, cnt = decompose.projected_gate_curve(E["fP_0.5"], f0, f1, lo, EDGES)
    assert len(c) >= 8 and cnt.min() >= 20
    np.testing.assert_allclose(w_hat, w_exact, rtol=1e-9, atol=1e-12)
    # the unweighted mean of w, a plausible wrong comparison line, misses the oracle in some bin
    w = expit(lo)
    bins = np.digitize(lo, EDGES) - 1
    unweighted = np.array([w[bins == np.searchsorted(EDGES, x) - 1].mean() for x in c])
    assert np.max(np.abs(w_hat - unweighted)) > 1e-3


def test_bins_where_the_experts_agree_are_skipped():
    rng = np.random.default_rng(0)
    lo = np.concatenate([np.full(30, -3.5), np.full(30, 2.5)])
    f0 = rng.normal(size=60)
    f1 = f0.copy()
    f1[30:] += rng.normal(size=30)  # the experts differ only in the second bin
    f = f0 + expit(lo) * (f1 - f0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no 0/0 in the bin with sum(d^2) = 0
        c, w_hat, w_exact, _ = decompose.projected_gate_curve(f, f0, f1, lo, EDGES)
    assert c.tolist() == [2.5]
    np.testing.assert_allclose(w_hat, w_exact, rtol=1e-12)


def test_summarize_reports_the_weighted_line(tmp_path):
    E = _mixed_set()
    path = tmp_path / "mixed.npz"
    np.savez(path, **E)
    g = evaluate.summarize(path, E["fP_0.5"], 0.5)["gate_curve"]
    np.testing.assert_allclose(g["w_hat"], g["w_exact"], rtol=1e-9, atol=1e-12)
