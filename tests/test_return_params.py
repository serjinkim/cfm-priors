"""sample_confounding(return_params=...). The flag must not change any default output.

The golden digest covers the draws that involve no floating-point reductions (n, K, tau,
and X inside raw), so it is portable across CPUs; it was computed from the sampler as of
commit f314fe1, before return_params existed. The full outputs, T, Y, and the sufficient
statistics included, are compared byte for byte between the flag's two values.
"""

import hashlib

import numpy as np
import pytest

from cpfn.priors.linear import ConfoundingSpec, sample_confounding

GOLDEN_RNG = "b005a2bf0838040a9fe8ab9bc7a7deb71b24530d4dc9f6e47b186f1554ed965c"
OPTIONS = ({"keep_raw": True}, {"n": 40, "keep_raw": True}, {"family": 1, "keep_raw": True})


def _sample(return_params=False, **kw):
    rng = np.random.default_rng(123)
    if return_params:
        kw["return_params"] = True
    return sample_confounding(ConfoundingSpec(), 0.05, 300, rng, **kw)


def test_return_params_default():
    h = hashlib.sha256()
    for kw in OPTIONS:
        out = _sample(**kw)
        assert "beta" not in out and "gamma" not in out
        for k in ("n", "K", "tau"):
            h.update(np.ascontiguousarray(out[k]).tobytes())
        h.update(np.ascontiguousarray(out["raw"][..., :5]).tobytes())
    assert h.hexdigest() == GOLDEN_RNG


@pytest.mark.parametrize("kw", [{}, *OPTIONS])
def test_return_params_leaves_other_outputs_byte_identical(kw):
    a, b = _sample(**kw), _sample(return_params=True, **kw)
    assert set(b) == set(a) | {"beta", "gamma"}
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k


@pytest.mark.parametrize("family, scale", [(0, 0.1), (1, 1.0)])
def test_returned_params_generate_the_data(family, scale):
    spec = ConfoundingSpec()
    out = sample_confounding(
        spec,
        0.05,
        400,
        np.random.default_rng(7),
        family=family,
        n=50,
        keep_raw=True,
        return_params=True,
    )
    raw = out["raw"][:, :50].astype(float)  # raw is zero-padded to n_max
    X, T, Y = raw[..., : spec.d], raw[..., spec.d], raw[..., spec.d + 1]
    eps_T = T - np.einsum("bnd,bd->bn", X, out["gamma"])
    eps_Y = Y - out["tau"][:, None] * T - np.einsum("bnd,bd->bn", X, out["beta"])
    assert np.std(eps_T) == pytest.approx(spec.sig_T, rel=0.02)
    assert np.std(eps_Y) == pytest.approx(spec.sig_Y, rel=0.02)
    assert np.std(out["beta"]) == pytest.approx(scale, rel=0.05)
    assert np.std(out["gamma"]) == pytest.approx(spec.s_gamma0, rel=0.05)
