"""Task-family priors and samplers.

Confounding families (primary setting):
    X ~ N(0, I_d),  T = gamma'X + sig_T eps_T,  Y = tau T + beta'X + sig_Y eps_Y,
    tau ~ N(0, s_tau^2), gamma | K=k ~ N(0, s_gamma_k^2 I), beta | K=k ~ N(0, s_k^2 I).
    With s_gamma0 == s_gamma1 (default) the design (X, T) is independent of K.

Effect-size families (matched-separability arm):
    same SCM, beta ~ N(0, s_beta^2 I) shared, gamma ~ N(0, s_gamma^2 I) shared,
    tau | K=0 ~ N(0, s^2), tau | K=1 ~ N(mu, s^2).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ConfoundingSpec:
    d: int = 5
    s0: float = 0.1  # beta prior scale, weak-confounding family (K=0)
    s1: float = 1.0  # beta prior scale, strong-confounding family (K=1)
    s_tau: float = 1.0
    s_gamma0: float = 1.0  # gamma prior scale, K=0
    s_gamma1: float = 1.0  # gamma prior scale, K=1 (equal -> design independent of K)
    sig_T: float = 1.0
    sig_Y: float = 1.0
    n_min: int = 10
    n_max: int = 100

    @property
    def design_independent(self):
        return self.s_gamma0 == self.s_gamma1


@dataclass
class EffectSpec:
    d: int = 5
    s: float = 0.15  # tau prior sd within each family
    mu: float = 0.6  # mean of tau in family 1 (family 0 has mean 0)
    s_beta: float = 0.5
    s_gamma: float = 1.0
    sig_T: float = 1.0
    sig_Y: float = 1.0
    n_min: int = 10
    n_max: int = 100


def _draw_n(spec, N, rng, n=None):
    if n is not None:
        return np.full(N, int(n))
    return rng.integers(spec.n_min, spec.n_max + 1, size=N)


def _finish(Xs, Ts, Ys, ns, out, keep_raw, n_max):
    """Assemble sufficient statistics (and optionally padded raw data) in the original order."""
    N = len(ns)
    d = Xs[0].shape[-1]
    ZZ = np.empty((N, d + 1, d + 1))
    ZY = np.empty((N, d + 1))
    YY = np.empty(N)
    raw = None
    if keep_raw:
        raw = np.zeros((N, n_max, d + 2), dtype=np.float32)
    for idx, X, T, Y in zip(out, Xs, Ts, Ys):
        Z = np.concatenate([T[..., None], X], axis=-1)  # (b, n, d+1)
        ZZ[idx] = np.einsum("bni,bnj->bij", Z, Z)
        ZY[idx] = np.einsum("bni,bn->bi", Z, Y)
        YY[idx] = np.einsum("bn,bn->b", Y, Y)
        if keep_raw:
            n = X.shape[1]
            raw[idx, :n, :d] = X
            raw[idx, :n, d] = T
            raw[idx, :n, d + 1] = Y
    return ZZ, ZY, YY, raw


def sample_confounding(
    spec, alpha, N, rng, family=None, n=None, keep_raw=False, return_params=False
):
    """Sample N tasks from P_alpha (or from one family if `family` in {0,1}).

    Returns a dict with n, K, tau, gamma-free sufficient statistics ZZ, ZY, YY and,
    if keep_raw, padded raw data of shape (N, n_max, d+2) with columns [X, T, Y].
    With return_params, also beta and gamma, each (N, d), in the same task order. The
    random draws are the same either way, so the other outputs do not change.
    """
    d = spec.d
    ns = _draw_n(spec, N, rng, n)
    if family is None:
        K = (rng.random(N) < alpha).astype(int)
    else:
        K = np.full(N, int(family))
    tau = rng.normal(0.0, spec.s_tau, N)
    sb = np.where(K == 1, spec.s1, spec.s0)
    sg = np.where(K == 1, spec.s_gamma1, spec.s_gamma0)
    order, Xs, Ts, Ys = [], [], [], []
    if return_params:
        betas, gammas = np.empty((N, d)), np.empty((N, d))
    for nv in np.unique(ns):
        idx = np.where(ns == nv)[0]
        b = len(idx)
        X = rng.normal(size=(b, nv, d))
        g = rng.normal(size=(b, d)) * sg[idx, None]
        beta = rng.normal(size=(b, d)) * sb[idx, None]
        if return_params:
            betas[idx], gammas[idx] = beta, g
        T = np.einsum("bnd,bd->bn", X, g) + spec.sig_T * rng.normal(size=(b, nv))
        Y = (
            tau[idx, None] * T
            + np.einsum("bnd,bd->bn", X, beta)
            + spec.sig_Y * rng.normal(size=(b, nv))
        )
        order.append(idx)
        Xs.append(X)
        Ts.append(T)
        Ys.append(Y)
    ZZ, ZY, YY, raw = _finish(Xs, Ts, Ys, ns, order, keep_raw, spec.n_max)
    out = {"n": ns, "K": K, "tau": tau, "ZZ": ZZ, "ZY": ZY, "YY": YY}
    if keep_raw:
        out["raw"] = raw
    if return_params:
        out["beta"], out["gamma"] = betas, gammas
    return out


def sample_effect(spec, alpha, N, rng, family=None, n=None, keep_raw=False, tau_override=None):
    """Sample N tasks from the effect-size mixture P_alpha.

    tau_override: optional callable rng, N -> tau, used for off-family targets.
    """
    d = spec.d
    ns = _draw_n(spec, N, rng, n)
    if family is None:
        K = (rng.random(N) < alpha).astype(int)
    else:
        K = np.full(N, int(family))
    if tau_override is not None:
        tau = tau_override(rng, N)
    else:
        tau = rng.normal(0.0, spec.s, N) + spec.mu * K
    order, Xs, Ts, Ys = [], [], [], []
    for nv in np.unique(ns):
        idx = np.where(ns == nv)[0]
        b = len(idx)
        X = rng.normal(size=(b, nv, d))
        g = rng.normal(size=(b, d)) * spec.s_gamma
        beta = rng.normal(size=(b, d)) * spec.s_beta
        T = np.einsum("bnd,bd->bn", X, g) + spec.sig_T * rng.normal(size=(b, nv))
        Y = (
            tau[idx, None] * T
            + np.einsum("bnd,bd->bn", X, beta)
            + spec.sig_Y * rng.normal(size=(b, nv))
        )
        order.append(idx)
        Xs.append(X)
        Ts.append(T)
        Ys.append(Y)
    ZZ, ZY, YY, raw = _finish(Xs, Ts, Ys, ns, order, keep_raw, spec.n_max)
    out = {"n": ns, "K": K, "tau": tau, "ZZ": ZZ, "ZY": ZY, "YY": YY}
    if keep_raw:
        out["raw"] = raw
    return out
