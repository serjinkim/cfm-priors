"""Exact Bayes references, computed from sufficient statistics (batched over datasets).

Notation: stats = dict(ZZ=(N,p,p), ZY=(N,p), YY=(N,), n=(N,)) with Z = [T, X], p = d+1.
"""
import numpy as np
from scipy.special import expit, logit

LOG2PI = np.log(2 * np.pi)


def _bvec(x, N, p):
    x = np.asarray(x, dtype=float)
    return np.broadcast_to(x, (N, p)) if x.ndim <= 1 else x


def conjugate(ZZ, ZY, YY, n, prior_var, prior_mean, sig2):
    """Gaussian linear model y = Z theta + N(0, sig2 I), theta ~ N(m, diag(v)).

    Returns (posterior mean of theta[0], log marginal likelihood of y).
    log det(sig2 I + Z S Z') = n log sig2 + log det S + log det P,  P = S^{-1} + Z'Z/sig2.
    """
    N, p = ZY.shape
    v = _bvec(prior_var, N, p); m = _bvec(prior_mean, N, p)
    P = ZZ / sig2 + np.einsum('ni,ij->nij', 1.0 / v, np.eye(p))
    Ztr = ZY - np.einsum('nij,nj->ni', ZZ, m)                         # Z'(y - Z m)
    rtr = YY - 2 * np.einsum('ni,ni->n', m, ZY) + np.einsum('ni,nij,nj->n', m, ZZ, m)
    L = np.linalg.cholesky(P)
    rhs = (m / v + ZY / sig2)[..., None]
    post = np.linalg.solve(P, rhs)[..., 0]
    u = np.linalg.solve(L, (Ztr / sig2)[..., None])[..., 0]          # L^{-1} Z'r/sig2
    quad = rtr / sig2 - np.einsum('ni,ni->n', u, u)
    logdetP = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
    logdetS = np.log(v).sum(1)
    logml = -0.5 * (n * (LOG2PI + np.log(sig2)) + logdetS + logdetP + quad)
    return post[:, 0], logml


# ---------------------------------------------------------------- confounding families
def gaussian_estimator(stats, spec, s_beta):
    """Posterior mean of tau under a single Gaussian prior beta ~ N(0, s_beta^2 I).
    s_beta may be a scalar or a per-dataset array. Returns (tau_hat, log m_Y)."""
    N, p = stats['ZY'].shape
    sb = np.asarray(s_beta, dtype=float)
    var = np.empty((N, p)); var[:, 0] = spec.s_tau ** 2; var[:, 1:] = (sb ** 2)[..., None] if sb.ndim else sb ** 2
    return conjugate(stats['ZZ'], stats['ZY'], stats['YY'], stats['n'], var, 0.0, spec.sig_Y ** 2)


def design_loglik(stats, spec, s_gamma):
    """log p(T | X) with gamma ~ N(0, s_gamma^2 I) integrated out (needed only if gamma priors differ)."""
    ZZ = stats['ZZ']; XX = ZZ[:, 1:, 1:]; XT = ZZ[:, 1:, 0]; TT = ZZ[:, 0, 0]
    N, d = XT.shape
    _, l = conjugate(XX, XT, TT, stats['n'], np.full(d, s_gamma ** 2), 0.0, spec.sig_T ** 2)
    return l


def design_posterior(stats, spec, alpha):
    """P_alpha(K=1 | X, T). Equals alpha when the design law does not depend on K."""
    N = len(stats['n'])
    if spec.design_independent:
        return np.full(N, float(alpha))
    if alpha in (0.0, 1.0):
        return np.full(N, float(alpha))
    l0 = design_loglik(stats, spec, spec.s_gamma0); l1 = design_loglik(stats, spec, spec.s_gamma1)
    return expit(logit(alpha) + l1 - l0)


def confounding_mixture(stats, spec, alpha):
    """Exact Bayes estimator under P_alpha for the confounding families.

    Returns dict: f (posterior mean of tau), w (P(K=1|D)), f0, f1 (family experts),
    logbf (log m_Y,1 - log m_Y,0 + design term), and pi_design = P(K=1|X,T)."""
    f0, l0 = gaussian_estimator(stats, spec, spec.s0)
    f1, l1 = gaussian_estimator(stats, spec, spec.s1)
    logbf = l1 - l0
    if not spec.design_independent:
        logbf = logbf + design_loglik(stats, spec, spec.s_gamma1) - design_loglik(stats, spec, spec.s_gamma0)
    if alpha == 0.0:
        w = np.zeros_like(f0)
    elif alpha == 1.0:
        w = np.ones_like(f0)
    else:
        w = expit(logit(alpha) + logbf)
    return dict(f=(1 - w) * f0 + w * f1, w=w, f0=f0, f1=f1, logbf=logbf,
                pi_design=design_posterior(stats, spec, alpha))


def comparator(stats, spec, alpha):
    """Best estimator affine in Y given (X, T) under P_alpha (Proposition 2 and its extension):
    posterior mean under beta ~ N(0, sbar^2 I), sbar^2 = (1 - pi) s0^2 + pi s1^2,
    pi = P_alpha(K=1 | X, T) (= alpha when the design is independent of K)."""
    pi = design_posterior(stats, spec, alpha)
    sbar = np.sqrt((1 - pi) * spec.s0 ** 2 + pi * spec.s1 ** 2)
    return gaussian_estimator(stats, spec, sbar)[0]


def bhattacharyya_design(stats, spec):
    """Per-design Bhattacharyya coefficient between N(0, Sigma_0) and N(0, Sigma_1),
    Sigma_k = sig_Y^2 I + s_tau^2 T T' + s_k^2 X X'. Uses G = X' A^{-1} X with A = sig_Y^2 I + s_tau^2 TT':
    BC = [det(I + s0^2 G) det(I + s1^2 G)]^{1/4} / det(I + sbar^2 G)^{1/2}, sbar^2 = (s0^2 + s1^2)/2."""
    ZZ = stats['ZZ']; XX = ZZ[:, 1:, 1:]; XT = ZZ[:, 1:, 0]; TT = ZZ[:, 0, 0]
    s2 = spec.sig_Y ** 2; c = spec.s_tau ** 2 / (s2 + spec.s_tau ** 2 * TT)
    G = (XX - c[:, None, None] * np.einsum('ni,nj->nij', XT, XT)) / s2
    I = np.eye(G.shape[-1])
    ld = lambda s: np.linalg.slogdet(I + s ** 2 * G)[1]
    sm = np.sqrt((spec.s0 ** 2 + spec.s1 ** 2) / 2)
    return np.exp(0.25 * ld(spec.s0) + 0.25 * ld(spec.s1) - 0.5 * ld(sm))


# ---------------------------------------------------------------- effect-size families
def effect_reduction(stats, spec):
    """GLS statistic and its variance with beta ~ N(0, s_beta^2 I) integrated out:
    tau_hat = T'Om^{-1}Y / T'Om^{-1}T, v = 1 / T'Om^{-1}T, Om = sig_Y^2 I + s_beta^2 XX'."""
    ZZ = stats['ZZ']; ZY = stats['ZY']
    XX = ZZ[:, 1:, 1:]; XT = ZZ[:, 1:, 0]; TT = ZZ[:, 0, 0]; XY = ZY[:, 1:]; TY = ZY[:, 0]
    s2 = spec.sig_Y ** 2; lam = s2 / spec.s_beta ** 2
    Gm = XX + lam * np.eye(XX.shape[-1])
    a = np.linalg.solve(Gm, XT[..., None])[..., 0]                  # (X'X + lam I)^{-1} X'T
    tOt = (TT - np.einsum('ni,ni->n', XT, a)) / s2
    tOy = (TY - np.einsum('ni,ni->n', a, XY)) / s2
    return tOy / tOt, 1.0 / tOt


def effect_mixture(stats, spec, alpha, tau_hat=None, v=None):
    if tau_hat is None:
        tau_hat, v = effect_reduction(stats, spec)
    s2 = spec.s ** 2; sig2 = s2 + v
    f0 = s2 * tau_hat / sig2; f1 = (s2 * tau_hat + v * spec.mu) / sig2
    logbf = (spec.mu * tau_hat - spec.mu ** 2 / 2) / sig2
    if alpha == 0.0:
        w = np.zeros_like(f0)
    elif alpha == 1.0:
        w = np.ones_like(f0)
    else:
        w = expit(logit(alpha) + logbf)
    return dict(f=(1 - w) * f0 + w * f1, w=w, f0=f0, f1=f1, logbf=logbf, tau_hat=tau_hat, v=v)


def effect_comparator(stats, spec, alpha, tau_hat=None, v=None):
    """Best estimator affine in Y given (X,T): moment-matched Gaussian prior on tau,
    mean alpha*mu, variance s^2 + alpha(1-alpha)mu^2 (equivalently best affine in tau_hat given v)."""
    if tau_hat is None:
        tau_hat, v = effect_reduction(stats, spec)
    m = alpha * spec.mu; V = spec.s ** 2 + alpha * (1 - alpha) * spec.mu ** 2
    return (V * tau_hat + v * m) / (V + v)


def effect_family_full(stats, spec, k):
    """Full conjugate update over theta = (tau, beta) for one effect family (used to test the reduction)."""
    N, p = stats['ZY'].shape
    var = np.full((N, p), spec.s_beta ** 2); var[:, 0] = spec.s ** 2
    m = np.zeros((N, p)); m[:, 0] = spec.mu * k
    return conjugate(stats['ZZ'], stats['ZY'], stats['YY'], stats['n'], var, m, spec.sig_Y ** 2)


def label_bayes_error(w):
    """Bayes error of the family label from per-dataset posteriors under a balanced prior."""
    return float(np.mean(np.minimum(w, 1 - w)))
