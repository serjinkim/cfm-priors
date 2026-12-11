"""The family space: K confounding families and their exact Bayes.

Setting (as in priors/linear.py):
    X ~ N(0, I_d),  T = gamma'X + sig_T eps_T,  Y = tau T + beta'X + sig_Y eps_Y,
    tau ~ N(0, s_tau^2),  gamma ~ N(0, s_gamma^2 I) shared by all families,
    beta | K = k ~ N(0, s_k^2 diag(w_k)),  P(K = k) = weights[k].

A family is a prior on beta only: the scale s_k sets its difficulty (confounding strength)
and the weights w_k (positive, summing to d) its direction. The design (X, T) does not
depend on K (ancillarity case 1), so the family posterior comes from the outcome model alone.

This module is the one sampler of the family space, the candidate pool and the bank drawn
from it: training tasks and eval sets for it come from sample_families.
With two isotropic families W (s0) and S (s1) in that order and weights (1 - alpha, alpha),
it reproduces linear.sample_confounding draw for draw (tests/test_families.py), so the
conf_s00.1_* eval sets are the W + S pair.

The exact references use bayes.conjugate with a per-coordinate prior variance; the trusted
core (linear.py, bayes.py) is used as is.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from cpfn.priors import bayes
from cpfn.priors.earlier_sets import CONF_S0
from cpfn.priors.linear import ConfoundingSpec, _draw_n, _finish

_CS = ConfoundingSpec()


@dataclass(frozen=True)
class DesignSpec:
    """What all families share. The defaults are ConfoundingSpec's, read from it."""

    d: int = _CS.d
    s_tau: float = _CS.s_tau
    s_gamma: float = _CS.s_gamma0
    sig_T: float = _CS.sig_T
    sig_Y: float = _CS.sig_Y
    n_min: int = _CS.n_min
    n_max: int = _CS.n_max

    def __post_init__(self):
        if not isinstance(self.d, (int, np.integer)) or self.d < 1:
            raise ValueError(f"d must be a positive integer, got {self.d!r}")
        for name in ("s_tau", "sig_Y"):  # the references divide by their squares
            v = getattr(self, name)
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be positive and finite, got {v}")
        for name in ("s_gamma", "sig_T"):
            v = getattr(self, name)
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be non-negative and finite, got {v}")
        if not 1 <= self.n_min <= self.n_max:
            raise ValueError(f"need 1 <= n_min <= n_max, got {self.n_min}, {self.n_max}")


DEFAULT_DESIGN = DesignSpec()


@dataclass(frozen=True)
class FamilySpec:
    """beta ~ N(0, s^2 diag(w)); w has one positive entry per covariate and sums to len(w)."""

    name: str
    s: float
    w: tuple

    def __post_init__(self):
        w = np.asarray(self.w, dtype=float)
        if w.ndim != 1 or len(w) == 0:
            raise ValueError(f"family {self.name!r}: w must be a non-empty vector")
        if not np.all(w > 0):
            raise ValueError(f"family {self.name!r}: every weight must be positive, got {self.w}")
        if not np.isclose(w.sum(), len(w), rtol=0, atol=1e-9):
            raise ValueError(f"family {self.name!r}: weights sum to {w.sum()}, not d = {len(w)}")
        if not (np.isfinite(self.s) and self.s > 0):
            raise ValueError(f"family {self.name!r}: s must be positive and finite, got {self.s}")
        object.__setattr__(self, "w", tuple(float(x) for x in w))

    @property
    def beta_var(self):
        """Prior variance of each coordinate of beta, s^2 w."""
        return self.s**2 * np.asarray(self.w)


def isotropic(name, s, d):
    """beta ~ N(0, s^2 I_d)."""
    return FamilySpec(name, s, (1.0,) * d)


@dataclass(frozen=True)
class FamilyPrior:
    """A mixture over families: P(K = k) = weights[k] (non-negative, summing to 1)."""

    families: tuple
    weights: tuple
    design: DesignSpec = DEFAULT_DESIGN

    def __post_init__(self):
        families, weights = tuple(self.families), tuple(float(x) for x in self.weights)
        if not families:
            raise ValueError("a prior needs at least one family")
        if len(weights) != len(families):
            raise ValueError(f"{len(weights)} weights for {len(families)} families")
        names = [f.name for f in families]
        if len(set(names)) != len(names):
            raise ValueError(f"family names must be unique, got {names}")
        if min(weights) < 0 or not np.isclose(sum(weights), 1.0, rtol=0, atol=1e-12):
            raise ValueError(f"weights must be non-negative and sum to 1, got {weights}")
        for f in families:
            if len(f.w) != self.design.d:
                raise ValueError(f"family {f.name!r} has {len(f.w)} weights, d = {self.design.d}")
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "weights", weights)

    @classmethod
    def uniform(cls, families, design=DEFAULT_DESIGN):
        """Equal weights, as in every B1 prior."""
        families = tuple(families)
        return cls(families, (1.0 / len(families),) * len(families), design)


def _draw_family(u, weights):
    """K from one uniform u per task, by inverse CDF over the families in reverse order.

    Family k takes the interval [c_{k+1}, c_k) with c_k = weights[k] + ... + weights[-1]:
    the last family gets [0, weights[-1]), the first gets the top of [0, 1). With two
    families and weights (1 - alpha, alpha) this is K = 1 exactly when u < alpha, the rule of
    linear.sample_confounding, so the two samplers draw the same K from the same u.
    """
    w = np.asarray(weights, dtype=float)
    upper = np.cumsum(w[::-1])  # c_{K-1}, c_{K-2}, ..., c_0
    k_rev = np.minimum(np.searchsorted(upper, u, side="right"), len(w) - 1)
    return len(w) - 1 - k_rev


def sample_families(prior, N, rng, family=None, n=None, keep_raw=False, return_params=False):
    """Sample N tasks from the prior (or from one family if `family` is its index).

    Same outputs as linear.sample_confounding: n, K, tau, the sufficient statistics ZZ, ZY,
    YY (float64, Z = [T, X]), the padded raw data (N, n_max, d + 2) with columns [X, T, Y] if
    keep_raw, and beta and gamma (N, d) if return_params. The random draws come in the same
    order as there (n, the family uniform, tau, then per context length X, gamma, beta, the T
    noise, the Y noise), so the outputs do not depend on keep_raw or return_params.

    K comes from one uniform u per task by inverse CDF over the families in reverse order
    (_draw_family): the last family takes [0, weights[-1]), the first the top of [0, 1).
    With two families and weights (1 - alpha, alpha), K = 1 exactly when u < alpha, as in
    linear.sample_confounding. With `family` set, no uniform is drawn, as there.
    """
    design = prior.design
    d = design.d
    ns = _draw_n(design, N, rng, n)
    if family is None:
        K = _draw_family(rng.random(N), prior.weights)
    else:
        if not 0 <= int(family) < len(prior.families):
            raise ValueError(f"family index {family} outside 0..{len(prior.families) - 1}")
        K = np.full(N, int(family))
    tau = rng.normal(0.0, design.s_tau, N)
    sd_beta = np.array([np.sqrt(f.beta_var) for f in prior.families])  # (families, d)
    order, Xs, Ts, Ys = [], [], [], []
    if return_params:
        betas, gammas = np.empty((N, d)), np.empty((N, d))
    for nv in np.unique(ns):
        idx = np.where(ns == nv)[0]
        b = len(idx)
        X = rng.normal(size=(b, nv, d))
        g = rng.normal(size=(b, d)) * design.s_gamma
        beta = rng.normal(size=(b, d)) * sd_beta[K[idx]]
        if return_params:
            betas[idx], gammas[idx] = beta, g
        T = np.einsum("bnd,bd->bn", X, g) + design.sig_T * rng.normal(size=(b, nv))
        Y = (
            tau[idx, None] * T
            + np.einsum("bnd,bd->bn", X, beta)
            + design.sig_Y * rng.normal(size=(b, nv))
        )
        order.append(idx)
        Xs.append(X)
        Ts.append(T)
        Ys.append(Y)
    ZZ, ZY, YY, raw = _finish(Xs, Ts, Ys, ns, order, keep_raw, design.n_max)
    out = {"n": ns, "K": K, "tau": tau, "ZZ": ZZ, "ZY": ZY, "YY": YY}
    if keep_raw:
        out["raw"] = raw
    if return_params:
        out["beta"], out["gamma"] = betas, gammas
    return out


def family_experts(stats, prior):
    """Each family's posterior mean of tau and log marginal likelihood of Y given (X, T).

    stats has ZZ (N, p, p), ZY (N, p), YY (N,), n (N,), p = d + 1. Returns two (N, K) arrays.
    """
    design = prior.design
    N = stats["ZY"].shape[0]
    f = np.empty((N, len(prior.families)))
    logm = np.empty((N, len(prior.families)))
    for k, fam in enumerate(prior.families):
        var = np.concatenate([[design.s_tau**2], fam.beta_var])
        f[:, k], logm[:, k] = bayes.conjugate(
            stats["ZZ"], stats["ZY"], stats["YY"], stats["n"], var, 0.0, design.sig_Y**2
        )
    return f, logm


def family_mixture(stats, prior):
    """The exact Bayes estimator under the prior: f = sum_k pi_k f_k, pi_k ∝ weights_k m_k.

    Returns dict: f (N,), pi (N, K) posterior family probabilities, f_k and logm (N, K).
    A family with weight 0 gets pi = 0.
    """
    f_k, logm = family_experts(stats, prior)
    return {**mix_experts(f_k, logm, prior.weights), "f_k": f_k, "logm": logm}


def mix_experts(f_k, logm, weights):
    """The Bayes estimator of a prior from its families' experts and log marginal likelihoods.

    f_k, logm: (N, K), the columns in the prior's family order; weights: (K,), summing to 1.
    Returns dict: f (N,) and pi (N, K), the posterior family probabilities (0 where the
    weight is 0). The eval sets store f_k and logm for every pool family, so the
    estimator of any prior over pool families follows from them.
    """
    with np.errstate(divide="ignore"):
        a = np.log(np.asarray(weights, dtype=float)) + logm
    a = a - a.max(axis=1, keepdims=True)
    pi = np.exp(a)
    pi /= pi.sum(axis=1, keepdims=True)
    return {"f": np.einsum("nk,nk->n", pi, f_k), "pi": pi}


def label_error(pi):
    """Bayes error of the family label, mean over tasks of 1 - max_k pi_k.

    With pi from a uniform prior over two families this is bayes.label_bayes_error.
    """
    return float(np.mean(1.0 - np.max(pi, axis=1)))


def bhattacharyya(a, b):
    """Bhattacharyya distance between the beta priors N(0, diag(a.beta_var)), N(0, diag(b.beta_var))."""
    va, vb = a.beta_var, b.beta_var
    return float(0.5 * np.sum(np.log((va + vb) / 2) - 0.5 * (np.log(va) + np.log(vb))))


def sym_kl(a, b):
    """Symmetric KL, KL(a || b) + KL(b || a), between the two beta priors."""
    va, vb = a.beta_var, b.beta_var
    return float(0.5 * np.sum(va / vb + vb / va - 2.0))


def spread(families, distance=bhattacharyya):
    """Mean pairwise distance of a set of families (0 for one family)."""
    pairs = list(combinations(families, 2))
    return float(np.mean([distance(a, b) for a, b in pairs])) if pairs else 0.0


def novelty(j, families, distance=bhattacharyya):
    """Distance from family j to the nearest family of the set."""
    return float(min(distance(j, k) for k in families))


# The candidate pool. B0 stage a narrowed it to the 20-family bank (its one definition in
# code is cpfn.eval.b1_design.BANK). Families are only ever appended: a family's index in the
# pool seeds its eval set (cpfn.priors.family_sets).
SCALE_EXPONENTS = range(-10, 4)  # isotropic s = 10^(m/8), 0.056 to 2.37 (W at m = -8, S at 0)
EPSILONS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)  # direction families, w = 1 + eps v
CONCENTRATION_LOWS = (0.5, 0.2, 0.05)  # concentration families: the weight off the main axis


def pool_directions(d):
    """The four directions v of the direction families: a ramp, one coordinate up, one
    down, and alternating signs. Each sums to 0 and has max |v_i| = 0.5, so w = 1 + eps v
    stays at or above 0.2 up to eps = 1.6."""
    if d < 2:
        raise ValueError(f"the pool needs d >= 2, got {d}")
    ramp = np.linspace(-0.5, 0.5, d)
    up = np.full(d, -0.5 / (d - 1))
    up[0] = 0.5
    alt = 0.5 * (-1.0) ** np.arange(d)
    if d % 2:
        alt[-1] = 0.0
    return ramp, up, -up, alt


def candidate_pool(design=DEFAULT_DESIGN):
    """The candidate pool, {name: FamilySpec} in index order. Not final: see above.

    - W, M, S: the isotropic families of the earlier work (their scales from
      cpfn.priors.earlier_sets and ConfoundingSpec, as the conf_* sets were built).
    - I<s>: isotropic, s = 10^(m/8) for m in SCALE_EXPONENTS, other than W's and S's scale.
    - V<i>e<eps>: S's scale, w = 1 + eps v_i (pool_directions): S' families, near to far.
    - D<j>_<low>: S's scale, weight `low` off coordinate j and the rest on it.
    """
    d = design.d
    s_w, s_m = CONF_S0
    s_s = _CS.s1
    pool = {"W": isotropic("W", s_w, d), "M": isotropic("M", s_m, d), "S": isotropic("S", s_s, d)}
    for m in SCALE_EXPONENTS:
        s = 10.0 ** (m / 8)
        if any(np.isclose(s, f.s) for f in pool.values()):
            continue
        name = f"I{s:.3g}"
        pool[name] = isotropic(name, s, d)
    for i, v in enumerate(pool_directions(d), start=1):
        for eps in EPSILONS:
            name = f"V{i}e{eps:g}"
            pool[name] = FamilySpec(name, s_s, tuple(1.0 + eps * v))
    for j in range(d):
        for low in CONCENTRATION_LOWS:
            w = np.full(d, low)
            w[j] = d - low * (d - 1)
            name = f"D{j + 1}_{low:g}"
            pool[name] = FamilySpec(name, s_s, tuple(w))
    return pool
