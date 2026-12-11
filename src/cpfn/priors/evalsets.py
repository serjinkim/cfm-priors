"""Build frozen evaluation sets with exact references (NumPy only).
Usage: python scripts/make_evalsets.py OUT_DIR [N=20000]
Each file stores raw padded data (float32), n, tau, K, the target's Bayes estimator fQ, and for every
training weight a: fP_a (exact Bayes for P_a), fG_a (best outcome-affine comparator), logodds_a; plus the
family experts f0, f1 and, for confounding sets, a grid of single-Gaussian estimators for s_hat."""
import os, sys, json
import numpy as np
from scipy.special import logit
from cpfn import ConfoundingSpec, EffectSpec, sample_confounding, sample_effect, bayes

SGRID = np.exp(np.linspace(np.log(0.03), np.log(3.0), 41))
ALPHAS_C = (0.0, 0.05, 0.5, 1.0); ALPHAS_E = (0.0, 0.05, 0.5)


def build_confounding(s0, qalpha, N, seed):
    spec = ConfoundingSpec(s0=s0); D = sample_confounding(spec, qalpha, N, np.random.default_rng(seed), keep_raw=True)
    E = dict(raw=D['raw'], n=D['n'], tau=D['tau'], K=D['K'], d=spec.d, n_max=spec.n_max, sgrid=SGRID)
    E['fQ'] = bayes.confounding_mixture(D, spec, qalpha)['f']
    for a in ALPHAS_C:
        m = bayes.confounding_mixture(D, spec, a)
        E[f'fP_{a:g}'] = m['f']; E[f'fG_{a:g}'] = bayes.comparator(D, spec, a)
        if 0 < a < 1:
            E[f'logodds_{a:g}'] = logit(a) + m['logbf']
    E['f0'], E['f1'] = m['f0'], m['f1']
    E['fgrid'] = np.stack([bayes.gaussian_estimator(D, spec, s)[0] for s in SGRID], 1)
    return E


def build_effect(s, mu, qalpha, N, seed):
    spec = EffectSpec(s=s, mu=mu); D = sample_effect(spec, qalpha, N, np.random.default_rng(seed), keep_raw=True)
    E = dict(raw=D['raw'], n=D['n'], tau=D['tau'], K=D['K'], d=spec.d, n_max=spec.n_max)
    E['fQ'] = bayes.effect_mixture(D, spec, qalpha)['f']
    for a in ALPHAS_E:
        m = bayes.effect_mixture(D, spec, a)
        E[f'fP_{a:g}'] = m['f']; E[f'fG_{a:g}'] = bayes.effect_comparator(D, spec, a)
        if 0 < a < 1:
            E[f'logodds_{a:g}'] = logit(a) + m['logbf']
    E['f0'], E['f1'] = m['f0'], m['f1']
    return E

