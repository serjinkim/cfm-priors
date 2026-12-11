"""Unit tests for the exact evaluator (go/no-go criterion G1). Run: python -m unittest -v"""
import unittest
import numpy as np
from scipy.stats import multivariate_normal as mvn
import sys, os
from cpfn import ConfoundingSpec, EffectSpec, sample_confounding, sample_effect, bayes, decompose


def dense_posterior(X, T, Y, spec, s_beta):
    """Independent n x n implementation: E[tau | D] = s_tau^2 T' Sigma^{-1} Y, log N(Y; 0, Sigma)."""
    S = spec.sig_Y ** 2 * np.eye(len(Y)) + spec.s_tau ** 2 * np.outer(T, T) + s_beta ** 2 * X @ X.T
    return spec.s_tau ** 2 * T @ np.linalg.solve(S, Y), mvn.logpdf(Y, np.zeros(len(Y)), S)


def affine_coef(X, T, spec, s_beta):
    S = spec.sig_Y ** 2 * np.eye(len(T)) + spec.s_tau ** 2 * np.outer(T, T) + s_beta ** 2 * X @ X.T
    return spec.s_tau ** 2 * np.linalg.solve(S, T)


def stats_of(X, T, Y):
    Z = np.column_stack([T, X])
    return dict(ZZ=(Z.T @ Z)[None], ZY=(Z.T @ Y)[None], YY=np.array([Y @ Y]), n=np.array([len(Y)]))


class TestEvaluator(unittest.TestCase):
    def test_sufficient_statistics_match_dense_formula(self):
        rng = np.random.default_rng(0); spec = ConfoundingSpec(s0=0.3)
        D = sample_confounding(spec, 0.5, 200, rng, keep_raw=True)
        for s in (spec.s0, spec.s1):
            f, l = bayes.gaussian_estimator(D, spec, s)
            for i in range(0, 200, 13):
                n = D['n'][i]; R = D['raw'][i, :n].astype(float)
                # raw is float32; recompute stats from raw for an exact comparison
                st = stats_of(R[:, :spec.d], R[:, spec.d], R[:, spec.d + 1])
                fi, li = bayes.gaussian_estimator(st, spec, s)
                fd, ld = dense_posterior(R[:, :spec.d], R[:, spec.d], R[:, spec.d + 1], spec, s)
                self.assertLess(abs(fi[0] - fd), 1e-10); self.assertLess(abs(li[0] - ld), 1e-8)

    def test_effect_reduction_is_exact(self):
        rng = np.random.default_rng(1); spec = EffectSpec(s=0.2, mu=0.5)
        D = sample_effect(spec, 0.3, 300, rng)
        m = bayes.effect_mixture(D, spec, 0.3)
        f0, l0 = bayes.effect_family_full(D, spec, 0); f1, l1 = bayes.effect_family_full(D, spec, 1)
        w = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + l1 - l0)))
        self.assertLess(np.max(np.abs(m['f'] - ((1 - w) * f0 + w * f1))), 1e-10)
        self.assertLess(np.max(np.abs(m['w'] - w)), 1e-10)

    def _regression_check(self, spec, alpha, seed, g_scale=None):
        rng = np.random.default_rng(seed); n, d, N = 12, spec.d, 300_000
        X = rng.normal(size=(n, d)); g = rng.normal(size=d) * (spec.s_gamma0 if g_scale is None else g_scale)
        T = X @ g + spec.sig_T * rng.normal(size=n)
        pi = bayes.design_posterior(stats_of(X, T, np.zeros(n)), spec, alpha)[0]
        K = rng.random(N) < pi; sb = np.where(K, spec.s1, spec.s0)
        tau = rng.normal(0, spec.s_tau, N)
        Y = tau[:, None] * T[None] + (rng.normal(size=(N, d)) * sb[:, None]) @ X.T + spec.sig_Y * rng.normal(size=(N, n))
        coef = np.linalg.lstsq(Y, tau, rcond=None)[0]
        sbar = np.sqrt((1 - pi) * spec.s0 ** 2 + pi * spec.s1 ** 2)
        a = affine_coef(X, T, spec, sbar)
        se = np.std(tau - Y @ coef) * np.sqrt(np.diag(np.linalg.inv(Y.T @ Y)))   # OLS coefficient s.e.
        return np.max(np.abs(coef - a) / se), pi

    def _regression_check_blind(self, spec, alpha, seed, g_scale):
        rng = np.random.default_rng(seed); n, d, N = 12, spec.d, 300_000
        X = rng.normal(size=(n, d)); g = rng.normal(size=d) * g_scale
        T = X @ g + spec.sig_T * rng.normal(size=n)
        pi = bayes.design_posterior(stats_of(X, T, np.zeros(n)), spec, alpha)[0]
        K = rng.random(N) < pi; sb = np.where(K, spec.s1, spec.s0); tau = rng.normal(0, spec.s_tau, N)
        Y = tau[:, None] * T[None] + (rng.normal(size=(N, d)) * sb[:, None]) @ X.T + spec.sig_Y * rng.normal(size=(N, n))
        coef = np.linalg.lstsq(Y, tau, rcond=None)[0]
        a = affine_coef(X, T, spec, np.sqrt((1 - alpha) * spec.s0 ** 2 + alpha * spec.s1 ** 2))
        se = np.std(tau - Y @ coef) * np.sqrt(np.diag(np.linalg.inv(Y.T @ Y)))
        return np.max(np.abs(coef - a) / se)

    def test_proposition2_design_independent(self):
        z, pi = self._regression_check(ConfoundingSpec(s0=0.2), 0.3, 2)
        self.assertAlmostEqual(pi, 0.3); self.assertLess(z, 5.0)

    def test_proposition2_design_dependent_extension(self):
        spec = ConfoundingSpec(s0=0.2, s_gamma0=0.3, s_gamma1=2.0)
        z, pi = self._regression_check(spec, 0.3, 3, g_scale=2.0)   # design drawn from family 1
        self.assertGreater(abs(pi - 0.3), 0.3)                        # the design is informative about K
        self.assertLess(z, 5.0)
        # the design-blind comparator (sbar from alpha) must be rejected by the same regression
        z_blind = self._regression_check_blind(spec, 0.3, 3, g_scale=2.0)
        self.assertGreater(z_blind, 10.0)

    def test_design_posterior_is_calibrated(self):
        rng = np.random.default_rng(4); spec = ConfoundingSpec(s_gamma0=0.7, s_gamma1=1.5, n_min=10, n_max=20)
        D = sample_confounding(spec, 0.5, 20_000, rng)
        pi = bayes.design_posterior(D, spec, 0.5)
        for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
            m = (pi >= lo) & (pi < hi)
            if m.sum() < 200: continue
            p = pi[m].mean(); se = np.sqrt(p * (1 - p) / m.sum())
            self.assertLess(abs(D['K'][m].mean() - p), 4 * se + 1e-3)

    def test_mixture_posterior_is_calibrated(self):
        rng = np.random.default_rng(5); spec = ConfoundingSpec(s0=0.5, n_min=10, n_max=30)
        D = sample_confounding(spec, 0.5, 20_000, rng); w = bayes.confounding_mixture(D, spec, 0.5)['w']
        for lo, hi in [(0, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)]:
            m = (w >= lo) & (w < hi)
            if m.sum() < 200: continue
            p = w[m].mean(); se = np.sqrt(p * (1 - p) / m.sum())
            self.assertLess(abs(D['K'][m].mean() - p), 4 * se + 1e-3)

    def test_decomposition_identity_and_orthogonality(self):
        rng = np.random.default_rng(6); spec = ConfoundingSpec(s0=0.3)
        D = sample_confounding(spec, 1.0, 20_000, rng)                     # Q = P_1
        fQ = bayes.confounding_mixture(D, spec, 1.0)['f']; fP = bayes.confounding_mixture(D, spec, 0.05)['f']
        fT = bayes.comparator(D, spec, 0.05)                                 # stand-in for a network
        r = decompose.decomposition(fT, fP, fQ, D['tau'])
        total = r['bayes_risk'][0] + r['M'][0] + r['A'][0] + r['I'][0] + r['orth'][0]
        self.assertLess(abs(r['risk'][0] - total), 1e-12)
        self.assertTrue(r['orth_ok'])

    def test_bhattacharyya_matches_dense(self):
        rng = np.random.default_rng(7); spec = ConfoundingSpec(s0=0.3)
        D = sample_confounding(spec, 0.5, 30, rng, keep_raw=True); bc = bayes.bhattacharyya_design(D, spec)
        for i in range(0, 30, 7):
            n = D['n'][i]; R = D['raw'][i, :n].astype(float); X, T = R[:, :spec.d], R[:, spec.d]
            st = stats_of(X, T, R[:, spec.d + 1]); bci = bayes.bhattacharyya_design(st, spec)[0]
            A = spec.sig_Y ** 2 * np.eye(n) + spec.s_tau ** 2 * np.outer(T, T)
            S0 = A + spec.s0 ** 2 * X @ X.T; S1 = A + spec.s1 ** 2 * X @ X.T
            ld = lambda M: np.linalg.slogdet(M)[1]
            dense = np.exp(0.25 * ld(S0) + 0.25 * ld(S1) - 0.5 * ld((S0 + S1) / 2))
            self.assertLess(abs(bci - dense), 1e-10)

    def test_label_error_below_half_bhattacharyya(self):
        rng = np.random.default_rng(8); spec = ConfoundingSpec(s0=0.3, n_min=10, n_max=40)
        D = sample_confounding(spec, 0.5, 4000, rng)
        eps = bayes.label_bayes_error(bayes.confounding_mixture(D, spec, 0.5)['w'])
        self.assertLessEqual(eps, 0.5 * bayes.bhattacharyya_design(D, spec).mean() + 0.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)
