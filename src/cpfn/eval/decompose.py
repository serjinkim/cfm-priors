"""Four-term evaluation-risk decomposition and diagnostics (prediction space)."""

import itertools

import numpy as np


def _mse(x):
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


def decomposition(f_theta, f_P, f_Q, tau):
    """R_Q(f_theta) = BR + M + A + I, all estimated on the same evaluation datasets.

    Returns dict of (mean, s.e.) pairs plus the orthogonality term 2(f_theta - f_Q)(f_Q - tau),
    whose expectation is zero; |orth| > 3 s.e. signals an error in the exact reference f_Q."""
    out = {}
    out["risk"] = _mse((f_theta - tau) ** 2)
    out["bayes_risk"] = _mse((f_Q - tau) ** 2)
    out["M"] = _mse((f_P - f_Q) ** 2)
    out["A"] = _mse((f_theta - f_P) ** 2)
    out["I"] = _mse(2 * (f_theta - f_P) * (f_P - f_Q))
    out["orth"] = _mse(2 * (f_theta - f_Q) * (f_Q - tau))
    BR = out["bayes_risk"][0]
    out["normalized"] = {k: out[k][0] / BR for k in ("M", "A", "I")}
    out["orth_ok"] = abs(out["orth"][0]) <= 3 * out["orth"][1]
    return out


def gating_gain(f_theta, f_P, f_G, min_den=None):
    """Gamma = 1 - E(f_theta - f_P)^2 / E(f_G - f_P)^2 on datasets from the training prior.
    Gamma > 0 means f_theta beats every estimator affine in the outcomes. Returns nan if the
    comparator gap is below min_den (to avoid a small denominator)."""
    den = np.mean((f_G - f_P) ** 2)
    if min_den is not None and den < min_den:
        return float("nan")
    return float(1 - np.mean((f_theta - f_P) ** 2) / den)


def effective_adjustment(f, f_grid, s_grid):
    """s_hat = argmin_s E(f - f_{G(s)})^2 over a grid of single-Gaussian estimators
    (f_grid: (N, len(s_grid))), refined by a parabola in log s around the grid minimum."""
    err = np.mean((f[:, None] - f_grid) ** 2, axis=0)
    j = int(np.argmin(err))
    if 0 < j < len(s_grid) - 1:
        x = np.log(s_grid[j - 1 : j + 2])
        y = err[j - 1 : j + 2]
        a, b, _ = np.polyfit(x, y, 2)
        if a > 0:
            return float(np.exp(np.clip(-b / (2 * a), x[0], x[2])))
    return float(s_grid[j])


def projected_gate_curve(f, f0, f1, logodds, edges):
    """Within bins of the exact posterior log-odds, the least-squares slope of (f - f0) on (f1 - f0).
    Stable where the experts agree (they get little weight). Returns (centres, w_hat, exact w, counts),
    where exact w = sum(w d^2) / sum(d^2) is the same d^2-weighted projection applied to the exact
    gate w, so the exact Bayes estimator gives w_hat = exact w in every bin. Bins with fewer than 20
    tasks or with sum(d^2) = 0 are skipped."""
    d = f1 - f0
    centres, wh, wb, cnt = [], [], [], []
    w = 1 / (1 + np.exp(-logodds))
    for lo, hi in itertools.pairwise(edges):
        m = (logodds >= lo) & (logodds < hi)
        den = np.sum(d[m] ** 2)
        if m.sum() < 20 or den == 0:
            continue
        centres.append((lo + hi) / 2)
        cnt.append(int(m.sum()))
        wh.append(float(np.sum((f[m] - f0[m]) * d[m]) / den))
        wb.append(float(np.sum(w[m] * d[m] ** 2) / den))
    return np.array(centres), np.array(wh), np.array(wb), np.array(cnt)
