"""Exact checks of B0's columns (cpfn.eval.bayes_map, scripts/b0_map.py).

Small in-memory sets only. Every expected value below is recomputed from the sets with an
independent implementation (softmax over the log marginal likelihoods, the beta-prior
densities, the distance formulas, the bootstrap streams), not through bayes_map's helpers.

1. At K = 2 and 3, every column a B1 feature or a bound reads (label_err, label_floor,
   lemma_ub, lemma_lb, bc_data, label_bound, novelty_bh, novelty_skl, spread_S_bh,
   spread_Pp_bh) equals its formula to 1e-12, with families for which the posterior of S's
   first family differs from j's. The row does not depend on the order of S.
2. Prop. 3(c), P7: at K = 1 B0's beta-known floor code equals the closed form for
   (W, S), (M, S), (W, M) within Monte Carlo error.
3. Stage b's CIs: for S of size 1 and 2, the dPp and dQj draws built by hand from the
   resample streams [ANALYSIS_TAG, B0_WORD, seed, pool index + 1], one matrix per family set
   shared by S and P', give subsets_table's and pairs_ci's limits to 1e-12.
4. A non-finite value fails: in a loaded set, in a row, and in the scripts' residual
   guard (max(0, nan) = 0 would let a NaN pass).
5. The columns that judge P3 to P6 "up to noise": the SEs and z of dB - lemma, the SEs of
   dB_Pp, dB_Qj, dB_S and label_err, A4_j = E_j[a^4], C3's upper bound, and
   C4's lower bound.
"""

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from cpfn.eval import bayes_map
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool
from cpfn.utils import rng as rng_streams

REPO = Path(__file__).resolve().parents[1]
FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237")
RTOL, ATOL = 1e-12, 1e-15

# K = 2 and 3 pairs. The posteriors of S's first family and of j differ on every set, so a
# floor or error read from the wrong column changes.
PAIRS = [
    (("S", "D1_0.2"), "I0.237"),
    (("D1_0.2", "I0.237"), "S"),
    (("V2e0.4", "D1_0.2", "I0.237"), "S"),
    (("S", "I0.237", "V2e0.4"), "D1_0.2"),
]


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 800).items() if x in keep}
        for k in FAMS
    }


# Independent implementation ------------------------------------------------------------


def _softmax(lp):
    lp = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def _lse(lp):
    m = lp.max(axis=1)
    return m + np.log(np.exp(lp - m[:, None]).sum(axis=1))


def _log_normal(beta, var):
    return np.sum(-0.5 * beta**2 / var - 0.5 * np.log(2 * np.pi * var), axis=1)


def _bh(a, b):
    va, vb = a.beta_var, b.beta_var
    return 0.5 * np.sum(np.log((va + vb) / 2)) - 0.25 * np.sum(np.log(va) + np.log(vb))


def _skl(a, b):
    va, vb = a.beta_var, b.beta_var
    return 0.5 * np.sum(va / vb + vb / va - 2)


def _spread(pool, names):
    pairs = list(combinations(names, 2))
    return float(np.mean([_bh(pool[a], pool[b]) for a, b in pairs])) if pairs else 0.0


def _on_set(E, pool, S, j):
    """Per-task f_S, f_P', f_j, pi on one set, uniform weights (they cancel in the softmax)."""
    names = list(pool)
    cS = [names.index(k) for k in S]
    cP = cS + [names.index(j)]
    pS = _softmax(E["logm"][:, cS])
    pP = _softmax(E["logm"][:, cP])
    return {
        "f_S": np.sum(pS * E["f"][:, cS], axis=1),
        "f_Pp": np.sum(pP * E["f"][:, cP], axis=1),
        "f_j": E["f"][:, cP[-1]],
        "pi": pP[:, -1],
        "lS": _lse(E["logm"][:, cS]) - np.log(len(S)),
        "lj": E["logm"][:, cP[-1]],
    }


def _expected(sets, pool, S, j):
    S = tuple(S)
    Pp = S + (j,)
    w = 1.0 / len(Pp)
    T = {k: _on_set(sets[k], pool, S, j) for k in Pp}
    eps, eps_b, bc, d, c3, N = {}, {}, {}, {}, {}, {}
    for k, t in T.items():
        tau = sets[k]["tau"]
        N[k] = len(tau)
        eps[k] = np.minimum(t["pi"], 1 - t["pi"])
        lb = np.stack([_log_normal(sets[k]["beta"], pool[x].beta_var) for x in Pp], axis=1)
        pb = _softmax(lb)[:, -1]
        eps_b[k] = np.mean(np.minimum(pb, 1 - pb))
        half = 0.5 * (t["lS"] - t["lj"]) if k == j else 0.5 * (t["lj"] - t["lS"])
        bc[k] = np.mean(np.exp(half))
        d[k] = (t["f_S"] - tau) ** 2 - (t["f_Pp"] - tau) ** 2
        a = t["f_S"] - t["f_j"]
        c3[k] = np.mean(eps[k] * a**2)
    tj = T[j]
    a = tj["f_S"] - tj["f_j"]
    pi = tj["pi"]
    U, A4 = np.mean(a**2), np.mean(a**4)
    label_err = w * sum(np.mean(e) for e in eps.values())
    bc_data = 0.5 * np.mean([bc[k] for k in S]) + 0.5 * bc[j]
    lab = math.sqrt(w * (1 - w))
    out = {
        "label_err": label_err,
        "label_floor": w * sum(eps_b.values()),
        "lemma_ub": w * U,
        "lemma_lb": w * U - math.sqrt(w * label_err) * math.sqrt(A4),
        "bc_data": bc_data,
        "label_bound": lab * bc_data,
        "novelty_bh": min(_bh(pool[j], pool[k]) for k in S),
        "novelty_skl": min(_skl(pool[j], pool[k]) for k in S),
        "spread_S_bh": _spread(pool, S),
        "spread_Pp_bh": _spread(pool, Pp),
        "U_j": U,
        # the noise columns
        "A4_j": A4,
        "c3_ub": w * sum(c3.values()),
        "label_lb": 0.5 * (1 - math.sqrt(max(0.0, 1 - 4 * w * (1 - w) * bc_data**2))),
        "label_err_se": math.sqrt(sum(w**2 * np.var(eps[k]) / N[k] for k in Pp)),
        "dB_Pp_se": math.sqrt(sum(w**2 * np.var(d[k]) / N[k] for k in Pp)),
        "dB_Qj_se": math.sqrt(np.var(d[j]) / N[j]),
        "dB_S_se": math.sqrt(sum(w**2 * np.var(d[k]) / N[k] for k in S)),
    }
    rest = sum(w**2 * np.var(d[k]) / N[k] for k in S)
    out["lemma_gain_se"] = math.sqrt(w**2 * np.var(d[j] - pi * a**2) / N[j] + rest)
    out["lemma_Qj_se"] = math.sqrt(np.var(d[j] - (2 * pi - pi**2) * a**2) / N[j])
    out["lemma_S_se"] = math.sqrt(w**2 * np.var(pi * (1 - pi) * a**2) / N[j] + rest)
    out["_diff"] = {
        "gain": w * sum(np.mean(d[k]) for k in Pp) - w * np.mean(pi * a**2),
        "Qj": np.mean(d[j]) - np.mean((2 * pi - pi**2) * a**2),
        "S": w * sum(np.mean(d[k]) for k in S) + w * np.mean(pi * (1 - pi) * a**2),
    }
    return out


# 1. K = 2 and 3, exactly -----------------------------------------------------------------

FEATURE_COLS = ("label_err", "label_floor", "lemma_ub", "lemma_lb", "bc_data", "label_bound",
            "novelty_bh", "novelty_skl", "spread_S_bh", "spread_Pp_bh", "U_j")  # fmt: skip


@pytest.mark.parametrize("S, j", PAIRS)
def test_feature_and_bound_columns_equal_their_formulas_at_k2_and_k3(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    want = _expected(sets, pool, S, j)
    for c in FEATURE_COLS:
        assert row[c] == pytest.approx(want[c], rel=RTOL, abs=ATOL), c
    # plausible wrong implementations differ by far more than 1e-12 here: the floor of S's first
    # family, the error of j's set alone, and sqrt(eps) in place of sqrt(alpha'_j eps)
    first = {}
    for k in S + (j,):
        lb = np.stack([_log_normal(sets[k]["beta"], pool[x].beta_var) for x in S + (j,)], axis=1)
        p0 = _softmax(lb)[:, 0]
        first[k] = np.mean(np.minimum(p0, 1 - p0))
    assert abs(np.mean(list(first.values())) - want["label_floor"]) > 1e-4
    pi_j = _on_set(sets[j], pool, S, j)["pi"]
    assert abs(np.mean(np.minimum(pi_j, 1 - pi_j)) - want["label_err"]) > 1e-4


@pytest.mark.parametrize("S, j", PAIRS)
def test_row_does_not_depend_on_the_order_of_S(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    for perm in (S[::-1], S[1:] + S[:1]):
        other = bayes_map.pair_row(sets, pool, perm, j)
        assert set(other) == set(row)
        for c, v in row.items():
            if c in ("S", "lemma_resid"):
                continue
            if isinstance(v, float):
                assert other[c] == pytest.approx(v, rel=1e-10, abs=1e-14), (perm, c)
            else:
                assert other[c] == v, (perm, c)


# 2. P7: the beta-known floor against Prop. 3(c) at K = 1 -------------------------------------


def _closed_form_floor(sk, sj, d):
    """Prop. 3(c): isotropic pair, s_k < s_j, uniform weights."""
    r = 2 * d * math.log(sj / sk) / (1 / sk**2 - 1 / sj**2)
    return 0.5 * (sps.chi2.sf(r / sk**2, d) + sps.chi2.cdf(r / sj**2, d))


@pytest.mark.parametrize("k, j", [("W", "S"), ("M", "S"), ("W", "M")])
def test_beta_known_floor_equals_the_closed_form_at_k1(pool, k, j):
    n = 400_000
    d = len(pool[k].w)
    rng = np.random.default_rng(20261122)
    errs = []
    for fam in (k, j):
        beta = rng.normal(size=(n, d)) * np.sqrt(pool[fam].beta_var)
        p = bayes_map._beta_posterior_j(beta, pool, (k, j))
        errs.append(np.minimum(p, 1 - p))
    est = 0.5 * (errs[0].mean() + errs[1].mean())
    se = 0.5 * math.sqrt(errs[0].var() / n + errs[1].var() / n)
    want = _closed_form_floor(pool[k].s, pool[j].s, d)
    assert abs(est - want) <= 5 * se, (est, want, se)


# 3. Stage b's CIs from the shared resample matrices -----------------------------------------


def _counts_by_hand(N, n_boot, seed, index):
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, bayes_map.B0_WORD, seed, index + 1)
    return np.stack([np.bincount(rng.integers(N, size=N), minlength=N) for _ in range(n_boot)])


def _ci_by_hand(sets, pool, S, j, n_boot, seed):
    names = list(pool)
    Pp = tuple(k for k in FAMS if k in S or k == j)
    w = 1.0 / len(Pp)
    boot = {}
    for k in Pp:
        E = sets[k]
        N = len(E["tau"])
        C = _counts_by_hand(N, n_boot, seed, names.index(k)).astype(float)
        for P in (tuple(S), Pp):
            cols = [names.index(x) for x in P]
            f = np.sum(_softmax(E["logm"][:, cols]) * E["f"][:, cols], axis=1)
            boot[(P, k)] = C @ ((f - E["tau"]) ** 2) / N  # one matrix per set: S and P' paired
    dPp = sum(w * (boot[(tuple(S), k)] - boot[(Pp, k)]) for k in Pp)
    dQj = boot[(tuple(S), j)] - boot[(Pp, j)]
    q = (1 - bayes_map.LEVEL) / 2
    return {
        "dB_Pp_lo": np.quantile(dPp, q), "dB_Pp_hi": np.quantile(dPp, 1 - q),
        "dB_Qj_lo": np.quantile(dQj, q), "dB_Qj_hi": np.quantile(dQj, 1 - q),
        "Pp": Pp,
    }  # fmt: skip


def test_stage_b_cis_are_the_paired_draws_built_by_hand(sets, pool):
    small = {k: {x: v[:200] for x, v in sets[k].items()} for k in FAMS}
    n_boot, seed = 60, 4
    table = bayes_map.subsets_table(small, pool, FAMS, kmax=2, n_boot=n_boot, seed=seed)
    by = {(r["S"], r["j"]): r for r in table}
    pick = [(("S",), "D1_0.2"), (("I0.237",), "S"), (("V2e0.4",), "I0.237"),
            (("S", "D1_0.2"), "V2e0.4"), (("V2e0.4", "I0.237"), "S")]  # fmt: skip
    hand = {p: _ci_by_hand(small, pool, *p, n_boot, seed) for p in pick}
    lims = ("dB_Pp_lo", "dB_Pp_hi", "dB_Qj_lo", "dB_Qj_hi")
    for (S, j), h in hand.items():
        r = by[("+".join(S), j)]
        for c in lims:
            assert r[c] == pytest.approx(h[c], rel=RTOL, abs=ATOL), (S, j, c)
    pairs = [{"S": list(S), "j": j, "Pp": list(hand[(S, j)]["Pp"])} for S, j in pick]
    ci = bayes_map.pairs_ci(small, pool, pairs, n_boot=n_boot, seed=seed)
    for c_row, (S, j) in zip(ci, pick):
        for c in lims:
            assert c_row[c] == pytest.approx(hand[(S, j)][c], rel=RTOL, abs=ATOL), (S, j, c)
    # a set's matrix is not another set's: shifting the stream changes the limits
    shifted = _counts_by_hand(200, n_boot, seed + 1, list(pool).index("S"))
    assert not np.array_equal(shifted, _counts_by_hand(200, n_boot, seed, list(pool).index("S")))


# 4. Non-finite values fail ------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("key", ["f", "logm", "tau", "beta"])
def test_pair_row_refuses_a_non_finite_value(sets, pool, key):
    S, j = ("S", "D1_0.2"), "I0.237"
    bad = {k: dict(v) for k, v in sets.items()}
    arr = bad["D1_0.2"][key].copy()
    if arr.ndim == 2:
        col = list(pool).index("I0.237") if key in ("f", "logm") else 0
        arr[3, col] = np.nan
    else:
        arr[3] = np.nan
    bad["D1_0.2"][key] = arr
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map.pair_row(bad, pool, S, j)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_pairs_ci_refuses_a_non_finite_value(sets, pool):
    small = {k: {x: v[:100].copy() for x, v in sets[k].items()} for k in FAMS}
    small["S"]["f"][5, list(pool).index("S")] = np.inf
    pairs = [{"S": ["S"], "j": "D1_0.2", "Pp": ["S", "D1_0.2"]}]
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map.pairs_ci(small, pool, pairs, n_boot=20, seed=0)


def _script():
    spec = importlib.util.spec_from_file_location("b0_map_script", REPO / "scripts" / "b0_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_residual_guard_fails_on_nan(tmp_path):
    mod = _script()
    with pytest.raises(SystemExit):
        mod.check_resid(float("nan"))
    with pytest.raises(SystemExit):
        mod.check_resid(1e-9)
    mod.check_resid(1e-14)  # passes
    rows = [{"K": 1, "lemma_resid": 1e-15, "point_measurable": True},
            {"K": 1, "lemma_resid": float("nan"), "point_measurable": False},
            {"K": 1, "lemma_resid": 2e-15, "point_measurable": False}]  # fmt: skip
    n, resid, by_K = mod.stream_table(iter(rows), tmp_path / "t.csv.gz", kmax=1)
    assert (
        n == 3 and math.isnan(resid) and by_K == {"1": [1, 3]}
    )  # a NaN is not swallowed by max(0, nan)


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True)  # fmt: skip


def test_load_sets_refuses_a_set_with_a_non_finite_value(tmp_path):
    root = tmp_path
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 30)
    assert r.returncode == 0, r.stderr
    # --allow-dirty: the pool builder refuses a dirty tree, and the test must
    # not depend on the checkout's state
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "sets", 30, "--pool", "--allow-dirty",
             "--families", "S,D1_0.2", "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    sets_dir = root / "sets"
    bayes_map.load_sets(sets_dir)  # clean sets load
    bad = root / "bad"
    shutil.copytree(sets_dir, bad)
    man = json.loads((bad / "pool_manifest.json").read_text())
    entry = next(e for e in man["sets"] if e["family"] == "D1_0.2")
    path = bad / entry["file"]
    with np.load(path) as E:
        arrays = {k: E[k] for k in E.files}
    arrays["logm"] = arrays["logm"].copy()
    arrays["logm"][2, 0] = np.nan
    np.savez_compressed(path, **arrays)
    from cpfn.utils.run_meta import sha256_file

    entry["sha256"] = sha256_file(path)  # the manifest matches: only the value is bad
    (bad / "pool_manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map.load_sets(bad)


# 5. The noise columns ------------------------------------------------------------------------

NOISE_COLS = ("A4_j", "c3_ub", "label_lb", "label_err_se", "dB_Pp_se", "dB_Qj_se", "dB_S_se",
            "lemma_gain_se", "lemma_Qj_se", "lemma_S_se")  # fmt: skip


@pytest.mark.parametrize("S, j", [(("S",), "V2e0.4"), (("I0.237",), "S")] + PAIRS)
def test_noise_columns_equal_their_formulas(sets, pool, S, j):
    row = bayes_map.pair_row(sets, pool, S, j)
    want = _expected(sets, pool, S, j)
    for c in NOISE_COLS:
        assert row[c] == pytest.approx(want[c], rel=1e-10, abs=ATOL), c
    for name in ("gain", "Qj", "S"):
        diff = want["_diff"][name]
        z = diff / want[f"lemma_{name}_se"]
        assert row[f"lemma_{name}_z"] == pytest.approx(z, rel=1e-8, abs=1e-10), name
    # the bounds the columns stand for
    assert row["label_lb"] <= row["label_bound"]
    assert -row["lemma_S"] <= row["c3_ub"] + 5 * row["lemma_S_se"] + 5 * row["dB_S_se"]
    assert row["A4_j"] >= row["U_j"] ** 2  # Jensen


def test_stage_a_residuals_are_within_a_few_standard_errors(sets, pool):
    """P3 as a statistical check on the new columns: on the sets' K = 1 pairs, |z| <= 5."""
    rows = bayes_map.pairs_table(sets, pool)
    for r in rows:
        for name in ("gain", "Qj", "S"):
            assert abs(r[f"lemma_{name}_z"]) <= 5.0, (r["S"], r["j"], name)


# 6. A degenerate z is a flag, not an abort ---------------------------------------------------


def test_degenerate_z_is_a_signed_infinity_not_nan():
    # se == 0 with a nonzero difference: flagged as +-inf so one row cannot abort stage b
    assert bayes_map._z(1e-3, 0.0) == math.inf
    assert bayes_map._z(-1e-3, 0.0) == -math.inf
    assert bayes_map._z(0.0, 0.0) == 0.0
    assert bayes_map._z(2.0, 4.0) == 0.5


def test_finite_check_lets_an_infinite_z_through_but_not_a_nan():
    bayes_map._check_finite({"lemma_gain_z": math.inf, "lemma_S_z": -math.inf}, "row")
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map._check_finite({"lemma_gain_z": float("nan")}, "row")
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map._check_finite({"dB_Pp": math.inf}, "row")
    with pytest.raises(ValueError, match="non-finite"):
        bayes_map._check_finite({"lemma_gain_se": math.inf}, "row")


# 7. Stage a's noise check: apparent violations counted in SE units ---------------------------


def _nrow(**kw):
    base = {"dB_Pp": 1.0, "lemma_ub": 2.0, "lemma_lb": 0.5, "dB_Pp_se": 0.1, "dB_S": -1.0,
            "dB_S_se": 0.1, "label_err": 0.2, "label_lb": 0.1, "label_bound": 0.3,
            "label_floor": 0.05, "label_err_se": 0.01, "lemma_gain_z": 0.0, "lemma_Qj_z": 0.0,
            "lemma_S_z": 0.0}  # fmt: skip
    return {**base, **kw}


def test_noise_check_counts_raw_and_se_scaled_violations():
    rows = [
        _nrow(),                                   # no violation anywhere
        _nrow(dB_Pp=2.2),                          # above lemma_ub by 2 SE
        _nrow(dB_Pp=2.4),                          # above lemma_ub by 4 SE
        _nrow(lemma_lb=1.6),                       # lb above dB_Pp by 6 SE
        _nrow(dB_S=0.35),                          # dB_S above 0 by 3.5 SE
        _nrow(label_err=0.04),                     # below label_lb by 6 SE, the floor by 1
        _nrow(label_err=0.32, lemma_gain_z=-5.5),  # above label_bound by 2 SE; |z| > 5
        _nrow(lemma_Qj_z=3.2, lemma_S_z=math.inf), # |z| > 3; an infinite z counts as > 5
    ]  # fmt: skip
    out = bayes_map.noise_check(rows)
    assert out["pairs"] == 8
    assert out["dB_Pp_above_lemma_ub"] == {"se": "dB_Pp_se", "raw": 2, "over_3se": 1,
                                           "over_5se": 0}  # fmt: skip
    assert out["lemma_lb_above_dB_Pp"] == {"se": "dB_Pp_se", "raw": 1, "over_3se": 1,
                                           "over_5se": 1}  # fmt: skip
    assert out["dB_S_above_0"] == {"se": "dB_S_se", "raw": 1, "over_3se": 1, "over_5se": 0}
    assert out["label_err_below_label_lb"] == {"se": "label_err_se", "raw": 1, "over_3se": 1,
                                               "over_5se": 1}  # fmt: skip
    assert out["label_err_above_label_bound"] == {"se": "label_err_se", "raw": 1,
                                                  "over_3se": 0, "over_5se": 0}  # fmt: skip
    assert out["label_err_below_label_floor"] == {"se": "label_err_se", "raw": 1,
                                                  "over_3se": 0, "over_5se": 0}  # fmt: skip
    assert out["lemma_gain_z"] == {"over_3": 1, "over_5": 1, "max_abs": 5.5}
    assert out["lemma_Qj_z"] == {"over_3": 1, "over_5": 0, "max_abs": 3.2}
    assert out["lemma_S_z"] == {"over_3": 1, "over_5": 1, "max_abs": math.inf}
    json.dumps(out)  # goes into summary.json


def test_noise_check_on_real_rows_matches_its_columns(sets, pool):
    rows = bayes_map.pairs_table(sets, pool)
    out = bayes_map.noise_check(rows)
    raw = sum(r["dB_Pp"] > r["lemma_ub"] for r in rows)
    assert out["pairs"] == len(rows) and out["dB_Pp_above_lemma_ub"]["raw"] == raw
    zmax = max(abs(r["lemma_gain_z"]) for r in rows)
    assert out["lemma_gain_z"]["max_abs"] == pytest.approx(zmax)


def test_stage_a_summary_carries_the_noise_check():
    src = (REPO / "scripts" / "b0_map.py").read_text()
    assert 'summary["noise_check"] = bayes_map.noise_check(rows)' in src
