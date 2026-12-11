"""analysis/explore/b0.py: the exploratory B0 analyses.

Synthetic tests check that the fit machinery recovers planted effects; the box, hull, Loewner and
isotropic-only counts come from the family definitions only. Tests that need stage b's table are
skipped where it is absent."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from explore import b0

TABLE = b0.DEFAULT_TABLE
have_table = pytest.mark.skipif(not TABLE.exists(), reason="stage b's table is not on this machine")


# --- family definitions -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def pairs():
    masks, js, K = b0.enumerate_pairs(len(b0.BANK), kmax=6)
    V = b0.family_matrix()
    return masks, js, K, V


def test_enumeration_has_the_stage_b_counts(pairs):
    masks, js, K, _ = pairs
    assert len(masks) == 875_900
    assert [int((K == k).sum()) for k in range(1, 7)] == [380, 3420, 19380, 77520, 232560, 542640]
    # every (S, j) once, j never in S
    assert not np.any((masks >> js.astype(np.int64)) & 1)
    assert len(np.unique(masks * 20 + js)) == len(masks)


def test_box_counts_and_shares_by_K(pairs):
    masks, js, K, V = pairs
    box = b0.box_flags(masks, js, V) & (K >= 2)
    assert [int(box[K == k].sum()) for k in range(2, 7)] == [257, 4301, 26454, 101111, 276583]
    assert int(box.sum()) == 408_706
    assert round(100 * box[K == 2].mean(), 1) == 7.5
    assert round(100 * box[K == 6].mean(), 1) == 51.0


def test_box_equals_fig_b0_in_range_on_a_sample(pairs):
    import fig_b0

    from cpfn.priors.families import candidate_pool

    masks, js, _K, V = pairs
    pool = candidate_pool()
    box = b0.box_flags(masks, js, V)
    rng = np.random.default_rng(1)
    for i in rng.choice(len(masks), 3000, replace=False):
        S = [b0.BANK[f] for f in range(20) if (masks[i] >> f) & 1]
        assert bool(box[i]) == fig_b0.in_range(S, b0.BANK[js[i]], pool)


def test_hull_counts_at_K2_and_K3_and_hull_inside_box(pairs):
    masks, js, K, V = pairs
    sel = K <= 3
    box = b0.box_flags(masks[sel], js[sel], V) & (K[sel] >= 2)
    hull = b0.hull_flags(masks[sel], js[sel], V, candidates=box)
    k = K[sel]
    assert [int(hull[k == 2].sum()), int(hull[k == 3].sum())] == [92, 1415]
    assert not np.any(hull & ~box)


@pytest.mark.slow
def test_hull_counts_at_every_K(pairs):
    masks, js, K, V = pairs
    box = b0.box_flags(masks, js, V) & (K >= 2)
    hull = b0.hull_flags(masks, js, V, candidates=box)
    assert [int(hull[K == k].sum()) for k in range(2, 7)] == [92, 1415, 10056, 44178, 135088]
    assert int(hull.sum()) == 190_829


def test_hull_is_box_for_isotropic_and_the_named_counterexample(pairs):
    masks, js, K, V = pairs
    iso = b0.iso_flags(masks, js)
    sel = iso & (K <= 4)
    box = b0.box_flags(masks[sel], js[sel], V)
    hull = b0.hull_flags(masks[sel], js[sel], V, candidates=box)
    assert np.array_equal(box, hull)
    # D1_0.2 with S = {M, D1_0.05}: box-in, hull-out
    f = b0.BANK.index
    m = np.array([(1 << f("M")) | (1 << f("D1_0.05"))], dtype=np.int64)
    j = np.array([f("D1_0.2")])
    assert b0.box_flags(m, j, V)[0]
    assert not b0.hull_flags(m, j, V, candidates=np.array([True]))[0]


def test_isotropic_only_count(pairs):
    masks, js, K, _ = pairs
    iso = b0.iso_flags(masks, js) & (K >= 2)
    assert int(iso.sum()) == 2142


def test_loewner_ordered_counts(pairs):
    masks, js, K, V = pairs
    ordered = b0.loewner_flags(masks, js, V)
    counts = [int(ordered[K == k].sum()) for k in range(2, 7)]
    assert counts[0] == 978 and counts[-1] == 73494
    # ordered: j comparable (coordinatewise >= or <=) with every family of S
    i = int(np.flatnonzero((K == 2) & ordered)[0])
    S = [f for f in range(20) if (masks[i] >> f) & 1]
    v = V[js[i]]
    assert all(np.all(v >= V[k]) or np.all(v <= V[k]) for k in S)


# --- fit machinery ----------------------------------------------------------------------------


def _synthetic(n_per=400, G=20, b_int=0.2, seed=0, cluster_sd=0.3):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(G), n_per)
    x = rng.normal(size=g.size) + 0.3 * rng.normal(size=G)[g]
    K = rng.integers(1, 7, size=g.size).astype(float)
    xc, Kc = x - x.mean(), K - K.mean()
    u = rng.normal(scale=cluster_sd, size=G)
    slope_u = rng.normal(scale=0.03, size=G)
    y = 1 + 0.5 * xc + 0.3 * Kc + b_int * Kc * xc + u[g] + slope_u[g] * Kc * xc
    y = y + rng.normal(scale=0.5, size=g.size)
    X = np.column_stack([np.ones_like(x), xc, Kc, Kc * xc])
    return X, y, g


def test_cluster_fit_recovers_a_planted_interaction():
    X, y, g = _synthetic(b_int=0.2)
    res = b0.cluster_fit(X, y, g, 20, names=["const", "x", "K", "Kx"], n_boot=500, seed=0)
    est = res["est"]["Kx"]
    assert abs(est["estimate"] - 0.2) < 0.05
    assert est["ci"][0] < 0.2 < est["ci"][1]
    assert est["p"] < 0.01


def test_cluster_fit_no_effect_is_not_rejected_too_often():
    rej = 0
    for s in range(40):
        X, y, g = _synthetic(b_int=0.0, seed=100 + s, n_per=60)
        res = b0.cluster_fit(X, y, g, 20, names=["const", "x", "K", "Kx"], n_boot=300, seed=s)
        rej += res["est"]["Kx"]["p"] < 0.05
    assert rej <= 8  # nominal 2 of 40; the percentile bootstrap with 20 clusters is a bit liberal


def test_cluster_fit_point_and_draw_equal_direct_weighted_lstsq():
    X, y, g = _synthetic(n_per=50)
    w = np.random.default_rng(3).uniform(0.5, 2, size=y.size)
    res = b0.cluster_fit(X, y, g, 20, names=["c", "x", "K", "Kx"], w=w, n_boot=20, seed=4)
    sw = np.sqrt(w)
    direct = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    assert np.allclose(res["point"], direct, rtol=0, atol=1e-10)
    Wb = b0.cm.cluster_weight_matrix(list(range(20)), 20, 4)[:, 7]  # (G,) draw 7
    wb = w * Wb[g]
    sw = np.sqrt(wb)
    direct7 = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    assert np.allclose(res["draws"][7], direct7, atol=1e-10)


def test_jackknife_drops_every_row_holding_the_family():
    X, y, g = _synthetic(n_per=50)
    rng = np.random.default_rng(5)
    other = rng.integers(0, 20, size=y.size)
    allmask = (1 << g.astype(np.int64)) | (1 << other.astype(np.int64))
    res = b0.cluster_fit(X, y, g, 20, names=["c", "x", "K", "Kx"], allmask=allmask, n_fam=20,
                         n_boot=10, seed=0)  # fmt: skip
    jk = res["est"]["Kx"]["jackknife"]
    assert len(jk["estimates"]) == 20
    keep = ((allmask >> 3) & 1) == 0
    direct = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0][3]
    assert math.isclose(jk["estimates"][3], direct, abs_tol=1e-10)
    assert jk["sign_flips"] == sum(np.sign(e) != np.sign(res["point"][3]) for e in jk["estimates"])


def test_derived_quantities_from_draws():
    X, y, g = _synthetic()
    res = b0.cluster_fit(X, y, g, 20, names=["c", "x", "K", "Kx"], n_boot=100, seed=0,
                         derived={"rel": lambda b: 5 * b[..., 3] / b[..., 1]})  # fmt: skip
    assert math.isclose(res["est"]["rel"]["estimate"], 5 * res["point"][3] / res["point"][1])
    assert len(res["draws_derived"]["rel"]) == 100


def test_omitted_variable_identity_is_exact():
    rng = np.random.default_rng(7)
    n = 3000
    g = rng.integers(0, 20, n)
    s, ins, nov = rng.uniform(0, 4, n), rng.integers(0, 2, n).astype(float), rng.normal(size=n)
    d = 0.4 * s * ins + 0.2 * nov + rng.normal(size=n)
    y = 0.1 * s + 0.3 * s * ins + 0.8 * d + 0.5 * nov + rng.normal(size=n)
    Xr = np.column_stack([np.ones(n), nov, s, ins, s * ins])
    out = b0.mediation(Xr, d, y, g, 20, slope=(2, 4), n_boot=50, seed=0)
    full = np.linalg.lstsq(np.column_stack([Xr, d]), y, rcond=None)[0]
    red = np.linalg.lstsq(Xr, y, rcond=None)[0]
    gam = np.linalg.lstsq(Xr, d, rcond=None)[0]
    assert math.isclose(out["total"], red[2] + red[4], abs_tol=1e-12)
    assert math.isclose(out["direct"], full[2] + full[4], abs_tol=1e-12)
    assert math.isclose(out["mediated"], full[5] * (gam[2] + gam[4]), abs_tol=1e-12)
    assert math.isclose(out["total"], out["direct"] + out["mediated"], abs_tol=1e-12)


def test_oaxaca_components_sum_to_the_total():
    rng = np.random.default_rng(8)
    n = 5000
    K = rng.integers(1, 7, n).astype(float)
    nov = rng.normal(size=n) - 0.3 * K
    d = rng.normal(size=n) + 0.1 * K
    y = 0.7 * nov + 0.9 * d - 0.05 * K + rng.normal(size=n)
    X = np.column_stack([np.ones(n), nov, d, K])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    parts = b0.oaxaca(X, y, K, b, groups={"novelty": [1], "d_rel": [2], "K": [3]}, k0=1, k1=6)
    tot = y[K == 6].mean() - y[K == 1].mean()
    assert math.isclose(parts["total"], tot, abs_tol=1e-12)
    s = parts["novelty"] + parts["d_rel"] + parts["K"] + parts["residual"]
    assert math.isclose(s, tot, abs_tol=1e-12)


def test_nested_steps_on_a_small_bank():
    F = 5
    masks, js, K = b0.enumerate_pairs(F, kmax=4)
    key = masks * F + js
    child, parent, added = b0.nested_steps(masks, js, K, F)
    # every K >= 2 row has K parents
    assert len(child) == int(K[K >= 2].sum())
    for c, p, f in zip(child[:200], parent[:200], added[:200]):
        assert js[c] == js[p]
        assert masks[p] == masks[c] & ~(1 << int(f))
        assert (masks[c] >> int(f)) & 1
    assert len(np.unique(key)) == len(key)


def test_weighted_median_and_cluster_quantile():
    rng = np.random.default_rng(9)
    v = rng.normal(size=4001)
    assert math.isclose(b0.weighted_median(v, np.ones_like(v)), np.median(v), abs_tol=1e-12)
    w = np.r_[np.ones(2000), np.zeros(2001)]
    assert math.isclose(b0.weighted_median(v, w), np.median(v[:2000]), abs_tol=1e-12)
    g = rng.integers(0, 20, v.size)
    shift = 0.3
    W = b0.cm.cluster_weight_matrix(list(range(20)), 300, 0)
    draws = b0.cluster_quantile(v + shift, g, W)
    assert abs(np.median(draws) - shift) < 0.05
    ones = b0.cluster_quantile(v, g, np.ones((20, 1)))
    assert abs(ones[0] - np.median(v)) < 2e-3


def test_k_balanced_weights_give_each_K_equal_total():
    K = np.array([1] * 3 + [2] * 7 + [3] * 90)
    w = b0.k_balanced(K)
    assert np.allclose([w[K == k].sum() for k in (1, 2, 3)], w.sum() / 3)
    assert math.isclose(w.mean(), 1.0)


# --- the real tables --------------------------------------------------------------------------


def test_stage_a_reproduces_fig_b0_descriptive():
    """B0-13's loader and fit on stage a's kappa table equal fig_b0.descriptive's K = 1 fit."""
    import fig_b0

    from cpfn.priors.families import candidate_pool

    rows = fig_b0.read(b0.STAGE_A)
    reg = fig_b0.descriptive(rows, candidate_pool())["fit"]["log_gain_k1"]
    A = b0.stage_a_frame()
    X = np.column_stack([np.ones(len(A["y1"])), A["log_novelty"], A["d_rel"]])
    b = np.linalg.lstsq(X, A["y1"], rcond=None)[0]
    assert np.allclose(b, [reg["const"], reg["log_novelty"], reg["d_rel"]], rtol=1e-9)
    assert len(A["y1"]) == 2862


def test_design_pairs_join_ci_and_pairs_csv():
    D = b0.design_frame()
    assert len(D["j"]) == 45
    assert len(set(D["j"])) == 19
    for m in ("Pp", "Qj", "S"):
        assert np.allclose(D[f"dB_{m}_pairs"], D[f"dB_{m}_ci"], rtol=2e-6, atol=1e-9)


@have_table
@pytest.mark.slow
def test_gate_reproduces_the_registered_p23_to_p25():
    T = b0.load(TABLE)
    rep = b0.gate(T)
    assert rep["passed"], rep
    assert rep["max_rel_dev"] < 1e-9


@have_table
@pytest.mark.slow
def test_unit_S_and_population_scales_equal_pairs_csv_on_the_design_pairs():
    """The population outcomes B0-7 and B0-8 divide by the same units as B1 (pairs.csv's unit
    on P', Q_j and S); the S unit is sum over k in S of R_k(f_k) / (K + 1), not R_P(f_P)."""
    T = b0.load(TABLE)
    D = b0.design_frame()
    fi = {f: i for i, f in enumerate(b0.BANK)}
    key = T["mask"] * 32 + T["j"].astype(np.int64)
    order = np.argsort(key)
    want = np.array([(m & ~(1 << fi[j])) * 32 + fi[j] for m, j in zip(D["allmask"], D["j"])])
    pos = np.searchsorted(key[order], want)
    assert np.array_equal(key[order][pos], want)
    r = order[pos]
    assert np.allclose(b0.unit_S(T)[r], D["unit_S"], rtol=1e-6)
    assert np.allclose(T["R_Pp_fPp"][r], D["unit_Pp"], rtol=1e-6)
    assert np.allclose(T["R_Qj_fj"][r], D["unit_Qj"], rtol=1e-6)
    assert not np.allclose(T["parent_R"][r], D["unit_S"], rtol=1e-3)


@have_table
@pytest.mark.slow
def test_measurable_shares():
    T = b0.load(TABLE)
    m = T["point_measurable"]
    K = T["K"]
    assert int(m[K == 1].sum()) == 262
    assert int(m[K == 6].sum()) == 9166
    reg = json.loads(b0.REGISTERED.read_text())
    assert len(K) == sum(v["n"] for v in reg["P24"]["by_K"].values())


def test_every_fdr_family_member_is_a_b0_id():
    assert {i for i, _ in b0.FAMILY_MEMBERS} <= set(b0.IDS)
    assert len(b0.FAMILY_MEMBERS) == 13


# --- every runner on a small synthetic table (planted effects, structure of the outputs) ------


def _synthetic_table(kmax=3, seed=0, b_knov=0.1):
    """A stage b-shaped table over the real bank at K <= kmax, with y1 = log gain_k1 planted as
    0.7 log nov + 0.9 d_rel - 0.03 K + 0.2 spread x box - 0.1 spread x outside + b_knov (K - Kbar)
    (log nov - mean) + noise; the other columns random."""
    rng = np.random.default_rng(seed)
    masks, js, K = b0.enumerate_pairs(len(b0.BANK), kmax)
    n = len(masks)
    T = {c: rng.uniform(0.1, 1.0, n) for c in b0.FLOAT_COLS}
    T["K"] = K.astype(np.int8)
    T["mask"], T["j"] = masks, js
    kind_of_j = np.array([1] * 9 + [2] * 5 + [3] * 6)
    T["kind"] = kind_of_j[js.astype(int)].astype(np.int8)
    T["point_measurable"] = rng.random(n) < 0.3
    T["R_Qj_fj"] = rng.uniform(0.5, 2.0, len(b0.BANK))[js.astype(int)]
    pm = masks | (np.int64(1) << js.astype(np.int64))
    T["R_Pp_fPp"] = 1.0 + (pm % 97) / 97.0
    # novelty as in stage b, a minimum over S (adding a family leaves it unchanged or lowers
    # it); a value per family of S only, so the planted j effects stay uncorrelated with it
    a = rng.lognormal(-1.0, 0.8, len(b0.BANK))
    T["novelty_bh"] = np.array([min(a[f] for f in range(len(a)) if (m >> f) & 1)
                                for m in masks])  # fmt: skip
    T["spread_S_bh"] = rng.uniform(0, 4, n) * (K >= 2)
    T["lemma_S"] = -rng.uniform(0.01, 1.0, n)
    T["lemma_gain_z"] = rng.normal(0, 3, n)
    T = b0.derive(T)
    Kf = T["K"].astype(float)
    ln = T["log_novelty"]
    box = T["box"].astype(float)
    sp = T["spread_S_bh"]
    y1 = (0.7 * ln + 0.9 * T["d_rel"] - 0.03 * Kf + 0.2 * sp * box - 0.1 * sp * (1 - box)
          * T["big"] + b_knov * (Kf - Kf.mean()) * (ln - ln.mean())
          + rng.normal(scale=0.3, size=len(b0.BANK))[T["j"].astype(int)]
          + rng.normal(scale=0.2, size=n))  # fmt: skip
    T["lemma_gain"] = np.exp(y1) / (Kf + 1)
    T["gain_k1"] = np.exp(y1)
    T["y1"] = y1
    T["U_j"] = np.exp(y1 + 0.5 + rng.normal(scale=0.1, size=n))
    T["y2"] = np.log(T["U_j"])
    T["log_rho"] = T["y1"] - T["y2"]
    T["ok"] = np.ones(n, bool)
    return T


@pytest.fixture(scope="module")
def synth():
    return _synthetic_table()


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    captured = {}

    def fake_write(c, name, rows, caption, notes=()):
        captured[name] = rows

    monkeypatch.setattr(b0, "_write", fake_write)
    for fig in ("dot_by_K", "fig_bins", "fig_per_j", "fig_measurable"):
        monkeypatch.setattr(b0, fig, lambda *a, **k: None)
    c = b0.Ctx(n_boot=30, seed=0, out=tmp_path)
    c.n_tasks_check = 200
    c.captured = captured
    return c


def test_interactions_recover_a_planted_K_x_novelty(synth, ctx):
    b0.run_interactions(synth, ctx)
    row = next(r for r in ctx.tested if r["id"] == "B0-1" and r["outcome"] == "y1")
    assert abs(row["main"]["estimate"] - 0.1) < 0.02
    assert row["check"] is not None


def test_within_K_inside_slope_is_spread_plus_spread_x_in(synth, ctx):
    b0.run_p23_by_K(synth, ctx)
    rows = ctx.captured["b0_p23_by_K"]
    for k in (2, 3):
        get = {r["term"]: r["estimate"] for r in rows if r["K"] == k and r["outcome"] == "y1"}
        assert math.isclose(get["slope_in"], get["spread"] + get["spread_x_in"], abs_tol=1e-10)
        assert abs(get["slope_in"] - 0.2) < 0.05 and abs(get["spread"] + 0.1) < 0.05


def test_isotropic_inside_slope_is_spread_plus_spread_x_in(synth, ctx):
    b0.run_isotropic(synth, ctx, n_tasks=200)
    rows = ctx.captured["b0_p23_isotropic"]
    for v in {r["variant"] for r in rows}:
        get = {r["term"]: r["estimate"] for r in rows if r["variant"] == v}
        if np.isfinite(get["spread"]):
            assert math.isclose(get["slope_in"], get["spread"] + get["spread_x_in"], abs_tol=1e-9)
    chk = ctx.captured["b0_check_bspread_k2"]
    assert chk and all(r["a"] in ("I0.75", "I1.33") for r in chk)


def test_every_runner_runs_on_the_synthetic_table(synth, ctx):
    for key, fn in b0.RUNNERS.items():
        if key == "B0-4e":
            fn(synth, ctx, n_tasks=200)
        else:
            fn(synth, ctx)
    b0.run_stage_a(ctx)
    ids = {r["id"] for r in ctx.tested}
    assert {i for i, _ in b0.FAMILY_MEMBERS} == ids
    assert len(ctx.tested) == len(b0.FAMILY_MEMBERS)
    summ = b0.summarize(ctx)
    assert all(r["strength"] in ("strong", "weak", "no evidence") for r in summ)


def test_unit_S_is_the_share_weighted_sum_of_own_expert_risks(synth):
    T = dict(synth)
    T.pop("unit_S", None)
    u = b0.unit_S(T)
    own = {int(j): r for j, r in zip(T["j"], T["R_Qj_fj"])}
    for i in range(0, len(u), 997):
        S = [f for f in range(len(b0.BANK)) if (int(T["mask"][i]) >> f) & 1]
        assert math.isclose(u[i], sum(own[f] for f in S) / (len(S) + 1), rel_tol=1e-12)


def test_design_json_holds_the_population_lookup(synth, ctx):
    b0.run_design(synth, ctx)
    js = json.loads((ctx.out / "interactions_for_b1g07.json").read_text())
    model = "registered + K_x_nov + K_x_drel (B1G-07)"
    for m, yn in (("Pp", "yB_Pp"), ("Qj", "yB_Qj"), ("S", "yB_S")):
        pop = js["population"][model][yn]
        for c, nm in (("K", "K"), ("log_novelty", "log_novelty"), ("K_x_log_novelty", "K_x_nov"),
                      ("K_x_d_rel", "K_x_drel")):  # fmt: skip
            v = js[m][c]["estimate"]
            assert math.isclose(v, pop["point"][pop["names"].index(nm)])


# --- reduced scope (the stage b table is not read) --------------------------------------------


def test_design_only_b0_8_writes_estimate_and_ci_per_model_and_coefficient(ctx):
    b0.run_design(None, ctx)
    js = json.loads((ctx.out / "interactions_for_b1g07.json").read_text())
    assert js["population"] is None and "deferred" in js["population_status"]
    coefs = js["design_coefficients"]
    assert set(coefs) == set(b0.B1G07_MODELS)
    for model, inter in b0.B1G07_MODELS.items():
        for yn in ("y1", "yB_Pp", "yB_Qj", "yB_S"):
            terms = coefs[model][yn]
            assert set(terms) == {*b0.B1_TERMS, *inter}
            for v in terms.values():
                assert math.isfinite(v["estimate"]) and len(v["ci"]) == 2
                assert v["ci"][0] <= v["ci"][1]
    # a design-only file holds no population lookup
    assert not any(m in js for m in ("Pp", "Qj", "S"))
    rows = ctx.captured["b0_design_vs_bank"]
    assert rows and all(r["bank_estimate"] is None for r in rows)
    assert {r["n_design"] for r in rows if "Delta_B > 0" not in r["outcome"]} == {45}


def test_reduced_main_never_reads_stage_b(tmp_path, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the stage b table must not be read in the reduced scope")

    monkeypatch.setattr(b0, "load", refuse)
    monkeypatch.setattr(b0, "read_table", refuse)
    out, res = tmp_path / "out", tmp_path / "res"
    b0.main(["--reduced", "--n-boot", "20", "--out", str(out), "--results", str(res),
             "--allow-dirty"])  # fmt: skip
    nr = json.loads((out / "b0_not_run.json").read_text())["rows"]
    deferred = {r["id"] for r in nr}
    assert deferred == set(b0.IDS) - {"B0-8", "B0-13"}
    assert all(r["status"].startswith("not run (deferred: population table") for r in nr)
    summ = json.loads((out / "b0_summary.json").read_text())["rows"]
    assert [r["id"] for r in summ] == ["B0-13"]
    assert summ[0]["q_bh_bound_m13"] >= summ[0]["q_bh"]
    for name in ("interactions_for_b1g07.json", "b0_stage_a_interaction.csv", "manifest.json"):
        assert (out / name).exists() and (res / name).exists()
    man = json.loads((out / "manifest.json").read_text())
    assert "stage_b_table" not in man["inputs"]
