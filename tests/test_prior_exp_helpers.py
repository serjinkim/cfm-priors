"""prior_exp helpers of the registered analysis, on synthetic data.

The singleton offset E_j(K) - E_j(alone) and the family fixed effect; the seed-mode rule from the
same-seed correlation; H2's expected half-width and power rule; H2's sign reading on single-twin
near pairs; the named descriptive contrast; H4's share r from B2's runs and the deadline rule.
"""

import json

import numpy as np
import pytest

from cpfn.eval import prior_exp, stats
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool, mix_experts

FAMS = ("S", "D1_0.2", "I0.237", "W", "V4e1.6")
SEEDS = [0, 1, 2]
PAIRS = ((("S",), "D1_0.2"), (("S",), "I0.237"), (("S", "D1_0.2"), "I0.237"))
N = 300


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, N).items() if x in keep}
        for k in FAMS
    }


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], np.full(len(prior), 1 / len(prior)))[
        "f"
    ]


class _Arms:
    """One prediction array per (prior, set), so pairs that share a prior share its array."""

    def __init__(self, sets, pool, n_seeds=3):
        self.sets, self.pool, self.n_seeds, self.cache = sets, pool, n_seeds, {}

    def __call__(self, prior, k, noise=0.06):
        prior = tuple(prior)
        if (prior, k) not in self.cache:
            rng = np.random.default_rng(len(self.cache) + 11)
            f = _fP(self.sets[k], self.pool, prior)
            self.cache[prior, k] = f + noise * rng.normal(size=(self.n_seeds, len(f)))
        return self.cache[prior, k]


def _pairs(sets, pool, arms, pairs=PAIRS):
    out = []
    for S, j in pairs:
        Pp = (*S, j)
        preds = {"P": {k: arms(S, k) for k in Pp}, "Pp": {k: arms(Pp, k, 0.09) for k in Pp}}
        per_set, measures = prior_exp.pair_inputs(sets, pool, S, j, preds)
        out.append({"S": S, "j": j, "per_set": per_set, "measures": measures,
                    "seeds": {"P": list(SEEDS), "Pp": list(SEEDS)}})  # fmt: skip
    return out


def _singletons(sets, pool, arms, fams):
    return [prior_exp.singleton_input(sets, pool, j, arms((j,), j), SEEDS) for j in fams]


# The singleton offset -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_singletons_share_the_seed_draw_and_task_indices(sets, pool, mode):
    arms = _Arms(sets, pool)
    pairs = _pairs(sets, pool, arms)
    sing = _singletons(sets, pool, arms, ["D1_0.2", "I0.237", "S"])
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=30, seed=4, seed_mode=mode,
                                  singletons=sing)  # fmt: skip
    assert [s["j"] for s in J["singletons"]] == ["D1_0.2", "I0.237", "S"]
    # the singleton {S} is pair 0's parent: the same networks on the same set, so its excess
    # E_S(alone) is twice pair 0's G_P on the measure "S" (weight 1/2) in every resample
    s_S = J["singletons"][2]
    np.testing.assert_allclose(s_S["joint"], 2 * J["pairs"][0]["joint"]["S"]["G_P"], rtol=1e-12)
    np.testing.assert_allclose(s_S["corrected"], 2 * J["pairs"][0]["corrected"]["S"]["G_P"],
                               rtol=1e-12)  # fmt: skip
    # by hand: the singleton {D1_0.2}'s excess on fam_D1_0.2 over the same resamples
    groups = J["seed_groups"]
    f_j = sets["D1_0.2"]["f"][:, list(pool).index("D1_0.2")]
    tau = sets["D1_0.2"]["tau"]
    net = arms(("D1_0.2",), "D1_0.2")
    want = []
    for tasks, sd in stats.seed_task_resamples({k: N for k in J["families"]}, groups, 30, 4):
        s = sd["seeds"] if mode == "shared" else sd["D1_0.2"]
        t = tasks["D1_0.2"]
        want.append(((net - tau) ** 2)[s][:, t].mean() - ((f_j - tau) ** 2)[t].mean())
    np.testing.assert_allclose(J["singletons"][0]["joint"], want, rtol=1e-10)
    point = np.mean((net - tau) ** 2) - np.mean((f_j - tau) ** 2)
    assert J["singletons"][0]["point"] == pytest.approx(point, rel=1e-12)
    assert J["singletons"][0]["unit"] == pytest.approx(np.mean((f_j - tau) ** 2), rel=1e-12)


def test_no_singletons_leaves_the_draws_unchanged(sets, pool):
    arms = _Arms(sets, pool)
    pairs = _pairs(sets, pool, arms)
    a = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=2)
    sing = _singletons(sets, pool, arms, ["D1_0.2", "I0.237"])
    b = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=20, seed=2, singletons=sing)
    assert a["singletons"] == []
    for pa, pb in zip(a["pairs"], b["pairs"], strict=True):
        for m in pa["joint"]:
            for key in prior_exp.JOINT_KEYS:
                np.testing.assert_array_equal(pa["joint"][m][key], pb["joint"][m][key])


def test_singleton_offset_is_the_pair_minus_its_singleton(sets, pool):
    arms = _Arms(sets, pool)
    pairs = _pairs(sets, pool, arms)
    sing = _singletons(sets, pool, arms, ["D1_0.2", "I0.237"])
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=25, seed=1, singletons=sing)
    for kind in ("joint", "corrected"):
        pts, draws = prior_exp.singleton_offset_draws(J, "Qj.G_Pp_over_unit", kind)
        y, yd = prior_exp.outcome_draws(J, "Qj.G_Pp_over_unit", kind)
        by = {s["j"]: s for s in J["singletons"]}
        for i, o in enumerate(J["pairs"]):
            s = by[o["j"]]
            assert pts[i] == pytest.approx(y[i] - s["point"] / s["unit"], rel=1e-12)
            np.testing.assert_allclose(draws[i], yd[i] - s[kind] / s["unit"], rtol=1e-12)
    # the absolute outcome subtracts the absolute singleton excess
    pts, _ = prior_exp.singleton_offset_draws(J, "Qj.G_Pp")
    y, _ = prior_exp.outcome_draws(J, "Qj.G_Pp")
    assert pts[0] == pytest.approx(y[0] - J["singletons"][0]["point"], rel=1e-12)
    # only E_j has a singleton offset; a missing singleton is named
    with pytest.raises(ValueError, match="E_j"):
        prior_exp.singleton_offset_draws(J, "S.gap_over_unit")
    J2 = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=5, seed=1, singletons=sing[:1])
    with pytest.raises(ValueError, match="I0.237"):
        prior_exp.singleton_offset_draws(J2, "Qj.G_Pp_over_unit")


def test_family_term_fits(sets, pool):
    arms = _Arms(sets, pool)
    pairs = _pairs(sets, pool, arms)
    sing = _singletons(sets, pool, arms, ["D1_0.2", "I0.237"])
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=40, seed=3, singletons=sing)
    feats = [prior_exp.pair_features(sets, pool, S, j) for S, j in PAIRS]
    out = "Qj.G_Pp_over_unit"
    # singleton: the regression of y - offset on the covariates, refitted on the offset draws
    fit = prior_exp.family_term_fit(J, feats, out, ["K"], "singleton", kind="corrected")
    pts, draws = prior_exp.singleton_offset_draws(J, out, "corrected")
    rows = [{**f, "y": v} for f, v in zip(feats, pts, strict=True)]
    want = prior_exp.joint_regression(rows, "y", ["K"], draws)
    assert fit["family_term"] == "singleton" and fit["coef"] == want["coef"]
    assert fit["ci"] == want["ci"] and fit["p_greater"] == want["p_greater"]
    assert "E_j(K) - E_j(alone)" in fit["offset"]
    # fixed effect: y on the covariates and one indicator per added family but the first
    fe = prior_exp.family_term_fit(J, feats, out, ["K"], "fixed_effect", kind="corrected")
    assert fe["fixed_effects"] == ["fe_I0.237"] and fe["reference_family"] == "D1_0.2"
    assert fe["rank"] == 3 and fe["n_params"] == 3 and not fe["rank_deficient"]
    y, yd = prior_exp.outcome_draws(J, out, "corrected")
    rows = [{**f, "y": v, "fe_I0.237": float(f["j"] == "I0.237")} for f, v in zip(feats, y)]
    want = prior_exp.joint_regression(rows, "y", ["K", "fe_I0.237"], yd)
    assert fe["coef"] == want["coef"]
    # the offset is constant within a family, so the fixed effect absorbs it: same K slope
    fe_off = prior_exp.joint_regression(
        [{**r, "y": v} for r, v in zip(rows, prior_exp.singleton_offset_draws(J, out)[0])],
        "y", ["K", "fe_I0.237"], prior_exp.singleton_offset_draws(J, out, "corrected")[1])  # fmt: skip
    assert fe_off["coef"]["K"] == pytest.approx(fe["coef"]["K"], rel=1e-10)
    none = prior_exp.family_term_fit(J, feats, out, ["K"], "none", kind="corrected")
    assert none["coef"] == prior_exp.joint_regression(
        [{**f, "y": v} for f, v in zip(feats, y)], "y", ["K"], yd)["coef"]  # fmt: skip
    with pytest.raises(ValueError, match="family_term"):
        prior_exp.family_term_fit(J, feats, out, ["K"], "random", kind="corrected")


def test_family_dummies_take_the_first_family_as_reference():
    rows = [{"j": "a", "K": 1.0, "y": 0.1}, {"j": "b", "K": 2.0, "y": 0.3},
            {"j": "b", "K": 2.0, "y": 0.2}]  # fmt: skip
    X, names, ref = prior_exp.family_dummies(rows)
    assert names == ["fe_b"] and ref == "a"
    assert [r["fe_b"] for r in X] == [0.0, 1.0, 1.0]


# The seed rule from the same-seed correlation -------------------------------------------------


def _f12(diffs):
    return {f"set{i}/L{L}": {"same_seed": 0.2 + d, "different_seed": 0.2, "risk_P": [0.1, 0.1]}
            for i, (L, d) in enumerate(diffs)}  # fmt: skip


def test_seed_rule_from_f12(tmp_path):
    shared = prior_exp.seed_rule_from_f12(_f12([(1, 0.10), (4, 0.06), (8, 0.01)]))
    assert shared["seed_mode"] == "shared" and shared["ci"] == "corrected"
    assert shared["median_diff"] == pytest.approx(0.06) and shared["threshold"] == 0.05
    assert "operationalization" in shared["label"]
    assert shared["n_cells"] == 3
    ind = prior_exp.seed_rule_from_f12(_f12([(1, 0.10), (4, 0.02), (8, 0.01)]))
    assert ind["seed_mode"] == "independent" and ind["ci"] == "corrected"
    # "at least 0.05" includes the boundary
    edge = prior_exp.seed_rule_from_f12(_f12([(1, 0.05), (4, 0.05), (8, 0.05)]))
    assert edge["seed_mode"] == "shared"
    # the synthetic coverage is stated either way
    assert "0.80" in shared["coverage"] and "0.88" in ind["coverage"]
    # read from a file
    path = tmp_path / "f12_seed_corr.json"
    path.write_text(json.dumps(_f12([(1, 0.0), (4, 0.0), (8, 0.0)])))
    assert prior_exp.seed_rule_from_f12(path)["seed_mode"] == "independent"
    with pytest.raises(ValueError, match="different_seed"):
        prior_exp.seed_rule_from_f12({"a/L1": {"same_seed": 0.3, "different_seed": None}})
    with pytest.raises(ValueError, match="no cell"):
        prior_exp.seed_rule_from_f12({})


# H2's expected half-width --------------------------------------------------------------------

QUOTA_MIX = [K for K in range(1, 7) for _ in range(4)]  # 4 near pairs at each K = 1 to 6


def test_h2_half_width_reproduces_the_planning_numbers():
    # Q_j, per-run SD 0.01 (K + 1) R, three seeds
    seed = prior_exp.h2_seed_term(QUOTA_MIX, a=0.01, p=1.0, n_seeds=3)
    assert seed == pytest.approx(0.01 * 4.5 / np.sqrt(3), rel=1e-12)
    assert round(seed, 3) == 0.026
    hw = [prior_exp.h2_half_width(QUOTA_MIX, 0.01, 1.0, tau) for tau in (0.0, 0.1, 0.2)]
    assert [round(h, 3) for h in hw] == [0.043, 0.054, 0.080]
    # every near pair at one K (orientation numbers at tau = 0)
    one_k = [round(prior_exp.h2_half_width([K] * 24, 0.01, 1.0, 0.0), 3) for K in (1, 3, 6, 8)]
    assert one_k == [0.019, 0.038, 0.066, 0.085]

    # the n needed for a half-width below the 0.1 margin
    def need(K, tau):
        return next(n for n in range(1, 500)
                    if prior_exp.h2_half_width([K] * n, 0.01, 1.0, tau) < 0.1)  # fmt: skip

    assert [need(1, 0.1), need(1, 0.2), need(6, 0.1), need(6, 0.2), need(8, 0.1), need(8, 0.2)] \
        == [3, 12, 5, 20, 11, 41]  # fmt: skip


def test_h2_power_per_measure_and_the_rule():
    models = {"Qj": {"a": 0.01, "p": 1.0}, "Pp": {"a": 0.01, "p": 0.5}, "S": {"a": 0.014, "p": 0.0}}
    out = prior_exp.h2_power(QUOTA_MIX, models, taus=(0.0, 0.1, 0.2), margin=0.1)
    assert out["n_near"] == 24 and out["K_mix"] == {str(K): 4 for K in range(1, 7)}
    q = out["by_measure"]["Qj"]
    assert round(q["seed_term"], 3) == 0.026
    assert [round(q["half_width"][t], 3) for t in ("0", "0.1", "0.2")] == [0.043, 0.054, 0.080]
    assert q["exceeds_margin"] == {"0": False, "0.1": False, "0.2": False}
    s = out["by_measure"]["S"]
    assert s["seed_term"] == pytest.approx(0.014 / np.sqrt(3), rel=1e-12)
    pp = out["by_measure"]["Pp"]
    assert pp["seed_term"] == pytest.approx(np.mean([0.01 * np.sqrt(K + 1) for K in QUOTA_MIX])
                                            / np.sqrt(3), rel=1e-12)  # fmt: skip
    assert out["h2_exploratory"] == {"0": False, "0.1": False, "0.2": False}
    # three near pairs at K = 6 with large heterogeneity: the half-width exceeds the margin
    few = prior_exp.h2_power([6, 6, 6], models, taus=(0.0, 0.2), margin=0.1)
    assert few["by_measure"]["Qj"]["exceeds_margin"] == {"0": False, "0.2": True}
    assert few["h2_exploratory"] == {"0": False, "0.2": True}
    none = prior_exp.h2_power([], models, taus=(0.0,), margin=0.1)
    assert none["n_near"] == 0 and none["h2_exploratory"] == {"0": True}


def test_h2_power_decides_at_tau_zero():
    # the decision uses the half-width at tau = 0; tau = 0.1 R and 0.2 R are reported beside it
    assert prior_exp.H2_POWER_DECISION_TAU == 0.0
    assert prior_exp.H2_MARGIN == 0.1
    models = {"Qj": {"a": 0.01, "p": 1.0}, "Pp": {"a": 0.01, "p": 0.5}, "S": {"a": 0.014, "p": 0.0}}
    few = prior_exp.h2_power([6, 6, 6], models, taus=(0.0, 0.2))
    assert few["margin"] == prior_exp.H2_MARGIN  # the TOST's margin, not a second default
    assert few["decision"]["tau"] == "0"
    assert few["decision"]["h2_exploratory"] is False  # tau = 0.2 exceeds, but tau = 0 decides
    assert few["h2_exploratory"]["0.2"] is True
    assert "tau = 0" in few["decision"]["rule"]
    big = {**models, "S": {"a": 0.3, "p": 0.0}}
    assert prior_exp.h2_power([1, 2], big, taus=(0.0, 0.1))["decision"]["h2_exploratory"] is True
    assert prior_exp.h2_power([], models, taus=(0.0,))["decision"]["h2_exploratory"] is True
    with pytest.raises(ValueError, match="tau = 0"):
        prior_exp.h2_power([1, 2], models, taus=(0.1, 0.2))


# H2's sign reading on single-twin pairs ------------------------------------------------------


def test_sharing_model_predictions():
    c = 0.0428
    assert prior_exp.sharing_model_prediction("shared", "Qj", 6, c) == pytest.approx(2.5 * c)
    assert prior_exp.sharing_model_prediction("shared", "Pp", 3, c) == 0.0
    assert prior_exp.sharing_model_prediction("shared", "S", 4, c) == pytest.approx(-3 / 8 * c)
    assert prior_exp.sharing_model_prediction("shared", "Qj", 1, c) == 0.0
    for m in ("Pp", "Qj", "S"):
        assert prior_exp.sharing_model_prediction("separate", m, 5, c) == -c


def test_h2_sign_reading_uses_single_twin_pairs_only(sets, pool):
    arms = _Arms(sets, pool)
    pairs = _pairs(sets, pool, arms)
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=40, seed=6)
    feats = [{"S": list(S), "j": j, "K": len(S), "novelty": nov}
             for (S, j), nov in zip(PAIRS, (0.05, 0.3, 0.15))]  # fmt: skip
    near = [True, True, True]
    out = prior_exp.h2_sign_reading(J, feats, near, ["Pp", "Qj", "S"], kind="corrected")
    assert out["single_twin_max"] == 0.2
    assert out["single_twin_pairs"] == [["S", "D1_0.2"], ["S+D1_0.2", "I0.237"]]
    assert out["jointly_covered_pairs"] == [["S", "I0.237"]]
    assert "not part of the confirmatory test" in out["role"]
    g1 = out["by_group"]["K=1"]["Qj"]
    assert g1["n_pairs"] == 1
    _, d = prior_exp.outcome_draws(J, "Qj.gap_over_unit", "corrected")
    pts, _ = prior_exp.outcome_draws(J, "Qj.gap_over_unit", "corrected")
    assert g1["point"] == pytest.approx(pts[0])
    assert g1["ci"] == stats.percentile_ci(d[0], 0.95)
    assert g1["predictions"] == {"shared": 0.0, "separate": pytest.approx(-0.0428)}
    g2 = out["by_group"]["K>=2"]["Qj"]
    assert g2["n_pairs"] == 1 and g2["predictions"]["shared"] == pytest.approx(0.5 * 0.0428)
    assert set(g2["inside_ci"]) == {"shared", "separate"}
    # per-K point estimates on Q_j for every near pair (registered descriptive reading)
    assert out["per_K_Qj_all_near"] == {
        "1": pytest.approx(np.mean(pts[:2])),
        "2": pytest.approx(pts[2]),
    }
    # a pair that is not near is never classified
    out2 = prior_exp.h2_sign_reading(J, feats, [False, True, True], ["Qj"], kind="joint")
    assert out2["single_twin_pairs"] == [["S+D1_0.2", "I0.237"]]
    assert out2["by_group"]["K=1"]["Qj"]["n_pairs"] == 0


# The named descriptive contrast -------------------------------------------------------------


def test_named_descriptive_contrast(sets, pool):
    arms = _Arms(sets, pool)
    named = ((("S",), "V4e1.6"), (("V4e1.6",), "S"))
    # the pairs come from the design (b1_design.NAMED_DESCRIPTIVE_PAIRS via design.json), never
    # from a second list here
    assert not hasattr(prior_exp, "NAMED_CONTRAST_PAIRS")
    pairs = _pairs(sets, pool, arms, pairs=(*named, (("S",), "D1_0.2")))
    J = prior_exp.joint_bootstrap(pairs, SEEDS, n_boot=30, seed=2)
    out = prior_exp.named_descriptive_contrasts(J, named, kind="corrected")
    assert out["status"] == "computed"
    assert out["role"].startswith("named descriptive result")
    assert set(out["by_outcome"]) == set(prior_exp.NAMED_CONTRAST_OUTCOMES)
    for o, r in out["by_outcome"].items():
        want = prior_exp.pair_contrast(J, named[0], named[1], o, kind="corrected")
        assert r == want
    J2 = prior_exp.joint_bootstrap(_pairs(sets, pool, arms), SEEDS, n_boot=5, seed=2)
    miss = prior_exp.named_descriptive_contrasts(J2, named, kind="joint")
    assert miss["status"].startswith("not computed") and "S + V4e1.6" in miss["status"]


# H4: the accumulate arm's share from B2's runs ------------------------------------------------


def _b2_inputs(sets, pool, pairs=((("W",), "S"), (("V4e1.6",), "S"), (("S",), "D1_0.2"))):
    out, raw = [], {}
    for i, ((k,), j) in enumerate(pairs):
        rng = np.random.default_rng(100 + i)
        f = _fP(sets[j], pool, (k, j))
        rep = f + 0.12 * rng.normal(size=(3, 3, N))  # (seeds, tail points, tasks)
        acc = f + 0.09 * rng.normal(size=(3, 3, N))
        raw[k, j] = (rep, acc, f)
        out.append(prior_exp.b2_pair_input(sets, pool, k, j, {"rep": rep, "acc": acc}, SEEDS))
    return out, raw


def test_h4_share_from_b2_pairs(sets, pool):
    inputs, raw = _b2_inputs(sets, pool)
    assert inputs[0]["groups"] == {"P": "b2/W_add_S/rep", "Pp": "b2/W_add_S/acc"}
    # the two arms of a pair are one seed trajectory up to S, so in independent mode they share
    # the pair's seed draw (same-seed pairing)
    assert inputs[0]["draw_groups"] == {"P": "b2/W_add_S", "Pp": "b2/W_add_S"}
    J = prior_exp.joint_bootstrap(inputs, SEEDS, n_boot=60, seed=7)
    h4 = prior_exp.h4_share(J, kind="corrected")
    num = den = 0.0
    for (k, j), (rep, acc, f) in raw.items():
        tau = sets[j]["tau"]
        e_rep = np.mean((rep - tau) ** 2) - np.mean((f - tau) ** 2)
        e_acc = np.mean((acc - tau) ** 2) - np.mean((f - tau) ** 2)
        num += e_rep - e_acc
        den += e_rep
    assert h4["r"] == pytest.approx(num / den, rel=1e-10)
    draws = sum(o["corrected"]["Qj"]["delta_N"] for o in J["pairs"]) / sum(
        o["corrected"]["Qj"]["G_P"] for o in J["pairs"])  # fmt: skip
    assert h4["p"] == stats.one_sided_p(draws, 0.5, side="greater")
    assert h4["ci"] == stats.percentile_ci(draws, 0.95)
    assert h4["null"] == 0.5 and h4["n_pairs"] == 3
    assert [p["pair"] for p in h4["pairs"]] == [["W", "S"], ["V4e1.6", "S"], ["S", "D1_0.2"]]
    p0 = h4["pairs"][0]
    assert p0["c_stat"] == pytest.approx(p0["E_rep"] - p0["E_acc"], rel=1e-12)
    # the two anchors score the same set fam_S, so they share its task indices; in independent
    # mode every pair is one seed group, shared by its rep and acc arms
    Ji = prior_exp.joint_bootstrap(inputs, SEEDS, n_boot=5, seed=7, seed_mode="independent")
    assert set(Ji["seed_groups"]) == {f"b2/{k}_add_{j}" for (k,), j in
                                      ((("W",), "S"), (("V4e1.6",), "S"), (("S",), "D1_0.2"))}  # fmt: skip
    # a removed run leaves its (pair, arm) group with its stable runs
    Jd = prior_exp.joint_bootstrap(inputs, SEEDS, n_boot=5, seed=7,
                                   drop_runs=[("b2/W_add_S/acc", 1)])  # fmt: skip
    assert Jd["seed_groups"] == {"seeds": 3, "b2/W_add_S/acc": 2}
    Jdi = prior_exp.joint_bootstrap(inputs, SEEDS, n_boot=5, seed=7, seed_mode="independent",
                                    drop_runs=[("b2/W_add_S/acc", 1)])  # fmt: skip
    assert Jdi["seed_groups"] == {"b2/W_add_S": 3, "b2/W_add_S/acc": 2, "b2/V4e1.6_add_S": 3,
                                  "b2/S_add_D1_0.2": 3}  # fmt: skip


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_b2_arms_share_the_seed_draw_in_both_seed_modes(sets, pool, mode):
    # acc equal to rep run by run: with one seed draw for both arms of the pair, c_stat is zero
    # in every resample; separate draws per arm would make it nonzero
    f = _fP(sets["S"], pool, ("W", "S"))
    rep = f + 0.3 * np.random.default_rng(5).normal(size=(3, 3, N)) * np.array([1, 2, 4])[:, None,
                                                                                         None]  # fmt: skip
    inp = prior_exp.b2_pair_input(sets, pool, "W", "S", {"rep": rep, "acc": rep.copy()}, SEEDS)
    J = prior_exp.joint_bootstrap([inp], SEEDS, n_boot=50, seed=3, seed_mode=mode)
    for kind in ("joint", "corrected"):
        assert np.all(J["pairs"][0][kind]["Qj"]["delta_N"] == 0.0)
    # the arms' own names still key rule 1.4's removed runs
    Jd = prior_exp.joint_bootstrap([inp], SEEDS, n_boot=5, seed=3, seed_mode=mode,
                                   drop_runs=[("b2/W_add_S/rep", 0)])  # fmt: skip
    assert Jd["seed_groups"]["b2/W_add_S/rep"] == 2


def test_h4_deadline_rule():
    cut = prior_exp.H4_CUTOFF
    assert cut == "2026-12-01T12:00:00-05:00"
    runs = [{"run": "b2/W_add_S/rep/seed0", "complete": True,
             "finished_at": "2026-11-30T20:00:00-05:00"},
            {"run": "b2/W_add_S/acc/seed0", "complete": True,
             "finished_at": "2026-12-01T16:59:59+00:00"}]  # fmt: skip
    ok = prior_exp.h4_deadline(runs, expected=[r["run"] for r in runs])
    assert ok["confirmatory"] is True and ok["late"] == [] and ok["missing"] == []
    late = runs + [{"run": "b2/W_add_S/orc/seed0", "complete": True,
                    "finished_at": "2026-12-01T12:00:01-05:00"}]  # fmt: skip
    r = prior_exp.h4_deadline(late, expected=[x["run"] for x in late])
    assert r["confirmatory"] is False and r["late"] == ["b2/W_add_S/orc/seed0"]
    r = prior_exp.h4_deadline(runs, expected=[x["run"] for x in runs] + ["b2/M_add_S/rep/seed2"])
    assert r["confirmatory"] is False and r["missing"] == ["b2/M_add_S/rep/seed2"]
    bad = [{**runs[0], "complete": False, "why": "steps_done 5000"}]
    r = prior_exp.h4_deadline(bad, expected=[runs[0]["run"]])
    assert r["confirmatory"] is False and r["incomplete"] == [runs[0]["run"]]
