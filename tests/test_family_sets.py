"""The candidate pool and its eval sets (cpfn.priors.family_sets).

1. The earlier sets' definition (cpfn.priors.earlier_sets, moved from make_evalsets.py) is
   unchanged, and the pool's W, M, S read their scales from it and from ConfoundingSpec.
2. The candidate pool: the scale grid, the directions, the
   concentrations; valid families with unique names.
3. mix_experts gives family_mixture from stored experts, for any prior over pool families.
4. A family's set: its tasks come from sample_families with the family's own stream; the
   stored experts and log marginal likelihoods are family_experts on the stored statistics.
5. W, M, S use the earlier seeds: raw, n, tau are equal byte for byte to the earlier sets
   built by the original code's build_confounding (same N).
6. scripts/make_evalsets.py --pool writes the sets and a manifest with each file's SHA-256 and,
   for W, M, S, the earlier set's name, SHA-256, and the byte check; a mismatch fails.
7. The stratified risk is the prior-weighted sum of the family sets' risks, and estimates the
   mixture-set risk.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.priors import earlier_sets, family_sets
from cpfn.priors.evalsets import build_confounding
from cpfn.priors.families import (
    FamilyPrior,
    candidate_pool,
    family_experts,
    family_mixture,
    mix_experts,
    sample_families,
    sym_kl,
)
from cpfn.priors.linear import ConfoundingSpec
from cpfn.utils import rng as rng_streams
from cpfn.utils.run_meta import sha256_file

REPO = Path(__file__).resolve().parents[1]
CS = ConfoundingSpec()
Z_TOL = 5.0


# 1. The earlier sets ----------------------------------------------------------------------


def test_earlier_sets_are_unchanged():
    """The six conf_* sets as make_evalsets.py built them (pinned values)."""
    assert earlier_sets.confounding_sets() == [
        ("conf_s00.1_strong", 0.1, 1.0, 7001),
        ("conf_s00.1_weak", 0.1, 0.0, 7002),
        ("conf_s00.1_mix", 0.1, 0.05, 7003),
        ("conf_s00.5_strong", 0.5, 1.0, 7004),
        ("conf_s00.5_weak", 0.5, 0.0, 7005),
        ("conf_s00.5_mix", 0.5, 0.05, 7006),
    ]
    assert earlier_sets.CONF_S0[0] == CS.s0


def test_make_evalsets_reads_the_earlier_sets_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("me", REPO / "scripts" / "make_evalsets.py")
    me = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(me)
    assert me.confounding_sets is earlier_sets.confounding_sets


# 2. The candidate pool ----------------------------------------------------------------------


def test_pool_anchors_read_their_scales_from_one_place():
    pool = candidate_pool()
    assert list(pool)[:3] == ["W", "M", "S"]
    assert pool["W"].s == CS.s0 == earlier_sets.CONF_S0[0]
    assert pool["M"].s == earlier_sets.CONF_S0[1]
    assert pool["S"].s == CS.s1
    for name in ("W", "M", "S"):
        assert pool[name].w == (1.0,) * CS.d


def test_pool_composition():
    pool = candidate_pool()
    d = CS.d
    assert len(set(pool)) == len(pool) and all(f.name == k for k, f in pool.items())
    iso = [f for f in pool.values() if f.w == (1.0,) * d]
    scales = sorted(f.s for f in iso)
    assert len(iso) == 15 and 0.05 <= scales[0] and scales[-1] <= 3.0
    grid = [f.s for k, f in pool.items() if k.startswith("I")]
    assert all(np.isclose(np.log10(s) * 8, round(np.log10(s) * 8)) for s in grid)
    V = {k: f for k, f in pool.items() if k.startswith("V")}
    D = {k: f for k, f in pool.items() if k.startswith("D")}
    assert len(V) == 4 * 6 and len(D) == d * 3
    assert len(pool) == len(iso) + len(V) + len(D)
    for f in list(V.values()) + list(D.values()):
        assert f.s == CS.s1 and min(f.w) > 0 and np.isclose(sum(f.w), d)
    eps = sorted({float(k.split("e")[1]) for k in V})
    assert eps == [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    FamilyPrior.uniform(list(pool.values()))  # every family is valid together


def test_pool_distances_grow_with_epsilon_and_concentration():
    pool = candidate_pool()
    S = pool["S"]
    for i in range(1, 5):
        dist = [sym_kl(pool[f"V{i}e{e:g}"], S) for e in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)]
        assert np.all(np.diff(dist) > 0), i
    for j in range(1, CS.d + 1):
        dist = [sym_kl(pool[f"D{j}_{low:g}"], S) for low in (0.5, 0.2, 0.05)]
        assert np.all(np.diff(dist) > 0), j


# 3. mix_experts -------------------------------------------------------------------------


def test_mix_experts_equals_family_mixture_for_a_sub_prior():
    pool = candidate_pool()
    fams = [pool[k] for k in ("W", "S", "V2e0.4", "D3_0.2")]
    prior = FamilyPrior(tuple(fams), (0.1, 0.4, 0.0, 0.5))
    D = sample_families(prior, 300, np.random.default_rng(4))
    ref = family_mixture(D, prior)
    f_k, logm = family_experts(D, FamilyPrior.uniform(tuple(fams)))
    out = mix_experts(f_k, logm, prior.weights)
    np.testing.assert_allclose(out["f"], ref["f"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["pi"], ref["pi"], rtol=0, atol=1e-12)
    assert np.all(out["pi"][:, 2] == 0.0)


# 4. and 5. A family's set ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["V1e0.05", "D2_0.05", "I2.37"])
def test_a_family_set_draws_its_tasks_from_its_own_stream(name):
    pool = candidate_pool()
    N = 40
    E = family_sets.build_family_set(name, pool, N)
    index = list(pool).index(name)
    D = sample_families(
        FamilyPrior((pool[name],), (1.0,)),
        N,
        rng_streams.stream(rng_streams.FAMILY_SET_TAG, index),
        keep_raw=True,
        return_params=True,
    )
    for key in ("raw", "n", "tau", "beta", "gamma", "ZZ", "ZY", "YY"):
        assert E[key].dtype == D[key].dtype and E[key].tobytes() == D[key].tobytes(), key
    assert E["family"] == name and int(E["family_index"]) == index
    assert list(E["pool_names"]) == list(pool)
    f, logm = family_experts(
        {k: E[k] for k in ("ZZ", "ZY", "YY", "n")}, FamilyPrior.uniform(tuple(pool.values()))
    )
    assert np.array_equal(E["f"], f) and np.array_equal(E["logm"], logm)
    assert E["f"].shape == (N, len(pool)) and E["f"].dtype == np.float64
    np.testing.assert_array_equal(E["pool_w"][index], pool[name].w)


def test_different_families_get_different_tasks():
    pool = candidate_pool()
    a = family_sets.build_family_set("V1e0.05", pool, 20)
    b = family_sets.build_family_set("V1e0.1", pool, 20)
    assert not np.array_equal(a["tau"], b["tau"])


@pytest.mark.parametrize("name", ["W", "M", "S"])
def test_w_m_s_sets_have_the_earlier_tasks(name):
    pool = candidate_pool()
    old_name = family_sets.SAME_TASKS_AS[name]
    _, s0, qa, seed = next(t for t in earlier_sets.confounding_sets() if t[0] == old_name)
    N = 50
    new = family_sets.build_family_set(name, pool, N)
    old = build_confounding(s0, qa, N, seed)
    assert family_sets.same_tasks(new, old) == {"raw": True, "n": True, "tau": True}
    other = build_confounding(s0, qa, N + 1, seed)  # another N draws other tasks
    assert not all(family_sets.same_tasks(new, other).values())


# 6. make_evalsets.py --pool --------------------------------------------------------------


def _make(*args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_evalsets.py"), *map(str, args)],
        check=False,  # the tests read the return code
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    out = tmp_path_factory.mktemp("earlier")
    r = _make(out, 30)
    assert r.returncode == 0, r.stderr
    return out


def test_pool_build_writes_the_manifest(earlier, tmp_path):
    names = ["W", "S", "V1e0.05", "D1_0.2"]
    fams = ",".join(names)
    r = _make(tmp_path, 30, "--pool", "--allow-dirty", "--families", fams, "--earlier-dir", earlier)
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "pool_manifest.json").read_text())
    assert man["N"] == 30 and [s["family"] for s in man["sets"]] == names
    assert len(man["pool"]) == len(candidate_pool())
    for entry in man["sets"]:
        path = tmp_path / entry["file"]
        assert entry["file"] == f"fam_{entry['family']}.npz"
        assert entry["sha256"] == sha256_file(path)
        if entry["family"] in ("W", "S"):
            old = entry["same_tasks_as"]
            assert old["name"] == family_sets.SAME_TASKS_AS[entry["family"]]
            assert old["sha256"] == sha256_file(earlier / f"{old['name']}.npz")
            assert old["equal"] == {"raw": True, "n": True, "tau": True}
            assert entry["seed"] == {"seed": old["seed"]}
        else:
            assert "same_tasks_as" not in entry
            idx = list(candidate_pool()).index(entry["family"])
            assert entry["seed"] == {"tag": rng_streams.FAMILY_SET_TAG, "index": idx}
    assert man["git"]["commit"] is None or len(man["git"]["commit"]) == 40


def test_pool_build_fails_when_the_earlier_tasks_differ(earlier, tmp_path):
    r = _make(tmp_path, 31, "--pool", "--allow-dirty", "--families", "W", "--earlier-dir", earlier)
    assert r.returncode != 0 and "conf_s00.1_weak" in r.stderr
    assert not (tmp_path / "pool_manifest.json").exists()


def test_pool_build_needs_the_earlier_sets_for_w_m_s(tmp_path):
    r = _make(tmp_path, 30, "--pool", "--allow-dirty", "--families", "M")
    assert r.returncode != 0 and "--earlier-dir" in r.stderr
    r = _make(tmp_path, 30, "--pool", "--allow-dirty", "--families", "V1e0.05")
    assert r.returncode == 0, r.stderr


def test_pool_build_refuses_unknown_families(tmp_path):
    r = _make(tmp_path, 30, "--pool", "--allow-dirty", "--families", "W,nope")
    assert r.returncode != 0 and "nope" in r.stderr


# 7. Stratified risk ---------------------------------------------------------------------


def test_stratified_risk_is_the_weighted_sum():
    assert family_sets.stratified_risk({"a": 2.0, "b": 4.0}, {"a": 0.25, "b": 0.75}) == 3.5
    with pytest.raises(ValueError):
        family_sets.stratified_risk({"a": 2.0}, {"a": 0.5, "b": 0.5})


def test_stratified_risk_estimates_the_mixture_set_risk():
    """W + S at alpha = 0.05: the stratified risk of f_P on the W and S sets and the risk on
    a mixture set drawn from the same prior agree within their standard errors."""
    pool = candidate_pool()
    N = 4000
    sets = {k: family_sets.build_family_set(k, pool, N) for k in ("W", "S")}
    cols = [list(pool).index(k) for k in ("W", "S")]
    w = {"W": 0.95, "S": 0.05}
    risk, var = {}, {}
    for k, E in sets.items():
        f = mix_experts(E["f"][:, cols], E["logm"][:, cols], (w["W"], w["S"]))["f"]
        loss = (f - E["tau"]) ** 2
        risk[k], var[k] = loss.mean(), loss.var() / N
    strat = family_sets.stratified_risk(risk, w)
    prior = FamilyPrior((pool["W"], pool["S"]), (w["W"], w["S"]))
    D = sample_families(prior, N, np.random.default_rng(99))
    loss = (family_mixture(D, prior)["f"] - D["tau"]) ** 2
    se = np.sqrt(sum(w[k] ** 2 * var[k] for k in w) + loss.var() / N)
    assert abs(strat - loss.mean()) <= Z_TOL * se


# One design check for every consumer of a family set (trainer and rescore) --------------------


def test_check_design_accepts_the_build_design_and_refuses_any_other():
    from dataclasses import replace

    from cpfn.priors.families import DEFAULT_DESIGN

    pool = candidate_pool()
    E = family_sets.build_family_set("D1_0.2", pool, 8)
    family_sets.check_design(E, DEFAULT_DESIGN)  # the design it was built with
    for change in ({"sig_Y": 2.0 * DEFAULT_DESIGN.sig_Y}, {"n_min": DEFAULT_DESIGN.n_min + 5}):
        with pytest.raises(ValueError, match="design"):
            family_sets.check_design(E, replace(DEFAULT_DESIGN, **change), "fam_D1_0.2.npz")
    no_design = {k: v for k, v in E.items() if k != "design_json"}
    with pytest.raises(ValueError, match="design_json"):
        family_sets.check_design(no_design, DEFAULT_DESIGN)


def test_bayes_reference_names_what_r_bayes_p_is():
    assert family_sets.bayes_reference(False) == "f_P"
    assert family_sets.bayes_reference(True) == "f_k"
