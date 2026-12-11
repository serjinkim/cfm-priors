"""B0, the Bayes map (cpfn.eval.bayes_map and scripts/b0_map.py).

Small N only (the full-size map runs on a cluster). The tests pin:

1. Lemma 1's identities against B0's Delta_B:
   - per task, exactly (1e-10): the mixing identity f_P' = (1 - pi) f_P + pi f_j, and
     (f_P - tau)^2 - (f_P' - tau)^2 = pi^2 a^2 + 2 pi a (f_P' - tau), a = f_P - f_j;
   - in expectation (Z_TOL standard errors): Delta_B(P') = alpha'_j E_j[pi a^2],
     Delta_B(Q_j) = E_j[(2 pi - pi^2) a^2], and the existing families' change
     -alpha'_j E_j[pi (1 - pi) a^2].
2. The stratified quantities are the alpha'-weighted sums over the sets of P'.
3. Stage b's bootstrap (matrix form) equals a direct loop over the same resamples; the
   measurable rule is applied on P'.
4. Stage a covers every ordered pair once; the candidate-bank proposal has a reason per
   family.
5. scripts/b0_map.py end to end on small sets, refusing a set whose SHA-256 differs from the
   manifest.
6. (slow) The pilot's Delta_B on conf_s00.1_mix and conf_s00.1_strong is reproduced.
7. Stage b: point estimates for every |S| <= kmax,
   in parallel and identical to the sequential rows; CIs only for given pairs (the B1
   design's), identical to the full bootstrap on the same pairs.
"""

import csv
import gzip
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import bayes_map
from cpfn.eval.curves import DELTA_B_MIN
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool

REPO = Path(__file__).resolve().parents[1]
Z_TOL = 5.0
FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237")  # S's set uses the earlier seed; the rest tagged


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def sets(pool):
    """Small in-memory sets: 3,000 tasks per family."""
    keep = ("tau", "f", "logm", "beta")
    return {
        k: {x: v for x, v in family_sets.build_family_set(k, pool, 3000).items() if x in keep}
        for k in FAMS
    }


# 1. Lemma 1 ---------------------------------------------------------------------------


@pytest.mark.parametrize("S, j", [(("S",), "V2e0.4"), (("S", "D1_0.2"), "I0.237"),
                                  (("V2e0.4", "D1_0.2", "I0.237"), "S")])  # fmt: skip
def test_lemma_per_task_identities_hold_exactly(sets, pool, S, j):
    for k in S + (j,):
        t = bayes_map.pair_on_set(sets[k], pool, S, j)
        mix = t["f_Pp"] - ((1 - t["pi"]) * t["f_S"] + t["pi"] * t["f_j"])
        assert np.max(np.abs(mix)) <= 1e-12, k
        a = t["f_S"] - t["f_j"]
        dl = (t["f_S"] - t["tau"]) ** 2 - (t["f_Pp"] - t["tau"]) ** 2
        rhs = t["pi"] ** 2 * a**2 + 2 * t["pi"] * a * (t["f_Pp"] - t["tau"])
        np.testing.assert_allclose(dl, rhs, rtol=0, atol=1e-10)
    row = bayes_map.pair_row(sets, pool, S, j)
    assert row["lemma_resid"] <= 1e-10


@pytest.mark.parametrize("S, j", [(("S",), "V2e0.4"), (("S", "D1_0.2"), "I0.237"),
                                  (("I0.237",), "S")])  # fmt: skip
def test_lemma_expectations_hold_within_standard_errors(sets, pool, S, j):
    Pp = S + (j,)
    w = 1.0 / len(Pp)
    T = {k: bayes_map.pair_on_set(sets[k], pool, S, j) for k in Pp}
    d = {k: (t["f_S"] - t["tau"]) ** 2 - (t["f_Pp"] - t["tau"]) ** 2 for k, t in T.items()}
    tj = T[j]
    a = tj["f_S"] - tj["f_j"]
    pi = tj["pi"]
    N = len(a)
    row = bayes_map.pair_row(sets, pool, S, j)

    # Delta_B(P') - alpha'_j E_j[pi a^2]: on Q_j the per-task term w (d - pi a^2), elsewhere w d
    var = w**2 * np.var(d[j] - pi * a**2) / N + sum(w**2 * np.var(d[k]) / N for k in S)
    assert abs(row["dB_Pp"] - row["lemma_gain"]) <= Z_TOL * np.sqrt(var)
    # Delta_B(Q_j) - E_j[(2 pi - pi^2) a^2] is the mean cross term on Q_j
    cross = d[j] - (2 * pi - pi**2) * a**2
    assert abs(row["dB_Qj"] - row["lemma_Qj"]) <= Z_TOL * np.sqrt(np.var(cross) / N)
    # the existing families' change
    var = w**2 * np.var(pi * (1 - pi) * a**2) / N + sum(w**2 * np.var(d[k]) / N for k in S)
    assert abs(row["dB_S"] - row["lemma_S"]) <= Z_TOL * np.sqrt(var)
    assert row["lemma_S"] <= 0 <= row["lemma_gain"] <= row["lemma_ub"]


# 2. Stratified quantities -----------------------------------------------------------------


def test_row_is_the_weighted_sum_over_the_sets(sets, pool):
    S, j = ("S", "D1_0.2"), "V2e0.4"
    Pp = S + (j,)
    T = {k: bayes_map.pair_on_set(sets[k], pool, S, j) for k in Pp}
    risk = {k: np.mean((t["f_Pp"] - t["tau"]) ** 2) for k, t in T.items()}
    gain = {k: np.mean((t["f_S"] - t["tau"]) ** 2) - risk[k] for k, t in T.items()}
    row = bayes_map.pair_row(sets, pool, S, j)
    w = 1 / 3
    assert row["R_Pp_fPp"] == pytest.approx(w * sum(risk.values()), rel=1e-12)
    assert row["dB_Pp"] == pytest.approx(w * sum(gain.values()), rel=1e-12)
    assert row["dB_Qj"] == pytest.approx(gain[j], rel=1e-12)
    assert row["dB_S"] == pytest.approx(w * (gain["S"] + gain["D1_0.2"]), rel=1e-12)
    assert row["dB_Pp_rel"] == pytest.approx(row["dB_Pp"] / row["R_Pp_fPp"])
    assert row["K"] == 2 and row["S"] == "S+D1_0.2" and row["j"] == "V2e0.4"
    assert 0 <= row["label_floor"] <= row["label_err"] + 0.05  # beta known: no worse, up to noise
    assert 0 < row["bc_data"] <= 1.0 + 0.05


# 3. Stage b's bootstrap -------------------------------------------------------------------


def test_bootstrap_matrix_form_equals_a_loop(sets, pool):
    bank = ("S", "V2e0.4", "D1_0.2")
    small = {k: {x: v[:40] for x, v in sets[k].items()} for k in bank}
    n_boot = 30
    boot = bayes_map.bootstrap_risks(small, pool, bank, kmax=2, n_boot=n_boot, seed=3)
    counts = bayes_map.resample_counts(40, n_boot, seed=3, index=list(pool).index("D1_0.2"))
    P = ("S", "V2e0.4")
    t = bayes_map.pair_on_set(small["D1_0.2"], pool, P[:1], P[1])
    loss = (t["f_Pp"] - t["tau"]) ** 2
    loop = np.array([np.sum(c * loss) / 40 for c in counts])
    np.testing.assert_allclose(boot[(P, "D1_0.2")], loop, rtol=1e-12)
    assert counts.shape == (n_boot, 40) and np.all(counts.sum(1) == 40)


def test_subsets_table_cis_and_measurable_rule(sets, pool):
    bank = FAMS
    rows = bayes_map.subsets_table(sets, pool, bank, kmax=2, n_boot=200, seed=0)
    pairs = [(S, j) for K in (1, 2) for S in combinations(bank, K) for j in bank if j not in S]
    assert len(rows) == len(pairs)
    for r in rows:
        assert r["dB_Pp_lo"] <= r["dB_Pp_hi"] and r["dB_Qj_lo"] <= r["dB_Qj_hi"]
        rule = r["dB_Pp_lo"] > 0 and r["dB_Pp"] >= DELTA_B_MIN * r["R_Pp_fPp"]
        assert r["measurable"] == rule
    again = bayes_map.subsets_table(sets, pool, bank, kmax=2, n_boot=200, seed=0)
    assert [r["dB_Pp_lo"] for r in again] == [r["dB_Pp_lo"] for r in rows]


# 4. Stage a and the proposal -----------------------------------------------------------


def test_pairs_table_covers_every_ordered_pair_once(sets, pool):
    rows = bayes_map.pairs_table(sets, pool)
    keys = [(r["S"], r["j"]) for r in rows]
    assert sorted(keys) == sorted((k, j) for k in FAMS for j in FAMS if j != k)
    assert all(r["K"] == 1 and r["spread_S_bh"] == 0.0 for r in rows)
    assert all("dB_Pp_lo" not in r for r in rows)  # stage a: point estimates only


def test_propose_bank_gives_a_reason_per_family(sets, pool):
    rows = bayes_map.pairs_table(sets, pool)
    prop = bayes_map.propose_bank(rows, {k: pool[k] for k in FAMS}, size=3)
    names = [p["family"] for p in prop]
    assert len(names) == len(set(names)) <= 3 and names[0] == "S"
    assert all(p["reason"] for p in prop)


# 5. The script ---------------------------------------------------------------------------


def _run(*args):
    return subprocess.run(
        [sys.executable, *map(str, args)], check=False, capture_output=True, text=True
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("b0")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 40)
    assert r.returncode == 0, r.stderr
    r = _run(
        REPO / "scripts" / "make_evalsets.py", root / "sets", 40, "--pool", "--allow-dirty",
        "--families", ",".join(FAMS), "--earlier-dir", root / "earlier",
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def test_script_stage_a_and_b(built):
    out_a, out_b = built / "a", built / "b"
    r = _run(REPO / "scripts" / "b0_map.py", "a", "--evalsets", built / "sets", "--out", out_a,
             "--allow-dirty", "--bank-size", 3, "--partial-pool")  # fmt: skip
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader((out_a / "table.csv").open()))
    assert len(rows) == len(FAMS) * (len(FAMS) - 1)
    summ = json.loads((out_a / "summary.json").read_text())
    assert summ["stage"] == "a" and summ["lemma_resid_max"] <= 1e-10
    assert [s["family"] for s in summ["sets"]] == list(FAMS)
    prop = json.loads((out_a / "proposed_bank.json").read_text())
    assert 1 <= len(prop["bank"]) <= 3
    r = _run(REPO / "scripts" / "b0_map.py", "b", "--evalsets", built / "sets", "--out", out_b,
             "--bank", "S,V2e0.4,D1_0.2", "--kmax", 2, "--workers", 2, "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    with gzip.open(out_b / "table.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 2 + 3 * 1 and "point_measurable" in rows[0]
    assert "dB_Pp_lo" not in rows[0]  # point estimates only; CIs come from the ci stage
    summ = json.loads((out_b / "summary.json").read_text())
    assert summ["stage"] == "b" and summ["bank"] == ["S", "V2e0.4", "D1_0.2"] and summ["kmax"] == 2
    assert summ["pairs"] == 9 and sum(v[1] for v in summ["point_measurable_by_K"].values()) == 9
    assert summ["lemma_resid_max"] <= 1e-10
    # the ci stage: CIs for the pairs of a B1 design drawn from the bank
    from cpfn.eval import b1_design

    design = b1_design.space_filling_design(["S", "V2e0.4", "D1_0.2"], candidate_pool(), 4,
                                            kmax=2, seed=0)  # fmt: skip
    (built / "design.json").write_text(json.dumps(design))
    r = _run(REPO / "scripts" / "b0_map.py", "ci", "--evalsets", built / "sets", "--out", out_b,
             "--design", built / "design.json", "--n-boot", 50, "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    ci = list(csv.DictReader((out_b / "ci.csv").open()))
    assert [(c["S"], c["j"]) for c in ci] == [("+".join(p["S"]), p["j"]) for p in design["pairs"]]
    assert {"dB_Pp_lo", "dB_Pp_hi", "dB_Qj_lo", "dB_Qj_hi", "measurable"} <= set(ci[0])
    sci = json.loads((out_b / "summary_ci.json").read_text())
    assert sci["n_boot"] == 50 and sci["pairs"] == len(design["pairs"])
    for stage, table in (("a", out_a / "table.csv"), ("b", out_b / "table.csv.gz")):
        fig = built / f"b0_{stage}.pdf"  # the figures read the tables
        r = _run(REPO / "analysis" / "fig_b0.py", "--stage", stage, "--table", table,
                 "--out", fig)  # fmt: skip
        assert r.returncode == 0 and fig.stat().st_size > 0, r.stderr


def test_ci_stage_refuses_a_design_outside_the_sets(built, tmp_path):
    from cpfn.eval import b1_design

    design = b1_design.space_filling_design(["S", "W", "D1_0.2"], candidate_pool(), 3, kmax=1)
    (tmp_path / "design.json").write_text(json.dumps(design))
    r = _run(REPO / "scripts" / "b0_map.py", "ci", "--evalsets", built / "sets", "--out",
             tmp_path, "--design", tmp_path / "design.json", "--allow-dirty")  # fmt: skip
    assert r.returncode != 0 and "W" in r.stderr


def test_script_refuses_a_set_that_does_not_match_the_manifest(built, tmp_path):
    import shutil

    sets = tmp_path / "sets"
    shutil.copytree(built / "sets", sets)
    man = json.loads((sets / "pool_manifest.json").read_text())
    man["sets"][1]["sha256"] = "0" * 64
    (sets / "pool_manifest.json").write_text(json.dumps(man))
    r = _run(REPO / "scripts" / "b0_map.py", "a", "--evalsets", sets, "--out", tmp_path / "a",
             "--allow-dirty")  # fmt: skip
    assert r.returncode != 0 and "SHA-256" in r.stderr


# 6. The pilot's Delta_B (slow: N = 20,000) -------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("name, delta_b", [("conf_s00.1_mix", 0.005642241315895531),
                                           ("conf_s00.1_strong", 0.11479723215039771)])  # fmt: skip
def test_pilot_delta_b_is_reproduced(name, delta_b):
    """results/pilot/pilot_summary.json: Delta_B = R(f_P0) - R(f_P0.05) on the set, W + S."""
    from cpfn.priors.earlier_sets import confounding_sets
    from cpfn.priors.families import FamilyPrior, family_experts, sample_families

    pool = candidate_pool()
    _, s0, qa, seed = next(t for t in confounding_sets() if t[0] == name)
    assert s0 == pool["W"].s  # both sets are the W + S pair
    D = sample_families(
        FamilyPrior((pool["W"], pool["S"]), (1 - qa, qa)), 20000, np.random.default_rng(seed)
    )
    f, logm = family_experts(D, FamilyPrior.uniform((pool["W"], pool["S"])))
    E = {"tau": D["tau"], "f": f, "logm": logm}
    r0 = bayes_map.risk(E, [0, 1], (1.0, 0.0))
    r1 = bayes_map.risk(E, [0, 1], (0.95, 0.05))
    assert r0 - r1 == pytest.approx(delta_b, abs=1e-10)


# 7. Stage b: point estimates in parallel; CIs on given pairs ------------------------------


def test_cached_beta_logpdf_gives_the_same_row(sets, pool):
    cache = bayes_map.beta_logpdf(sets, pool, FAMS)
    for S, j in [(("S",), "V2e0.4"), (("S", "D1_0.2"), "I0.237"), (("V2e0.4", "I0.237"), "S")]:
        assert bayes_map.pair_row(sets, pool, S, j, beta_lp=cache) == bayes_map.pair_row(
            sets, pool, S, j
        )


def test_subsets_points_are_the_pair_rows_and_parallel_equals_sequential(sets, pool):
    small = {k: {x: v[:300] for x, v in sets[k].items()} for k in FAMS}
    pairs = [(S, j) for K in (1, 2, 3) for S in combinations(FAMS, K) for j in FAMS if j not in S]
    seq = list(bayes_map.subsets_points(small, pool, FAMS, kmax=3, workers=1))
    assert [(r["S"], r["j"]) for r in seq] == [("+".join(S), j) for S, j in pairs]
    assert seq[7] == bayes_map.pair_row(small, pool, *pairs[7])
    assert all("dB_Pp_lo" not in r and "point_measurable" in r for r in seq)
    par = list(bayes_map.subsets_points(small, pool, FAMS, kmax=3, workers=2))
    assert par == seq


def test_pairs_ci_equals_the_full_bootstrap_on_the_same_pairs(sets, pool):
    full = bayes_map.subsets_table(sets, pool, FAMS, kmax=2, n_boot=200, seed=0)
    pick = [full[1], full[9], full[-1]]
    pairs = []
    for r in pick:
        S = r["S"].split("+")
        pairs.append({"S": S, "j": r["j"], "Pp": [k for k in FAMS if k in S or k == r["j"]]})
    ci = bayes_map.pairs_ci(sets, pool, pairs, n_boot=200, seed=0)
    assert [(c["S"], c["j"]) for c in ci] == [(r["S"], r["j"]) for r in pick]
    for c, r in zip(ci, pick):
        for k in ("dB_Pp_lo", "dB_Pp_hi", "dB_Qj_lo", "dB_Qj_hi"):
            assert c[k] == pytest.approx(r[k], rel=1e-12, abs=1e-15)
        assert c["measurable"] == r["measurable"] and c["dB_Pp"] == r["dB_Pp"]
