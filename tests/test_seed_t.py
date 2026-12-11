"""The seed-replicate t and the H2 power rule, on synthetic data.

H2's TOST, H3's b_K and H4's r are computed once per seed number, SE^2 = var(T_s)/n + the
task-only bootstrap variance, t on n - 1 df (3 for B1's four seeds, 2 for H4 on B2's three); the
joint bootstrap stays descriptive and Holm reads the seed-t p-values. The power rule decides on
the seed-t half-width at tau = 0; the earlier z rule (z_nov24) and the beside half-widths are
reported, not deciding.
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import bayes_map, prior_exp, stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b2_h4_and_family_term as t24

ps, b2s = t24.ps, t24.b2s
SEED_T_SPEC = {**t24.SPEC, "inference": "seed_t"}
SEED_T_PART = t24.SEED_T_PART  # 3 df for H2 and H3 (B1's four seeds), 2 df for H4 (B2's three)
PRE = "joint bootstrap (before the seed-replicate t)"
TAIL = (105000, 107500, 109375)  # the fixtures' registered tail steps
# per-run SD models a (K + 1)^p of the three H2 measures, as the --power tests pass them (--sd)
MODELS = {"Qj": {"a": 0.01, "p": 1.0}, "Pp": {"a": 0.01, "p": 1.0}, "S": {"a": 0.014, "p": 0.0}}
Z90 = 1.6448536269514722  # z_0.95, the earlier z rule's quantile
T3_95 = 2.3533634348018264  # t_{3, 0.95}


def _t2_sf(t):
    """P(T_2 >= t), Student's t on 2 df in closed form (independent of scipy)."""
    return 0.5 - t / (2 * math.sqrt(2 + t * t))


def _t2_ppf(u):
    """The u-quantile of Student's t on 2 df in closed form."""
    return (2 * u - 1) / math.sqrt(2 * u * (1 - u))


def _t3_sf(t):
    """P(T_3 >= t), Student's t on 3 df in closed form (independent of scipy)."""
    x = t / math.sqrt(3)
    return 0.5 - (x / (1 + x * x) + math.atan(x)) / math.pi


# 1. The formulas by hand ------------------------------------------------------------------------


def test_the_seed_t_by_hand():
    per_seed = [0.10, 0.13, 0.07]
    draws = np.array([0.095, 0.105, 0.10, 0.11, 0.09])
    r = ps.seed_t_test(per_seed, draws, null=0.0, side="greater")
    var_seed = (0.0**2 + 0.03**2 + 0.03**2) / 2 / 3  # sample variance over seeds, over n = 3
    var_task = (0.005**2 + 0.005**2 + 0.0 + 0.01**2 + 0.01**2) / 4  # ddof 1 over 5 draws
    se = math.sqrt(var_seed + var_task)
    assert r["point"] == pytest.approx(0.10, rel=1e-12)
    assert r["per_seed"] == pytest.approx(per_seed, rel=1e-12)
    assert r["n_seeds"] == 3 and r["df"] == 2
    assert r["var_seed"] == pytest.approx(var_seed, rel=1e-10)
    assert r["var_task"] == pytest.approx(var_task, rel=1e-10)
    assert r["se"] == pytest.approx(se, rel=1e-10)
    assert r["t"] == pytest.approx(0.10 / se, rel=1e-10)
    assert r["p"] == pytest.approx(_t2_sf(0.10 / se), rel=1e-9)
    assert r["null"] == 0.0 and r["side"] == "greater"
    # side "less" against another null: P(T_2 <= t)
    r = ps.seed_t_test(per_seed, draws, null=0.12, side="less")
    t = (0.10 - 0.12) / se
    assert r["t"] == pytest.approx(t, rel=1e-10) and r["p"] == pytest.approx(_t2_sf(-t), rel=1e-9)
    # four seeds: var over n = 4 and t on 3 df
    r = ps.seed_t_test([0.1, 0.13, 0.07, 0.1], draws)
    assert r["df"] == 3 and r["var_seed"] == pytest.approx(np.var([0.1, 0.13, 0.07, 0.1],
                                                                  ddof=1) / 4, rel=1e-10)  # fmt: skip


def test_the_seed_t_tost_by_hand():
    per_seed = [0.01, -0.02, 0.04]
    draws = np.array([0.012, 0.008, 0.01, 0.0105, 0.0095])
    r = ps.seed_t_tost(per_seed, draws, margin=0.1, alpha=0.05)
    var_seed = (0.0 + 0.03**2 + 0.03**2) / 2 / 3
    var_task = float(np.var(draws, ddof=1))
    se = math.sqrt(var_seed + var_task)
    t_lower, t_upper = (0.01 + 0.1) / se, (0.01 - 0.1) / se
    assert r["point"] == pytest.approx(0.01, rel=1e-10) and r["df"] == 2
    assert r["se"] == pytest.approx(se, rel=1e-10) and r["margin"] == 0.1
    assert r["t_lower"] == pytest.approx(t_lower, rel=1e-10)
    assert r["t_upper"] == pytest.approx(t_upper, rel=1e-10)
    assert r["p_lower"] == pytest.approx(_t2_sf(t_lower), rel=1e-9)  # H0: theta <= -margin
    assert r["p_upper"] == pytest.approx(_t2_sf(-t_upper), rel=1e-9)  # H0: theta >= margin
    assert r["p"] == max(r["p_lower"], r["p_upper"])
    assert r["equivalent"] is (r["p"] < 0.05)
    q = _t2_ppf(0.95)  # 2.919986: the 90% t interval, the TOST's own interval at alpha 0.05
    assert r["ci"] == pytest.approx([0.01 - q * se, 0.01 + q * se], rel=1e-9)
    # inside the margins exactly when equivalent
    assert r["equivalent"] is (-0.1 < r["ci"][0] and r["ci"][1] < 0.1)


def test_a_zero_se_gives_a_conservative_p():
    # no seed and no task variation at the null: t is undefined, p = 1 (not a rejection)
    r = ps.seed_t_test([0.0, 0.0, 0.0], np.zeros(5), null=0.0)
    assert r["se"] == 0.0 and r["p"] == 1.0
    r = ps.seed_t_test([0.25, 0.25, 0.25], np.full(5, 0.25), null=0.0)  # exact binary values
    assert r["t"] == math.inf and r["p"] == 0.0


# 2. The size under a common seed effect that loads on K ---------------------------------------


def _size(rho, n_rep, rng_seed, beta=0.0, B=100, N=100, per_K=5):
    """Rejection rates at one-sided 0.025 of (the seed-replicate t, a naive pooled OLS z test)
    for H3's b_K on synthetic pairs at K = 1 to 6: three seed numbers, each with a common effect
    u_s shared by every prior with correlation rho and scaled by 0.01 (K + 1) (K-scaled seed
    noise, so it loads on K), a task effect per pair common to its
    seeds (the same eval set), and seed x task noise. The task-only bootstrap resamples tasks
    per family set (six sets, each shared by its pairs), seeds fixed."""
    rng = np.random.default_rng(rng_seed)
    Ks = np.repeat(np.arange(1, 7), per_K).astype(float)
    P, S = len(Ks), 3
    X = np.column_stack([np.ones(P), Ks])
    row = np.linalg.pinv(X)[1]
    fam = np.arange(P) % 6
    rej_t = rej_naive = 0
    for _ in range(n_rep):
        u = rng.normal(size=S)
        v = rng.normal(size=(S, P))
        seed_eff = 0.01 * (Ks + 1) * (math.sqrt(rho) * u[:, None] + math.sqrt(1 - rho) * v)
        task = 0.05 * rng.normal(size=(P, N))
        noise = 0.05 * rng.normal(size=(S, P, N))
        y = beta * Ks[None, :, None] + seed_eff[:, :, None] + task[None] + noise  # (S, P, N)
        per_seed = y.mean(axis=2) @ row  # b_K on each seed number's runs
        ybar = y.mean(axis=0)
        boot = np.empty((P, B))
        for f in range(6):
            idx = rng.integers(N, size=(B, N))
            C = np.bincount((idx + N * np.arange(B)[:, None]).ravel(), minlength=N * B)
            boot[fam == f] = ybar[fam == f] @ C.reshape(B, N).T / N
        r = ps.seed_t_test(per_seed, row @ boot, null=0.0, side="greater")
        rej_t += r["p"] < 0.025
        # naive: every (seed, pair) value an independent row, OLS SE, normal p
        yy, XX = y.mean(axis=2).ravel(), np.tile(X, (S, 1))
        b = np.linalg.lstsq(XX, yy, rcond=None)[0]
        res = yy - XX @ b
        se = math.sqrt(res @ res / (len(yy) - 2) * np.linalg.inv(XX.T @ XX)[1, 1])
        rej_naive += 0.5 * math.erfc(b[1] / se / math.sqrt(2)) < 0.025
    return rej_t / n_rep, rej_naive / n_rep


@pytest.mark.parametrize("rho", [0.0, 0.3, 1.0])
def test_the_seed_t_keeps_its_size_when_the_seed_effect_loads_on_K(rho):
    # 600 replications: Monte Carlo SE about 0.0064 at a true size of 0.025
    size, naive = _size(rho, 600, 20 + int(10 * rho))
    assert 0.005 <= size <= 0.05, (rho, size)
    if rho == 1.0:  # the case a naive pooled analysis gets wrong
        assert naive > 0.10, naive


@pytest.mark.slow
def test_the_seed_t_size_at_more_replications():
    # 4,000 replications per rho: Monte Carlo SE about 0.0025.
    # Measured: 0.013, 0.019, 0.022 at rho 0, 0.3, 1 (naive pooled OLS
    # 0.035, 0.091, 0.235). The seed-t is at or below its level: never above 0.025 + 4 MC SE; at
    # rho 0 it is conservative, because the task term floors SE^2 exactly where the 2-df seed
    # variance comes out small (a pure t on the three seeds gave 0.030 there)
    for rho in (0.0, 0.3, 1.0):
        size, naive = _size(rho, 4000, 100 + int(10 * rho))
        print(f"rho {rho}: seed-t size {size:.4f}, naive pooled {naive:.4f}")
        assert 0.008 <= size <= 0.035, (rho, size)
        assert naive >= size, (rho, naive, size)


# 3. The per-seed joint bootstrap is seed s's task-only bootstrap ------------------------------


def _toy_pairs(n_seeds=3, C=2, N=40):
    """Two pairs on three toy family sets ("a", "b", "c") whose priors share arrays."""
    rng = np.random.default_rng(5)
    tau = {k: rng.normal(size=N) for k in "abc"}
    f = {(p, k): tau[k] + 0.3 * rng.normal(size=N) for p in ("a", "ab", "ac") for k in "abc"}
    net = {(p, k): f[p, k][None, None] + 0.1 * rng.normal(size=(n_seeds, C, N))
           for p in ("a", "ab", "ac") for k in "abc"}  # fmt: skip
    out = []
    for S, j in ((("a",), "b"), (("a",), "c")):
        Pp = "a" + j
        per_set = {k: {"tau": tau[k], "f_P": f["a", k], "f_Pp": f[Pp, k], "f_Q": tau[k] + 0.2,
                       "net_P": net["a", k], "net_Pp": net[Pp, k]} for k in ("a", j)}  # fmt: skip
        measures = {"Pp": ([("a", 0.5), (j, 0.5)], "Pp"), "Qj": ([(j, 1.0)], "own"),
                    "S": ([("a", 0.5)], "own")}  # fmt: skip
        out.append({"S": S, "j": j, "per_set": per_set, "measures": measures,
                    "seeds": {"P": list(range(n_seeds)), "Pp": list(range(n_seeds))},
                    "groups": {"P": "a", "Pp": Pp}})  # fmt: skip
    return out


def test_per_seed_joint_is_the_task_only_bootstrap_of_one_seed():
    pairs = _toy_pairs()
    n_boot, seed = 17, 3
    draws = {}
    for s in (0, 1, 2):
        keep, J = ps.per_seed_joint(pairs, [], s, n_boot, seed)
        assert keep == [0, 1]
        # brute force: the same resample stream (two identical replicate rows, one seed group)
        n_tasks = {k: 40 for k in J["families"]}
        want = {i: {m: [] for m in p["measures"]} for i, p in enumerate(pairs)}
        for tasks, _ in stats.seed_task_resamples(n_tasks, {"seeds": 2}, n_boot, seed):
            for i, p in enumerate(pairs):
                for m, (items, _) in p["measures"].items():
                    g = 0.0
                    for k, w in items:
                        d, t = p["per_set"][k], tasks[k]
                        err = ((d["net_Pp"][s] - d["tau"]) ** 2)[:, t].mean()
                        g += w * (err - ((d["f_Pp"] - d["tau"]) ** 2)[t].mean())
                    want[i][m].append(g)
        for i, (p, o) in enumerate(zip(pairs, J["pairs"])):
            for m in p["measures"]:
                np.testing.assert_allclose(o["joint"][m]["G_Pp"], want[i][m], rtol=1e-10)
                np.testing.assert_allclose(o["corrected"][m]["G_Pp"], want[i][m], rtol=1e-10)
                # the point is seed s's own risk
                items = p["measures"][m][0]
                pt = sum(w * (np.mean((p["per_set"][k]["net_Pp"][s] - p["per_set"][k]["tau"]) ** 2)
                              - np.mean((p["per_set"][k]["f_Pp"] - p["per_set"][k]["tau"]) ** 2))
                         for k, w in items)  # fmt: skip
                assert o["point"][m]["G_Pp"] == pytest.approx(pt, rel=1e-10)
        draws[s] = J["families"]
    assert draws[0] == draws[1] == draws[2]  # the same sets, so the same task indices per seed


def test_per_seed_joint_leaves_out_a_pair_whose_run_was_removed():
    pairs = _toy_pairs()
    keep, J = ps.per_seed_joint(pairs, [], 1, 5, 0, dropped={"ac": {1}})
    assert keep == [0] and len(J["pairs"]) == 1 and J["pairs"][0]["j"] == "b"
    keep, J = ps.per_seed_joint(pairs, [], 0, 5, 0, dropped={"ac": {1}})
    assert keep == [0, 1]


# 4. The analysis on the end-to-end tree of tests/test_b2_h4_and_family_term.py ---------------------


@pytest.fixture(scope="module")
def evalsets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    r = t24._run(REPO / "scripts" / "make_evalsets.py", root / "earlier", t24.NT)
    assert r.returncode == 0, r.stderr
    r = t24._run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", t24.NT, "--pool",
                 "--allow-dirty", "--families", ",".join(t24.BANK), "--earlier-dir",
                 root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root / "evalsets"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, evalsets):
    """tests/test_b2_h4_and_family_term.py's six-pair design with its B1 and B2 runs and ci.csv."""
    root = tmp_path_factory.mktemp("seedt")
    design = t24._design()
    (root / "design.json").write_text(json.dumps(design))
    t24.write_b1(root / "runs" / "b1", evalsets, design)
    cells = t24.write_b2_configs(root / "configs" / "b2")
    t24.write_b2_runs(root / "runs", evalsets, cells)
    t24._ci_csv(root / "ci.csv")
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


@pytest.fixture
def b2work(work, evalsets):
    (work.parent / "sets_link").symlink_to(evalsets)  # where t24._b2 reads the sets
    return work


@pytest.fixture
def seedt(b2work, evalsets):
    """b2_summary.py and prior_summary.py with the seed-t spec on the six-pair fixture."""
    b2 = t24._b2(b2work)
    summ = t24._ps(b2work, evalsets, SEED_T_SPEC, "--b2-summary",
                   b2work / "b2out" / "b2_summary.json")  # fmt: skip
    return b2work, b2, summ


def _arm(work, prior, k, s):
    rd = work / "runs" / "b1" / "+".join(prior) / f"seed{s}" / "curve"
    return np.stack([np.load(rd / f"pred_fam_{k}_step{st}.npy") for st in TAIL])


def _risk(pred, tau):
    return float(np.mean((np.asarray(pred) - tau) ** 2))


def _by_hand(work, evalsets):
    """Per seed: the pooled gap/unit on Q_j over the near pairs (H2's Q_j statistic) and H3's b_K
    on K with the singleton offset (the fixture's spec: covariates ["K"]), from the run files."""
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(t24.BANK))
    design = json.loads((work / "design.json").read_text())
    h2, h3 = [], []
    for s in t24.B1_SEEDS:
        gaps, ys, Ks = [], [], []
        for p in design["pairs"]:
            S, j, Pp = p["S"], p["j"], p["Pp"]
            E, tau = sets[j], sets[j]["tau"]
            fP, fPp = t24._fP(E, pool, S), t24._fP(E, pool, Pp)
            fj = E["f"][:, list(pool).index(j)]
            unit = _risk(fj, tau)
            rP, rPp = _risk(_arm(work, S, j, s), tau), _risk(_arm(work, Pp, j, s), tau)
            if ("+".join(S), j) in t24.NEAR:
                gaps.append(((rP - rPp) - (_risk(fP, tau) - _risk(fPp, tau))) / unit)
            e_j = (rPp - _risk(fPp, tau)) / unit
            alone = (_risk(_arm(work, [j], j, s), tau) - unit) / unit
            ys.append(e_j - alone)
            Ks.append(len(S))
        h2.append(float(np.mean(gaps)))
        X = np.column_stack([np.ones(len(Ks)), Ks])
        h3.append(float(np.linalg.lstsq(X, np.array(ys), rcond=None)[0][1]))
    return h2, h3


def test_the_registered_tests_are_the_seed_t_by_hand(seedt, evalsets):
    work, b2, summ = seedt
    c = summ["confirmatory"]
    assert c["inference"] == "seed_t"
    meta = c["seed_t"]
    # B1's four seeds: H2 and H3 on 3 df
    # df_registered: n_seeds - 1; each test block records the df it used
    assert meta["df_registered"] == 3 and meta["n_seeds"] == 4 and meta["seeds"] == [0, 1, 2, 3]
    assert meta["task_draws_shared_across_seeds"] is True
    assert meta["pairs_per_seed"] == {"0": 6, "1": 6, "2": 6, "3": 6}
    h2_hand, h3_hand = _by_hand(work, evalsets)
    # H2: the Q_j statistic per seed, its seed-t TOST, and the IUT over the three measures
    q = c["h2"]["seed_t"]["by_measure"]["Qj"]
    assert q["per_seed"] == pytest.approx(h2_hand, rel=1e-9)
    assert q["point"] == pytest.approx(np.mean(h2_hand), rel=1e-9)
    assert q["var_seed"] == pytest.approx(np.var(h2_hand, ddof=1) / 4, rel=1e-9)
    assert q["se"] == pytest.approx(math.sqrt(q["var_seed"] + q["var_task"]), rel=1e-12)
    assert q["var_task"] > 0 and q["df"] == 3 and q["n_pairs"] == 3
    assert q["p_lower"] == pytest.approx(_t3_sf((q["point"] + 0.1) / q["se"]), rel=1e-9)
    assert q["p_upper"] == pytest.approx(_t3_sf(-(q["point"] - 0.1) / q["se"]), rel=1e-9)
    by = c["h2"]["seed_t"]["by_measure"]
    assert set(by) == {"Pp", "Qj", "S"}
    assert c["h2"]["seed_t"]["p"] == max(r["p"] for r in by.values()) == c["h2"]["p"]
    # the seed mean is the main analysis' pooled point (every pair has every seed)
    for m in ("Pp", "Qj", "S"):
        assert by[m]["point"] == pytest.approx(c["h2"]["by_measure"][m]["point"], rel=1e-9)
    # the joint bootstrap's TOST stays beside it, descriptive
    assert c["h2"]["p_bootstrap"] == max(r["p"] for r in c["h2"]["by_measure"].values())
    # H3: b_K per seed with the singleton offset, one-sided t on 3 df
    h3 = c["h3"]["seed_t"]
    assert h3["per_seed"] == pytest.approx(h3_hand, rel=1e-8)
    assert h3["point"] == pytest.approx(c["h3"]["fit"]["coef"]["K"], rel=1e-9)
    assert h3["coefficient"] == "K" and h3["side"] == "greater" and h3["df"] == 3
    assert h3["var_seed"] == pytest.approx(np.var(h3_hand, ddof=1) / 4, rel=1e-8)
    assert h3["t"] == pytest.approx(h3["point"] / h3["se"], rel=1e-12)
    assert h3["p"] == pytest.approx(_t3_sf(h3["t"]), rel=1e-9) and h3["identified"] is True
    assert c["h3"]["p"] == h3["p"] and c["h3"]["p_bootstrap"] == c["h3"]["fit"]["p_greater"]["K"]
    # H4: b2_summary's seed-t on B2's own three seeds (2 df), read as it is
    assert c["h4"]["seed_t"] == b2["h4"]["seed_t"] and c["h4"]["p"] == b2["h4"]["seed_t"]["p"]
    assert c["h4"]["seed_t"]["df"] == 2 and c["h4"]["seed_t"]["seeds_used"] == [0, 1, 2]
    assert c["h4"]["p_bootstrap"] == b2["h4"]["p_by_kind"]["corrected"]
    # Holm reads the seed-t p-values; the family and the levels are unchanged
    assert set(c["holm"]) == {"H2", "H3", "H4"}
    assert c["holm"]["H2"]["p"] == c["h2"]["seed_t"]["p"]
    assert c["holm"]["H3"]["p"] == h3["p"] and c["holm"]["H4"]["p"] == b2["h4"]["seed_t"]["p"]
    assert want_holm(c) == c["holm"]
    assert SEED_T_PART not in summ["registered_complete"]["missing"]


def want_holm(c):
    return stats.holm({"H2": c["h2"]["seed_t"]["p"], "H3": c["h3"]["seed_t"]["p"],
                       "H4": c["h4"]["seed_t"]["p"]})  # fmt: skip


def test_b2_summary_computes_h4s_seed_t_by_hand(b2work, evalsets):
    out = t24._b2(b2work)
    st = out["h4"]["seed_t"]
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(t24.BANK))
    per_seed = []
    for s in t24.B2_SEEDS:
        num = den = 0.0
        for p in t24.B2_PAIRS:
            k, j = p["S"][0], p["j"]
            tau = sets[j]["tau"]
            f = t24._fP(sets[j], pool, t24._bank_order({k, j}))
            e = {}
            for arm, steps in (("rep", t24.S_BUDGET), ("acc", 2 * t24.S_BUDGET)):
                rd = b2work / "runs" / "b2" / f"{k}_add_{j}" / arm / f"seed{s}" / "curve"
                pred = np.stack([np.load(rd / f"pred_fam_{j}_step{steps - 3125 * i}.npy")
                                 for i in (2, 1, 0)])  # fmt: skip
                e[arm] = _risk(pred, tau) - _risk(f, tau)
            num += e["rep"] - e["acc"]
            den += e["rep"]
        per_seed.append(num / den)
    assert st["per_seed"] == pytest.approx(per_seed, rel=1e-9)
    assert st["point"] == pytest.approx(np.mean(per_seed), rel=1e-9)
    assert st["var_seed"] == pytest.approx(np.var(per_seed, ddof=1) / 3, rel=1e-9)
    assert st["null"] == 0.5 and st["side"] == "greater" and st["df"] == 2
    assert st["t"] == pytest.approx((st["point"] - 0.5) / st["se"], rel=1e-12)
    assert st["p"] == pytest.approx(_t2_sf(st["t"]), rel=1e-9)
    assert "the deciding test of H4" in st["role"]
    # the pooled r and its bootstrap interval and p stay, descriptive
    assert out["h4"]["p"] == out["h4"]["p_by_kind"]["corrected"]
    assert "descriptive" in out["h4"]["bootstrap_role"]


def test_load_b2_refuses_a_b2_summary_without_the_seed_t(work):
    path = t24._b2_record(work)
    with pytest.raises(SystemExit) as e:
        ps.load_b2(path, SEED_T_SPEC)
    assert "seed_t" in str(e.value.code)
    assert ps.load_b2(path, t24.SPEC)["h4"]["p"] == 0.2  # older spec: as before


def test_an_older_spec_reads_as_the_joint_bootstrap_and_fails_the_part(b2work, evalsets):
    t24._b2(b2work)
    summ = t24._ps(b2work, evalsets, t24.SPEC, "--b2-summary",
                   b2work / "b2out" / "b2_summary.json")  # fmt: skip
    c = summ["confirmatory"]
    assert c["inference"] == PRE and "seed_t" not in c["h2"] and "seed_t" not in c["h3"]
    assert c["h2"]["p"] == max(r["p"] for r in c["h2"]["by_measure"].values())  # as before
    assert summ["registered_complete"]["parts"][SEED_T_PART] is False
    assert SEED_T_PART in summ["registered_complete"]["missing"]


def test_registered_complete_requires_the_seed_t():
    # H2 and H3 on B1's four seeds (3 df), H4 on B2's three (2 df)
    st = {"df": 3, "p": 0.01}
    c = {"inference": "seed_t",
         "h2": {"near_pairs": [["S", "V4e1.6"]], "p": 0.01, "seed_t": {**st}},
         "h3": {"p": 0.02, "family_term": "singleton", "seed_t": {"df": 3, "p": 0.02}},
         "h4": {"r": 0.6, "p": 0.03, "seed_t": {"df": 2, "p": 0.03}},
         "holm": {"H2": {"p": 0.01}, "H3": {"p": 0.02}, "H4": {"p": 0.03}}}  # fmt: skip

    def part(conf):
        return ps.registered_complete(SEED_T_SPEC, {"confirmatory": conf})["parts"][SEED_T_PART]

    assert part(c) is True
    assert part({**c, "inference": PRE}) is False
    h3 = c["h3"]
    assert part({**c, "h3": {"p": 0.02, "family_term": "singleton"}}) is False  # no seed-t
    assert part({**c, "h3": {**h3, "seed_t": {"df": 1, "p": 0.02}}}) is False  # not 3 df
    # three B1 seeds (2 df) do not pass, for H2 or H3
    assert part({**c, "h3": {**h3, "seed_t": {"df": 2, "p": 0.02}}}) is False
    assert part({**c, "h2": {**c["h2"], "seed_t": {"df": 2, "p": 0.01}}}) is False
    # H4's seed-t is on B2's three seeds: 2 df, not B1's 3
    assert part({**c, "h4": {**c["h4"], "seed_t": {"df": 3, "p": 0.03}}}) is False
    assert part({**c, "holm": {**c["holm"], "H3": {"p": 0.5}}}) is False  # Holm read another p
    assert part({**c, "h2": {**c["h2"], "p": 0.4}}) is False  # H2's p is not its seed-t's
    # H2 without a near pair is not tested (p = 1): no seed-t is needed for it
    assert part({**c, "h2": {"near_pairs": [], "p": 1.0}, "holm": {k: v for k, v in
                                                                  c["holm"].items() if k != "H2"}})  # fmt: skip


def test_registered_complete_reads_four_b1_seeds_and_three_b2_seeds():
    """A summary as a four-seed B1 run writes it (seeds 0 to 3, H2 and H3 on 3 df, H4 on B2's 2
    df) holds the seeds and seed-t parts; one as a three-seed B1 run wrote it (seeds 0 to 2, every
    seed-t on 2 df) lacks both."""

    def summary(seeds, df_b1):
        conf = {"inference": "seed_t",
                "h2": {"near_pairs": [["S", "V4e1.6"]], "p": 0.01,
                       "seed_t": {"df": df_b1, "p": 0.01}},
                "h3": {"p": 0.02, "family_term": "singleton", "seed_t": {"df": df_b1, "p": 0.02}},
                "h4": {"r": 0.6, "p": 0.03, "seed_t": {"df": 2, "p": 0.03}},
                "holm": {"H2": {"p": 0.01}, "H3": {"p": 0.02}, "H4": {"p": 0.03}}}  # fmt: skip
        return {"confirmatory": conf, "seeds": seeds}

    four = ps.registered_complete(SEED_T_SPEC, summary([0, 1, 2, 3], 3))
    assert four["parts"][t24.SEEDS_PART] is True and four["parts"][SEED_T_PART] is True
    three = ps.registered_complete(SEED_T_SPEC, summary([0, 1, 2], 2))
    assert three["parts"][t24.SEEDS_PART] is False and three["parts"][SEED_T_PART] is False
    assert {t24.SEEDS_PART, SEED_T_PART} <= set(three["missing"])


def test_the_spec_names_its_inference(work, evalsets):
    spec = {**SEED_T_SPEC, "inference": "bootstrap"}
    with pytest.raises(SystemExit) as e:
        t24._ps(work, evalsets, spec)
    assert "inference" in str(e.value.code) and "seed_t" in str(e.value.code)


def test_the_sensitivity_analysis_reruns_the_seed_t_without_the_unstable_run(b2work, evalsets):
    # S+V4e1.6 seed 1 unstable: rule 1.4's sensitivity analysis keeps its seeds 0, 2 and 3, so
    # seed 1's statistics leave out the two pairs that read S+V4e1.6
    p = b2work / "runs" / "b1" / "S+V4e1.6" / "seed1" / "eval_summary.json"
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    spec = {k: v for k, v in SEED_T_SPEC.items() if k != "h4"}
    summ = t24._ps(b2work, evalsets, spec)
    sens = summ["sensitivity_excluding_unstable"]["confirmatory"]
    assert sens["inference"] == "seed_t"
    assert sens["seed_t"]["pairs_per_seed"] == {"0": 6, "1": 4, "2": 6, "3": 6}
    q = sens["h2"]["seed_t"]["by_measure"]["Qj"]
    assert q["n_pairs_per_seed"] == {"0": 3, "1": 2, "2": 3, "3": 3} and q["df"] == 3
    assert sens["holm"]["H2"]["p"] == sens["h2"]["seed_t"]["p"]
    assert sens["holm"]["H3"]["p"] == sens["h3"]["seed_t"]["p"]
    main = summ["confirmatory"]
    assert main["seed_t"]["pairs_per_seed"] == {"0": 6, "1": 6, "2": 6, "3": 6}


# 5. The power rule's beside half-widths ---------------------------------------------------------


def test_power_reports_z975_and_t_beside_the_seed_t(work):
    # the beside values rescale the earlier z half-width (under z_nov24); the decision is the
    # seed-t's. --seeds defaults to B1's four seeds, so the beside t is on 3 df.
    out = work / "power.json"
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", "Qj=0.01:1", "--sd", "Pp=0.01:1", "--sd", "S=0.014:0",
             "--taus", "0,0.1", "--out", str(out)])  # fmt: skip
    r = json.loads(out.read_text())
    bes = r["beside"]
    assert "not deciding" in bes["role"] and "z_0.975" in bes["role"] and bes["df"] == 3
    assert "The deciding half-width is the seed-t's" in bes["role"]
    z90, z975 = 1.6448536269514722, 1.959963984540054
    t3_975 = 3.182446305284263  # t_{3, 0.975}
    assert bes["quantiles"]["z_0.975"] == pytest.approx(z975, rel=1e-9)
    assert bes["quantiles"]["t3_0.95"] == pytest.approx(T3_95, rel=1e-9)
    assert bes["quantiles"]["t3_0.975"] == pytest.approx(t3_975, rel=1e-9)
    assert _t3_sf(T3_95) == pytest.approx(0.05, rel=1e-9)  # the constants, without scipy
    assert _t3_sf(t3_975) == pytest.approx(0.025, rel=1e-9)
    for m, b in r["z_nov24"]["by_measure"].items():
        for tau, hw in b["half_width"].items():
            assert bes["by_measure"][m]["z_0.975"][tau] == pytest.approx(hw * z975 / z90, rel=1e-9)
            assert bes["by_measure"][m]["t3_0.95"][tau] == pytest.approx(
                hw * T3_95 / z90, rel=1e-9)  # fmt: skip
            assert bes["by_measure"][m]["t3_0.975"][tau] == pytest.approx(
                hw * t3_975 / z90, rel=1e-9)  # fmt: skip
    # the earlier z rule is kept as z_nov24, h2_power's output unchanged; the seed-t decides
    want = prior_exp.h2_power([1, 1, 2], MODELS, [0.0, 0.1], n_seeds=4)
    assert r["z_nov24"]["decision"] == want["decision"]
    assert r["z_nov24"]["by_measure"] == want["by_measure"]
    assert r["decision"] == ps.h2_power_seed_t([1, 1, 2], MODELS, [0.0, 0.1], 4)["decision"]
    assert r["deciding"] == "seed_t" and r["n_seeds"] == 4


def test_the_realised_power_rule_reports_the_beside_half_widths_too(work, evalsets):
    power = t24._power(work, 0.001)
    rec = json.loads(power.read_text())
    assert "beside" in rec
    spec = {k: v for k, v in SEED_T_SPEC.items() if k != "h4"}
    (work / "runs" / "b1" / "W+S" / "seed2" / "eval_summary.json").unlink()
    summ = t24._ps(work, evalsets, spec, "--h2-power", power, "--skip-missing")
    real = summ["coverage"]["h2_power_realised"]
    assert real["computed"] is True and "beside" in real["power"]
    assert real["power"]["beside"]["df"] == 3  # the record's four seeds


# 6. The power rule decides on the seed-replicate t ----------------------------------------------


def _se_by_hand(Ks, a, p, n_seeds, rho, var_task, tau):
    """SE^2 = [rho abar^2 + (1 - rho) mean(a_i^2)/n]/n_seeds + var_task + tau^2/n."""
    ai = [a * (k + 1) ** p for k in Ks]
    n = len(ai)
    abar, m2 = sum(ai) / n, sum(x * x for x in ai) / n
    return math.sqrt((rho * abar**2 + (1 - rho) * m2 / n) / n_seeds + var_task + tau**2 / n)


def test_the_power_rule_at_rho_1_without_a_task_term_is_t_times_the_registered_seed_term():
    r = ps.h2_power_seed_t([1, 1, 2], MODELS, [0.0, 0.1], 3)
    assert r["deciding"] == "seed_t" and r["df"] == 2 and r["n_seeds"] == 3
    assert r["rho"] == 1.0 and r["var_task"] == 0.0  # the defaults: the registered seed term
    assert r["quantile"] == pytest.approx(_t2_ppf(0.95), rel=1e-12)
    assert r["margin"] == prior_exp.H2_MARGIN and r["taus"] == ["0", "0.1"]
    assert r["n_near"] == 3 and r["K_mix"] == {"1": 2, "2": 1}
    for m, sd in MODELS.items():
        b = r["by_measure"][m]
        seed = prior_exp.h2_seed_term([1, 1, 2], sd["a"], sd["p"], 3)
        assert (b["a"], b["p"]) == (sd["a"], sd["p"])
        assert b["seed_term"] == pytest.approx(seed, rel=1e-12)
        assert b["se"]["0"] == pytest.approx(seed, rel=1e-12)
        assert b["half_width"]["0"] == pytest.approx(_t2_ppf(0.95) * seed, rel=1e-12)
        # at tau > 0: the z rule's sqrt(seed^2 + tau^2/n), times t_{2, 0.95} in place of z_0.95
        z = prior_exp.h2_half_width([1, 1, 2], sd["a"], sd["p"], 0.1)
        assert b["half_width"]["0.1"] == pytest.approx(z * _t2_ppf(0.95) / Z90, rel=1e-12)
        assert b["exceeds_margin"] == {t: bool(v > 0.1) for t, v in b["half_width"].items()}
    # the earlier z rule is kept under z_nov24, exactly as prior_exp.h2_power computes it
    assert r["z_nov24"] == prior_exp.h2_power([1, 1, 2], MODELS, [0.0, 0.1])


def test_the_power_rule_with_rho_and_a_task_term_by_hand():
    Ks = [1, 2, 3, 3]
    r = ps.h2_power_seed_t(Ks, MODELS, [0.0, 0.2], 4, rho=0.3, var_task=0.0004)
    assert r["df"] == 3 and r["quantile"] == pytest.approx(T3_95, rel=1e-12)
    assert r["rho"] == 0.3 and r["var_task"] == 0.0004 and r["K_mix"] == {"1": 1, "2": 1, "3": 2}
    for m, sd in MODELS.items():
        b = r["by_measure"][m]
        for tau in (0.0, 0.2):
            se = _se_by_hand(Ks, sd["a"], sd["p"], 4, 0.3, 0.0004, tau)
            assert b["se"][f"{tau:g}"] == pytest.approx(se, rel=1e-12)
            assert b["half_width"][f"{tau:g}"] == pytest.approx(T3_95 * se, rel=1e-12)
        seed = _se_by_hand(Ks, sd["a"], sd["p"], 4, 0.3, 0.0, 0.0)
        assert b["seed_term"] == pytest.approx(seed, rel=1e-12)


def test_the_decision_is_the_seed_t_half_width_at_tau_0():
    # a = 0.03 on P' and Q_j at K = 1, 1, 2: the z rule's half-width 0.0665 R keeps H2
    # confirmatory, the seed-t's 0.1180 R records it as exploratory
    models = {"Pp": {"a": 0.03, "p": 1.0}, "Qj": {"a": 0.03, "p": 1.0}, "S": {"a": 0.01, "p": 0.0}}
    r = ps.h2_power_seed_t([1, 1, 2], models, [0.0, 0.1], 3)
    assert r["z_nov24"]["decision"]["h2_exploratory"] is False
    assert r["by_measure"]["Qj"]["half_width"]["0"] == pytest.approx(0.11800, abs=5e-5)
    assert r["decision"]["h2_exploratory"] is True and r["decision"]["tau"] == "0"
    assert "on the seed-replicate t" in r["decision"]["rule"]
    assert r["by_measure"]["Qj"]["exceeds_margin"]["0"] is True
    assert r["by_measure"]["S"]["exceeds_margin"]["0"] is False
    assert r["h2_exploratory"] == {"0": True, "0.1": True}
    # a = 0.02: 0.0787 R, confirmatory; a task term var_task = 0.0005 R^2 tips it (0.1022 R)
    models = {m: {"a": 0.02, "p": b["p"]} for m, b in models.items()}
    assert ps.h2_power_seed_t([1, 1, 2], models, [0.0], 3)["decision"]["h2_exploratory"] is False
    r = ps.h2_power_seed_t([1, 1, 2], models, [0.0], 3, var_task=0.0005)
    assert r["by_measure"]["Qj"]["half_width"]["0"] == pytest.approx(0.10224, abs=5e-5)
    assert r["decision"]["h2_exploratory"] is True
    # rho < 1 lowers the seed term (the pairs' independent parts average out over the n pairs)
    lo = ps.h2_power_seed_t([1, 1, 2], models, [0.0], 3, rho=0.0)
    assert lo["by_measure"]["Qj"]["half_width"]["0"] < 0.0787 / math.sqrt(2)


def test_no_near_pair_records_h2_as_exploratory():
    r = ps.h2_power_seed_t([], MODELS, [0.0], 3)
    assert r["n_near"] == 0 and r["decision"]["h2_exploratory"] is True
    assert math.isinf(r["by_measure"]["Qj"]["half_width"]["0"])


@pytest.mark.parametrize("kw, msg", [({"n_seeds": 1}, "two seeds"), ({"rho": 1.5}, "rho"),
                                     ({"rho": -0.1}, "rho"), ({"var_task": -1e-4}, "var_task")])  # fmt: skip
def test_the_power_rule_refuses_bad_inputs(kw, msg):
    with pytest.raises(ValueError, match=msg):
        ps.h2_power_seed_t([1, 2], MODELS, [0.0], **{"n_seeds": 3, **kw})
    with pytest.raises(ValueError, match="tau = 0"):  # the registered reading is at tau = 0
        ps.h2_power_seed_t([1, 2], MODELS, [0.1], 3)


def _power_cli(work, out, *extra):
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", "Qj=0.01:1", "--sd", "Pp=0.01:1", "--sd", "S=0.014:0", "--taus", "0,0.1",
             "--out", str(out), *extra])  # fmt: skip
    return json.loads(out.read_text())


def test_power_cli_decides_on_the_seed_t_and_records_rho_and_var_task(work):
    r = _power_cli(work, work / "power.json", "--rho", "0.3", "--var-task", "0.0001")
    # n_seeds 4: --seeds defaults to B1's registered four
    want = ps.h2_power_seed_t([1, 1, 2], MODELS, [0.0, 0.1], 4, rho=0.3, var_task=0.0001)
    assert {k: r[k] for k in want} == json.loads(json.dumps(want))
    assert r["inputs"]["rho"] == 0.3 and r["inputs"]["var_task"] == 0.0001
    assert "beside" in r and r["near_pairs"]
    # the defaults are the registered seed term: rho = 1, no task term
    r = _power_cli(work, work / "power_default.json")
    assert r["rho"] == 1.0 and r["var_task"] == 0.0
    assert r["inputs"]["rho"] == 1.0 and r["inputs"]["var_task"] == 0.0
    with pytest.raises(SystemExit) as e:
        _power_cli(work, work / "bad.json", "--rho", "2")
    assert "rho" in str(e.value.code)


def test_the_realised_rule_reads_rho_and_var_task_from_the_record(work):
    design = json.loads((work / "design.json").read_text())
    spec = {k: v for k, v in SEED_T_SPEC.items() if k != "h4"}
    # the near pair (S, V4e1.6) not analysed: the realised near set is K = 1, 2
    analysed = {(tuple(p["S"]), p["j"]) for p in design["pairs"]} - {(("S",), "V4e1.6")}
    rec = {"by_measure": MODELS, "taus": ["0", "0.1"], "n_seeds": 3, "deciding": "seed_t",
           "rho": 0.3, "var_task": 0.0004}  # fmt: skip
    real = ps.h2_realised(spec, rec, design["pairs"], analysed, work / "ci.csv", False)
    want = ps.h2_power_seed_t([1, 2], MODELS, [0.0, 0.1], 3, rho=0.3, var_task=0.0004)
    assert {k: v for k, v in real["power"].items() if k != "beside"} == want
    # a record without them: rho = 1 and var_task = 0, the registered seed term
    rec = {k: v for k, v in rec.items() if k not in ("rho", "var_task")}
    real = ps.h2_realised(spec, rec, design["pairs"], analysed, work / "ci.csv", False)
    want = ps.h2_power_seed_t([1, 2], MODELS, [0.0, 0.1], 3)
    assert {k: v for k, v in real["power"].items() if k != "beside"} == want


def test_a_seed_t_spec_refuses_a_power_record_that_the_seed_t_did_not_decide(work):
    out = work / "power.json"
    r = _power_cli(work, out)
    spec = {k: v for k, v in SEED_T_SPEC.items() if k != "h4"}
    rec = ps.load_h2_power(out, spec, work / "design.json", work / "ci.csv", 4)
    assert rec["deciding"] == "seed_t"
    # an older --power record: the z rule's output, without "deciding"
    old = {**r["z_nov24"], "inputs": r["inputs"], "near_pairs": r["near_pairs"]}
    (work / "old.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit) as e:
        ps.load_h2_power(work / "old.json", spec, work / "design.json", work / "ci.csv", 4)
    msg = str(e.value.code)
    assert "seed_t" in msg and "--power" in msg and "decides on the seed-t" in msg
    # a spec without the inference key (the joint bootstrap's tests) still reads it
    pre = {k: v for k, v in t24.SPEC.items() if k != "h4"}
    got = ps.load_h2_power(work / "old.json", pre, work / "design.json", work / "ci.csv", 4)
    assert got["decision"] == old["decision"]
