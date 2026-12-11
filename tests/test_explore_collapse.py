"""Tests of analysis/explore/collapse.py (CL1 to CL8): synthetic data with planted effects, an
exact reproduction of the registered collapse scan, and known closed forms (Firth on a 2 x 2
table, Fisher's exact test)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))

from explore import b1_data
from explore import collapse as cl

RUNS_ROOT = b1_data.default_runs_root()
HAVE_RUNS = (RUNS_ROOT / "W+S" / "seed0" / "train_log.jsonl").exists()


# The curriculum ----------------------------------------------------------------------------------


def test_curriculum_timeline():
    assert cl.n_points(1) == 10 and cl.n_points(2000) == 10 and cl.n_points(2001) == 12
    assert cl.n_points(90001) == 100 and cl.n_points(92000) == 100 and cl.n_points(92001) == 101
    assert cl.n_points(109375) == 101
    tr = cl.transitions()
    assert len(tr) == 46 and tr[0] == 2001 and tr[-1] == 92001
    # a train_log row at step s averages steps s - 99 .. s; the row right after a transition
    assert cl.phase(2100) == 1 and cl.phase(2001) == 1 and cl.phase(2000) == 20
    assert cl.phase(2200) == 2 and cl.phase(4000) == 20 and cl.phase(4100) == 1


class _FakeRun:
    def __init__(self, rows):
        self._rows = rows

    def train_log(self):
        return self._rows, []


def test_curriculum_check_counts_rows_whose_logged_context_length_differs():
    good = [{"step": s, "loss": 1.0, "n_points": cl.n_points(s)} for s in range(100, 6001, 100)]
    good.append({"step": 6075, "loss": 1.0, "n_points": cl.n_points(6075)})  # partial last window
    bad = [dict(r) for r in good]
    bad[20]["n_points"] += 2  # step 2,100 logged with the old length
    bad[3].pop("n_points")
    off = [dict(r, step=r["step"] + 50) for r in good]
    runs = {("A", 0): _FakeRun(good), ("A", 1): _FakeRun(bad), ("B", 0): _FakeRun(off)}
    r = cl.curriculum_check({"runs": runs})
    assert r["n_runs"] == 3 and r["n_rows"] == 183
    assert r["n_rows_without_n_points"] == 1
    assert r["mismatch_examples"][0] == {"run": "A/seed1", "step": 2100, "logged": 14,
                                          "formula": 12}  # fmt: skip
    assert r["n_runs_with_window_boundary_off_grid"] == 1


# Spike and onset detection -------------------------------------------------------------------


def _trace(n=600, spike_at=None, mult=6.0, base=0.8):
    steps = np.arange(1, n + 1) * 100
    loss = base * (1 + 3 * np.exp(-np.arange(n) / 50.0))
    loss = loss * (1 + 0.01 * np.sin(np.arange(n)))
    if spike_at is not None:
        loss[spike_at : spike_at + 30] = loss[spike_at - 1] * mult  # a collapse plateau
    return steps, loss


def test_onset_finds_a_planted_spike_and_respects_the_floor():
    steps, loss = _trace(spike_at=400)
    assert cl.find_onset(steps, loss, after=20000, until=60000) == steps[400]
    # the floor of 2.0: a 6x jump from 0.1 is below it
    steps2, loss2 = _trace(spike_at=400, base=0.05)
    assert cl.find_onset(steps2, loss2, after=20000, until=60000) is None
    # sensitivity multipliers
    assert cl.find_onset(steps, loss, after=20000, until=60000, mult=5.0) == steps[400]
    assert cl.find_onset(steps, loss, after=20000, until=60000, mult=7.0) is None
    # the search starts after `after` (a plateau keeps flagging until the median catches up)
    assert cl.find_onset(steps, loss, after=steps[400], until=60000) == steps[401]
    assert cl.find_onset(steps, loss, after=steps[440], until=60000) is None
    assert cl.find_onset(steps, loss, after=20000, until=steps[399]) is None


def test_spike_events_keep_the_first_window_of_a_run_of_flags():
    steps, loss = _trace(spike_at=400)
    ev = cl.spike_events(steps, loss)
    assert steps[400] in ev
    assert steps[401] not in ev  # same event


# The registered scan and the event types --------------------------------------------------------


@pytest.mark.skipif(not HAVE_RUNS, reason="synced B1 runs not on this machine")
def test_scan_at_the_registered_band_reproduces_the_registered_collapse_set():
    ctx = cl.load_context()
    reg = json.loads((REPO / "results/collapse/b1.json").read_text())
    got = {}
    for key, r in ctx["runs"].items():
        pts = cl.scan(r, ctx["R0"], band=0.01, first_step=27500)
        if pts:
            got[f"{key[0]}/seed{key[1]}"] = pts
    want = {r["run"]: r["points"] for r in reg["runs"]}
    assert set(got) == set(want) and len(got) == 39
    for run, pts in want.items():
        assert [(p["step"], p["set"], p["R_net"], p["R0"]) for p in pts] == [
            (p["step"], p["set"], p["R_net"], p["R0"]) for p in got[run]
        ]


def test_classify_types():
    steps = [2500 * i for i in range(1, 45)]
    learned = [0.9] * 2 + [0.1] * 42
    # learned, collapsed at index 20, back at 22: C-R
    u = list(learned)
    u[20] = u[21] = 1.0
    c = cl.classify(steps, u, coll_steps=[steps[20], steps[21]], theta=0.5)
    assert c["type"] == "C-R" and c["first_collapsed"] == steps[20]
    assert c["last_learned_before"] == steps[19] and not c["censored"]
    # collapsed through the end: C-U, censored if the last collapsed point is the final one
    u2 = list(learned)
    for i in range(20, 44):
        u2[i] = 1.0
    c2 = cl.classify(steps, u2, coll_steps=steps[20:], theta=0.5)
    assert c2["type"] == "C-U" and c2["censored"]
    # never learned before the collapse: P
    c3 = cl.classify(steps, [1.0] * 44, coll_steps=[steps[15]], theta=0.5)
    assert c3["type"] == "P" and c3["last_learned_before"] is None
    # stratified u still learned at the collapsed point: partial
    c4 = cl.classify(steps, learned, coll_steps=[steps[30]], theta=0.5)
    assert c4["partial"]


# Tests and estimators ------------------------------------------------------------------------


def test_phase_binomial_and_kuiper():
    planted = [1] * 12 + [5, 9, 13]
    b = cl.phase_binomial(planted, target=(1,))
    assert b["k"] == 12 and b["n"] == 15 and b["p"] < 1e-10
    assert b["p"] == pytest.approx(sps.binomtest(12, 15, 0.05, alternative="greater").pvalue)
    uni = list(range(1, 21)) * 3
    assert cl.phase_binomial(uni, target=(1,))["p"] > 0.3
    assert cl.kuiper_discrete(uni, n_sim=4000, seed=0)["p"] > 0.5
    assert cl.kuiper_discrete(planted, n_sim=4000, seed=0)["p"] < 0.01


def test_firth_2x2_equals_the_half_corrected_log_odds_ratio():
    # a saturated 2 x 2 logistic model: Firth's estimate adds 0.5 to every cell
    a, b, c, d = 7, 30, 2, 60  # x = 1: 7 events / 30 non-events; x = 0: 2 / 60
    x = np.r_[np.ones(a + b), np.zeros(c + d)]
    y = np.r_[np.ones(a), np.zeros(b), np.ones(c), np.zeros(d)]
    X = np.c_[np.ones_like(x), x]
    fit = cl.firth(X, y)
    want = math.log((a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)))
    assert fit["beta"][1] == pytest.approx(want, abs=1e-8)
    # complete separation stays finite
    y2 = x.copy()
    assert np.all(np.isfinite(cl.firth(X, y2)["beta"]))


def test_firth_vectorised_over_weights_equals_single_fits():
    rng = np.random.default_rng(1)
    n = 80
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 0.8 * x)))).astype(float)
    X = np.c_[np.ones(n), x]
    W = rng.poisson(1.0, size=(n, 5)).astype(float)
    vec = cl.firth_batch(X, y, W)["beta"]
    for k in range(5):
        one = cl.firth(X[W[:, k] > 0], y[W[:, k] > 0], w=W[W[:, k] > 0, k])["beta"]
        assert np.allclose(vec[k], one, atol=1e-7)


def test_firth_plr_test_detects_a_planted_effect():
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.0 + 1.0 * x)))).astype(float)
    X = np.c_[np.ones(n), x]
    assert cl.firth_plr_p(X, y, 1) < 1e-6
    y0 = (rng.random(n) < 0.1).astype(float)
    assert cl.firth_plr_p(X, y0, 1) > 0.01


def test_freeman_halton_matches_fisher_on_2x2_and_sums_to_one():
    t = [[3, 9], [8, 2]]
    assert cl.freeman_halton(t) == pytest.approx(sps.fisher_exact(t).pvalue, rel=1e-9)
    assert cl.freeman_halton([[10, 89], [7, 92], [9, 90], [13, 86]]) <= 1.0
    assert cl.freeman_halton([[5, 5], [5, 5], [5, 5], [5, 5]]) == pytest.approx(1.0)


def test_rate_ratio_test():
    eq = cl.rate_ratio(10, 1000.0, 2, 200.0)
    assert eq["ratio"] == pytest.approx(1.0) and eq["p"] > 0.5
    hi = cl.rate_ratio(5, 1000.0, 20, 200.0)
    assert hi["ratio"] == pytest.approx(20.0) and hi["p"] < 1e-8


def test_weighted_km_median():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    e = np.array([1, 1, 1, 1, 1])
    assert cl.km_median(t, e) == 3.0
    # censoring: S = 5/6, then 5/9 at t = 4, then 5/18 at t = 5
    t2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e2 = np.array([1, 0, 0, 1, 1, 0])
    assert cl.km_median(t2, e2) == 5.0
    assert math.isinf(cl.km_median(np.array([1.0, 2.0]), np.array([0, 0])))
    # weights: duplicating an item equals weight 2
    W = np.array([[1.0, 2.0], [1, 1], [1, 1], [1, 0], [1, 1]])
    out = cl.km_median_stat(t, e)(None, W)
    assert out[0] == 3.0 and out[1] == cl.km_median(np.r_[t, 1.0][[0, 5, 1, 2, 4]], np.ones(5))


def test_same_seed_coincidence_detects_a_planted_batch_trigger():
    rng = np.random.default_rng(3)
    ev = []
    for s in range(4):  # each seed: 3 priors with an onset at one shared window
        w = int(rng.integers(300, 900)) * 100
        ev += [{"prior": f"P{s}{k}", "seed": s, "step": w} for k in range(3)]
    for k in range(12):  # unrelated onsets
        ev.append({"prior": f"Q{k}", "seed": k % 4, "step": int(rng.integers(300, 900)) * 100})
    out = cl.coincidence(ev, n_perm=2000, seed=0)
    assert out["observed"] >= 12 and out["p"] < 0.01
    flat = [{"prior": f"Q{k}", "seed": k % 4, "step": int(rng.integers(300, 900)) * 100}
            for k in range(24)]  # fmt: skip
    assert cl.coincidence(flat, n_perm=2000, seed=0)["p"] > 0.05
    # the within-phase-bin null keeps isolated coincident triples intact (degenerate)
    phase = cl.coincidence(ev, n_perm=2000, seed=0, null="phase")
    assert phase["expected"] >= out["expected"]


def test_resume_restarts_from_repeated_steps():
    dups = [{"key": (s,)} for s in (10100, 10200, 10300, 50100, 50200)]
    assert cl.resume_restarts(dups) == [10001, 50001]


def test_wilson_interval():
    lo, hi = cl.wilson(39, 396)
    assert lo == pytest.approx(0.0729, abs=5e-4) and hi == pytest.approx(0.1317, abs=5e-4)


def test_paired_sign_flip_detects_a_planted_shift():
    rng = np.random.default_rng(4)
    d = rng.normal(0.8, 1.0, size=30)
    clusters = [f"p{i // 2}" for i in range(30)]
    out = cl.sign_flip(d, clusters, n_perm=4000, seed=0)
    assert out["p"] < 0.01 and out["std_diff"] > 0.4
    z = rng.normal(0.0, 1.0, size=30)
    assert cl.sign_flip(z, clusters, n_perm=4000, seed=0)["p"] > 0.05


def test_within_prior_clustering_permutation():
    # 10 priors x 4 seeds; all events in 2 priors: strongly clustered
    priors = [f"p{i}" for i in range(10) for _ in range(4)]
    seeds = [s for _ in range(10) for s in range(4)]
    y = np.array([1 if p in ("p0", "p1") else 0 for p in priors])
    out = cl.within_prior_clustering(y, priors, seeds, n_perm=2000, seed=0)
    assert out["observed"] == 12 and out["p"] < 0.01


# CL6, snapshot part (per-layer statistics of the snapshots) ------------------------------------


def test_main_takes_a_results_folder_outside_the_checkout(capsys):
    # so a clean-tree run can write its committed tables elsewhere and keep the tree clean
    with pytest.raises(SystemExit):
        cl.main(["--help"])
    assert "--results" in capsys.readouterr().out


def _snap_rows(prior, seed, step, scale=1.0, layers=2):
    base = {"block": "b1", "prior": prior, "seed": seed, "step": step, "file": f"m{step}"}
    rows = [{**base, "layer": "", "total_norm": 100.0 * scale, "ln_f_gain_mean": 0.8 * scale,
             "ln_f_gain_max": 1.5 * scale}]  # fmt: skip
    for i in range(layers):
        rows.append({**base, "layer": i, "q_norm": 8.0, "k_norm": 9.0,
                     "qk_norm_product": (70.0 + i) * scale, "qk_spectral": (15.0 + i) * scale,
                     "ln_1_gain_mean": 0.2 * scale, "ln_1_gain_max": 0.5 * scale,
                     "ln_2_gain_mean": 0.9 * scale, "ln_2_gain_max": (1.3 + i) * scale})  # fmt: skip
    return rows


def test_snapshot_features_are_logs_of_layer_summaries():
    f = cl.snapshot_features(_snap_rows("A", 0, 27344))[("A", 0, 27344)]
    assert f["total"] == pytest.approx(math.log(100.0))
    assert f["qk"] == pytest.approx(math.log(70.5))
    assert f["qk_spec"] == pytest.approx(math.log(16.0))
    assert f["ln_mean"] == pytest.approx(math.log(np.mean([0.2, 0.9, 0.2, 0.9, 0.8])))
    assert f["ln_max"] == pytest.approx(math.log(2.3))
    assert set(f) == {k for k, _ in cl.SNAP_FEATURES}


def test_pre_snapshot_is_the_last_snapshot_before_onset():
    assert cl.pre_snapshot(27344) is None
    assert cl.pre_snapshot(27345) == 27344
    assert cl.pre_snapshot(60500) == 54688
    assert cl.pre_snapshot(109000) == 82032


def test_cl6_data_compares_with_siblings_and_placebo_runs():
    rows = []
    for p in ("A", "B", "C"):
        for s in range(4):
            for st in cl.SNAP_STEPS:
                sc = 2.0 if (p, s) == ("A", 0) else 1.0 + 0.01 * s
                rows += _snap_rows(p, s, st, scale=sc)
    feats = cl.snapshot_features(rows)
    ev = {("A", 0): {"run": "A/seed0", "prior": "A", "seed": 0, "onset": 60000},
          ("B", 3): {"run": "B/seed3", "prior": "B", "seed": 3, "onset": 20000},
          ("C", 1): {"run": "C/seed1", "prior": "C", "seed": 1, "onset": None}}  # fmt: skip
    data = cl.cl6_data(ev, feats)
    assert [d["run"] for d in data] == ["A/seed0"]
    d = data[0]
    assert d["snap_step"] == 54688 and d["lag"] == 60000 - 54688 and d["n_siblings"] == 3
    sib = np.mean([math.log(100.0 * (1.0 + 0.01 * s)) for s in (1, 2, 3)])
    assert d["diff_total"] == pytest.approx(math.log(200.0) - sib)
    assert d["auc_total"] == pytest.approx(1.0)
    skipped = cl.cl6_skipped(ev, feats)
    assert skipped == {"no onset": 1, "onset before the first snapshot": 1}


def test_cl6_detects_a_planted_snapshot_shift():
    rng = np.random.default_rng(3)
    rows, ev = [], {}
    for i in range(16):
        p = f"P{i}"
        for s in range(4):
            sc = math.exp(rng.normal(0.0, 0.05)) * (1.3 if s == 0 else 1.0)
            for st in cl.SNAP_STEPS:
                rows += _snap_rows(p, s, st, scale=sc)
        ev[(p, 0)] = {"run": f"{p}/seed0", "prior": p, "seed": 0, "onset": 70000}
    res = cl.cl6_tests(cl.cl6_data(ev, cl.snapshot_features(rows)), n_boot=200)
    assert res["total"]["p"] < 0.01 and res["total"]["mean"] == pytest.approx(math.log(1.3),
                                                                             abs=0.05)  # fmt: skip
    assert res["total"]["auc"] > 0.9


def test_snapshot_loader_checks_the_manifest(tmp_path):
    import gzip
    import hashlib

    raw = tmp_path / "snapshot_stats.csv.gz"
    with gzip.open(raw, "wt") as f:
        f.write("block,prior,seed,step,file,layer,total_norm\nb1,A,0,27344,m,,100.0\n")
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    man = tmp_path / "manifest_snapshots.json"
    man.write_text(json.dumps({"git": {"commit": "x", "dirty": False, "allow_dirty": False},
                               "outputs": [{"path": raw.name, "sha256": sha}]}))  # fmt: skip
    rows, rec = cl.load_snapshots(tmp_path, man)
    assert rows[0]["seed"] == 0 and rows[0]["step"] == 27344 and rows[0]["layer"] == ""
    assert rows[0]["total_norm"] == 100.0 and rec["sha256"] == sha
    man.write_text(json.dumps({"git": {"commit": "x", "dirty": False, "allow_dirty": False},
                               "outputs": [{"path": raw.name, "sha256": "0" * 64}]}))  # fmt: skip
    with pytest.raises(ValueError, match="SHA-256"):
        cl.load_snapshots(tmp_path, man)
    man.write_text(json.dumps({"git": {"commit": "x", "dirty": True, "allow_dirty": True},
                               "outputs": [{"path": raw.name, "sha256": sha}]}))  # fmt: skip
    with pytest.raises(ValueError, match="dirty"):
        cl.load_snapshots(tmp_path, man)


# CL6, task part (tau_hat statistics per curve step) -------------------------------------------


def _task_rows(prior, seed, steps, sd=1.0, sets=None, small=0.05):
    sets = sets or [f"fam_{f}" for f in prior.split("+")]
    rows = []
    for k in sets:
        for st in steps:
            rows.append({"block": "b1", "prior": prior, "seed": seed, "set": k, "step": st,
                         "n": 100, "mean_pred": 0.0, "sd_pred": sd, "slope": 0.9 * sd,
                         "corr": 0.95, "share_small": small, "R_net_recomputed": 0.1,
                         "R_net_curve": 0.1, "R_bayes": 0.01})  # fmt: skip
    return rows


CURVE = tuple(range(2500, 110000, 2500))


def test_task_features_average_the_priors_own_sets():
    rows = _task_rows("A+B", 0, (2500,), sets=["fam_A"], sd=2.0)
    rows += _task_rows("A+B", 0, (2500,), sets=["fam_B"], sd=0.5, small=0.25)
    rows += _task_rows("A+B", 0, (2500,), sets=["fam_W"], sd=100.0)  # not its own: ignored
    f = cl.task_features(rows)[("A+B", 0, 2500)]
    assert set(f) == {k for k, _ in cl.TASK_FEATURES}
    assert f["sd"] == pytest.approx(0.5 * (math.log(2.0) + math.log(0.5)))
    assert f["slope"] == pytest.approx(0.9 * 1.25)
    assert f["small"] == pytest.approx(0.15)
    assert f["corr"] == pytest.approx(0.95)


def test_cl6_task_data_uses_the_last_curve_point_before_onset():
    rows = []
    for p in ("A", "B"):
        for s in range(4):
            sd = 0.5 if (p, s) == ("A", 0) else 1.0
            rows += _task_rows(p, s, CURVE, sd=sd)
    feats = cl.task_features(rows)
    ev = {("A", 0): {"run": "A/seed0", "prior": "A", "seed": 0, "onset": 30000,
                     "recovery": 50000}}  # fmt: skip
    data = cl.cl6_task_data(ev, feats)
    assert len(data) == 1
    d = data[0]
    assert d["snap_step"] == 27500 and d["lag"] == 2500 and d["n_siblings"] == 3
    assert d["diff_sd"] == pytest.approx(math.log(0.5))
    assert d["auc_sd"] == pytest.approx(0.0)
    assert d["during_step"] == 30000


def test_cl6_task_detects_a_planted_shrinkage_before_onset():
    rng = np.random.default_rng(5)
    rows, ev = [], {}
    for i in range(16):
        p = f"P{i}"
        for s in range(4):
            sd = math.exp(rng.normal(0.0, 0.05)) * (0.7 if s == 0 else 1.0)
            rows += _task_rows(p, s, CURVE, sd=sd)
        ev[(p, 0)] = {"run": f"{p}/seed0", "prior": p, "seed": 0, "onset": 60000}
    res = cl.cl6_task_tests(cl.cl6_task_data(ev, cl.task_features(rows)), n_boot=200)
    assert res["sd"]["p"] < 0.01
    assert res["sd"]["mean"] == pytest.approx(math.log(0.7), abs=0.05)
    assert res["sd"]["auc"] < 0.1


def test_cl6_task_rows_join_the_precursor_family():
    rows = []
    for p in ("A", "B", "C"):
        for s in range(4):
            rows += _task_rows(p, s, CURVE, sd=1.0 + 0.01 * s)
    feats = cl.task_features(rows)
    ev = {("A", 0): {"run": "A/seed0", "prior": "A", "seed": 0, "onset": 60000},
          ("B", 1): {"run": "B/seed1", "prior": "B", "seed": 1, "onset": 70000}}  # fmt: skip
    d = cl.cl6_task_data(ev, feats)
    r = {"main": {"tests": cl.cl6_task_tests(d, 50)}, "check": {"tests": cl.cl6_task_tests(d, 50)}}
    out = cl.cl6_task_rows(r)
    assert len(out) == len(cl.TASK_FEATURES)
    assert all(x["id"] == "CL6" and x["family"] == cl.FAM_PRE for x in out)
    assert all(x["estimand"].startswith("task ") for x in out)


def test_task_stats_loader_checks_the_manifest(tmp_path):
    import gzip
    import hashlib

    raw = tmp_path / "task_stats.csv.gz"
    with gzip.open(raw, "wt") as f:
        f.write("block,prior,seed,set,step,n,mean_pred,sd_pred,slope,corr,share_small,"
                "R_net_recomputed,R_net_curve,R_bayes\n"
                "b1,A,0,fam_A,2500,10,0.0,1.0,0.9,0.95,0.05,0.1,0.1,0.01\n")  # fmt: skip
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    man = tmp_path / "manifest.json"

    def write(dirty=False, digest=sha, dev=0.0):
        man.write_text(json.dumps({"git": {"commit": "x", "dirty": dirty, "allow_dirty": dirty},
                                   "outputs": [{"path": raw.name, "sha256": digest}],
                                   "max_abs_R_net_diff": dev}))  # fmt: skip

    write()
    rows, rec = cl.load_task_stats(tmp_path, man)
    assert rows[0]["seed"] == 0 and rows[0]["step"] == 2500 and rows[0]["sd_pred"] == 1.0
    assert rec["sha256"] == sha
    write(digest="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        cl.load_task_stats(tmp_path, man)
    write(dirty=True)
    with pytest.raises(ValueError, match="dirty"):
        cl.load_task_stats(tmp_path, man)
    write(dev=1e-9)
    with pytest.raises(ValueError, match="R_net"):
        cl.load_task_stats(tmp_path, man)
