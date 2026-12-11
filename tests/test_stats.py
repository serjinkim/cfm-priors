"""eval/stats.py: the resampling and testing tools of B1's registered analysis.

1. joint_count_draws: the joint bootstrap's draws as count matrices. Tasks are keyed by family
   (one index vector per family set, shared by every pair that scores that set) and the seed
   draw is one vector of seed positions shared by every prior (seed numbers are shared, so a
   prior's run with seed number s is drawn together with every other prior's seed-s run). The
   draws are exactly seed_task_resamples' with a single seed group, whatever the chunk size.
2. seed_corrected: the S/(S - 1) correction of the seed component: a percentile
   bootstrap over S seeds shrinks the seed variance by (S - 1)/S.
3. cluster_weights: the cluster bootstrap alternative (resample clusters, e.g. the added
   family j, with replacement; each item weighted by its cluster's count).
4. tost (H2's equivalence test), one_sided_p (H3's coefficient sign), holm (the confirmatory
   family's multiplicity rule).
"""

import numpy as np
import pytest

from cpfn.eval import stats
from cpfn.utils import rng as rng_streams

# 1. Joint draws ----------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 3, 7, 50])
def test_joint_count_draws_are_the_shared_seed_resamples(chunk):
    n_tasks = {"S": 6, "D1_0.2": 4, "W": 5}
    ref = list(stats.seed_task_resamples(n_tasks, {"seeds": 3}, n_boot=11, seed=4))
    got_tasks = {k: [] for k in n_tasks}
    got_seeds = []
    for counts, seed_counts in stats.joint_count_draws(n_tasks, 3, n_boot=11, seed=4, chunk=chunk):
        b = seed_counts.shape[1]
        assert seed_counts.shape == (3, b)
        for k, N in n_tasks.items():
            assert counts[k].shape == (N, b)
            got_tasks[k].append(counts[k])
        got_seeds.append(seed_counts)
    for k, N in n_tasks.items():
        C = np.concatenate(got_tasks[k], axis=1)
        want = np.stack([np.bincount(t[k], minlength=N) for t, _ in ref], axis=1)
        np.testing.assert_array_equal(C, want)
    Sc = np.concatenate(got_seeds, axis=1)
    want = np.stack([np.bincount(s["seeds"], minlength=3) for _, s in ref], axis=1)
    np.testing.assert_array_equal(Sc, want)


def test_joint_count_draws_use_the_analysis_stream():
    (counts, seeds), *_ = stats.joint_count_draws({"a": 4}, 2, n_boot=1, seed=9)
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, 9)
    np.testing.assert_array_equal(
        counts["a"][:, 0], np.bincount(rng.integers(4, size=4), minlength=4)
    )
    np.testing.assert_array_equal(seeds[:, 0], np.bincount(rng.integers(2, size=2), minlength=2))


# 2. Seed correction --------------------------------------------------------------------------


def test_seed_corrected_scales_only_the_seed_component():
    point = 1.0
    seed_only = np.array([0.9, 1.2, 1.0])
    task_only = np.array([1.05, 0.95, 1.0])
    got = stats.seed_corrected(point, seed_only, task_only, n_seeds=3)
    want = point + np.sqrt(1.5) * (seed_only - point) + (task_only - point)
    np.testing.assert_allclose(got, want, rtol=1e-15)
    with pytest.raises(ValueError, match="at least two seeds"):
        stats.seed_corrected(point, seed_only, task_only, n_seeds=1)


def test_seed_correction_restores_the_seed_variance():
    # a mean over S seed values: the bootstrap variance is (S - 1)/S x var/S; corrected, var/S
    rng = np.random.default_rng(0)
    S = 3
    x = rng.normal(size=S)
    draws = np.array([x[rng.integers(S, size=S)].mean() for _ in range(40000)])
    corrected = stats.seed_corrected(x.mean(), draws, np.full_like(draws, x.mean()), n_seeds=S)
    v = x.var(ddof=1) / S
    assert draws.var() == pytest.approx(v * (S - 1) / S, rel=0.03)
    assert corrected.var() == pytest.approx(v, rel=0.03)


# 3. Cluster bootstrap --------------------------------------------------------------------------


def test_cluster_weights_resample_whole_clusters():
    clusters = ["a", "b", "a", "c", "b", "a"]
    W = np.stack(list(stats.cluster_weights(clusters, n_boot=200, seed=1)))
    assert W.shape == (200, 6)
    np.testing.assert_array_equal(W[:, 0], W[:, 2])
    np.testing.assert_array_equal(W[:, 0], W[:, 5])
    np.testing.assert_array_equal(W[:, 1], W[:, 4])
    # each resample draws 3 clusters: the counts of a, b, c sum to 3
    assert np.all(W[:, 0] + W[:, 1] + W[:, 3] == 3)
    assert W.min() >= 0 and (W[:, 0] == 0).any() and (W[:, 0] > 1).any()


# 4. Tests and multiplicity -------------------------------------------------------------------


def test_tost_is_the_two_one_sided_bootstrap_tests():
    rng = np.random.default_rng(2)
    draws = rng.normal(0.01, 0.02, size=4000)
    r = stats.tost(0.01, draws, margin=0.1)
    B = len(draws)
    assert r["p_lower"] == (1 + np.sum(draws <= -0.1)) / (B + 1)
    assert r["p_upper"] == (1 + np.sum(draws >= 0.1)) / (B + 1)
    assert r["p"] == max(r["p_lower"], r["p_upper"])
    assert r["equivalent"] and r["margin"] == 0.1 and r["alpha"] == 0.05
    lo, hi = r["ci"]  # the 90% interval for alpha = 0.05
    assert lo == pytest.approx(np.quantile(draws, 0.05)) and hi == pytest.approx(
        np.quantile(draws, 0.95)
    )
    near_edge = stats.tost(0.09, rng.normal(0.09, 0.02, size=4000), margin=0.1)
    assert not near_edge["equivalent"] and near_edge["p"] > 0.05
    with pytest.raises(ValueError):
        stats.tost(0.0, draws, margin=0.0)


def test_one_sided_p():
    draws = np.array([-0.1, 0.2, 0.3, 0.4])
    assert stats.one_sided_p(draws, side="greater") == (1 + 1) / 5
    assert stats.one_sided_p(draws, side="less") == (1 + 3) / 5
    with pytest.raises(ValueError):
        stats.one_sided_p(draws, side="two")


def test_holm():
    out = stats.holm({"H2": 0.01, "H3": 0.04, "H4": 0.03})
    assert out["H2"]["p_holm"] == pytest.approx(0.03)
    assert out["H4"]["p_holm"] == pytest.approx(0.06)
    assert out["H3"]["p_holm"] == pytest.approx(0.06)  # monotone: max(0.04, 0.06)
    assert out["H2"]["reject"] and not out["H3"]["reject"] and not out["H4"]["reject"]
    assert stats.holm({"H2": 0.7})["H2"]["p_holm"] == 0.7
    assert stats.holm({"a": 0.5, "b": 0.6})["b"]["p_holm"] == 1.0  # max(2 x 0.5, 0.6), capped
    assert stats.holm({}) == {}
