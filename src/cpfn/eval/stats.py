"""Shared bootstrap tools.

- paired_bootstrap_ratio: the RUN-0 go/no-go's percentile CI of a risk ratio, resampling seeds
  and tasks.
- seed_task_resamples: the resample indices of a paired seed x task bootstrap over several
  family sets and groups of runs. Each resample draws the tasks of every set (in the order
  given), then the seeds of every group (in the order given), from the stream
  [ANALYSIS_TAG, seed]. The same task indices serve every estimator scored on a set (paired),
  and a group's seed indices serve every set (a seed's network is one network). With one set
  and two groups this is the RUN-1 pilot's resampling (eval/pilot.capture).
- percentile_ci.

B1's analysis (inference conditional on the bank and the design, by a joint bootstrap):
- joint_count_draws: the joint bootstrap's resamples as count matrices. Tasks are keyed by family
  set, so every pair that scores a set gets the same task indices. Seeds: one group shared by
  every prior (seed numbers are shared, and a resample draws seed positions once for all
  priors, each prior's run with that seed number), or one group per prior
  (independent seed draws, the alternative). The draws are seed_task_resamples', so they do not
  depend on the chunk size.
- seed_corrected: the S/(S - 1) correction of the seed component. With S seeds a percentile
  bootstrap shrinks the seed variance by (S - 1)/S (to 2/3 at S = 3); the corrected draw adds the
  seed-only deviation scaled by sqrt(S/(S - 1)) to the task-only deviation (first order).
- cluster_weights: the cluster bootstrap alternative (whole clusters resampled with replacement).
- tost, one_sided_p: bootstrap tests (H2's equivalence test; H3's coefficient sign).
- holm: Holm's step-down adjustment over the confirmatory family.
"""

import numpy as np

from cpfn.utils import rng as rng_streams


def percentile_ci(x, level=0.95):
    q = (1 - level) / 2
    return [float(np.quantile(x, q)), float(np.quantile(x, 1 - q))]


def paired_bootstrap_ratio(err_net, err_ref, n_boot=2000, seed=0, level=0.95):
    """Percentile CI of mean(err_net) / mean(err_ref), resampling seeds and tasks.

    err_net is (S, N) squared errors of the network per seed and task, err_ref (N,) those
    of the reference. Each resample draws S seeds and N tasks with replacement and uses
    the same tasks for both risks (paired).
    """
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed)
    S, N = err_net.shape
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        s_idx = rng.integers(S, size=S)
        t_idx = rng.integers(N, size=N)
        ratios[b] = err_net[s_idx][:, t_idx].mean() / err_ref[t_idx].mean()
    q = (1 - level) / 2
    return float(np.quantile(ratios, q)), float(np.quantile(ratios, 1 - q))


def seed_task_resamples(n_tasks, n_seeds, n_boot=2000, seed=0):
    """Yield n_boot pairs (tasks {set: indices}, seeds {group: indices}).

    n_tasks: {set: N_k}; n_seeds: {group: S_g}. Draw order per resample: every set's N_k task
    indices, then every group's S_g seed indices, each with replacement."""
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed)
    for _ in range(n_boot):
        tasks = {k: rng.integers(N, size=N) for k, N in n_tasks.items()}
        seeds = {g: rng.integers(S, size=S) for g, S in n_seeds.items()}
        yield tasks, seeds


def joint_count_draws(n_tasks, n_seeds, n_boot=2000, seed=0, chunk=100):
    """Yield (counts {set: (N_k, b) int}, seed_counts) in chunks of b <= chunk resamples: column
    c holds how often each task (seed position) is drawn in that resample.

    n_seeds: an int, one seed group "seeds" shared by every prior (seed_counts is then an
    (n_seeds, b) array); or {group: S_g}, one group per prior (independent seed draws; seed_counts
    is then {group: (S_g, b)}). The resamples are seed_task_resamples(n_tasks, groups, n_boot,
    seed): tasks of every set in the order of n_tasks, then the seed positions of every group."""
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    shared = not isinstance(n_seeds, dict)
    groups = {"seeds": n_seeds} if shared else dict(n_seeds)
    draws = seed_task_resamples(n_tasks, groups, n_boot, seed)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        counts = {k: np.empty((N, b), dtype=np.int64) for k, N in n_tasks.items()}
        seed_counts = {g: np.empty((S, b), dtype=np.int64) for g, S in groups.items()}
        for c in range(b):
            tasks, seeds = next(draws)
            for k, N in n_tasks.items():
                counts[k][:, c] = np.bincount(tasks[k], minlength=N)
            for g, S in groups.items():
                seed_counts[g][:, c] = np.bincount(seeds[g], minlength=S)
        done += b
        yield counts, (seed_counts["seeds"] if shared else seed_counts)


def seed_corrected(point, seed_only, task_only, n_seeds):
    """point + sqrt(S/(S - 1)) (seed_only - point) + (task_only - point), per resample.

    seed_only: the statistic with the seeds resampled and every task kept; task_only: with the
    tasks resampled and every seed kept (both from the same resamples as the joint draws)."""
    if n_seeds < 2:
        raise ValueError("the seed correction needs at least two seeds")
    c = np.sqrt(n_seeds / (n_seeds - 1))
    return point + c * (np.asarray(seed_only) - point) + (np.asarray(task_only) - point)


def cluster_weights(clusters, n_boot=2000, seed=0):
    """Yield, per resample, each item's weight: how often its cluster was drawn when the distinct
    clusters (in order of first appearance) are resampled with replacement."""
    names = list(dict.fromkeys(clusters))
    index = np.array([names.index(c) for c in clusters])
    rng = rng_streams.stream(rng_streams.ANALYSIS_TAG, seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
        yield counts[index].astype(float)


def one_sided_p(draws, null=0.0, side="greater"):
    """Bootstrap p-value of H1: theta > null ("greater") or theta < null ("less"):
    (1 + #draws on the null side, ties included) / (B + 1)."""
    draws = np.asarray(draws)
    if side == "greater":
        k = int(np.sum(draws <= null))
    elif side == "less":
        k = int(np.sum(draws >= null))
    else:
        raise ValueError(f"side must be 'greater' or 'less', not {side!r}")
    return (1 + k) / (len(draws) + 1)


def tost(point, draws, margin, alpha=0.05):
    """Two one-sided tests of equivalence within (-margin, margin) from bootstrap draws.

    p_lower tests H0: theta <= -margin, p_upper H0: theta >= margin (one_sided_p each); the TOST
    p is their maximum, and equivalence is p < alpha. ci is the (1 - 2 alpha) percentile interval
    (90% at alpha = 0.05), which lies inside the margins when equivalence holds."""
    if margin <= 0:
        raise ValueError("the equivalence margin must be positive")
    p_lower = one_sided_p(draws, -margin, side="greater")
    p_upper = one_sided_p(draws, margin, side="less")
    p = max(p_lower, p_upper)
    return {
        "point": float(point),
        "margin": float(margin),
        "alpha": alpha,
        "ci": percentile_ci(draws, 1 - 2 * alpha),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p": p,
        "equivalent": bool(p < alpha),
    }


def holm(pvalues, alpha=0.05):
    """Holm's step-down adjustment: {name: {"p", "p_holm", "reject"}} for {name: p}."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = {"p": pvalues[k], "p_holm": running, "reject": bool(running <= alpha)}
    return out
