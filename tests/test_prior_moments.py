"""The training prior matches the evaluator's prior.

The exact Bayes references (priors/bayes.py) assume, for the confounding families,

    tau ~ N(0, s_tau^2),  beta | K ~ N(0, s_K^2 I),  gamma | K ~ N(0, s_gamma_K^2 I),
    eps_T ~ N(0, sig_T^2),  eps_Y ~ N(0, sig_Y^2),  P(K = 1) = alpha,

all read from one ConfoundingSpec. Training batches come from CausalLinear.sample
(pfns/tasks.py), which calls sample_confounding (priors/linear.py). These tests check the
first two moments of every draw against those numbers, at two levels:

1. the sampler, with return_params=True (tau, beta, gamma, eps_T, eps_Y per family);
2. the trainer's own path, CausalLinear.sample built from a config by build_task: tau and
   K come back directly, beta is recovered exactly from the noise-free target, and
   eps_Y = y - target.

A non-default spec is included so that a hard-coded 1.0 anywhere in the sampler shows up.

Tolerance: every check is |empirical - expected| <= Z_TOL standard errors, with the
standard error computed under the evaluator's prior (mean: sd / sqrt(m); variance of a
Gaussian: var * sqrt(2 / (m - 1))). Seeds are fixed, so the tests are deterministic. With
N_TASKS = 20000 a variance is checked to about 5 * 1% = 5%, so a prior scale that is off by
5% or more (variance off by 10%) fails.

A third check pins the ancillarity case: every confounding config
uses the same gamma prior in both families, so the treatment model carries no family
information and the evaluator's log Bayes factor is the outcome model's alone.
"""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from cpfn.pfns.tasks import CausalLinear, build_task
from cpfn.priors import bayes
from cpfn.priors.evalsets import ALPHAS_C
from cpfn.priors.linear import ConfoundingSpec, sample_confounding

Z_TOL = 5.0
N_TASKS = 20000
# config cells only: a JSON with a "task" key. configs/ also holds manifests
# (configs/b2/manifest.json, configs/b4/manifest.json, configs/b1's design.json and
# analysis_spec.json), which are records, not cells.
CONFIG_FILES = sorted((Path(__file__).resolve().parents[1] / "configs").rglob("*.json"))
CONFIGS = [p for p in CONFIG_FILES if "task" in json.loads(p.read_text())]
CONFOUNDING_CONFIGS = [
    p
    for p in CONFIGS
    if json.loads(p.read_text()).get("task", {}).get("setting", "confounding") == "confounding"
]
EVALSET_NAME = re.compile(r"conf_s0(?P<s0>[0-9.]+)_(?P<q>strong|weak|mix)$")

SPECS = {
    "default": ConfoundingSpec(),
    "s0=0.5": ConfoundingSpec(s0=0.5),
    # every field off its default, and gamma differing by family
    "nondefault": ConfoundingSpec(
        s0=0.3, s1=1.7, s_tau=0.6, s_gamma0=0.8, s_gamma1=2.0, sig_T=1.4, sig_Y=0.5
    ),
}


def assert_moments(x, sd, name):
    """Mean 0 and variance sd^2 for the draws in x (any shape; all entries pooled)."""
    x = np.asarray(x, dtype=float).ravel()
    m = len(x)
    se_mean = sd / np.sqrt(m)
    se_var = sd**2 * np.sqrt(2.0 / (m - 1))
    z_mean = x.mean() / se_mean
    z_var = (x.var(ddof=1) - sd**2) / se_var
    assert abs(z_mean) <= Z_TOL, f"{name}: mean {x.mean():.4g}, expected 0 (z = {z_mean:.1f})"
    assert abs(z_var) <= Z_TOL, (
        f"{name}: variance {x.var(ddof=1):.4g}, expected {sd**2:.4g} (z = {z_var:.1f})"
    )


def assert_rate(K, alpha, name):
    """Share of K = 1 equal to alpha (binomial standard error; exact at alpha in {0, 1})."""
    if alpha in (0.0, 1.0):
        assert np.all(K == alpha), f"{name}: K should all be {alpha:g}"
        return
    se = np.sqrt(alpha * (1 - alpha) / len(K))
    z = (K.mean() - alpha) / se
    assert abs(z) <= Z_TOL, f"{name}: P(K=1) = {K.mean():.4f}, expected {alpha} (z = {z:.1f})"


# ---------------------------------------------------------------- 1. the sampler itself
@pytest.mark.parametrize("spec_name", list(SPECS))
@pytest.mark.parametrize("family", [0, 1])
def test_sampler_moments_match_prior(spec_name, family):
    spec = SPECS[spec_name]
    n = 40
    out = sample_confounding(
        spec,
        0.5,
        N_TASKS,
        np.random.default_rng(2026 + family),
        family=family,
        n=n,
        keep_raw=True,
        return_params=True,
    )
    s_beta = spec.s1 if family else spec.s0
    s_gamma = spec.s_gamma1 if family else spec.s_gamma0
    tag = f"{spec_name}, K={family}"
    assert np.all(out["K"] == family)
    assert_moments(out["tau"], spec.s_tau, f"tau ({tag})")
    for j in range(spec.d):  # each coordinate separately, so a wrong d-th entry is caught
        assert_moments(out["beta"][:, j], s_beta, f"beta[{j}] ({tag})")
        assert_moments(out["gamma"][:, j], s_gamma, f"gamma[{j}] ({tag})")

    raw = out["raw"][:, :n].astype(float)
    X, T, Y = raw[..., : spec.d], raw[..., spec.d], raw[..., spec.d + 1]
    assert_moments(X, 1.0, f"X ({tag})")
    eps_T = T - np.einsum("bnd,bd->bn", X, out["gamma"])
    eps_Y = Y - out["tau"][:, None] * T - np.einsum("bnd,bd->bn", X, out["beta"])
    # raw is float32, so the residuals carry ~1e-7 rounding; irrelevant at this tolerance
    assert_moments(eps_T, spec.sig_T, f"eps_T ({tag})")
    assert_moments(eps_Y, spec.sig_Y, f"eps_Y ({tag})")


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5, 1.0])
def test_sampler_mixture_weight(alpha):
    out = sample_confounding(
        ConfoundingSpec(), alpha, N_TASKS, np.random.default_rng(11), return_params=True
    )
    assert_rate(out["K"], alpha, f"sampler, alpha={alpha}")
    # the marginal variance of beta under P_alpha is (1 - alpha) s0^2 + alpha s1^2
    spec = ConfoundingSpec()
    sd = np.sqrt((1 - alpha) * spec.s0**2 + alpha * spec.s1**2)
    if 0 < alpha < 1:
        # beta is a scale mixture, not Gaussian: use its exact 4th moment for the SE
        b = out["beta"].ravel()
        m4 = 3 * ((1 - alpha) * spec.s0**4 + alpha * spec.s1**4)
        se_var = np.sqrt((m4 - sd**4) / len(b))
        z = (b.var() - sd**2) / se_var
        assert abs(z) <= Z_TOL, f"beta marginal variance {b.var():.4g} vs {sd**2:.4g}"
    else:
        assert_moments(out["beta"], sd, f"beta, alpha={alpha}")


# ---------------------------------------------------------------- 2. the trainer's path
def _trainer_batch(task, n_points, n_tasks, seed, chunk=500):
    """Draw n_tasks tasks through CausalLinear.sample, in batches as the trainer does."""
    rng = np.random.default_rng(seed)
    parts = [task.sample(n_points, chunk, rng) for _ in range(n_tasks // chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


@pytest.mark.parametrize("mix_level", ["task", "batch"])
@pytest.mark.parametrize("alpha", [0.0, 0.05, 1.0])
def test_trainer_path_matches_prior(alpha, mix_level):
    spec = ConfoundingSpec()
    task = build_task(
        {"setting": "confounding", "spec": {}, "alpha": alpha, "mix_level": mix_level}
    )
    assert isinstance(task, CausalLinear) and task.spec == spec
    n = 20  # > d, so beta is identified from the noise-free target
    b = _trainer_batch(task, n, N_TASKS, seed=5)
    d = spec.d
    X = b["xs"][..., :d].astype(float)
    T = b["xs"][..., d].astype(float)
    tau, K = b["tau"].astype(float), b["K"]
    tag = f"trainer, alpha={alpha}, mix_level={mix_level}"

    if mix_level == "task":
        assert_rate(K, alpha, tag)
    else:  # one family per batch of 500: check the batch-level rate instead
        assert_rate(K.reshape(-1, 500)[:, 0], alpha, tag)
    assert_moments(tau, spec.s_tau, f"tau ({tag})")

    # target = tau t + beta'x exactly (no noise), so beta solves a least-squares fit exactly
    r = b["target"].astype(float) - tau[:, None] * T
    XX, Xr = np.einsum("bni,bnj->bij", X, X), np.einsum("bni,bn->bi", X, r)
    beta = np.linalg.solve(XX, Xr[..., None])[..., 0]
    for k in (0, 1):
        sel = K == k
        if sel.sum() < 1000:
            continue
        assert_moments(beta[sel], spec.s1 if k else spec.s0, f"beta | K={k} ({tag})")

    eps_Y = b["ys"].astype(float) - b["target"].astype(float)
    assert_moments(eps_Y, spec.sig_Y, f"eps_Y ({tag})")


# ---------------------------------------------------------------- 3. configs and eval sets
@pytest.mark.parametrize("path", CONFOUNDING_CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_config_prior_matches_its_evalsets(path):
    """A run is trained on P_alpha(spec) and scored against Bayes for the same P_alpha(spec).

    evaluate_run compares the network with the eval set's fP_<alpha>, where alpha is
    cfg["eval"]["alpha"] and the eval set was built with ConfoundingSpec(s0=<from its name>)
    (priors/evalsets.py). Both have to equal what the trainer samples from.
    """
    cfg = json.loads(path.read_text())
    task = build_task(cfg["task"])
    ev = cfg.get("eval") or {}
    alpha_eval = ev.get("alpha", cfg["task"]["alpha"])
    assert alpha_eval == cfg["task"]["alpha"], "eval alpha differs from the training alpha"
    assert alpha_eval in ALPHAS_C, f"eval sets store fP only for alpha in {ALPHAS_C}"
    for name in ev.get("sets", []):
        m = EVALSET_NAME.match(name)
        assert m, f"unrecognized confounding eval set name {name!r}"
        built = ConfoundingSpec(s0=float(m["s0"]))
        assert _carried(task.spec, alpha_eval) == _carried(built, alpha_eval), (
            f"{name} is built with ConfoundingSpec(s0={m['s0']}), "
            f"but the config trains on {task.spec}"
        )
    # curriculum points never exceed n_max + 1: the eval sets' n_max context pairs plus the
    # readout's query position (CausalLinear.sample refuses more)
    pts = cfg["training"].get("curriculum", {}).get("points")
    if pts:
        assert pts["end"] <= task.n_positions == task.spec.n_max + 1


def _carried(spec, alpha):
    """The spec fields that P_alpha depends on: at alpha = 1 the weak family's scales never
    enter the sampler or fP_1, and at alpha = 0 the strong family's never enter fP_0 (so
    conf_s00.5_strong and conf_s00.1_strong serve the same alpha = 1 prior)."""
    fields = asdict(spec)
    if alpha == 1:
        fields.pop("s0"), fields.pop("s_gamma0")
    elif alpha == 0:
        fields.pop("s1"), fields.pop("s_gamma1")
    return fields


@pytest.mark.parametrize("path", CONFOUNDING_CONFIGS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_design_is_ancillary_in_every_config(path):
    """Ancillarity: families differ only in the scale of beta.

    If a config ever sets s_gamma0 != s_gamma1, T | X becomes a family cue and the
    separability-floor argument changes; this test then fails on purpose, so the change is
    a decision rather than an accident.
    """
    spec = build_task(json.loads(path.read_text())["task"]).spec
    assert spec.design_independent


def test_ancillary_design_drops_out_of_the_evaluator():
    """With equal gamma priors, P(K=1 | X, T) = alpha and the log BF is the outcome model's."""
    spec = ConfoundingSpec()
    D = sample_confounding(spec, 0.5, 2000, np.random.default_rng(3))
    m = bayes.confounding_mixture(D, spec, 0.5)
    _, l0 = bayes.gaussian_estimator(D, spec, spec.s0)
    _, l1 = bayes.gaussian_estimator(D, spec, spec.s1)
    np.testing.assert_array_equal(m["pi_design"], 0.5)
    np.testing.assert_allclose(m["logbf"], l1 - l0, rtol=0, atol=1e-12)
    # and the gamma draws really are family-blind: same variance in K = 0 and K = 1
    out = sample_confounding(spec, 0.5, N_TASKS, np.random.default_rng(4), return_params=True)
    for k in (0, 1):
        assert_moments(out["gamma"][out["K"] == k], spec.s_gamma0, f"gamma | K={k}")


def test_config_collection_takes_every_cell_and_no_manifest():
    """Every numbered cell under configs/ is collected; manifests are not."""
    root = Path(__file__).resolve().parents[1] / "configs"
    names = {p.relative_to(root).as_posix() for p in CONFIGS}
    assert not [n for n in names if n.endswith("manifest.json")]
    cells = [p for p in CONFIG_FILES if p.stem.isdigit()]
    assert cells and all(p in CONFIGS for p in cells)
