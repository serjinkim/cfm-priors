"""Eval sets of the candidate pool: one set per family.

A family's set holds N tasks of that family alone, drawn by sample_families, the same
sampler that draws the training tasks:
- raw (float32, what the network sees), n, tau, beta, gamma;
- the float64 sufficient statistics ZZ, ZY, YY, from which every reference is computed;
- for every pool family k, its expert f_k and log marginal likelihood logm_k on these tasks
  (f, logm: (N, pool size), columns in pool order), so the Bayes estimator of any prior over
  pool families follows by families.mix_experts;
- the pool's definition (pool_names, pool_s, pool_w) and the set's own family and index.

A prior's mixture risk is stratified: the prior-weighted sum of
the risks on its families' sets (stratified_risk); there are no mixture sets.

Seeds: W, M, S reuse the seeds of the earlier sets with the same tasks (SAME_TASKS_AS), so
the gate cell's and the pilot's predictions on those sets carry over where raw, n, tau are
equal byte for byte (same_tasks; scripts/make_evalsets.py --pool records the check). Every
other family draws from the stream [FAMILY_SET_TAG, its index in the pool].
"""

import json
from dataclasses import asdict

import numpy as np

from cpfn.priors.earlier_sets import confounding_sets
from cpfn.priors.families import (
    DEFAULT_DESIGN,
    FamilyPrior,
    family_experts,
    sample_families,
)
from cpfn.utils import rng as rng_streams

# pool family -> the earlier set with its tasks (that set's seed and N = 20,000)
SAME_TASKS_AS = {"W": "conf_s00.1_weak", "M": "conf_s00.5_weak", "S": "conf_s00.1_strong"}
TASK_KEYS = ("raw", "n", "tau")


def set_name(family):
    return f"fam_{family}"


def family_seed(name, pool):
    """The seed of a family's set: {"seed": s} for W, M, S, else {"tag": t, "index": i}."""
    if name in SAME_TASKS_AS:
        seeds = {set_name: seed for set_name, _, _, seed in confounding_sets()}
        return {"seed": seeds[SAME_TASKS_AS[name]]}
    return {"tag": rng_streams.FAMILY_SET_TAG, "index": list(pool).index(name)}


def _rng(seed):
    if "seed" in seed:
        return np.random.default_rng(seed["seed"])
    return rng_streams.stream(seed["tag"], seed["index"])


def build_family_set(name, pool, N, design=DEFAULT_DESIGN):
    """The eval set of pool family `name`: a dict of arrays for np.savez_compressed."""
    if name not in pool:
        raise ValueError(f"unknown family {name!r}")
    names = list(pool)
    seed = family_seed(name, pool)
    # one family, weight 1: the family uniform is drawn as for the earlier sets, so W, M, S
    # draw the same tasks as their earlier sets (K = 0 here, K = 1 in conf_s00.1_strong)
    D = sample_families(
        FamilyPrior((pool[name],), (1.0,), design), N, _rng(seed), keep_raw=True,
        return_params=True,
    )  # fmt: skip
    stats = {k: D[k] for k in ("ZZ", "ZY", "YY", "n")}
    f, logm = family_experts(stats, FamilyPrior.uniform(tuple(pool.values()), design))
    return {
        "raw": D["raw"],
        "n": D["n"],
        "tau": D["tau"],
        "beta": D["beta"],
        "gamma": D["gamma"],
        "ZZ": D["ZZ"],
        "ZY": D["ZY"],
        "YY": D["YY"],
        "f": f,
        "logm": logm,
        "family": np.array(name),
        "family_index": np.array(names.index(name)),
        "pool_names": np.array(names),
        "pool_s": np.array([pool[k].s for k in names]),
        "pool_w": np.array([pool[k].w for k in names]),
        "design_json": np.array(json.dumps(design.__dict__)),
        "seed_json": np.array(json.dumps(seed)),
    }


def check_design(E, design, where="the family set"):
    """Refuse family set E unless it was built with `design` (a DesignSpec): its design_json
    must equal asdict(design). A change that keeps every family's s and w, such as sig_Y or the
    n range, would otherwise pass unnoticed. The one check for every consumer
    of family sets: the trainer and rescore."""
    if "design_json" not in (E.files if hasattr(E, "files") else E):
        raise ValueError(f"{where} has no design_json; rebuild it with make_evalsets.py --pool")
    built = json.loads(str(E["design_json"]))
    want = json.loads(json.dumps(asdict(design)))
    if built != want:
        raise ValueError(f"{where}: the set's design {built} differs from the run's design {want}")


def bayes_reference(label_token):
    """What a family set's R_bayes_P is scored against: "f_P", the prior's Bayes estimator, or
    for a label_token run (the oracle arm) "f_k", the set's family expert."""
    return "f_k" if label_token else "f_P"


def same_tasks(new, old):
    """{key: equal byte for byte (dtype, shape, bytes)} for the task arrays raw, n, tau."""
    out = {}
    for k in TASK_KEYS:
        a, b = np.asarray(new[k]), np.asarray(old[k])
        out[k] = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return out


def stratified_risk(risks, weights):
    """R_P(f) = sum_k weights[k] risks[k]: a prior's mixture risk from its families' sets."""
    if set(weights) - set(risks):
        raise ValueError(f"no risk for {sorted(set(weights) - set(risks))}")
    return float(sum(w * risks[k] for k, w in weights.items()))
