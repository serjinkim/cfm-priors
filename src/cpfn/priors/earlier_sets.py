"""The confounding eval sets of the earlier work, conf_s0<s0>_<q>: their one definition.

tests/test_family_sets.py pins the values. scripts/make_evalsets.py builds the sets from
this list with cpfn.priors.evalsets.build_confounding. Code that refers to these sets (the
candidate pool's W, M, S and their eval sets) reads this module, so each value is written
once.
"""

from cpfn.priors.linear import ConfoundingSpec

SEED0 = 7000
# beta scale of the weak family in each pair: W (ConfoundingSpec's s0) and M; the strong
# family is ConfoundingSpec's s1 (S)
CONF_S0 = (ConfoundingSpec().s0, 0.5)
CONF_QUERIES = (("strong", 1.0), ("weak", 0.0), ("mix", 0.05))  # (name, share of S)


def confounding_sets():
    """(name, s0, q_alpha, seed) of the six confounding sets, in build order."""
    grid = [(s0, q, qa) for s0 in CONF_S0 for q, qa in CONF_QUERIES]
    return [(f"conf_s0{s0:g}_{q}", s0, qa, SEED0 + i + 1) for i, (s0, q, qa) in enumerate(grid)]
