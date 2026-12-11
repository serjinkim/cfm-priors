"""Random streams by purpose: every numpy stream our code draws from starts with a tag.

numpy's SeedSequence drops trailing zero words, so default_rng([s, 0]) is the same stream
as default_rng(s), and an untagged scheme like [seed, step] can meet a bare seed. Every
stream here has entropy [tag, ...] with a fixed tag per purpose, so streams of different
purposes never coincide, whatever the seeds and steps.

The frozen eval sets are left as the zip builds them (scripts/make_evalsets.py seeds
default_rng with the bare integers 7001 to 7008); no tag is one of those integers, so no
tagged stream can equal an eval-set stream (tests/test_rng.py checks this). The candidate
pool's eval sets (cpfn.priors.family_sets) use [FAMILY_SET_TAG, family index], except W,
M, S, which reuse the seeds of the earlier sets with the same tasks.
"""

import numpy as np

TRAIN_TAG = 0x43504654  # "CPFT": CausalLinear training batches, [TRAIN_TAG, seed, step]
REPLICATION_TAG = 0x43505250  # "CPRP": LinearRegression (RUN-0 replication) training batches
EVAL_TAG = 0x43504556  # "CPEV": fixed evaluation prompts, [EVAL_TAG, eval_seed]
ANALYSIS_TAG = 0x43504142  # "CPAB": bootstrap resampling in the decision checks
FAMILY_SET_TAG = 0x43504653  # "CPFS": the candidate pool's eval sets, [FAMILY_SET_TAG, index]
DESIGN_TAG = 0x43504453  # "CPDS": B-block design draws (B1's space-filling design), [tag, seed]

TAGS = (TRAIN_TAG, REPLICATION_TAG, EVAL_TAG, ANALYSIS_TAG, FAMILY_SET_TAG, DESIGN_TAG)


def stream(tag, *words):
    """np.random.Generator for entropy [tag, *words]; tag must be one of TAGS."""
    if tag not in TAGS:
        raise ValueError(f"unknown stream tag {tag!r}")
    return np.random.default_rng([tag, *words])
