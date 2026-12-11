"""Tagged random streams (cpfn.utils.rng) never meet the frozen eval sets' streams.

scripts/make_evalsets.py (the original code's method, unchanged) seeds default_rng with bare
integers. Every training, evaluation, and replication stream has entropy [tag, ...]; numpy
strips only trailing zero words, so its first word stays the tag, and a stream with first
word tag cannot equal the one-word stream of an eval-set seed unless the two are equal.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.utils import rng

REPO = Path(__file__).resolve().parents[1]


def _state(entropy):
    return tuple(np.random.SeedSequence(entropy).generate_state(8))


@pytest.fixture(scope="module")
def evalset_seeds(tmp_path_factory):
    """The seeds make_evalsets.py passes to default_rng, recorded while it runs (4 tasks/set)."""
    seen, real = [], np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    out = tmp_path_factory.mktemp("evalsets")
    argv = sys.argv
    np.random.default_rng = spy
    try:
        sys.argv = ["make_evalsets.py", str(out), "4"]
        runpy.run_path(str(REPO / "scripts" / "make_evalsets.py"), run_name="__main__")
    finally:
        np.random.default_rng, sys.argv = real, argv
    return seen


def test_make_evalsets_uses_bare_integer_seeds(evalset_seeds):
    assert evalset_seeds == list(range(7001, 7009))


def test_no_tag_is_an_evalset_seed(evalset_seeds):
    assert len(set(rng.TAGS)) == len(rng.TAGS)
    for e in evalset_seeds:
        assert isinstance(e, int) and 0 <= e < 2**32 and e not in rng.TAGS


def test_tagged_streams_differ_from_evalset_streams(evalset_seeds):
    evalset_states = {_state(e) for e in evalset_seeds}
    for tag in rng.TAGS:
        for seed in range(4):
            for step in (0, 1, 2, 7000, 7001):
                assert _state([tag, seed, step]) not in evalset_states
    # trailing zeros are stripped, but the leading tag is not
    assert _state([rng.TRAIN_TAG, 0, 0]) == _state([rng.TRAIN_TAG])
    assert _state([rng.TRAIN_TAG, 0, 0]) not in evalset_states


def test_purposes_get_distinct_streams():
    states = {_state([tag, 3, 5]) for tag in rng.TAGS}
    assert len(states) == len(rng.TAGS)
    with pytest.raises(ValueError):
        rng.stream(12345, 0)


def test_params_mode_redraws_the_confounding_sets_with_their_own_seeds(tmp_path):
    """make_evalsets.py --params writes beta and gamma for the six confounding sets from
    the same seeds (7001 to 7006), so its n, K, and tau equal the sets'; with another N it
    writes nothing and fails."""
    sys.argv, argv = ["make_evalsets.py", str(tmp_path), "6"], sys.argv
    try:
        runpy.run_path(str(REPO / "scripts" / "make_evalsets.py"), run_name="__main__")
    finally:
        sys.argv = argv
    seen, real = [], np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    np.random.default_rng = spy
    sys.argv, argv = ["make_evalsets.py", str(tmp_path), "6", "--params"], sys.argv
    try:
        runpy.run_path(str(REPO / "scripts" / "make_evalsets.py"), run_name="__main__")
    finally:
        np.random.default_rng, sys.argv = real, argv
    assert seen == list(range(7001, 7007))
    for f in sorted(tmp_path.glob("conf_*.params.npz")):
        E, P = np.load(str(f).replace(".params", "")), np.load(f)
        for k in ("n", "K", "tau"):
            np.testing.assert_array_equal(P[k], E[k])
        assert P["beta"].shape == P["gamma"].shape == (6, int(E["d"]))
    assert len(list(tmp_path.glob("conf_*.params.npz"))) == 6
    for f in tmp_path.glob("*.params.npz"):
        f.unlink()
    sys.argv, argv = ["make_evalsets.py", str(tmp_path), "7", "--params"], sys.argv
    try:
        with pytest.raises(SystemExit, match="do not match"):
            runpy.run_path(str(REPO / "scripts" / "make_evalsets.py"), run_name="__main__")
    finally:
        sys.argv = argv
    assert not list(tmp_path.glob("*.params.npz"))
