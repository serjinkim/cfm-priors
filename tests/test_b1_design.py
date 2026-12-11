"""B1's space-filling design (cpfn.eval.b1_design) and its config cells
(scripts/make_b1_configs.py), written to temporary directories.

Priors are drawn from the fixed bank as pairs (S, S + j) spread over K, log novelty, the signed
relative difficulty d_rel = log R_Qj(f_j) - log R_P(f_P) (Bayes risks only, never B0 stage b
output) and spread (K >= 2), with design seed 0, a cap on repeats of j, every singleton prior,
the B2 anchors ({W}, S) and ({M}, S) and the named descriptive pairs forced in. Every design is
logged with its arguments, commit and SHA-256, names its departures from the registered rule, and
can be reproduced by --check. The near-pair marker and quota are tested in test_b1_near.py.
"""

import gzip
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import b1_design, bayes_map
from cpfn.eval.curves import K1_GATE
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool
from cpfn.utils import rng as rng_streams
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "make_b1_configs", REPO / "scripts" / "make_b1_configs.py"
)
make_b1_configs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_b1_configs)
BANK = ["W", "M", "S", "I0.0562", "I0.237", "I2.37", "V1e0.1", "V3e1.6", "D1_0.2", "D2_0.2",
        "D3_0.05", "V2e0.4"]  # fmt: skip


def synthetic_risks(bank, kmax, seed=3):
    """Positive stand-ins for the Bayes risks R_P(f_P) of every prior of size <= kmax (the
    mechanism tests do not need real sets; bayes_risks is tested on real ones below)."""
    rng = np.random.default_rng(seed)
    R = {}
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            R["+".join(S)] = float(0.02 * np.exp(rng.normal()))
    return {"bank": list(bank), "kmax": kmax, "n_tasks": None, "R_P": R}


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def risks():
    return synthetic_risks(BANK, 4)


@pytest.fixture(scope="module")
def design(pool, risks):
    return b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks)


def _drawn(design):
    return [p for p in design["pairs"] if not p["forced"]]


# Candidates and features -------------------------------------------------------------------


def test_candidate_pairs_are_every_s_and_j(pool, risks):
    pairs = b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks)
    n = sum(math.comb(12, m) * (12 - m) for m in range(1, 5))
    assert len(pairs) == n == 6732
    p = pairs[0]
    assert {"S", "j", "K", "spread", "novelty", "log_novelty", "log_s_j", "d_rel"} <= set(p)
    for p in pairs[::97]:
        S = "+".join(p["S"])
        assert p["d_rel"] == pytest.approx(
            math.log(risks["R_P"][p["j"]]) - math.log(risks["R_P"][S]), abs=1e-15
        )
        assert p["log_novelty"] == pytest.approx(math.log(p["novelty"]))


def test_candidates_without_risks_have_no_d_rel(pool):
    pairs = b1_design.candidate_pairs(BANK, pool, kmax=2)
    assert all(p["d_rel"] is None for p in pairs)


def test_risks_must_cover_every_parent_and_the_bank(pool, risks):
    short = {**risks, "R_P": {k: v for k, v in risks["R_P"].items() if k != "W+M"}}
    with pytest.raises(ValueError, match="W\\+M"):
        b1_design.candidate_pairs(BANK, pool, kmax=4, risks=short)
    with pytest.raises(ValueError, match="bank"):
        b1_design.candidate_pairs(BANK, pool, kmax=4, risks={**risks, "bank": BANK[::-1]})


def test_rank_features_are_within_each_k_stratum(pool, risks):
    """Ranks scaled to [0, 1] within K; the difficulty axis is d_rel (no ties among
    the s = 1 families); spread is 0 at K = 1, where it is 0 for every pair."""
    cands = b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks)
    X = b1_design.rank_features(cands)
    K = np.array([c["K"] for c in cands])
    for k in range(1, 5):
        Xk = X[K == k]  # average ranks, so ties keep a column off its ends
        assert Xk.min() >= 0 and Xk.max() <= 1
        assert Xk[:, 0].max() - Xk[:, 0].min() > 0.9 and Xk[:, 1].max() - Xk[:, 1].min() > 0.99
        if k == 1:
            assert np.all(Xk[:, 2] == 0)
        else:
            assert Xk[:, 2].max() - Xk[:, 2].min() > 0.9
    d = np.array([c["d_rel"] for c in cands])
    order = np.argsort(d[K == 2])
    assert np.all(np.diff(X[K == 2][order, 1]) >= 0)  # the difficulty column ranks d_rel
    # equal s, different d_rel: S and V3e1.6 both have s = 1 but differ on this axis
    k1 = [i for i, c in enumerate(cands) if c["K"] == 1 and c["S"] == ["W"]]
    by_j = {cands[i]["j"]: X[i, 1] for i in k1}
    assert by_j["S"] != by_j["V3e1.6"]


def test_rank_features_fall_back_to_log_s_without_risks(pool):
    cands = b1_design.candidate_pairs(BANK, pool, kmax=2)
    X = b1_design.rank_features(cands)
    k1 = [i for i, c in enumerate(cands) if c["K"] == 1 and c["S"] == ["W"]]
    by_j = {cands[i]["j"]: X[i, 1] for i in k1}
    assert by_j["S"] == by_j["V3e1.6"]  # the log s tie, kept only in a provisional design


def test_bayes_risks_from_sets(pool):
    """R_P(f_P) is the stratified Bayes risk of P over its own families' sets (uniform
    weights), from bayes_map.risk; a singleton's is R_Qj(f_j). Workers give the same numbers."""
    fams = ["W", "S", "D1_0.2"]
    keep = bayes_map.SET_KEYS
    sets = {k: {x: v for x, v in family_sets.build_family_set(k, pool, 60).items() if x in keep}
            for k in fams}  # fmt: skip
    R = b1_design.bayes_risks(sets, pool, fams, kmax=2)
    assert R["bank"] == fams and R["kmax"] == 2 and R["n_tasks"] is None
    assert set(R["R_P"]) == {"W", "S", "D1_0.2", "W+S", "W+D1_0.2", "S+D1_0.2"}
    fS = sets["S"]["f"][:, list(pool).index("S")]
    assert R["R_P"]["S"] == pytest.approx(np.mean((fS - sets["S"]["tau"]) ** 2), rel=1e-14)
    cols = [list(pool).index(k) for k in ("W", "S")]
    want = 0.5 * sum(bayes_map.risk(sets[k], cols, [0.5, 0.5]) for k in ("W", "S"))
    assert R["R_P"]["W+S"] == pytest.approx(want, rel=1e-14)
    sub = b1_design.bayes_risks(sets, pool, fams, kmax=1, n_tasks=20)
    fW = sets["W"]["f"][:20, list(pool).index("W")]
    assert sub["n_tasks"] == 20
    assert sub["R_P"]["W"] == pytest.approx(np.mean((fW - sets["W"]["tau"][:20]) ** 2))
    assert b1_design.bayes_risks(sets, pool, fams, kmax=2, workers=2) == R


# The design --------------------------------------------------------------------------------


def test_design_size_and_structure(design):
    priors = [tuple(p) for p in design["priors"]]
    assert len(set(priors)) == len(priors)
    assert design["n_priors_requested"] == 150
    assert design["n_priors_realised"] == design["n_priors"] == len(priors) in (150, 151)
    for pair in design["pairs"]:
        S, j = tuple(pair["S"]), pair["j"]
        assert 1 <= len(S) <= 4 and j not in S and set(S) <= set(BANK)
        assert S in priors and tuple(pair["Pp"]) in priors
        assert set(pair["Pp"]) == set(S) | {j}
    for p in priors:  # bank order inside each prior
        assert list(p) == [k for k in BANK if k in p]
    assert design["difficulty_axis"] == "d_rel" and design["provisional"] is False


def test_every_singleton_prior_is_in_the_design(pool, risks):
    """Every bank family has its alpha = 1 anchor, {S} included."""
    d = b1_design.space_filling_design(BANK, pool, n_priors=40, kmax=4, seed=0, risks=risks)
    priors = {tuple(p) for p in d["priors"]}
    assert all((k,) in priors for k in BANK)
    drawn = {tuple(p["S"]) for p in d["pairs"]} | {tuple(p["Pp"]) for p in d["pairs"]}
    assert sorted(d["singletons_added"]) == sorted(k for k in BANK if (k,) not in drawn)
    assert d["n_priors_realised"] == len(d["priors"]) in (40, 41)  # singletons count


def test_b2_anchor_pairs_are_forced_in(pool, risks, design):
    """({W}, S) and ({M}, S), with both priors, whatever the draw gives."""
    forced = [(tuple(p["S"]), p["j"]) for p in design["pairs"] if p["forced"]]
    assert (
        forced
        == [(("W",), "S"), (("M",), "S")]
        == [(tuple(f["S"]), f["j"]) for f in design["forced_pairs"]]
    )
    priors = {tuple(p) for p in design["priors"]}
    assert {("W",), ("W", "S"), ("M",), ("M", "S")} <= priors
    extra = b1_design.space_filling_design(
        BANK, pool, n_priors=60, kmax=4, seed=0, risks=risks,
        forced=b1_design.B2_ANCHORS + ((("S", "D1_0.2"), "V2e0.4"),),
    )  # fmt: skip
    assert (("S", "D1_0.2"), "V2e0.4") in [(tuple(p["S"]), p["j"]) for p in extra["pairs"]]
    with pytest.raises(ValueError, match="nope"):
        b1_design.space_filling_design(BANK, pool, n_priors=60, kmax=4, risks=risks,
                                       forced=((("W",), "nope"),))  # fmt: skip
    with pytest.raises(ValueError):  # j inside S
        b1_design.space_filling_design(BANK, pool, n_priors=60, kmax=4, risks=risks,
                                       forced=((("W", "S"), "S"),))  # fmt: skip


def test_default_forced_pairs_keep_to_the_bank(pool):
    d = b1_design.space_filling_design(["S", "W", "D1_0.2"], pool, 3, kmax=1)
    assert [(tuple(p["S"]), p["j"]) for p in d["pairs"] if p["forced"]] == [(("W",), "S")]


def test_j_repeats_are_capped(pool, risks, design):
    """j is drawn only if it was the added family in fewer than
    max(2, ceil(1.5 (n + 1) / |bank|)) of the n pairs drawn so far, unless a waiver is recorded."""
    waived = {w["draw"] for w in design["cap_waivers"]}
    counts = {}
    for n, p in enumerate(design["pairs"]):
        cap = b1_design.j_cap(n, len(BANK))
        assert cap == max(2, math.ceil(1.5 * (n + 1) / len(BANK)))
        if not p["forced"] and n not in waived:
            assert counts.get(p["j"], 0) < cap
        counts[p["j"]] = counts.get(p["j"], 0) + 1
    off = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                         j_cap=False)  # fmt: skip
    assert off["j_cap"] is None and off["cap_waivers"] == []


def test_design_balances_k(design):
    counts = np.bincount([p["K"] for p in design["pairs"]], minlength=5)[1:]
    assert counts.max() - counts.min() <= 1


def test_design_is_reproducible_and_seeded(pool, risks, design):
    again = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks)
    assert again == design
    other = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=1, risks=risks)
    assert other["pairs"] != design["pairs"]
    assert design["rng"] == {"tag": rng_streams.DESIGN_TAG, "seed": 0}
    assert design["risks_sha256"] == b1_design.risks_sha256(risks)


def test_design_spreads_out_more_than_random_draws(pool, risks, design):
    """The smallest distance between drawn pairs of the same K (rank space) beats the median
    over random draws of the same pairs-per-K."""
    cands = b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks)
    X = b1_design.rank_features(cands)
    key = {(tuple(c["S"]), c["j"]): i for i, c in enumerate(cands)}
    chosen = [key[(tuple(p["S"]), p["j"])] for p in _drawn(design)]
    ours = b1_design.min_spacing(X, chosen, cands)
    rng = np.random.default_rng(5)
    per_K = np.bincount([cands[i]["K"] for i in chosen])
    rand = []
    for _ in range(20):
        idx = []
        for K, m in enumerate(per_K):
            pool_K = [i for i, c in enumerate(cands) if c["K"] == K]
            if m:
                idx += list(rng.choice(pool_K, size=m, replace=False))
        rand.append(b1_design.min_spacing(X, idx, cands))
    assert ours > np.median(rand)


def test_analysis_pairs_are_the_design_pairs(design):
    """The analysis pair set is the design pairs; other nested pairs among the priors are
    exported apart, as exploratory."""
    assert design["analysis_pairs"] == [
        {"S": p["S"], "j": p["j"], "K": p["K"]} for p in design["pairs"]
    ]
    analysis = {("+".join(p["S"]), p["j"]) for p in design["analysis_pairs"]}
    priors = {tuple(p) for p in design["priors"]}
    assert design["exploratory_nested_pairs"]
    for p in design["exploratory_nested_pairs"]:
        assert ("+".join(p["S"]), p["j"]) not in analysis
        assert tuple(p["S"]) in priors and tuple(p["Pp"]) in priors
        assert set(p["Pp"]) == set(p["S"]) | {p["j"]}
        # analysed with a prior-cluster bootstrap; the cluster is the parent prior S
        assert p["cluster"] == "+".join(p["S"])
    assert design["exploratory_cluster"] == "S"


def test_anchors_missing_is_recorded(pool):
    """The library records which B2 anchors the forced pairs lack."""
    d = b1_design.space_filling_design(["S", "W", "D1_0.2"], pool, 3, kmax=1)
    assert d["anchors_missing"] == [{"S": ["M"], "j": "S"}]
    assert b1_design.anchor_pairs(["S", "W", "M"], 1) == [(("W",), "S"), (("M",), "S")]
    assert b1_design.anchor_pairs(["S", "W"], 1) == [(("W",), "S")]


def test_curve_sets_follow_the_contract(design):
    """Own families, then every j of a design pair whose smaller side is this prior, then the
    fixed sets W and S; no repeats, in a stable order."""
    assert design["fixed_curve_sets"] == ["W", "S"]
    for prior in design["priors"]:
        cs = b1_design.curve_sets(design, prior)
        js = [p["j"] for p in design["pairs"] if p["S"] == prior]
        want = []
        for k in list(prior) + [k for k in BANK if k in js] + ["W", "S"]:
            if k not in want:
                want.append(k)
        assert cs == want and len(set(cs)) == len(cs)


def test_design_refuses_bad_inputs(pool):
    with pytest.raises(ValueError):
        b1_design.space_filling_design(BANK + ["nope"], pool, n_priors=10)
    with pytest.raises(ValueError):
        b1_design.space_filling_design(BANK, pool, n_priors=10**6)


def test_default_kmax_is_six_and_seed_zero():
    """K up to 6; design seed 0."""
    import inspect

    sig = inspect.signature(b1_design.space_filling_design)
    assert sig.parameters["kmax"].default == 6 and sig.parameters["seed"].default == 0
    assert inspect.signature(b1_design.candidate_pairs).parameters["kmax"].default == 6


def test_equal_k_weights_are_the_round_robin(pool, risks, design):
    again = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                           k_weights={1: 1, 2: 1, 3: 1, 4: 1})  # fmt: skip
    assert again["pairs"] == design["pairs"]


def test_k_weights_add_a_few_large_k_pairs(pool):
    """Some K = 7 to 8: those strata get half the draws of K = 1 to 6."""
    w = {K: 1.0 for K in range(1, 7)} | {7: 0.5, 8: 0.5}
    d = b1_design.space_filling_design(BANK, pool, n_priors=200, seed=0, k_weights=w,
                                       risks=synthetic_risks(BANK, 8))  # fmt: skip
    counts = np.bincount([p["K"] for p in d["pairs"]], minlength=9)[1:]
    assert counts[6] > 0 and counts[7] > 0
    assert counts[:6].max() - counts[:6].min() <= 1
    assert abs(counts[6] - counts[0] / 2) <= 1 and abs(counts[7] - counts[0] / 2) <= 1
    assert d["kmax"] == 8 and d["k_weights"] == {str(k): v for k, v in w.items()}
    with pytest.raises(ValueError):
        b1_design.space_filling_design(BANK, pool, n_priors=10, k_weights={1: 1, 3: -1})


def test_the_generator_reads_no_b0_output():
    """The design reads Bayes risks from the sets (bayes_map), never stage b's table."""
    for path in (REPO / "src/cpfn/eval/b1_design.py", REPO / "scripts/make_b1_configs.py"):
        text = path.read_text()
        assert "stage_b" not in text and "table.csv" not in text and "results/b0" not in text


# The cells and the script ------------------------------------------------------------------


def _keys(obj):
    if isinstance(obj, dict):
        return [k for k in obj] + [x for v in obj.values() for x in _keys(v)]
    return []


def _make(*args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_b1_configs.py"), *map(str, args)],
        check=False,
        capture_output=True,
        text=True,
    )


# A design of the test bank (no V4e1.6) without the near columns also carries these departures
REG_Q = "{'1': 4, '2': 4, '3': 4, '4': 4, '5': 4, '6': 4, '7': 1, '8': 1}"
NAMED_MISSING = [
    "named descriptive pair ({S}, V4e1.6) missing",
    "named descriptive pair ({V4e1.6}, S) missing",
]
UNREGISTERED_NO_NEAR = [
    "no near-pair marker (lemma_ub < 0.1 R_Pp_fPp; --near or --evalsets)",
    f"near-pair quota none is not the registered {REG_Q}",
]


@pytest.fixture(scope="module")
def risks_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("risks") / "risks.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(synthetic_risks(BANK, 6), f)
    return path


@pytest.fixture(scope="module")
def cells(tmp_path_factory, risks_file):
    out = tmp_path_factory.mktemp("b1")
    log = out.parent / "b1_log" / "design_log.jsonl"
    r = _make("--bank", ",".join(BANK), "--n-priors", 120, "--seed", 0, "--out", out,
              "--risks", risks_file, "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    return out, log


def test_cells_follow_the_gate_cell_with_s_steps_and_three_snapshots(cells):
    cells, _ = cells
    design = json.loads((cells / "design.json").read_text())
    files = sorted(cells.glob("[0-9]*.json"), key=lambda p: int(p.stem))
    assert len(files) == len(design["priors"]) == design["n_priors_realised"] >= 120
    assert [p.name for p in files[:3]] == ["00.json", "01.json", "02.json"]  # the array's names
    base = json.loads((REPO / K1_GATE["cell"]).read_text())
    S = b1_design.step_budget()
    assert S == 109375
    names = set()
    # cell i is the i-th prior of make_b1_configs.cell_priors, the order the job array runs them
    # in; every prior of the design has one cell
    order = make_b1_configs.cell_priors(design)
    assert sorted(map(tuple, order)) == sorted(map(tuple, design["priors"]))
    for i, p in enumerate(files):
        cfg = json.loads(p.read_text())
        assert not [k for k in _keys(cfg) if "seed" in k.lower()]  # the seed comes from --seed
        assert cfg["exp"] == "b1" and cfg["task"]["setting"] == "family_mixture"
        assert cfg["task"]["families"] == order[i]
        assert cfg["task"]["weights"] == "uniform"
        assert cfg["task"]["bank"] == BANK  # resolved_task.json records its definitions
        assert cfg["model"] == base["model"]
        tr = cfg["training"]
        assert {k: v for k, v in tr.items() if k not in ("train_steps", "keep_every_steps")} == {
            k: v
            for k, v in base["training"].items()
            if k not in ("train_steps", "keep_every_steps")
        }
        assert tr["train_steps"] == S
        assert len(range(tr["keep_every_steps"], S + 1, tr["keep_every_steps"])) == 3
        assert cfg["eval"]["sets"] == [f"fam_{k}" for k in BANK]  # the final evaluation: all
        assert cfg["eval"]["risk"] == "stratified"
        assert cfg["eval"]["curve_sets"] == b1_design.curve_sets(design, order[i])
        assert "curve_tasks" not in cfg["eval"]  # absent = every task
        assert "curve contract" in cfg["_comment"]  # the key is honoured by a trainer with it
        assert tr["eval_every_steps"] and S // tr["eval_every_steps"] >= 3  # three tail points
        names.add(cfg["run_name"])
    assert len(names) == len(files)


# The output directory and the cell order ------------------------------------------------------
# A second design written into the same --out must not leave the first one's extra numbered
# cells in place. Cells numbered by prior size would make a cut-short array lose the high-K
# pairs first, so the order mixes K.


def _cell_priors(directory):
    files = sorted(Path(directory).glob("[0-9]*.json"), key=lambda p: int(p.stem))
    return [tuple(json.loads(p.read_text())["task"]["families"]) for p in files]


def test_an_out_with_a_design_is_refused_unless_overwrite(tmp_path, risks_file):
    out, log = tmp_path / "d", tmp_path / "log.jsonl"
    common = ("--bank", ",".join(BANK), "--kmax", 3, "--out", out, "--risks", risks_file,
              "--design-log", log)  # fmt: skip
    r = _make("--n-priors", 60, *common)
    assert r.returncode == 0, r.stderr
    assert len(_cell_priors(out)) == json.loads((out / "design.json").read_text())[
        "n_priors_realised"] >= 60  # fmt: skip
    r = _make("--n-priors", 40, *common)  # a smaller design into the same directory: refused
    assert r.returncode != 0 and "--overwrite" in r.stderr
    assert json.loads((out / "design.json").read_text())["n_priors_requested"] == 60
    r = _make("--n-priors", 40, "--overwrite", *common)
    assert r.returncode == 0, r.stderr
    design = json.loads((out / "design.json").read_text())
    assert design["n_priors_requested"] == 40
    assert sorted(_cell_priors(out)) == sorted(map(tuple, design["priors"]))  # no stale cell
    # numbered cells without a design.json are refused too
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "00.json").write_text("{}")
    r = _make("--n-priors", 40, "--bank", ",".join(BANK), "--kmax", 3, "--out", lone, "--risks",
              risks_file, "--design-log", log)  # fmt: skip
    assert r.returncode != 0 and "--overwrite" in r.stderr


def _complete_pairs_per_K(design, prefix):
    """Design pairs per K whose two priors are both among the first `prefix` cells."""
    order = [tuple(p) for p in make_b1_configs.cell_priors(design)]
    have = set(order[:prefix])
    out = {}
    for p in design["pairs"]:
        out.setdefault(p["K"], 0)
        out[p["K"]] += tuple(p["S"]) in have and tuple(p["Pp"]) in have
    return out


def _without_continuation(design):
    """The design without its continuation block: singletons first, then the draw order."""
    return {k: v for k, v in design.items() if k != "continuation"}


def test_cells_put_the_singletons_first_then_the_priors_in_draw_order(cells):
    """The continuation priors, then the singletons, then the draw order."""
    out, _ = cells
    design = json.loads((out / "design.json").read_text())
    order = make_b1_configs.cell_priors(design)
    first = [tuple(p) for p in design["continuation"]["priors"]]
    assert first and [tuple(p) for p in order[: len(first)]] == first
    rest = [tuple(p) for p in order[len(first) :]]
    assert rest[: len(BANK)] == [(k,) for k in BANK]
    assert _cell_priors(out) == [tuple(p) for p in order]
    # after the singletons, each prior first appears where the draw (design["pairs"], forced
    # pairs first) first needs it
    need = []
    for p in design["pairs"]:
        for q in (tuple(p["S"]), tuple(p["Pp"])):
            if len(q) > 1 and q not in need and q not in first:
                need.append(q)
    assert rest[len(BANK) :] == need


def _pair(S, j, n=None):
    S = list(S)
    return {"S": S, "j": j, "K": len(S), "Pp": sorted(S + [j], key=lambda k: "ABCDEFGHIJ".index(k))}


def test_continuation_priors_follow_the_registered_selection_rule():
    """Rank j by its largest K (descending), then its number of design pairs (descending), then bank order; take the first
    four j with a K = 1 pair; for each, the P' of its first K = 1 pair and of its first largest-K
    pair, in the design's pair order; a P' chosen twice is kept once. Design features only."""
    bank = list("ABCDEFGHIJ")
    pairs = [
        _pair("A", "B"),            # j = B: K 1 and 3
        _pair("CDE", "B"),
        _pair("C", "D"),            # j = D: K 1 and 3, three pairs (wins the tie with B)
        _pair("A", "D"),
        _pair("ACE", "D"),
        _pair("EFG", "H"),          # j = H: K 3 but no K = 1 pair: skipped
        _pair("A", "F"),            # j = F: K 1 and 2
        _pair("AC", "F"),
        _pair("A", "G"),            # j = G: K 1 only: ranked last, fifth, not taken
        _pair("B", "J"),            # j = J: K 1 and 2, two pairs, after F in bank order
        _pair("AB", "J"),
    ]  # fmt: skip
    design = {"bank": bank, "pairs": pairs, "priors": []}
    got = make_b1_configs.continuation_priors(design)
    assert got["js"] == ["D", "B", "F", "J"]
    assert [tuple(p) for p in got["priors"]] == [
        ("C", "D"), ("A", "C", "D", "E"),   # D: first K = 1 pair, first K = 3 pair
        ("A", "B"), ("B", "C", "D", "E"),   # B
        ("A", "F"), ("A", "C", "F"),        # F
        ("B", "J"), ("A", "B", "J"),        # J
    ]  # fmt: skip
    # a j whose largest K is 1: its two P' coincide and are kept once
    lone = make_b1_configs.continuation_priors({"bank": bank, "pairs": [_pair("A", "G")]})
    assert lone["js"] == ["G"] and [tuple(p) for p in lone["priors"]] == [("A", "G")]
    assert len(lone["pairs"]) == 1
    assert "design features only" in got["rule"]
    # outcomes never enter: adding any outcome-like field to the pairs changes nothing
    noisy = {**design, "pairs": [{**p, "E_j": 9.9} for p in pairs]}
    assert make_b1_configs.continuation_priors(noisy) == got


def test_a_design_without_continuation_keeps_the_singletons_first_order():
    """Designs without "continuation": cell_priors is singletons first, then the draw order."""
    design = {"bank": list("ABC"), "priors": [["A"], ["B"], ["C"], ["A", "B"]],
              "pairs": [{"S": ["A"], "j": "B", "K": 1, "Pp": ["A", "B"]}]}  # fmt: skip
    assert make_b1_configs.cell_priors(design) == [["A"], ["B"], ["C"], ["A", "B"]]


def test_any_prefix_of_the_cells_is_mixed_in_K(cells):
    """Whatever share of the array finishes, every K stratum has about the same share of its
    pairs complete; numbered by prior size, the first 70% of the cells held no K = 6 pair. The
    continuation P' come first, so at every prefix every K has at least as many complete pairs
    as the order without that block has len(block) cells earlier."""
    out, _ = cells
    design = json.loads((out / "design.json").read_text())
    Ks = sorted({p["K"] for p in design["pairs"]})
    total = {K: sum(p["K"] == K for p in design["pairs"]) for K in Ks}
    n = len(design["priors"])
    for prefix in range(len(BANK), n + 1):
        got = _complete_pairs_per_K(_without_continuation(design), prefix)
        share = [got[K] / total[K] for K in Ks]
        assert max(share) - min(share) <= 0.2, (prefix, got, total)
    block = len(design["continuation"]["priors"])
    assert block >= 2
    for prefix in range(block, n + 1):
        now = _complete_pairs_per_K(design, prefix)
        before = _complete_pairs_per_K(_without_continuation(design), prefix - block)
        assert all(now[K] >= before[K] for K in Ks), (prefix, now, before)
    # cells by prior size instead: at 70% of the cells no K = 6 pair
    by_size = sorted(design["priors"], key=len)
    have = {tuple(p) for p in by_size[: int(0.7 * n)]}
    k6 = [p for p in design["pairs"] if p["K"] == max(Ks)]
    assert not any(tuple(p["Pp"]) in have for p in k6)


def test_design_json_records_its_arguments(cells, risks_file):
    out, _ = cells
    design = json.loads((out / "design.json").read_text())
    assert design["args"] == {
        "bank": BANK, "n_priors": 120, "kmax": 6, "k_extra": "", "seed": 0, "force": "",
        "force_b2": [], "force_b2_sha256": None, "no_j_cap": False, "risk_tasks": None,
        "force_b2_rule_registered": None, "force_b2_rule_status": None, "near_quota": None,
        "curve_predictions": "all",
    }  # fmt: skip
    with gzip.open(risks_file, "rt") as f:
        risks = json.load(f)
    assert design["risks_sha256"] == b1_design.risks_sha256(risks)
    # the test bank is not b1_design.BANK and no B2 manifest is given: not the registered rule
    assert design["rule_departures"] == [
        "bank is not b1_design.BANK",
        *NAMED_MISSING,
        "no B2 pairs from B2's manifest (--force-b2)",
        *UNREGISTERED_NO_NEAR,
    ]
    assert design["registered_rule"] is False
    assert design["anchors_missing"] == []


def test_every_design_is_logged_with_commit_and_hash(cells):
    """Every design the generator writes is logged."""
    out, log = cells
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    row = rows[-1]
    assert row["out"] == str(out)
    assert row["design_sha256"] == run_meta.sha256_file(out / "design.json")
    assert row["git_commit"] == run_meta.git_state()[0]
    assert row["args"]["seed"] == 0 and row["registered_rule"] is False
    assert row["rule_departures"] == [
        "bank is not b1_design.BANK",
        *NAMED_MISSING,
        "no B2 pairs from B2's manifest (--force-b2)",
        *UNREGISTERED_NO_NEAR,
    ]
    assert row["n_priors_requested"] == 120 and row["n_priors_realised"] >= 120


def test_check_reproduces_a_design_directory(cells, risks_file, tmp_path):
    """--check regenerates a directory from its recorded arguments and compares SHA-256."""
    out, _ = cells
    log = tmp_path / "log.jsonl"
    r = _make("--check", out, "--risks", risks_file, "--design-log", log)
    assert r.returncode == 0, r.stderr
    assert "matches" in r.stdout
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    cfg = json.loads((bad / "03.json").read_text())
    cfg["training"]["train_steps"] = 1
    (bad / "03.json").write_text(json.dumps(cfg, indent=1) + "\n")
    r = _make("--check", bad, "--risks", risks_file, "--design-log", log)
    assert r.returncode != 0 and "03.json" in r.stderr
    other = tmp_path / "other_risks.json"
    other.write_text(json.dumps(synthetic_risks(BANK, 6, seed=4)))
    r = _make("--check", out, "--risks", other, "--design-log", log)
    assert r.returncode != 0 and "risks" in r.stderr


def test_check_reads_design_json_and_the_numbered_cells_only(cells, risks_file, tmp_path):
    """configs/b1 also holds analysis_spec.json (and the design log), which --check must not
    count as a cell; a stale numbered cell still fails it."""
    out, _ = cells
    d = tmp_path / "d"
    shutil.copytree(out, d)
    (d / "analysis_spec.json").write_text("{}")
    log = tmp_path / "log.jsonl"
    r = _make("--check", d, "--risks", risks_file, "--design-log", log)
    assert r.returncode == 0, r.stderr
    n = len(json.loads((d / "design.json").read_text())["priors"])
    assert f"({n + 1} files;" in r.stdout  # design.json and the cells
    (d / f"{n}.json").write_text("{}")  # a stale cell beyond the design
    r = _make("--check", d, "--risks", risks_file, "--design-log", log)
    assert r.returncode != 0 and f"{n}.json" in r.stderr


def test_a_non_registered_design_is_marked(tmp_path, risks_file):
    """Seed 0 only; any other seed, or no Bayes risks (log s_j), is marked and logged."""
    log = tmp_path / "log.jsonl"
    r = _make("--bank", ",".join(BANK), "--n-priors", 30, "--kmax", 2, "--seed", 1, "--out",
              tmp_path / "s1", "--risks", risks_file, "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "s1" / "design.json").read_text())
    assert d["registered_rule"] is False and "seed" in r.stderr
    r = _make("--bank", ",".join(BANK), "--n-priors", 30, "--kmax", 2, "--out", tmp_path / "p",
              "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "p" / "design.json").read_text())
    assert d["provisional"] is True and d["difficulty_axis"] == "log_s_j"
    assert d["registered_rule"] is False and "PROVISIONAL" in r.stderr
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 2 and not any(x["registered_rule"] for x in rows)


def test_rule_departures_name_every_departure_from_the_registered_rule(monkeypatch):
    """The registered rule is the default bank, seed 0, Bayes risks, the j cap, both B2 anchors,
    and further forced pairs only from B2's manifest (--force-b2). The near marker, the quota,
    the K = 7 to 8 weights, and the B2 rule's status are tested in test_b1_near.py; here they
    are set to registered values so that each departure below shows alone."""
    monkeypatch.setattr(b1_design, "REGISTERED_NEAR_QUOTA", {1: 4})
    monkeypatch.setattr(b1_design, "REGISTERED_K_EXTRA", lambda n: "")
    rd = make_b1_configs.rule_departures
    args = {"bank": list(b1_design.BANK), "seed": 0, "no_j_cap": False, "force": "",
            "force_b2": [{"S": ["D1_0.05"], "j": "V4e1.6"}], "near_quota": {"1": 4},
            "k_extra": "", "kmax": 6, "n_priors": 300, "force_b2_rule_registered": True}  # fmt: skip
    named = [{"S": list(S), "j": j} for S, j in b1_design.NAMED_DESCRIPTIVE_PAIRS]
    design = {"provisional": False, "anchors_missing": [], "near": {"quota": {"1": 4}},
              "pairs": named}  # fmt: skip
    assert rd(args, design) == []
    assert rd({**args, "seed": 1}, design) == ["seed 1 (the registered design seed is 0)"]
    assert rd({**args, "no_j_cap": True}, design) == ["no cap on repeats of j"]
    assert rd(args, {**design, "provisional": True}) == ["no Bayes risks (log s_j axis)"]
    assert rd({**args, "force": "W+M:S"}, design) == ["--force pairs (not from B2's manifest)"]
    assert rd(args, {**design, "anchors_missing": [{"S": ["M"], "j": "S"}]}) == [
        "B2 anchor ({M}, S) missing"
    ]
    assert rd({**args, "bank": list(b1_design.BANK)[:-1]}, design) == ["bank is not b1_design.BANK"]
    # B2's further pairs are forced in from B2's manifest
    assert rd({**args, "force_b2": []}, design) == ["no B2 pairs from B2's manifest (--force-b2)"]


def test_script_drops_anchors_outside_a_custom_bank(tmp_path):
    """A --bank without M keeps ({W}, S), drops ({M}, S), records it, and is marked."""
    bank = [k for k in BANK if k != "M"]
    rfile = tmp_path / "risks.json"
    rfile.write_text(json.dumps(synthetic_risks(bank, 2)))
    log = tmp_path / "log.jsonl"
    r = _make("--bank", ",".join(bank), "--n-priors", 20, "--kmax", 2, "--out", tmp_path / "d",
              "--risks", rfile, "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "d" / "design.json").read_text())
    assert [(tuple(p["S"]), p["j"]) for p in d["pairs"] if p["forced"]] == [(("W",), "S")]
    assert d["anchors_missing"] == [{"S": ["M"], "j": "S"}]
    assert "B2 anchor ({M}, S) missing" in d["rule_departures"]
    assert d["registered_rule"] is False and "anchor" in r.stderr


def test_b2_pairs_are_forced_from_b2s_manifest(tmp_path, risks_file):
    """--force-b2 reads B2's manifest (make_b2_configs.py's "pairs"); its pairs are forced in
    with both priors, recorded in the arguments with the file's SHA-256, and B2's K range,
    K = |S| = 1 (H4 at K = 1), is enforced."""
    man = tmp_path / "manifest.json"
    pairs = [{"S": ["W"], "j": "S", "K": 1, "role": "anchor"},
             {"S": ["D1_0.2"], "j": "V2e0.4", "K": 1, "role": "label_err_q"}]  # fmt: skip
    man.write_text(json.dumps({"block": "b2", "pairs": pairs}))
    out, log = tmp_path / "d", tmp_path / "log.jsonl"
    r = _make("--bank", ",".join(BANK), "--n-priors", 40, "--kmax", 3, "--out", out,
              "--risks", risks_file, "--design-log", log, "--force-b2", man)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((out / "design.json").read_text())
    forced = [(tuple(p["S"]), p["j"]) for p in d["pairs"] if p["forced"]]
    assert forced == [(("W",), "S"), (("M",), "S"), (("D1_0.2",), "V2e0.4")]
    assert {("D1_0.2",), ("D1_0.2", "V2e0.4")} <= {tuple(p) for p in d["priors"]}
    assert d["args"]["force_b2"] == [{"S": ["W"], "j": "S"}, {"S": ["D1_0.2"], "j": "V2e0.4"}]
    assert d["args"]["force_b2_sha256"] == run_meta.sha256_file(man)
    man.unlink()  # --check needs only the recorded arguments
    r = _make("--check", out, "--risks", risks_file, "--design-log", log)
    assert r.returncode == 0, r.stderr
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"pairs": [{"S": ["W", "M"], "j": "S"}]}))
    r = _make("--bank", ",".join(BANK), "--n-priors", 40, "--kmax", 3, "--out", tmp_path / "e",
              "--risks", risks_file, "--design-log", log, "--force-b2", bad)  # fmt: skip
    assert r.returncode != 0 and "K = 1" in r.stderr


def test_cells_carry_the_curve_predictions_mode(cells, risks_file, tmp_path):
    """eval.curve_predictions is written into every cell, "all" by default (the trainer's
    default, made explicit) or "tail" (--curve-predictions tail, to save disk space); recorded
    in args, so --check reproduces it and a changed mode is caught."""
    out, _ = cells
    for p in sorted(out.glob("[0-9]*.json")):
        assert json.loads(p.read_text())["eval"]["curve_predictions"] == "all"
    log = tmp_path / "log.jsonl"
    tail = tmp_path / "tail"
    r = _make("--bank", ",".join(BANK), "--n-priors", 30, "--kmax", 2, "--out", tail,
              "--risks", risks_file, "--design-log", log, "--curve-predictions", "tail")  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((tail / "design.json").read_text())
    assert d["args"]["curve_predictions"] == "tail"
    cfgs = [json.loads(p.read_text()) for p in sorted(tail.glob("[0-9]*.json"))]
    assert cfgs and all(c["eval"]["curve_predictions"] == "tail" for c in cfgs)
    r = _make("--check", tail, "--risks", risks_file, "--design-log", log)
    assert r.returncode == 0, r.stderr
    cfg = json.loads((tail / "00.json").read_text())
    cfg["eval"]["curve_predictions"] = "all"
    (tail / "00.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    r = _make("--check", tail, "--risks", risks_file, "--design-log", log)
    assert r.returncode != 0 and "00.json" in r.stderr
    r = _make("--bank", ",".join(BANK), "--n-priors", 30, "--kmax", 2, "--out", tmp_path / "x",
              "--risks", risks_file, "--design-log", log, "--curve-predictions", "some")  # fmt: skip
    assert r.returncode != 0 and "curve-predictions" in r.stderr


def test_older_designs_without_the_mode_are_reproduced(risks_file, tmp_path):
    """An older design.json has no curve_predictions in its args; --check must still reproduce
    its cells, which carried no eval.curve_predictions key."""
    with gzip.open(risks_file, "rt") as f:
        risks = json.load(f)
    args = {"bank": BANK, "n_priors": 30, "kmax": 2, "k_extra": "", "seed": 0, "force": "",
            "no_j_cap": False, "risk_tasks": None}  # fmt: skip
    design = make_b1_configs.write_design(args, risks, tmp_path / "old")
    assert design["args"]["curve_predictions"] is None
    cfg = json.loads((tmp_path / "old" / "00.json").read_text())
    assert "curve_predictions" not in cfg["eval"]


# Bayes risks from the sets, end to end (small sets built by make_evalsets.py) --------------

SMALL = ("W", "M", "S", "D1_0.2")


def _py(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True)  # fmt: skip


@pytest.fixture(scope="module")
def small_sets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    r = _py(REPO / "scripts" / "make_evalsets.py", root / "earlier", 40)
    assert r.returncode == 0, r.stderr
    r = _py(REPO / "scripts" / "make_evalsets.py", root / "sets", 40, "--pool", "--allow-dirty",
            "--families", ",".join(SMALL), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def test_script_computes_bayes_risks_from_the_sets(small_sets, tmp_path):
    out, rout, log = tmp_path / "d", tmp_path / "risks.json.gz", tmp_path / "log.jsonl"
    r = _make("--bank", ",".join(SMALL), "--n-priors", 8, "--kmax", 2, "--out", out,
              "--evalsets", small_sets / "sets", "--risks-out", rout, "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((out / "design.json").read_text())
    with gzip.open(rout, "rt") as f:
        risks = json.load(f)
    sets, pool, man = bayes_map.load_sets(small_sets / "sets", SMALL)
    want = b1_design.bayes_risks(sets, pool, list(SMALL), kmax=2)
    assert {k: v for k, v in risks.items() if k != "sets_sha256"} == want
    assert risks["sets_sha256"] == {e["family"]: e["sha256"] for e in man["sets"]}
    assert d["difficulty_axis"] == "d_rel" and d["risks_sha256"] == b1_design.risks_sha256(risks)
    assert [(tuple(p["S"]), p["j"]) for p in d["pairs"] if p["forced"]] == [
        (("W",), "S"),
        (("M",), "S"),
    ]
    # b0_map's ci summary reports the realised number of priors
    r = _py(REPO / "scripts" / "b0_map.py", "ci", "--evalsets", small_sets / "sets", "--out",
            tmp_path / "ci", "--design", out / "design.json", "--n-boot", 20, "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    sci = json.loads((tmp_path / "ci" / "summary_ci.json").read_text())
    assert sci["design_n_priors"] == len(d["priors"]) == d["n_priors_realised"]
