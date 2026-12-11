"""Near-pair oversampling in B1's design and the rule_departures checks.

A candidate pair is near-marked when lemma_ub < 0.1 R_Pp_fPp (B0 point columns from the bank's
eval sets). The registered quota is 4 near pairs per K = 1 to 6 and 1 per drawn K = 7, 8;
rule_departures names a missing marker, another quota, K range or --k-extra, a missing named
descriptive pair, or a B2 manifest whose rule is not registered.
"""

import gzip
import importlib.util
import json
import math
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import b1_design, bayes_map
from cpfn.eval import b2_b4_design as b2d
from cpfn.priors import family_sets
from cpfn.priors.families import candidate_pool

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "make_b1_configs", REPO / "scripts" / "make_b1_configs.py"
)
make_b1_configs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_b1_configs)

BANK = ["W", "M", "S", "I0.0562", "I0.237", "I2.37", "V1e0.1", "V3e1.6", "D1_0.2", "D2_0.2",
        "D3_0.05", "V2e0.4"]  # fmt: skip


def synthetic_risks(bank, kmax, seed=3):
    rng = np.random.default_rng(seed)
    R = {}
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            R["+".join(S)] = float(0.02 * np.exp(rng.normal()))
    return {"bank": list(bank), "kmax": kmax, "n_tasks": None, "R_P": R}


def synthetic_near(bank, kmax, frac=0.03, seed=7):
    """Stand-ins for the near columns: a fraction frac of candidates below the 0.1 level."""
    rng = np.random.default_rng(seed)
    ub, R = {}, {}
    for m in range(1, kmax + 1):
        for S in combinations(bank, m):
            for j in bank:
                if j in S:
                    continue
                k = b1_design.pair_key(S, j)
                R[k] = float(0.02 * np.exp(rng.normal()))
                ratio = rng.uniform(0.0, 0.1) if rng.random() < frac else rng.uniform(0.1, 3.0)
                ub[k] = ratio * R[k]
    return {"bank": list(bank), "kmax": kmax, "n_tasks": None, "lemma_ub": ub, "R_Pp_fPp": R}


@pytest.fixture(scope="module")
def pool():
    return candidate_pool()


@pytest.fixture(scope="module")
def risks():
    return synthetic_risks(BANK, 4)


@pytest.fixture(scope="module")
def near():
    return synthetic_near(BANK, 4)


# 1. The near columns from the sets ---------------------------------------------------------


def test_near_columns_are_b0s_lemma_ub_and_risk(pool):
    """lemma_ub = alpha'_j U_j and R_Pp_fPp, as bayes_map.pair_row computes them, for every
    candidate (S, j) with |S| <= kmax; workers give the same numbers."""
    fams = ["W", "S", "D1_0.2", "V2e0.4"]
    keep = bayes_map.SET_KEYS
    sets = {k: {x: v for x, v in family_sets.build_family_set(k, pool, 80).items() if x in keep}
            for k in fams}  # fmt: skip
    nc = b1_design.near_columns(sets, pool, fams, kmax=2)
    assert nc["bank"] == fams and nc["kmax"] == 2 and nc["n_tasks"] is None
    n = sum(math.comb(4, m) * (4 - m) for m in (1, 2))
    assert len(nc["lemma_ub"]) == len(nc["R_Pp_fPp"]) == n
    for m in (1, 2):
        for S in combinations(fams, m):
            for j in fams:
                if j in S:
                    continue
                row = bayes_map.pair_row(sets, pool, S, j)
                k = b1_design.pair_key(S, j)
                assert nc["lemma_ub"][k] == pytest.approx(row["lemma_ub"], rel=1e-10)
                assert nc["R_Pp_fPp"][k] == pytest.approx(row["R_Pp_fPp"], rel=1e-10)
    assert b1_design.near_columns(sets, pool, fams, kmax=2, workers=2) == nc
    sub = b1_design.near_columns(sets, pool, fams, kmax=1, n_tasks=30)
    assert sub["n_tasks"] == 30 and len(sub["lemma_ub"]) == 12


def test_pair_key_names_s_and_j():
    assert b1_design.pair_key(("W", "S"), "M") == "W+S|M"


def test_the_marker_is_the_registered_c1_cap():
    assert b1_design.NEAR_LEVEL == 0.1
    assert b1_design.NEAR_MARKER == "lemma_ub < 0.1 R_Pp_fPp"


# 2. Candidates carry the marker ------------------------------------------------------------


def test_candidates_carry_the_near_ratio_and_marker(pool, risks, near):
    cands = b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks, near=near)
    for c in cands[::53]:
        k = b1_design.pair_key(c["S"], c["j"])
        ratio = near["lemma_ub"][k] / near["R_Pp_fPp"][k]
        assert c["near_ratio"] == pytest.approx(ratio, rel=1e-15)
        assert c["near"] is (ratio < 0.1)
    assert 0 < sum(c["near"] for c in cands) < len(cands)
    plain = b1_design.candidate_pairs(BANK, pool, kmax=2, risks=risks)
    assert all(c["near"] is None and c["near_ratio"] is None for c in plain)


def test_near_columns_must_cover_the_candidates_and_the_bank(pool, risks, near):
    short = {**near, "lemma_ub": {k: v for k, v in near["lemma_ub"].items() if k != "W|M"}}
    with pytest.raises(ValueError, match="W\\|M"):
        b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks, near=short)
    with pytest.raises(ValueError, match="bank"):
        b1_design.candidate_pairs(
            BANK, pool, kmax=4, risks=risks, near={**near, "bank": BANK[::-1]}
        )
    bad = {**near, "R_Pp_fPp": {**near["R_Pp_fPp"], "W|M": 0.0}}
    with pytest.raises(ValueError, match="positive"):
        b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks, near=bad)


# 3. The quota ------------------------------------------------------------------------------

QUOTA = {1: 4, 2: 4, 3: 4, 4: 4}


def _near_by_k(design):
    return {K: sum(1 for p in design["pairs"] if p["K"] == K and p["near"]) for K in range(1, 5)}


def test_quota_restricts_each_stratum_until_it_is_met(pool, risks, near):
    d = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                       near=near, near_quota=QUOTA)  # fmt: skip
    by_k = _near_by_k(d)
    assert all(by_k[K] >= 4 for K in range(1, 5))
    # the first draws of each stratum are near-marked until its quota is met (forced pairs count)
    for K in range(1, 5):
        seq = [p for p in d["pairs"] if p["K"] == K]
        need, have = QUOTA[K], 0
        for p in seq:
            if have < need:
                assert p["near"] or p["forced"]
            have += bool(p["near"])
    info = d["near"]
    assert info["marker"] == "lemma_ub < 0.1 R_Pp_fPp" and info["level"] == 0.1
    assert info["quota"] == {str(K): q for K, q in QUOTA.items()}
    assert info["pairs_per_K"] == {str(K): by_k[K] for K in range(1, 5)}
    assert info["shortfall"] == []
    assert info["sha256"] == b1_design.risks_sha256(near)
    assert info["restricted_draws"] >= 1
    cands = b1_design.candidate_pairs(BANK, pool, kmax=4, risks=risks, near=near)
    for K in range(1, 5):
        assert info["candidates_per_K"][str(K)] == sum(c["near"] for c in cands if c["K"] == K)


def test_quota_oversamples_near_pairs(pool, risks, near):
    """With 3% of candidates marked, a design without the quota has fewer near pairs."""
    plain = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                           near=near)  # fmt: skip
    quota = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                           near=near, near_quota=QUOTA)  # fmt: skip
    assert sum(_near_by_k(quota).values()) > sum(_near_by_k(plain).values())
    assert plain["near"]["quota"] is None and plain["near"]["restricted_draws"] == 0


def test_marker_alone_does_not_change_the_draw(pool, risks, near):
    """Without a quota the near columns only mark pairs: the draw equals the unmarked design."""
    plain = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks)
    marked = b1_design.space_filling_design(BANK, pool, n_priors=150, kmax=4, seed=0, risks=risks,
                                            near=near)  # fmt: skip
    strip = ("near", "near_ratio")
    assert [{k: v for k, v in p.items() if k not in strip} for p in marked["pairs"]] == [
        {k: v for k, v in p.items() if k not in strip} for p in plain["pairs"]
    ]
    assert plain["near"] is None


def test_shortfall_is_recorded(pool, risks):
    """A stratum with fewer near-marked candidates than its quota takes them all and records
    the shortfall."""
    near = synthetic_near(BANK, 2, frac=0.0)
    k1 = [b1_design.pair_key((s,), j) for s in BANK for j in BANK if j != s]
    for k in k1[:2]:  # two near-marked candidates at K = 1, none at K = 2
        near["lemma_ub"][k] = 0.01 * near["R_Pp_fPp"][k]
    d = b1_design.space_filling_design(BANK, pool, n_priors=60, kmax=2, seed=0, risks=risks,
                                       near=near, near_quota={1: 4, 2: 1})  # fmt: skip
    assert sum(1 for p in d["pairs"] if p["K"] == 1 and p["near"]) == 2
    assert d["near"]["shortfall"] == [{"K": 1, "quota": 4, "near": 2},
                                      {"K": 2, "quota": 1, "near": 0}]  # fmt: skip


def test_quota_needs_the_near_columns_and_valid_values(pool, risks, near):
    with pytest.raises(ValueError, match="near"):
        b1_design.space_filling_design(BANK, pool, n_priors=60, kmax=4, risks=risks,
                                       near_quota=QUOTA)  # fmt: skip
    with pytest.raises(ValueError, match="quota"):
        b1_design.space_filling_design(BANK, pool, n_priors=60, kmax=4, risks=risks, near=near,
                                       near_quota={1: -1})  # fmt: skip


def test_quota_design_is_reproducible(pool, risks, near):
    a = b1_design.space_filling_design(BANK, pool, n_priors=100, kmax=4, seed=0, risks=risks,
                                       near=near, near_quota=QUOTA)  # fmt: skip
    b = b1_design.space_filling_design(BANK, pool, n_priors=100, kmax=4, seed=0, risks=risks,
                                       near=near, near_quota=QUOTA)  # fmt: skip
    assert a == b


# 4. rule_departures ------------------------------------------------------------------------

REGISTERED_QUOTA_ARG = "1:4,2:4,3:4,4:4,5:4,6:4,7:1,8:1"  # the registered --near-quota
REG_Q = {"1": 4, "2": 4, "3": 4, "4": 4, "5": 4, "6": 4, "7": 1, "8": 1}
NAMED = [{"S": ["S"], "j": "V4e1.6"}, {"S": ["V4e1.6"], "j": "S"}]


def _args(**kw):
    base = {"bank": list(b1_design.BANK), "seed": 0, "no_j_cap": False, "force": "",
            "n_priors": 300, "kmax": 6, "k_extra": "7:0.5,8:0.5", "near_quota": dict(REG_Q),
            "force_b2": [{"S": ["D1_0.05"], "j": "V4e1.6"}], "force_b2_rule_registered": True,
            "force_b2_rule_status": "registered"}  # fmt: skip
    return {**base, **kw}


DESIGN = {"provisional": False, "anchors_missing": [], "near": {"quota": REG_Q}, "pairs": NAMED}


def test_the_registered_constants():
    assert b1_design.REGISTERED_NEAR_QUOTA == {1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4, 7: 1, 8: 1}
    assert make_b1_configs.parse_quota(REGISTERED_QUOTA_ARG) == REG_Q
    assert b1_design.REGISTERED_K_EXTRA is b1_design.registered_k_extra
    assert b1_design.REGISTERED_K_EXTRA(300) == "7:0.5,8:0.5"
    assert b1_design.REGISTERED_K_EXTRA(299) == "" and b1_design.REGISTERED_K_EXTRA(120) == ""
    assert b2d.B2_RULE_REGISTERED is True
    assert b1_design.NAMED_DESCRIPTIVE_PAIRS == ((("S",), "V4e1.6"), (("V4e1.6",), "S"))
    assert b1_design.FIXED_CURVE_SETS == ("W", "S")
    assert b1_design.REGISTERED_KMAX == 6


def test_registered_arguments_have_no_departure():
    """The arguments of the registered command give no departure,
    at the cap (K = 7, 8 drawn) and below it (not drawn)."""
    rd = make_b1_configs.rule_departures
    for n in (300, 250):
        args = _args(n_priors=n, k_extra=b1_design.REGISTERED_K_EXTRA(n),
                     near_quota=make_b1_configs.parse_quota(REGISTERED_QUOTA_ARG))  # fmt: skip
        assert rd(args, DESIGN) == []
    assert rd(_args(n_priors=250, k_extra="7:0.5,8:0.5"), DESIGN) == [
        "--k-extra '7:0.5,8:0.5' is not the registered '' for 250 priors"
    ]
    reg = str(REG_Q)
    assert rd(_args(near_quota=None), DESIGN) == [
        f"near-pair quota none is not the registered {reg}"
    ]
    assert rd(_args(near_quota={"1": 4}), DESIGN) == [
        f"near-pair quota {{'1': 4}} is not the registered {reg}"
    ]


def test_a_design_lacking_a_named_descriptive_pair_departs():
    """Both (S, V4e1.6) pairs are forced in; a design without either is not the rule."""
    rd = make_b1_configs.rule_departures
    got = rd(_args(), {**DESIGN, "pairs": NAMED[:1]})
    assert got == ["named descriptive pair ({V4e1.6}, S) missing"]
    got = rd(_args(), {**DESIGN, "pairs": []})
    assert got == [
        "named descriptive pair ({S}, V4e1.6) missing",
        "named descriptive pair ({V4e1.6}, S) missing",
    ]


def test_a_k_range_other_than_one_to_six_departs():
    rd = make_b1_configs.rule_departures
    assert rd(_args(kmax=5, k_extra=""), DESIGN) == [
        "kmax 5 (the registered K range is 1 to 6, with K = 7, 8 only by the registered --k-extra)",
        "--k-extra '' is not the registered '7:0.5,8:0.5' for 300 priors",
    ]


def test_forced_pairs_add_the_named_pairs_after_b2s(pool):
    fp = make_b1_configs.forced_pairs
    b2 = [{"S": ["W"], "j": "S"}, {"S": ["D2_0.05"], "j": "V4e1.6"}]
    assert fp("", list(b1_design.BANK), 6, b2) == [
        (("W",), "S"), (("M",), "S"), (("W",), "S"), (("D2_0.05",), "V4e1.6"),
        (("S",), "V4e1.6"), (("V4e1.6",), "S"),
    ]  # fmt: skip
    assert fp("W+M:S", list(b1_design.BANK), 6)[-1] == (("W", "M"), "S")
    # a bank without V4e1.6 has no named pair to force (that design departs on the bank anyway)
    assert b1_design.named_pairs(BANK) == []
    assert b1_design.named_pairs(list(b1_design.BANK)) == list(b1_design.NAMED_DESCRIPTIVE_PAIRS)


def test_quota_entries_apply_to_drawn_strata_only(pool):
    """The registered quota names K = 7, 8; with kmax 3 those entries are ignored (no
    shortfall, no error) and recorded as given; with K = 7, 8 drawn they are applied."""
    risks3, near3 = synthetic_risks(BANK, 3), synthetic_near(BANK, 3, frac=0.05)
    d = b1_design.space_filling_design(BANK, pool, 60, kmax=3, risks=risks3, near=near3,
                                       near_quota=b1_design.REGISTERED_NEAR_QUOTA)  # fmt: skip
    assert d["near"]["quota"] == REG_Q
    assert sorted(d["near"]["pairs_per_K"]) == ["1", "2", "3"]
    assert all(s["K"] <= 3 for s in d["near"]["shortfall"])
    assert all(d["near"]["pairs_per_K"][k] >= 4 for k in ("1", "2", "3"))
    risks8, near8 = synthetic_risks(BANK, 8), synthetic_near(BANK, 8, frac=0.05)
    w = make_b1_configs.k_weights(6, b1_design.REGISTERED_K_EXTRA(300))
    assert w == {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0, 7: 0.5, 8: 0.5}
    d = b1_design.space_filling_design(BANK, pool, 150, k_weights=w, risks=risks8, near=near8,
                                       near_quota=b1_design.REGISTERED_NEAR_QUOTA)  # fmt: skip
    assert d["kmax"] == 8 and d["near"]["shortfall"] == []
    assert d["near"]["pairs_per_K"]["7"] >= 1 and d["near"]["pairs_per_K"]["8"] >= 1
    assert all(d["near"]["pairs_per_K"][str(K)] >= 4 for K in range(1, 7))


def test_registered_values_are_compared(monkeypatch):
    rd = make_b1_configs.rule_departures
    monkeypatch.setattr(b1_design, "REGISTERED_NEAR_QUOTA", {1: 4, 2: 4})
    monkeypatch.setattr(b1_design, "REGISTERED_K_EXTRA",
                        lambda n: "7:0.5,8:0.5" if n >= 300 else "")  # fmt: skip
    ok = _args(near_quota={"1": 4, "2": 4}, k_extra="7:0.5,8:0.5")
    assert rd(ok, DESIGN) == []
    assert rd({**ok, "n_priors": 200, "k_extra": ""}, DESIGN) == []
    assert rd({**ok, "near_quota": {"1": 3, "2": 4}}, DESIGN) == [
        "near-pair quota {'1': 3, '2': 4} is not the registered {'1': 4, '2': 4}"
    ]
    assert rd({**ok, "near_quota": None}, DESIGN) == [
        "near-pair quota none is not the registered {'1': 4, '2': 4}"
    ]
    assert rd({**ok, "k_extra": ""}, DESIGN) == [
        "--k-extra '' is not the registered '7:0.5,8:0.5' for 300 priors"
    ]


def test_no_near_marker_is_a_departure(monkeypatch):
    monkeypatch.setattr(b1_design, "REGISTERED_NEAR_QUOTA", {1: 4})
    monkeypatch.setattr(b1_design, "REGISTERED_K_EXTRA", lambda n: "")
    rd = make_b1_configs.rule_departures
    got = rd(_args(near_quota={"1": 4}, k_extra=""), {**DESIGN, "near": None})
    assert got == ["no near-pair marker (lemma_ub < 0.1 R_Pp_fPp; --near or --evalsets)"]


def test_unregistered_b2_rule_is_a_departure(monkeypatch):
    monkeypatch.setattr(b1_design, "REGISTERED_NEAR_QUOTA", {1: 4})
    monkeypatch.setattr(b1_design, "REGISTERED_K_EXTRA", lambda n: "")
    rd = make_b1_configs.rule_departures
    args = _args(near_quota={"1": 4}, k_extra="", force_b2_rule_registered=False,
                 force_b2_rule_status="proposed, not yet registered")  # fmt: skip
    assert rd(args, DESIGN) == [
        (
            "B2 manifest's selection rule is not registered "
            "(rule_status: proposed, not yet registered)"
        )
    ]
    # a manifest without the field (an older manifest) counts as not registered
    old = {k: v for k, v in args.items() if not k.startswith("force_b2_rule")}
    assert any("not registered" in x for x in rd(old, DESIGN))


def test_b2_manifest_records_whether_its_rule_is_registered(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_b2_configs.py"), "--out",
                        str(tmp_path)], check=False, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    man = json.loads((tmp_path / "manifest.json").read_text())
    # the B2 rule is registered: the manifest says so
    assert man["rule_registered"] is True and "quantile pairs registered" in man["rule_status"]
    pairs, status = make_b1_configs.read_b2_manifest_status(tmp_path / "manifest.json")
    assert pairs == make_b1_configs.read_b2_manifest(tmp_path / "manifest.json")
    assert status == {"rule_registered": True, "rule_status": man["rule_status"]}


# 5. The script -----------------------------------------------------------------------------


def _make(*args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_b1_configs.py"), *map(str, args)],
        check=False, capture_output=True, text=True,
    )  # fmt: skip


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("near_inputs")
    rf, nf = d / "risks.json.gz", d / "near.json.gz"
    with gzip.open(rf, "wt") as f:
        json.dump(synthetic_risks(BANK, 3), f)
    with gzip.open(nf, "wt") as f:
        json.dump(synthetic_near(BANK, 3, frac=0.05), f)
    return rf, nf


def test_script_applies_the_quota_and_records_it(files, tmp_path):
    rf, nf = files
    out, log = tmp_path / "d", tmp_path / "log.jsonl"
    r = _make("--bank", ",".join(BANK), "--n-priors", 60, "--kmax", 3, "--out", out, "--risks",
              rf, "--near", nf, "--near-quota", "1:3,2:3,3:3", "--design-log", log)  # fmt: skip
    assert r.returncode == 0, r.stderr
    d = json.loads((out / "design.json").read_text())
    assert d["args"]["near_quota"] == {"1": 3, "2": 3, "3": 3}
    assert d["near"]["quota"] == {"1": 3, "2": 3, "3": 3}
    assert all(d["near"]["pairs_per_K"][str(K)] >= 3 for K in (1, 2, 3))
    assert (f"near-pair quota {{'1': 3, '2': 3, '3': 3}} is not the registered {REG_Q}"
            in d["rule_departures"])  # fmt: skip
    assert (
        "kmax 3 (the registered K range is 1 to 6, with K = 7, 8 only by the registered "
        "--k-extra)" in d["rule_departures"]
    )
    assert d["registered_rule"] is False
    r = _make("--check", out, "--risks", rf, "--near", nf, "--design-log", log)
    assert r.returncode == 0, r.stderr
    r = _make("--check", out, "--risks", rf, "--design-log", log)
    assert r.returncode != 0 and "near" in r.stderr


def test_script_refuses_a_quota_without_the_near_columns(files, tmp_path):
    rf, _ = files
    r = _make("--bank", ",".join(BANK), "--n-priors", 30, "--kmax", 2, "--out", tmp_path / "d",
              "--risks", rf, "--near-quota", "1:2", "--design-log", tmp_path / "l")  # fmt: skip
    assert r.returncode != 0 and "near" in r.stderr


SMALL = ("W", "M", "S", "D1_0.2")


def test_script_computes_the_near_columns_from_the_sets(tmp_path):
    root = tmp_path / "sets"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_evalsets.py"),
                        str(root / "earlier"), "40"], check=False, capture_output=True,
                       text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_evalsets.py"),
                        str(root / "pool"), "40", "--pool", "--allow-dirty", "--families",
                        ",".join(SMALL), "--earlier-dir", str(root / "earlier")],
                       check=False, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    out, nout = tmp_path / "d", tmp_path / "near.json.gz"
    r = _make("--bank", ",".join(SMALL), "--n-priors", 8, "--kmax", 2, "--out", out,
              "--evalsets", root / "pool", "--risks-out", tmp_path / "risks.json.gz",
              "--near-out", nout, "--design-log", tmp_path / "log.jsonl")  # fmt: skip
    assert r.returncode == 0, r.stderr
    with gzip.open(nout, "rt") as f:
        near = json.load(f)
    sets, pool, man = bayes_map.load_sets(root / "pool", SMALL)
    want = b1_design.near_columns(sets, pool, list(SMALL), kmax=2)
    assert {k: v for k, v in near.items() if k != "sets_sha256"} == want
    assert near["sets_sha256"] == {e["family"]: e["sha256"] for e in man["sets"]}
    d = json.loads((out / "design.json").read_text())
    assert d["near"]["sha256"] == b1_design.risks_sha256(near)
    assert all(p["near"] in (True, False) for p in d["pairs"])


# 6. The registered arguments, end to end ---------------------------------------------------


@pytest.mark.slow
def test_a_design_with_the_registered_arguments_is_the_registered_rule(tmp_path):
    """The full bank at kmax 6 (875,900 candidates; about a minute, hence slow), synthetic
    risks and near columns in place of the real ones, B2's manifest from make_b2_configs.py, and
    every other argument at its registered value: registered_rule is true. n_priors 250, below the
    cap, so K = 7, 8 are not drawn (registered_k_extra gives ""); the cap case is covered by
    test_registered_arguments_have_no_departure."""
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_b2_configs.py"), "--out",
                        str(tmp_path / "b2")], check=False, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    pairs, status = make_b1_configs.read_b2_manifest_status(tmp_path / "b2" / "manifest.json")
    bank, n = list(b1_design.BANK), 250
    args = {
        "bank": bank, "n_priors": n, "kmax": 6, "k_extra": b1_design.REGISTERED_K_EXTRA(n),
        "seed": 0, "force": "", "force_b2": pairs, "force_b2_sha256": "x", "no_j_cap": False,
        "risk_tasks": None, "force_b2_rule_registered": status["rule_registered"],
        "force_b2_rule_status": status["rule_status"],
        "near_quota": make_b1_configs.parse_quota(REGISTERED_QUOTA_ARG), "curve_predictions": "all",
    }  # fmt: skip
    design = make_b1_configs.write_design(args, synthetic_risks(bank, 6),
                                          tmp_path / "d", synthetic_near(bank, 6))  # fmt: skip
    assert design["rule_departures"] == [] and design["registered_rule"] is True
    have = {(tuple(p["S"]), p["j"]) for p in design["pairs"] if p["forced"]}
    assert set(b1_design.NAMED_DESCRIPTIVE_PAIRS) <= have
    assert {(tuple(p["S"]), p["j"]) for p in pairs} <= have
    assert design["near"]["shortfall"] == []
    assert [x["in_design"] for x in design["named_descriptive_pairs"]] == [True, True]
