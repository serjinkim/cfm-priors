"""Study 2's out-of-prior analysis (analysis/explore/s2_ood.py; post hoc exploratory), on
synthetic eval_summary.json trees."""

import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s2_ood", REPO / "analysis/explore/s2_ood.py")
ood = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ood)

BANK = ["X", "Y", "Z", "U"]
PRIORS = {"X": ["X"], "Y": ["Y"], "X+Y": ["X", "Y"]}
SEEDS = (10, 11, 12, 13)


def _set(risk, rb, br, A, I):
    M = rb - br
    return {"risk": risk, "R_bayes_P": rb, "bayes_risk": br, "M": M, "A": A, "I": I,
            "M_norm": M / br, "A_norm": A / br, "I_norm": I / br}  # fmt: skip


def _summary(prior, seed, shift=0.0):
    fams = PRIORS[prior]
    ev = {}
    for i, k in enumerate(BANK):
        br = 0.01 * (i + 1)
        rb = br * (1.0 if k in fams else 1.5 + 0.1 * len(fams) * (k == "Z"))
        # the network: 2% above its Bayes estimator plus a seed term
        risk = rb * 1.02 + 1e-4 * (seed - 11.5) + shift
        ev[f"fam_{k}"] = _set(risk, rb, br, risk - rb + 1e-5, -1e-5)
    ev["stratified"] = {"families": fams, "weights": [1 / len(fams)] * len(fams)}
    return {"eval": ev}


def _tree(root, seeds, priors=PRIORS, shift=None):
    for p in priors:
        for s in seeds:
            d = root / p / f"seed{s}"
            d.mkdir(parents=True)
            (d / "eval_summary.json").write_text(
                json.dumps(_summary(p, s, (shift or {}).get(p, 0)))
            )


@pytest.fixture
def roots(tmp_path):
    a, b = tmp_path / "part_a", tmp_path / "part_b"
    _tree(a, SEEDS[:2])
    _tree(b, SEEDS[2:])
    return a, b


def test_runs_come_from_both_roots_and_a_duplicate_is_refused(roots, tmp_path):
    runs = ood.load_runs(list(roots))
    assert sorted({s for _, s in runs}) == list(SEEDS) and len(runs) == 3 * 4
    _tree(tmp_path / "dup", (10,), {"X": ["X"]})
    with pytest.raises(SystemExit, match="X/seed10"):
        ood.load_runs([*roots, tmp_path / "dup"])


def test_a_missing_seed_is_refused(roots):
    (roots[1] / "Y" / "seed13" / "eval_summary.json").unlink()
    (roots[1] / "Y" / "seed13").rmdir()
    with pytest.raises(SystemExit, match="seeds"):
        ood.load_runs(list(roots))


def test_bayes_quantities_must_not_vary_by_seed(roots):
    f = roots[1] / "X" / "seed12" / "eval_summary.json"
    d = json.loads(f.read_text())
    d["eval"]["fam_Z"]["R_bayes_P"] *= 1.01
    f.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="R_bayes_P"):
        ood.cell_rows(ood.load_runs(list(roots)), {})


def test_seed_t_interval():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    m, lo, hi = ood.seed_t(x)
    h = sps.t.ppf(0.95, 3) * x.std(ddof=1) / 2
    assert m == pytest.approx(3.5) and lo == pytest.approx(3.5 - h) and hi == pytest.approx(3.5 + h)


def test_cells_excess_parts_membership_and_novelty(roots):
    nov = {("X", "Z"): 2.0, ("Y", "Z"): 0.5, ("X", "U"): 1.0, ("Y", "U"): 3.0,
           ("X", "Y"): 4.0, ("Y", "X"): 4.0}  # fmt: skip
    rows = {(r["prior"], r["k"]): r for r in ood.cell_rows(ood.load_runs(list(roots)), nov)}
    assert len(rows) == 3 * 4
    r = rows[("X+Y", "Z")]
    assert r["member"] is False and r["prior_size"] == 2
    assert r["novelty"] == 0.5 and r["log_novelty"] == pytest.approx(math.log(0.5))
    br, rb = 0.03, 0.03 * 1.7
    want = np.array([(rb * 1.02 + 1e-4 * (s - 11.5) - rb) / br for s in SEEDS])
    assert r["excess"] == pytest.approx(want.mean())
    assert r["excess_lo"] == pytest.approx(ood.seed_t(want)[1])
    assert r["M_norm"] == pytest.approx((rb - br) / br)
    assert r["A_norm"] == pytest.approx(want.mean() + 1e-5 / br)
    assert r["I_norm"] == pytest.approx(-1e-5 / br)
    assert rows[("X", "X")]["member"] is True and math.isnan(rows[("X", "X")]["novelty"])
    assert r["n_seeds"] == 4


def test_pair_cells_pair_the_seeds_and_skip_member_families(roots, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _tree(a, SEEDS[:2], shift={"X": 0.002})
    _tree(b, SEEDS[2:], shift={"X": 0.002})
    runs = ood.load_runs([a, b])
    rows = ood.pair_rows(runs, [("X", "Y", 1)])
    assert sorted(r["k"] for r in rows) == ["U", "Z"]
    z = next(r for r in rows if r["k"] == "Z")
    br = 0.03
    rbS, rbP = br * 1.6, br * 1.7
    dN = np.array([((rbS * 1.02 + 0.002) - rbP * 1.02) / br for _ in SEEDS])  # seed terms cancel
    assert z["dN"] == pytest.approx(dN.mean()) and z["dB"] == pytest.approx((rbS - rbP) / br)
    assert z["gap"] == pytest.approx(dN.mean() - (rbS - rbP) / br)
    assert z["dN_hi"] - z["dN_lo"] == pytest.approx(0, abs=1e-12)  # paired: no seed spread left
    assert z["prior_S"] == "X" and z["prior_Pp"] == "X+Y" and z["K"] == 1


def test_summary_spearman_same_sign_and_pair_bootstrap():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(6):
        for k in range(5):
            b = rng.normal()
            rows.append({"pair": f"p{p}", "dN": 2 * b, "dB": b, "gap": b, "K": 1 + p % 3,
                         "dN_lo": 2 * b - 0.1, "dN_hi": 2 * b + 0.1, "gap_lo": b - 0.1,
                         "gap_hi": b + 0.1})  # fmt: skip
    s = ood.pair_summary(rows, n_boot=500)
    assert s["spearman"] == pytest.approx(1.0) and s["same_sign_share"] == 1.0
    assert s["spearman_ci90"] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert s["n_cells"] == 30 and s["n_pairs"] == 6


def test_main_writes_its_outputs(roots, tmp_path):
    pairs = tmp_path / "pairs.csv"
    with open(pairs, "w", newline="") as f:
        w = csv.DictWriter(f, ["S", "j", "K", "measure"])
        w.writeheader()
        for m in ("Pp", "Qj", "S"):
            w.writerow({"S": "X", "j": "Y", "K": 1, "measure": m})
    stage_a = tmp_path / "stage_a.csv"
    with open(stage_a, "w", newline="") as f:
        w = csv.DictWriter(f, ["S", "j", "novelty_bh"])
        w.writeheader()
        for s in BANK:
            for j in BANK:
                if s != j:
                    w.writerow({"S": s, "j": j, "novelty_bh": 1.0 + BANK.index(s) + BANK.index(j)})
    out = tmp_path / "out"
    ood.main(["--roots", str(roots[0]), str(roots[1]), "--pairs", str(pairs), "--stage-a",
              str(stage_a), "--out", str(out), "--n-boot", "200", "--no-figure"])  # fmt: skip
    for n in ("cells.csv", "pair_cells.csv", "summary.json"):
        assert (out / n).exists(), n
    s = json.loads((out / "summary.json").read_text())
    assert s["label"].startswith("post hoc exploratory")
    assert s["inputs"]["n_runs"] == 12 and s["inputs"]["seeds"] == list(SEEDS)
    assert set(s) >= {"nonmember", "member", "by_prior_size", "pairs_ood", "novelty"}


def test_label_and_plan_can_name_another_plan_and_default_to_study_2s(roots, tmp_path):
    """Study 2b applies this script unchanged under its own label: --label and --plan only rename
    the record; by default the record is Study 2's post hoc one, with the same keys and values."""
    pairs = tmp_path / "pairs.csv"
    with open(pairs, "w", newline="") as f:
        w = csv.DictWriter(f, ["S", "j", "K"])
        w.writeheader()
        w.writerow({"S": "X", "j": "Y", "K": 1})
    stage_a = tmp_path / "stage_a.csv"
    with open(stage_a, "w", newline="") as f:
        w = csv.DictWriter(f, ["S", "j", "novelty_bh"])
        w.writeheader()
        for s in BANK:
            for j in BANK:
                if s != j:
                    w.writerow({"S": s, "j": j, "novelty_bh": 1.0 + BANK.index(s)})
    base = ["--roots", str(roots[0]), str(roots[1]), "--pairs", str(pairs), "--stage-a",
            str(stage_a), "--n-boot", "50", "--no-figure"]  # fmt: skip
    ood.main([*base, "--out", str(tmp_path / "a")])
    ood.main([*base, "--out", str(tmp_path / "b"), "--label", "pre-specified exploratory",
              "--plan", "Study 2b's plan, item 7"])  # fmt: skip
    a = json.loads((tmp_path / "a" / "summary.json").read_text())
    b = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert a["label"] == ood.LABEL and a["plan"] == ood.PLAN
    assert b["label"] == "pre-specified exploratory"
    assert b["plan"] == "Study 2b's plan, item 7"
    drop = ("label", "plan", "inputs")
    assert {k: v for k, v in a.items() if k not in drop} == {
        k: v for k, v in b.items() if k not in drop}  # fmt: skip
