"""Study 2b's cells (scripts/make_s2b_configs.py), from design files only: the rule reads
configs/b1/design.json's pair order and K, B0's ci.csv (the registered near definition) and
Study 2's design; no network outcome is read.

- make_s2b_configs.py: the pairs are every Study 1 design pair with K >= 2 that is not near
  (dB_Pp_hi >= 0.1 R_Pp_fPp in results/b0/stage_b/ci.csv); the priors each pair needs (S, S + j,
  {j}) that Study 2 already trained are reused, the rest are new cells; every new cell is a B1 cell
  of configs/b1 with only Study 2's changes (make_s2_configs.S2_CHANGES), Study 2's chosen
  training (results/s2/selection/choice.json) and run name s2b_main/<prior>.
"""

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mk = _load("make_s2_configs")
s2b = _load("make_s2b_configs")
DESIGN = json.loads((REPO / "configs" / "b1" / "design.json").read_text())
S2_DESIGN = json.loads((REPO / "configs/s2/main/design.json").read_text())
CHOICE = REPO / "results/s2/selection/choice.json"


def _ci():
    with open(REPO / "results/b0/stage_b/ci.csv") as f:
        return {(r["S"], r["j"]): r for r in csv.DictReader(f)}


def _key(p):
    return (mk.bank_name(p["S"], DESIGN["bank"]), p["j"])


def _paths(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_paths(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_the_rule_takes_every_far_pair_at_K_2_or_more_and_nothing_else():
    ci = _ci()
    pairs = s2b.pair_rule(DESIGN, ci)
    chosen = {_key(p) for p in pairs}
    for p in DESIGN["analysis_pairs"]:
        r = ci[_key(p)]
        far = float(r["dB_Pp_hi"]) >= 0.1 * float(r["R_Pp_fPp"])
        assert (_key(p) in chosen) == (p["K"] >= 2 and far)
    assert [_key(p) for p in pairs] == [
        _key(p) for p in DESIGN["analysis_pairs"] if _key(p) in chosen
    ]  # the design's own order
    assert len(pairs) == 7


def test_the_near_rule_is_studies_1_and_2s_registered_one():
    ps = json.loads((REPO / "results/b1/summary/prior_summary.json").read_text())
    near = {tuple(x) for x in ps["confirmatory"]["h2"]["near_pairs"]}
    ci = _ci()
    for p in DESIGN["analysis_pairs"]:
        assert s2b.is_near(ci[_key(p)]) == (_key(p) in near)


def test_priors_are_reused_from_study_2_where_trained_and_new_otherwise():
    pairs = s2b.pair_rule(DESIGN, _ci())
    new, reused = s2b.priors_needed(pairs, DESIGN["bank"], S2_DESIGN)
    s2_priors = {"+".join(p) for p in S2_DESIGN["priors"]}
    need = set()
    for p in pairs:
        need |= {_key(p)[0], mk.bank_name([*p["S"], p["j"]], DESIGN["bank"]), p["j"]}
    assert set(new) | set(reused) == need
    assert set(reused) == need & s2_priors
    assert not set(new) & s2_priors
    assert sorted(reused) == ["D2_0.05", "I1.78", "V4e1.6"]
    assert len(new) == 15


def test_every_new_cell_is_its_b1_cell_with_study_2s_changes_only(tmp_path):
    d = s2b.write_cells(tmp_path, CHOICE)
    b1 = mk.b1_cells()
    choice = json.loads(CHOICE.read_text())
    cells = sorted(tmp_path.glob("[0-9]*.json"))
    assert len(cells) == d["n_priors_realised"] == 15
    for path, row in zip(cells, d["cells"], strict=True):
        c = json.loads(path.read_text())
        assert row["cell"] == path.stem
        src = b1[row["prior"]][1]
        pa, pb = _paths(c), _paths(src)
        changed = {k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k)}
        assert changed <= set(mk.S2_CHANGES)
        assert c["exp"] == "s2"
        assert c["run_name"] == f"s2b_main/{row['prior']}"
        assert c["training"]["learning_rate"] == choice["training"]["learning_rate"]
        assert c["eval"]["curve_full_steps"] == mk.TAIL_STEPS
    assert d["choice"]["sha256"] == hashlib.sha256(CHOICE.read_bytes()).hexdigest()
    assert {r["prior"] for r in d["reused"]} == {"D2_0.05", "I1.78", "V4e1.6"}
    assert all(r["run_name"] == f"s2_main/{r['prior']}" for r in d["reused"])
    assert d["seeds"] == list(mk.MAIN_SEEDS)


def test_the_new_cells_match_study_2s_cells_of_the_same_prior_shape(tmp_path):
    # a reused prior's Study 2 cell and a fresh s2b cell from the same B1 cell differ only in the
    # run name and comment: same training and curve as Study 2
    s2b.write_cells(tmp_path, CHOICE)
    s2_cell = json.loads((REPO / "configs/s2/main/00.json").read_text())
    s2_name = s2_cell["run_name"].split("/", 1)[1]
    src = mk.b1_cells()[s2_name][1]
    redo = mk.s2_cell(src, s2_cell["run_name"], json.loads(CHOICE.read_text())["training"],
                      s2_cell["_comment"])  # fmt: skip
    assert redo == s2_cell


def _values(obj):
    """obj without free text ("_comment") and the input files' SHA-256 ("sha256")."""
    if isinstance(obj, dict):
        return {k: _values(v) for k, v in obj.items() if k not in ("_comment", "sha256")}
    if isinstance(obj, list):
        return [_values(v) for v in obj]
    return obj


def test_the_committed_cells_are_the_generators_output(tmp_path):
    s2b.write_cells(tmp_path, CHOICE)
    committed = REPO / "configs" / "s2b"
    names = sorted(p.name for p in committed.glob("*.json"))
    assert names == sorted(p.name for p in tmp_path.glob("*.json"))
    for n in names:
        want = _values(json.loads((committed / n).read_text()))
        assert want == _values(json.loads((tmp_path / n).read_text())), n
