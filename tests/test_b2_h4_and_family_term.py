"""scripts/b2_summary.py (H4) and scripts/prior_summary.py (B1's registered analysis), on
synthetic data.

- H4 is computed from B2's runs by b2_summary.py: r over B2's pairs on Q_j against f_P',
  one-sided against 1/2; the deadline rule reads only which registered runs are complete and
  checked by H4's cutoff (--status-only reads no prediction);
- prior_summary.py takes H4 from that JSON (spec "h4": {"source": "b2_summary"}), so H2, H3 and
  H4 and Holm over {H2, H3} (plus H4 when confirmatory) run from saved predictions to one JSON;
- H3's family term (singleton offset primary, family fixed effect as sensitivity), H2's sign
  reading on single-twin near pairs, the named descriptive contrast, the power rule (--power) and
  the seed rule (--seed-rule, --f12);
- design pairs whose P' is in bank order (b1_design's convention) are accepted.
"""

import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import b1_design, bayes_map, prior_exp
from cpfn.eval import b2_b4_design as b2d
from cpfn.pfns.tasks import build_task
from cpfn.priors.families import mix_experts
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
# a deadline record written before H4's cutoff (tests/conftest.py's clock)
BEFORE_H4_CUTOFF = "2026-12-01T11:00:00-05:00"
BANK = ("W", "S", "V4e1.6", "D1_0.2")  # in b1_design.BANK's order
NT = 60
S_BUDGET = b1_design.step_budget()
EVERY = 2500
CURVE_STEPS = [S_BUDGET - S_BUDGET % EVERY - EVERY * i for i in range(7, -1, -1)] + [S_BUDGET]
# design pairs (S, j); P' is in bank order, as b1_design writes it
PAIRS = [(["S"], "V4e1.6"), (["V4e1.6"], "S"), (["S"], "D1_0.2"), (["S", "D1_0.2"], "V4e1.6"),
         (["W"], "S"), (["S"], "W")]  # fmt: skip
# b1_design.NAMED_DESCRIPTIVE_PAIRS, as design.json records them
NAMED = ((("S",), "V4e1.6"), (("V4e1.6",), "S"))
NEAR = {("S", "V4e1.6"), ("S", "D1_0.2"), ("S+D1_0.2", "V4e1.6")}
B2_PAIRS = [{"S": ["W"], "j": "S", "K": 1, "role": "anchor"},
            {"S": ["S"], "j": "D1_0.2", "K": 1, "role": "quantile 0.5"}]  # fmt: skip
BEFORE = datetime.fromisoformat("2026-11-30T09:00:00-05:00").timestamp()
AFTER = datetime.fromisoformat("2026-12-01T12:30:00-05:00").timestamp()


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = _load("prior_summary")
b2s = _load("b2_summary")
# B1 runs four seeds per prior, B2 its own three (b2_b4_design.SEEDS["b2"]): the B1 fixtures
# carry the registered seeds, so H2's and H3's seed-replicate t is on 3 df and H4's on 2
B1_SEEDS = tuple(ps.REGISTERED_SEEDS)
B2_SEEDS = tuple(b2d.SEEDS["b2"])


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True)  # fmt: skip


@pytest.fixture(scope="module")
def evalsets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", NT)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", NT, "--pool", "--allow-dirty",
             "--families", ",".join(BANK), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root / "evalsets"


def _bank_order(fams, bank=BANK):
    return [k for k in bank if k in fams]


def _design(pair_list=PAIRS, bank=BANK):
    pairs = [{"S": S, "j": j, "Pp": _bank_order(set(S) | {j}, bank), "K": len(S)}
             for S, j in pair_list]  # fmt: skip
    priors = {tuple(p["S"]) for p in pairs} | {tuple(p["Pp"]) for p in pairs}
    priors |= {(k,) for k in bank}  # every singleton, as B1's design rule adds them
    have = {(tuple(S), j) for S, j in pair_list}
    named = [{"S": list(S), "j": j, "in_design": (tuple(S), j) in have} for S, j in NAMED]
    return {"bank": list(bank), "pairs": pairs, "fixed_curve_sets": ["W", "S"],
            "priors": [list(p) for p in sorted(priors, key=lambda p: (len(p), p))],
            "named_descriptive_pairs": named, "rng": {"tag": 0, "seed": 0}}  # fmt: skip


def _gate():
    return json.loads((REPO / "configs" / "run0" / "k1_strong_L8.json").read_text())


def _b1_cell(design, prior):
    gate = _gate()
    return {
        "exp": "b1",
        "run_name": "b1/" + "+".join(prior),
        "_comment": "test cell",
        "task": {
            "setting": "family_mixture",
            "families": list(prior),
            "weights": "uniform",
            "bank": list(design["bank"]),
            "mix_level": gate["task"]["mix_level"],
            "target": gate["task"]["target"],
        },
        "model": dict(gate["model"]),
        "training": {
            **gate["training"],
            "train_steps": S_BUDGET,
            "keep_every_steps": math.ceil(S_BUDGET / 4),
        },
        "eval": {
            "sets": [f"fam_{k}" for k in design["bank"]],
            "risk": "stratified",
            "curve_sets": [f"fam_{k}" for k in b1_design.curve_sets(design, prior)],
        },
    }


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    w = np.full(len(prior), 1 / len(prior))
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]


def _meta(run_name, s, exp):
    return {"exp": exp, "run_name": run_name, "seed": s, "git_hash": run_meta.git_state()[0],
            "git_dirty": False, "git_status": [], "device": "cuda", "device_name": "NVIDIA L40S"}  # fmt: skip


def write_b1(root, evalsets, design):
    bank = design["bank"]
    sets, pool, man = bayes_map.load_sets(evalsets, families=list(bank))
    sha = {e["family"]: e["sha256"] for e in man["sets"]}
    rng = np.random.default_rng(0)
    for prior in design["priors"]:
        cfg = _b1_cell(design, prior)
        for s in B1_SEEDS:
            rd = root / "+".join(prior) / f"seed{s}"
            (rd / "curve").mkdir(parents=True)
            (rd / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
            (rd / "resolved_task.json").write_text(json.dumps(build_task(cfg["task"]).resolved()))
            (rd / "meta.json").write_text(json.dumps(_meta(cfg["run_name"], s, "b1")))
            ev, lines = {}, []
            for k in bank:
                f = _fP(sets[k], pool, prior)
                noise = 0.03 * (len(prior) + (0 if k in prior else 3))
                np.save(rd / f"pred_fam_{k}.npy", f + noise * rng.normal(size=NT))
                ev[f"fam_{k}"] = {"evalset_sha256": sha[k], "ratio_P": 1.05}
                if f"fam_{k}" in cfg["eval"]["curve_sets"]:
                    for st in CURVE_STEPS:
                        pred = f + noise * rng.normal(size=NT)
                        np.save(rd / "curve" / f"pred_fam_{k}_step{st}.npy", pred)
                        # R_net as the trainer writes it (the collapse diagnostic reads it)
                        lines.append({"step": st, "evalset": f"fam_{k}", "evalset_sha256": sha[k],
                                      "ratio": 1.05,
                                      "R_net": float(np.mean((pred - sets[k]["tau"]) ** 2))})  # fmt: skip
            lines += [{"step": st, "evalset": "stratified", "ratio": 1.05} for st in CURVE_STEPS]
            ev["stratified"] = {"ratio": 1.05}
            (rd / "eval_curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            (rd / "eval_summary.json").write_text(json.dumps({"steps_done": S_BUDGET, "eval": ev}))


def write_b2_configs(out, bank=BANK):
    cells = b2d.b2_cells(_gate(), B2_PAIRS, S_BUDGET, list(bank))
    out.mkdir(parents=True)
    for i, c in enumerate(cells):
        (out / f"{i:02d}.json").write_text(json.dumps(c, indent=1))
    (out / "manifest.json").write_text(json.dumps({
        "block": "b2", "rule_registered": True, "pairs": B2_PAIRS, "S": S_BUDGET,
        "seeds": list(B2_SEEDS), "cells": [c["run_name"] for c in cells]}))  # fmt: skip
    return cells


def write_b2_runs(root, evalsets, cells, finished=BEFORE):
    sets, pool, man = bayes_map.load_sets(evalsets, families=list(BANK))
    sha = {e["family"]: e["sha256"] for e in man["sets"]}
    rng = np.random.default_rng(1)
    for c in cells:
        arm, steps = c["b2"]["arm"], c["training"]["train_steps"]
        every = c["training"]["eval_every_steps"]
        tail = [steps - every * i for i in range(7, -1, -1)]
        fams = c["task"]["families"]
        for s in B2_SEEDS:
            rd = root / c["run_name"] / f"seed{s}"
            (rd / "curve").mkdir(parents=True)
            (rd / "config.json").write_text(json.dumps(c, indent=1, sort_keys=True))
            (rd / "resolved_task.json").write_text(json.dumps(build_task(c["task"]).resolved()))
            (rd / "meta.json").write_text(json.dumps(_meta(c["run_name"], s, "b2")))
            ev, lines = {}, []
            for k in fams:
                ref = sets[k]["f"][:, list(pool).index(k)] if arm == "orc" else _fP(sets[k], pool,
                                                                                    fams)  # fmt: skip
                noise = {"rep": 0.12, "acc": 0.08, "orc": 0.06}[arm]
                for st in tail:
                    pred = ref + noise * rng.normal(size=NT)
                    np.save(rd / "curve" / f"pred_fam_{k}_step{st}.npy", pred)
                    lines.append({"step": st, "evalset": f"fam_{k}", "evalset_sha256": sha[k],
                                  "ratio": 1.05,
                                  "R_net": float(np.mean((pred - sets[k]["tau"]) ** 2))})  # fmt: skip
                np.save(rd / f"pred_fam_{k}.npy", ref + noise * rng.normal(size=NT))
                ev[f"fam_{k}"] = {"evalset_sha256": sha[k], "ratio_P": 1.05}
            lines += [{"step": st, "evalset": "stratified", "ratio": 1.05} for st in tail]
            ev["stratified"] = {"ratio": 1.05}
            (rd / "eval_curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            p = rd / "eval_summary.json"
            p.write_text(json.dumps({"steps_done": steps, "eval": ev}))
            os.utime(p, (finished, finished))


def _ci_csv(path, pair_list=PAIRS, near=NEAR):
    rows = [{"S": "+".join(S), "j": j, "dB_Pp_hi": "0.001" if ("+".join(S), j) in near else "1.0",
             "R_Pp_fPp": "1.0"} for S, j in pair_list]  # fmt: skip
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, evalsets):
    root = tmp_path_factory.mktemp("h4b1")
    design = _design()
    (root / "design.json").write_text(json.dumps(design))
    write_b1(root / "runs" / "b1", evalsets, design)
    cells = write_b2_configs(root / "configs" / "b2")
    write_b2_runs(root / "runs", evalsets, cells)
    _ci_csv(root / "ci.csv")
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


SPEC = {
    "ci": "corrected",
    "seed_mode": "shared",
    "network_outcome": {"kind": "tail3", "final_on_curve": True},
    "h2": {"measures": ["Pp", "Qj", "S"], "margin": 0.1, "combine": "iut", "confirmatory": True},
    "h3": {
        "outcome": "Qj.G_Pp_over_unit",
        "covariates": ["K"],
        "coefficient": "K",
        "side": "greater",
        "family_term": "singleton",
    },
    "h4": {"source": "b2_summary"},
    "estimates": [
        {"name": "O2", "outcome": "S.gap_over_unit", "covariates": ["K"], "family_term": "none"}
    ],
}


def _b2(work, *extra, allow_dirty=True, record=True):
    """b2_summary.py; the full analysis reads the deadline record (--status), which record=True
    first writes with --status-only, as at the cutoff."""
    argv = ["--runs", str(work / "runs"), "--configs", str(work / "configs" / "b2"),
            "--evalsets", str(work.parent / "sets_link"), "--n-boot", "2000",
            "--out", str(work / "b2out"), *map(str, extra)]  # fmt: skip
    # 2,000 resamples: prior_summary.load_b2 reads only a B2 summary with the registered
    # REGISTERED_N_BOOT
    if allow_dirty:
        argv.append("--allow-dirty")
    full = "--status-only" not in extra
    if full and record and "--status" not in extra:
        b2s.main([*argv, "--status-only"])
        argv += ["--status", str(work / "b2out" / "b2_status.json")]
    b2s.main(argv)
    name = "b2_summary.json" if full else "b2_status.json"
    return json.loads((work / "b2out" / name).read_text())


@pytest.fixture
def b2work(work, evalsets):
    (work.parent / "sets_link").symlink_to(evalsets)
    return work


def _ps(work, evalsets, spec=SPEC, *extra):
    (work / "spec.json").write_text(json.dumps(spec))
    argv = ["--runs", str(work / "runs" / "b1"), "--design", str(work / "design.json"),
            "--evalsets", str(evalsets), "--n-boot", "40", "--out", str(work / "out"),
            "--analysis", str(work / "spec.json"), "--b0-ci", str(work / "ci.csv"),
            "--allow-dirty", *map(str, extra)]  # fmt: skip
    ps.main(argv)
    return json.loads((work / "out" / "prior_summary.json").read_text())


# B2: H4 and its deadline rule -----------------------------------------------------------------


def test_b2_status_reads_completion_only(b2work):
    for npy in (b2work / "runs" / "b2").rglob("*.npy"):
        npy.unlink()  # the status check opens no prediction
    st = _b2(b2work, "--status-only")
    assert st["deadline"]["cutoff"] == prior_exp.H4_CUTOFF
    assert st["deadline"]["confirmatory"] is True
    assert st["deadline"]["n_expected"] == 18 and st["deadline"]["missing"] == []
    assert st["rule_registered"] is True
    assert all(r["finished_at_source"] == "eval_summary.json mtime" for r in st["runs"])


def test_b2_status_late_or_missing_runs_make_h4_exploratory(b2work):
    late = b2work / "runs" / "b2" / "S_add_D1_0.2" / "orc" / "seed2" / "eval_summary.json"
    os.utime(late, (AFTER, AFTER))
    st = _b2(b2work, "--status-only")
    assert st["deadline"]["confirmatory"] is False
    assert st["deadline"]["late"] == ["b2/S_add_D1_0.2/orc/seed2"]
    shutil.rmtree(b2work / "runs" / "b2" / "W_add_S" / "rep" / "seed1")
    st = _b2(b2work, "--status-only")
    assert st["deadline"]["missing"] == ["b2/W_add_S/rep/seed1"]


def test_b2_summary_computes_h4(b2work, evalsets):
    out = _b2(b2work)
    h4 = out["h4"]
    assert h4["confirmatory"] is True and out["seed_mode"] == "shared" and out["ci"] == "corrected"
    assert h4["null"] == 0.5 and h4["n_pairs"] == 2
    assert set(h4["p_by_kind"]) == {"joint", "corrected"} and 0 < h4["p_by_kind"]["corrected"] <= 1
    # h4.ci and h4.p are those of --ci (a [lo, hi] list and a number, the form
    # analysis/report/b1.py h4_table reads); both kinds are in ci_by_kind and p_by_kind
    assert h4["ci_kind"] == "corrected" and h4["p"] == h4["p_by_kind"]["corrected"]
    assert isinstance(h4["p"], float) and h4["ci"] == h4["ci_by_kind"]["corrected"]
    assert len(h4["ci"]) == 2 and h4["ci"][0] <= h4["r"] <= h4["ci"][1]
    # the deadline is the cutoff record's; the recomputed status agrees with it
    assert out["deadline"]["confirmatory"] is True
    assert out["deadline_record"]["path"].endswith("b2_status.json")
    assert out["deadline_recheck"]["confirmatory"] is True
    assert "operationalization" in out["seed_mode_reading"]
    # r by hand from the tail predictions on Q_j against f_P'
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(BANK))
    num = den = 0.0
    for p in B2_PAIRS:
        k, j = p["S"][0], p["j"]
        tau = sets[j]["tau"]
        f = _fP(sets[j], pool, _bank_order({k, j}))
        risk = {}
        for arm, steps in (("rep", S_BUDGET), ("acc", 2 * S_BUDGET)):
            rd = b2work / "runs" / "b2" / f"{k}_add_{j}" / arm
            tail = [steps - 3125 * i for i in (2, 1, 0)]
            risk[arm] = np.mean([np.mean((np.load(rd / f"seed{s}" / "curve" /
                                                  f"pred_fam_{j}_step{st}.npy") - tau) ** 2)
                                 for s in B2_SEEDS for st in tail])  # fmt: skip
        e_rep = risk["rep"] - np.mean((f - tau) ** 2)
        e_acc = risk["acc"] - np.mean((f - tau) ** 2)
        num += e_rep - e_acc
        den += e_rep
    assert h4["r"] == pytest.approx(num / den, rel=1e-10)
    assert h4["tail_steps"] == {"rep": [103125, 106250, 109375], "acc": [212500, 215625, 218750],
                                "orc": [212500, 215625, 218750]}  # fmt: skip
    # the three costs (descriptive) at the point, with the oracle arm, on both sets of each pair
    c = out["costs"][0]
    assert c["pair"] == ["W", "S"] and set(c["by_set"]) == {"W", "S"}
    s = c["by_set"]["S"]
    total = s["c_stat"] + s["c_gate"] + s["c_comp"] + s["V_k"]
    assert total == pytest.approx(s["R_rep"] - s["R_fk"], rel=1e-10)
    assert len(out["stability"]["runs"]) == 18
    assert "missing" in out and any("c_gate" in m for m in out["missing"])


@pytest.mark.git
def test_b2_summary_refuses_runs_that_fail_the_checks(b2work, clock, monkeypatch):
    """A run trained from a dirty tree fails the run checks without --allow-dirty (from a checkout
    git reports clean); --allow-dirty accepts it."""
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    rd = b2work / "runs" / "b2" / "W_add_S" / "acc" / "seed0"
    meta = json.loads((rd / "meta.json").read_text())
    meta["git_dirty"] = True
    (rd / "meta.json").write_text(json.dumps(meta))
    st = _b2(b2work, "--status-only")  # --allow-dirty
    assert st["deadline"]["confirmatory"] is True and st["deadline"]["failed_checks"] == []
    head = run_meta.git_state()[0]
    monkeypatch.setattr(b2s.run_meta, "git_state", lambda: (head, []))
    st = _b2(b2work, "--status-only", allow_dirty=False)
    assert st["deadline"]["confirmatory"] is False
    assert st["deadline"]["failed_checks"] == ["b2/W_add_S/acc/seed0"]
    with pytest.raises(SystemExit) as e:
        _b2(b2work, allow_dirty=False)
    assert "dirty tree" in str(e.value.code)


def test_b2_summary_refuses_a_config_other_than_the_cell(b2work, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    rd = b2work / "runs" / "b2" / "S_add_D1_0.2" / "rep" / "seed1"
    cfg = json.loads((rd / "config.json").read_text())
    cfg["training"]["learning_rate"] = 3e-4
    (rd / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as e:
        _b2(b2work)
    assert "differs from its cell" in str(e.value.code)


# B1: the registered analysis end to end -----------------------------------------------------


def test_registered_analysis_end_to_end(b2work, evalsets):
    _b2(b2work)
    summ = _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    assert len(summ["pairs"]) == 6 and summ["skipped"] == []
    # the pair ({V4e1.6}, S) reads the prior S+V4e1.6 (bank order), as ({S}, V4e1.6) does
    by = {("+".join(p["features"]["S"]), p["features"]["j"]): p for p in summ["pairs"]}
    assert by["V4e1.6", "S"]["runs"] == {"P": "V4e1.6", "Pp": "S+V4e1.6"}
    c = summ["confirmatory"]
    # H2: TOST per measure on the near pairs, the IUT p, and the sign reading
    assert sorted(map(tuple, c["h2"]["near_pairs"])) == sorted(NEAR)
    assert set(c["h2"]["by_measure"]) == {"Pp", "Qj", "S"} and c["h2"]["confirmatory"] is True
    sr = c["h2"]["sign_reading"]
    assert sr["single_twin_max"] == 0.2
    n_near = len(sr["single_twin_pairs"]) + len(sr["jointly_covered_pairs"])
    assert n_near == 3
    # H3 with the singleton offset, and the fixed-effect sensitivity
    h3 = c["h3"]
    assert h3["family_term"] == "singleton" and h3["p"] == h3["fit"]["p_greater"]["K"]
    assert h3["sensitivity"]["fixed_effect"]["family_term"] == "fixed_effect"
    assert h3["sensitivity"]["none"]["family_term"] == "none"
    assert h3["singletons"] == ["D1_0.2", "S", "V4e1.6", "W"]
    # H4 from B2's summary
    assert c["h4"]["source"].endswith("b2_summary.json") and c["h4"]["confirmatory"] is True
    b2 = json.loads((b2work / "b2out" / "b2_summary.json").read_text())
    assert c["h4"]["p"] == b2["h4"]["p_by_kind"]["corrected"] == b2["h4"]["p"]
    assert set(c["holm"]) == {"H2", "H3", "H4"}
    assert c["holm"]["H4"]["p"] == c["h4"]["p"]
    # the registered estimate O2 (no test) and the named descriptive contrast
    assert c["estimates"]["O2"]["outcome"] == "S.gap_over_unit"
    d = summ["descriptive"]["named_contrast"]
    assert d["status"] == "computed" and "not in the Holm family" in d["role"]
    assert "H_named" not in c["holm"]
    # covariates ["K"] (the six-pair design cannot fit the registered ones) and no --h2-power or
    # --f12: registered_complete names exactly these parts (the full run: the last test below);
    # no --collapse-ref either
    assert sorted(summ["registered_complete"]["missing"]) == sorted(STATEMENT_PARTS + RECORD_PARTS
                                                                    + RUN_PARTS + [SEED_T_PART,
                                                                                   COLLAPSE_PART,
                                                                                   CLEAN_PART])  # fmt: skip


def test_h4_exploratory_when_b2_misses_the_deadline(b2work, evalsets):
    late = b2work / "runs" / "b2" / "W_add_S" / "acc" / "seed2" / "eval_summary.json"
    os.utime(late, (AFTER, AFTER))
    _b2(b2work)
    summ = _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    c = summ["confirmatory"]
    assert c["h4"]["confirmatory"] is False and set(c["holm"]) == {"H2", "H3"}
    assert c["h4"]["role"] == "exploratory: B2 missed the deadline rule"


def test_h4_source_needs_the_b2_summary_with_the_same_seed_mode(b2work, evalsets):
    with pytest.raises(SystemExit) as e:
        _ps(b2work, evalsets, SPEC)
    assert "--b2-summary" in str(e.value.code)
    _b2(b2work, "--seed-mode", "independent")
    with pytest.raises(SystemExit) as e:
        _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    assert "seed_mode" in str(e.value.code)


def test_a_missing_singleton_is_refused_for_the_singleton_term(b2work, evalsets):
    _b2(b2work)
    shutil.rmtree(b2work / "runs" / "b1" / "D1_0.2")
    with pytest.raises(SystemExit) as e:
        _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    assert "singleton" in str(e.value.code) and "D1_0.2" in str(e.value.code)


@pytest.mark.parametrize(("change", "match"), [
    ({"family_term": None}, "h3.family_term"),
    ({"family_term": "random"}, "h3.family_term"),
])  # fmt: skip
def test_the_family_term_is_required(work, evalsets, change, match):
    spec = json.loads(json.dumps(SPEC))
    if change["family_term"] is None:
        del spec["h3"]["family_term"]
    else:
        spec["h3"].update(change)
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec)
    assert match in str(e.value.code)


# The power rule and the seed rule ---------------------------------------------------------------


def test_power_cli_writes_the_half_widths(work):
    out = work / "power.json"
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", "Qj=0.01:1", "--sd", "Pp=0.01:1", "--sd", "S=0.014:0",
             "--taus", "0,0.1,0.2", "--out", str(out)])  # fmt: skip
    r = json.loads(out.read_text())
    assert r["n_near"] == 3 and r["K_mix"] == {"1": 2, "2": 1}
    # --seeds defaults to B1's registered four seeds: n_seeds 4, so the seed-replicate t is on 3 df
    assert r["n_seeds"] == 4 and r["df"] == 3 and r["quantile_name"] == "t3_0.95"
    # the half-width that decides is the seed-replicate t's, t_{3, 0.95} times the same
    # sqrt(seed^2 + tau^2/n) at rho = 1 without a task term; the earlier z_0.95 value is kept
    # under z_nov24 (at the same four seeds)
    want = prior_exp.h2_half_width([1, 1, 2], 0.01, 1.0, 0.1, n_seeds=4)
    assert r["z_nov24"]["n_seeds"] == 4
    assert r["z_nov24"]["by_measure"]["Qj"]["half_width"]["0.1"] == pytest.approx(want, rel=1e-12)
    t3_95, z95 = 2.3533634348018264, 1.6448536269514722
    assert r["quantile"] == pytest.approx(t3_95, rel=1e-12)
    assert r["by_measure"]["Qj"]["half_width"]["0.1"] == pytest.approx(want * t3_95 / z95,
                                                                       rel=1e-12)  # fmt: skip
    assert r["deciding"] == "seed_t"
    assert set(r["by_measure"]) == {"Pp", "Qj", "S"} and "h2_exploratory" in r
    assert "before any B1 data" in r["note"]
    # the margin is the registered TOST margin (one source), and tau = 0 decides
    assert r["margin"] == prior_exp.H2_MARGIN and r["decision"]["tau"] == "0"
    base = [
        "--power",
        "--design",
        str(work / "design.json"),
        "--b0-ci",
        str(work / "ci.csv"),
        "--sd",
        "Qj=0.01:1",
        "--sd",
        "Pp=0.01:1",
        "--sd",
        "S=0.014:0",
        "--out",
        str(out),
    ]
    with pytest.raises(SystemExit) as e:
        ps.main([*base, "--taus", "0.1,0.2"])
    assert "tau = 0" in str(e.value.code)
    with pytest.raises(SystemExit):  # no second margin option
        ps.main([*base, "--margin", "0.2"])


def test_the_spec_margin_is_the_registered_tost_margin(work, evalsets):
    spec = json.loads(json.dumps(SPEC))
    del spec["h4"]
    spec["h2"]["margin"] = 0.2
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec)
    assert "h2.margin" in str(e.value.code)


def test_seed_rule_cli_and_the_spec_check(work, evalsets):
    f12 = work / "f12_seed_corr.json"
    f12.write_text(json.dumps({f"s/L{L}": {"same_seed": 0.3, "different_seed": 0.1}
                               for L in (1, 4, 8)}))  # fmt: skip
    ps.main(["--seed-rule", str(f12), "--out", str(work / "rule.json")])
    rule = json.loads((work / "rule.json").read_text())
    assert rule["seed_mode"] == "shared" and rule["ci"] == "corrected"
    # the spec must agree with the rule when --f12 is given
    spec = {k: v for k, v in SPEC.items() if k not in ("h4", "h3", "estimates")}
    spec["seed_mode"] = "independent"
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec, "--seed-mode", "independent", "--f12", f12)
    assert "seed rule" in str(e.value.code)
    spec["seed_mode"] = "shared"
    summ = _ps(work, evalsets, spec, "--f12", f12)
    assert summ["seed_rule"]["seed_mode"] == "shared"


def test_a_bank_ordered_prior_is_one_seed_group_in_the_sensitivity(work, evalsets):
    # S+V4e1.6 is P' of both ({S}, V4e1.6) and ({V4e1.6}, S); its unstable seed 1 is removed from
    # both pairs, and the prior is one seed group (it was two names, S+V4e1.6 and V4e1.6+S, when
    # joint_bootstrap named P' in the order (S, j))
    p = work / "runs" / "b1" / "S+V4e1.6" / "seed1" / "eval_summary.json"
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    spec = {k: v for k, v in SPEC.items() if k != "h4"}
    summ = _ps(work, evalsets, spec)
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_runs"] == ["S+V4e1.6/seed1"] and sens["excluded_pairs"] == []
    n = len(B1_SEEDS)  # the prior keeps its other seeds as its own seed group
    assert sens["joint"]["seed_groups"] == {"seeds": n, "S+V4e1.6": n - 1}
    for mode in ("independent",):
        summ = _ps(work, evalsets, {**spec, "seed_mode": mode}, "--seed-mode", mode)
        groups = summ["sensitivity_excluding_unstable"]["joint"]["seed_groups"]
        assert "V4e1.6+S" not in groups and groups["S+V4e1.6"] == n - 1


def test_the_named_contrast_reads_its_pairs_from_design_json(work, evalsets):
    # one source: make_b1_configs writes b1_design.NAMED_DESCRIPTIVE_PAIRS into design.json
    assert not hasattr(prior_exp, "NAMED_CONTRAST_PAIRS")
    spec = {k: v for k, v in SPEC.items() if k != "h4"}
    summ = _ps(work, evalsets, spec)
    d = summ["descriptive"]["named_contrast"]
    assert d["status"] == "computed" and d["a"] == ["S", "V4e1.6"] and d["b"] == ["V4e1.6", "S"]
    assert d["source"] == "design.json named_descriptive_pairs"
    design = json.loads((work / "design.json").read_text())
    del design["named_descriptive_pairs"]
    (work / "design.json").write_text(json.dumps(design))
    d = _ps(work, evalsets, spec)["descriptive"]["named_contrast"]
    assert d["status"].startswith("not computed") and "named_descriptive_pairs" in d["status"]
    assert "named descriptive contrast (item 4)" in _ps(work, evalsets, spec)[
        "registered_complete"]["missing"]  # fmt: skip


def _b2_record(work, **change):
    """A b2_summary.json-shaped record for load_b2's checks."""
    # n_boot, deadline_record and h4.confirmatory: load_b2 checks them
    rec = {"git": {"commit": "x", "dirty": False, "allow_dirty": False},
           "deadline": {"cutoff": prior_exp.H4_CUTOFF, "confirmatory": True, "late": []},
           "deadline_record": {"path": "b2_status.json", "written_at": "2026-12-01T12:05:00-05:00",
                               "sha256": "0" * 64},
           "n_boot": 2000,
           "rule_registered": True, "seeds": list(B2_SEEDS), "seed_mode": "shared",
           "h4": {"confirmatory": True, "p": 0.2, "ci": [0.4, 0.9], "ci_kind": "corrected",
                  "p_by_kind": {"joint": 0.1, "corrected": 0.2},
                  "ci_by_kind": {"joint": [0.45, 0.85], "corrected": [0.4, 0.9]}}}  # fmt: skip
    for k, v in change.items():
        if isinstance(v, dict):
            rec[k] = {**rec[k], **v}
        else:
            rec[k] = v
    path = work / "b2rec.json"
    path.write_text(json.dumps(rec))
    return path


@pytest.mark.parametrize(("change", "allow", "match"), [
    ({"deadline": {"cutoff": "2026-12-03T12:00:00-05:00"}}, True, "cutoff"),
    ({"git": {"dirty": True}}, False, "uncommitted"),
    ({"git": {"allow_dirty": True}}, False, "uncommitted"),
    ({"rule_registered": False}, True, "rule_registered"),
    ({"rule_registered": None}, True, "rule_registered"),
    ({"seeds": [0, 1, 3]}, True, "seeds"),
    ({"seeds": [0, 1]}, True, "seeds"),
    ({"seeds": [0, 1, 2, 3]}, True, "seeds"),  # B1's four seeds are not B2's three
])  # fmt: skip
def test_load_b2_refuses_an_unregistered_b2_summary(work, change, allow, match):
    path = _b2_record(work, **change)
    with pytest.raises(SystemExit) as e:
        ps.load_b2(path, SPEC, allow_dirty=allow)
    assert match in str(e.value.code)


def test_load_b2_accepts_the_registered_record_and_a_dirty_one_only_with_allow_dirty(work):
    rec = ps.load_b2(_b2_record(work, seeds=[2, 0, 1]), SPEC, allow_dirty=False)
    assert rec["h4"]["p_by_kind"]["corrected"] == 0.2
    rec = ps.load_b2(_b2_record(work, git={"dirty": True, "allow_dirty": True}), SPEC,
                     allow_dirty=True)  # fmt: skip
    assert rec["git"]["dirty"] is True


# B1 runs four seeds per prior, B2 three ------------------------------------------------------


def test_b1s_registered_seeds_are_four_and_b2s_are_its_own_three():
    assert ps.REGISTERED_SEEDS == (0, 1, 2, 3)
    assert ps.B2_REGISTERED_SEEDS == tuple(b2d.SEEDS["b2"]) == (0, 1, 2)
    assert ps._parse([]).seeds == "0,1,2,3"  # --seeds defaults to the registered seeds


def test_load_b2_reads_b2s_own_seeds_not_b1s(work):
    """B2's summary is checked against B2's registered seeds (b2_b4_design.SEEDS["b2"]), whatever
    B1's --seeds: its H4 (b2_summary.py's own joint bootstrap and seed-t) never resamples B1's
    runs, and Holm reads each hypothesis' marginal p-value."""
    rec = ps.load_b2(_b2_record(work), SPEC)
    assert rec["seeds"] == [0, 1, 2]
    with pytest.raises(SystemExit) as e:
        ps.load_b2(_b2_record(work, seeds=list(B1_SEEDS)), SPEC)
    msg = str(e.value.code)
    assert "[0, 1, 2, 3]" in msg and "B2's registered seeds [0, 1, 2]" in msg


def test_a_four_seed_b1_reads_a_three_seed_b2(b2work, evalsets):
    """End to end: B1's runs have seeds 0 to 3 (the default --seeds), B2's runs 0 to 2; the
    analysis reads B2's H4 and does not refuse B2's seeds as not B1's."""
    b2 = _b2(b2work)
    assert b2["seeds"] == [0, 1, 2] and b2["h4"]["seed_t"]["df"] == 2
    spec = {**SPEC, "inference": "seed_t"}
    summ = _ps(b2work, evalsets, spec, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    assert summ["seeds"] == [0, 1, 2, 3] and summ["skipped"] == []
    c = summ["confirmatory"]
    assert c["h2"]["seed_t"]["df"] == 3 and c["h3"]["seed_t"]["df"] == 3
    assert all(r["df"] == 3 for r in c["h2"]["seed_t"]["by_measure"].values())
    assert c["h4"]["seed_t"]["df"] == 2 and c["h4"]["p"] == b2["h4"]["seed_t"]["p"]
    assert set(c["holm"]) == {"H2", "H3", "H4"}
    assert SEED_T_PART not in summ["registered_complete"]["missing"]


def test_b2_summary_has_no_cutoff_option(b2work):
    # the cutoff is the registered one (prior_exp.H4_CUTOFF); it cannot be re-set
    with pytest.raises(SystemExit):
        _b2(b2work, "--status-only", "--cutoff", "2026-12-03T12:00:00-05:00")


def test_the_sensitivity_holm_takes_b2s_sensitivity_h4(b2work, evalsets):
    # an unstable B2 rep run: rule 1.4's sensitivity analysis removes it from H4 too, so the
    # sensitivity Holm reads b2_summary's sensitivity_excluding_unstable.h4, not its main H4
    p = b2work / "runs" / "b2" / "W_add_S" / "rep" / "seed1" / "eval_summary.json"
    st = os.stat(p).st_mtime
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    os.utime(p, (st, st))
    b2 = _b2(b2work)
    assert b2["sensitivity_excluding_unstable"]["excluded_runs"] == ["b2/W_add_S/rep/seed1"]
    want = b2["sensitivity_excluding_unstable"]["h4"]["p_by_kind"]["corrected"]
    want_r = b2["sensitivity_excluding_unstable"]["h4"]["r"]
    assert want_r != b2["h4"]["r"]
    summ = _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    assert summ["confirmatory"]["h4"]["p"] == b2["h4"]["p_by_kind"]["corrected"]
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_runs"] == []  # no B1 run is unstable
    h4 = sens["confirmatory"]["h4"]
    assert h4["p"] == want and h4["r"] == want_r
    assert h4["record"] == "b2_summary sensitivity_excluding_unstable.h4"
    assert h4["confirmatory"] is True and sens["confirmatory"]["holm"]["H4"]["p"] == want


def test_the_sensitivity_holm_uses_b2s_main_h4_when_b2_has_no_unstable_run(b2work, evalsets):
    p = b2work / "runs" / "b1" / "S+V4e1.6" / "seed1" / "eval_summary.json"
    d = json.loads(p.read_text())
    d["eval"]["stratified"]["ratio"] = 2.0
    p.write_text(json.dumps(d))
    b2 = _b2(b2work)
    summ = _ps(b2work, evalsets, SPEC, "--b2-summary", b2work / "b2out" / "b2_summary.json")
    h4 = summ["sensitivity_excluding_unstable"]["confirmatory"]["h4"]
    assert h4["p"] == b2["h4"]["p_by_kind"]["corrected"]
    assert h4["record"] == "b2_summary h4 (no unstable rep or acc run in B2)"


# The deadline record ----------------------------------------------------------------------------


def test_b2_status_records_when_it_was_written_and_whether_it_is_final(b2work, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    st = _b2(b2work, "--status-only")
    assert datetime.fromisoformat(st["written_at"]).tzinfo is not None
    assert st["final"] is True  # every run finished by the cutoff: the outcome cannot change
    shutil.rmtree(b2work / "runs" / "b2" / "W_add_S" / "rep" / "seed1")
    st = _b2(b2work, "--status-only")
    # written before the cutoff with a run missing: the run may still finish in time
    assert st["deadline"]["confirmatory"] is False and st["final"] is False


def test_b2_summary_needs_the_cutoff_record(b2work):
    with pytest.raises(SystemExit) as e:
        _b2(b2work, record=False)
    assert "--status" in str(e.value.code)


def _edit_record(work, **deadline):
    path = work / "b2out" / "b2_status.json"
    rec = json.loads(path.read_text())
    rec["deadline"].update(deadline)
    path.write_text(json.dumps(rec))
    return path


def test_b2_summary_refuses_a_provisional_record(b2work, clock):
    clock.set(BEFORE_H4_CUTOFF)  # the record is written before H4's cutoff (tests/conftest.py)
    _b2(b2work, "--status-only")
    path = _edit_record(b2work, confirmatory=False, incomplete=["b2/W_add_S/rep/seed1"])
    with pytest.raises(SystemExit) as e:
        _b2(b2work, "--status", path)
    assert "not final" in str(e.value.code)


def test_b2_summary_refuses_a_record_that_disagrees_with_the_runs(b2work):
    _b2(b2work, "--status-only")  # every run finished before the cutoff: confirmatory
    late = b2work / "runs" / "b2" / "W_add_S" / "acc" / "seed2" / "eval_summary.json"
    os.utime(late, (AFTER, AFTER))  # a time changed after the record was written
    with pytest.raises(SystemExit) as e:
        _b2(b2work, "--status", b2work / "b2out" / "b2_status.json")
    assert "disagree" in str(e.value.code)


def test_b2_summary_refuses_a_record_with_another_cutoff_or_other_runs(b2work):
    _b2(b2work, "--status-only")
    path = _edit_record(b2work, cutoff="2026-12-03T12:00:00-05:00")
    with pytest.raises(SystemExit) as e:
        _b2(b2work, "--status", path)
    assert "cutoff" in str(e.value.code)
    _b2(b2work, "--status-only")
    path = b2work / "b2out" / "b2_status.json"
    rec = json.loads(path.read_text())
    rec["seeds"] = [0, 1]
    path.write_text(json.dumps(rec))
    with pytest.raises(SystemExit) as e:
        _b2(b2work, "--status", path)
    assert "seeds" in str(e.value.code)


# H2 is the registered IUT -----------------------------------------------------------------------


def test_the_spec_refuses_h2_measures_as_separate_hypotheses(work, evalsets):
    spec = {**SPEC, "h2": {**SPEC["h2"], "combine": "each"}}
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec)
    assert "combine" in str(e.value.code) and "iut" in str(e.value.code)


def test_registered_complete_requires_the_iut():
    by = {m: {"p": 0.01} for m in ("Pp", "Qj", "S")}
    summ = {"confirmatory": {"h2": {"near_pairs": [["S", "V4e1.6"]], "by_measure": by,
                                    "combine": "each", "sign_reading": {}}}}  # fmt: skip
    got = ps.registered_complete(SPEC, summ)
    assert "H2 TOST per measure (Pp, Qj, S), IUT" in got["missing"]
    summ["confirmatory"]["h2"]["combine"] = "iut"
    got = ps.registered_complete(SPEC, summ)
    assert "H2 TOST per measure (Pp, Qj, S), IUT" not in got["missing"]


# H2 demoted by the power rule -------------------------------------------------------------------


def _power(work, sd, name="h2_power.json"):
    out = work / name
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", f"Qj={sd}:1", "--sd", f"Pp={sd}:1", "--sd", f"S={sd}:0",
             "--taus", "0,0.1", "--out", str(out)])  # fmt: skip
    return out


def _h2spec(confirmatory, h4=False):
    spec = json.loads(json.dumps(SPEC))
    spec["h2"]["confirmatory"] = confirmatory
    if not h4:
        del spec["h4"]
    return spec


@pytest.mark.parametrize("value", [None, "yes", 1])
def test_the_spec_needs_h2_confirmatory_as_a_bool(work, evalsets, value):
    spec = _h2spec(True)
    if value is None:
        del spec["h2"]["confirmatory"]
    else:
        spec["h2"]["confirmatory"] = value
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec)
    assert "h2.confirmatory" in str(e.value.code)


def test_h2_demoted_by_the_power_rule_keeps_its_tost_but_leaves_holm(b2work, evalsets):
    _b2(b2work)
    power = _power(b2work, 0.2)
    assert json.loads(power.read_text())["decision"]["h2_exploratory"] is True
    summ = _ps(b2work, evalsets, _h2spec(False, h4=True), "--b2-summary",
               b2work / "b2out" / "b2_summary.json", "--h2-power", power)  # fmt: skip
    c = summ["confirmatory"]
    h2 = c["h2"]
    assert h2["confirmatory"] is False and "power rule" in h2["role"]
    # the exploratory H2 is still reported in full: TOST per measure, IUT p, sign reading
    assert set(h2["by_measure"]) == {"Pp", "Qj", "S"} and "sign_reading" in h2
    assert h2["p"] == max(r["p"] for r in h2["by_measure"].values())
    assert set(c["holm"]) == {"H3", "H4"}
    assert summ["h2_power"]["decision"]["h2_exploratory"] is True
    assert summ["h2_power"]["path"] == str(power)
    assert sorted(summ["registered_complete"]["missing"]) == sorted(STATEMENT_PARTS
                                                                    + RECORD_PARTS[1:]
                                                                    + RUN_PARTS + [SEED_T_PART,
                                                                                   COLLAPSE_PART,
                                                                                   CLEAN_PART])  # fmt: skip


def test_h2_confirmatory_must_agree_with_the_power_rule(work, evalsets):
    low = _power(work, 0.001, "low.json")  # half-width far below the margin: confirmatory
    high = _power(work, 0.2, "high.json")  # above it: exploratory
    assert json.loads(low.read_text())["decision"]["h2_exploratory"] is False
    with pytest.raises(SystemExit) as e:  # a demotion only through the registered power rule
        _ps(work, evalsets, _h2spec(False))
    assert "--h2-power" in str(e.value.code)
    for spec, power in ((_h2spec(False), low), (_h2spec(True), high)):
        with pytest.raises(SystemExit) as e:
            _ps(work, evalsets, spec, "--h2-power", power)
        assert "power rule" in str(e.value.code)
    summ = _ps(work, evalsets, _h2spec(True), "--h2-power", low)
    c = summ["confirmatory"]
    assert c["h2"]["confirmatory"] is True and set(c["holm"]) == {"H2", "H3"}
    # the power file must be the one computed for this design
    design = json.loads((work / "design.json").read_text())
    design["note"] = "edited after the power rule"
    (work / "design.json").write_text(json.dumps(design))
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, _h2spec(True), "--h2-power", low)
    assert "design" in str(e.value.code)


# The registered covariates with the singleton offset --------------------------------------------

REG_COV = ["K", "log_novelty", "d_rel", "spread_k2", "in_range_k2", "spread_x_in_k2"]
BANK5 = ("W", "M", "S", "V4e1.6", "D1_0.2")  # in b1_design.BANK's order
# three pairs have j inside S's range (M added to {W, S} and to {W, S, .}); ({S}, M) separates
# M's fixed effect from the in-range indicator
PAIRS5 = [(["W"], "S"), (["S"], "W"), (["S"], "V4e1.6"), (["V4e1.6"], "S"), (["M"], "S"),
          (["S"], "D1_0.2"), (["S"], "M"), (["W", "S"], "M"), (["W", "S"], "V4e1.6"),
          (["S", "V4e1.6"], "W"), (["W", "D1_0.2"], "S"), (["S", "D1_0.2"], "V4e1.6"),
          (["W", "S", "V4e1.6"], "M"), (["W", "S", "D1_0.2"], "M"),
          (["W", "V4e1.6", "D1_0.2"], "S")]  # fmt: skip


@pytest.fixture(scope="module")
def registered_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("regmodel")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", NT)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", NT, "--pool", "--allow-dirty",
             "--families", ",".join(BANK5), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    work = root / "w"
    design = _design(PAIRS5, BANK5)
    work.mkdir()
    (work / "design.json").write_text(json.dumps(design))
    write_b1(work / "runs" / "b1", root / "evalsets", design)
    return work, root / "evalsets"


def test_the_registered_model_end_to_end_with_the_singleton_offset(registered_model):
    work, evalsets = registered_model
    spec = {k: v for k, v in SPEC.items() if k not in ("h2", "h4")}
    spec["h3"] = {**SPEC["h3"], "covariates": REG_COV}
    spec["estimates"] = [{"name": "O2", "outcome": "S.gap_over_unit", "covariates": REG_COV,
                          "family_term": "none"}]  # fmt: skip
    summ = _ps(work, evalsets, spec)
    assert len(summ["pairs"]) == len(PAIRS5) and summ["skipped"] == []
    h3 = summ["confirmatory"]["h3"]
    assert h3["covariates"] == REG_COV and h3["family_term"] == "singleton"
    assert set(h3["fit"]["coef"]) == {"intercept", *REG_COV}
    # the primary fit is identified: 7 parameters, rank 7
    assert h3["fit"]["n_params"] == h3["fit"]["rank"] == 7
    assert h3["fit"]["rank_deficient"] is False
    assert h3["sensitivity"]["none"]["rank"] == 7
    # the family fixed effect (sensitivity): its rank fields against an independent computation
    fe = h3["sensitivity"]["fixed_effect"]
    rows, names, ref = prior_exp.family_dummies([p["features"] for p in summ["pairs"]])
    X = np.array([[1.0] + [r[c] for c in REG_COV + names] for r in rows])
    assert fe["fixed_effects"] == names == ["fe_M", "fe_S", "fe_V4e1.6", "fe_W"]
    assert fe["reference_family"] == ref == "D1_0.2"
    assert fe["n_params"] == 7 + 4 and fe["rank"] == int(np.linalg.matrix_rank(X)) == 11
    assert fe["rank_deficient"] is False
    # the offset changes the outcome, not the covariates: singleton and none differ
    assert h3["fit"]["coef"]["K"] != h3["sensitivity"]["none"]["coef"]["K"]
    assert summ["confirmatory"]["estimates"]["O2"]["fit"]["rank"] == 7
    assert set(summ["confirmatory"]["holm"]) == {"H3"}


def test_a_registered_fit_that_is_not_identified_is_refused(work, evalsets):
    # the six-pair design has no pair with j inside S's range, so in_range_k2 and
    # spread_x_in_k2 are zero columns and b_K is not identified: the analysis stops by name
    spec = {k: v for k, v in SPEC.items() if k not in ("h2", "h4", "estimates")}
    spec["h3"] = {**SPEC["h3"], "covariates": REG_COV}
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec)
    assert "not identified" in str(e.value.code) and "h3" in str(e.value.code)


@pytest.mark.parametrize("coverage_met", [False, True])
def test_a_sensitivity_fit_that_is_not_identified_is_reported_not_tested(registered_model,
                                                                          tmp_path, monkeypatch,
                                                                          coverage_met):  # fmt: skip
    # rule 1.4's sensitivity analysis removes every pair with j inside S's range (all seeds of
    # their P' unstable), so its H3 fit loses in_range_k2: reported as not identified and left
    # out of that Holm, while the main analysis stands. H3's coverage rule is re-applied there:
    # 12 of 15 pairs (< 90%) and 1 of 3 at
    # K = 3 (< 50%) make H3 not computable (coverage) first; with the thresholds lowered so that
    # the coverage rule is met (a test device), the not-identified path is the one checked
    if coverage_met:
        monkeypatch.setattr(ps, "H3_MIN_SHARE", 0.8)
        monkeypatch.setattr(ps, "H3_MIN_SHARE_PER_K", 0.3)
    src, evalsets = registered_model
    work = tmp_path / "w"
    shutil.copytree(src, work)
    for prior in ("W+M+S", "W+M+S+V4e1.6", "W+M+S+D1_0.2"):
        for s in B1_SEEDS:
            p = work / "runs" / "b1" / prior / f"seed{s}" / "eval_summary.json"
            d = json.loads(p.read_text())
            d["eval"]["stratified"]["ratio"] = 2.0
            p.write_text(json.dumps(d))
    spec = {k: v for k, v in SPEC.items() if k not in ("h2", "h4", "estimates")}
    spec["h3"] = {**SPEC["h3"], "covariates": REG_COV}
    summ = _ps(work, evalsets, spec)
    assert set(summ["confirmatory"]["holm"]) == {"H3"}
    sens = summ["sensitivity_excluding_unstable"]
    assert len(sens["excluded_pairs"]) == 3
    h3 = sens["confirmatory"]["h3"]
    assert sens["h3_coverage"]["meets"] is coverage_met
    if coverage_met:
        assert h3["fit"]["rank_deficient"] is True and "not identified" in h3["note"]
    else:
        assert h3["computed"] is False and h3["role"].startswith("not computable (coverage)")
        assert sens["h3_coverage"]["failing_K"] == ["3"]
    assert "H3" not in sens["confirmatory"]["holm"]


# The full registered analysis to one JSON, and the power and seed rule records ------------------
# The power record is tied to the analysis run's ci.csv and seeds, and registered_complete asks
# for the power and seed rule records and for the registered H3 and O2 statements.

F12_SHARED = {f"s/L{L}": {"same_seed": 0.3, "different_seed": 0.1} for L in (1, 4, 8)}
# parts a run with the six-pair design's covariates ["K"] cannot hold (in_range_k2 is zero there)
STATEMENT_PARTS = [
    "H3 is the registered statement (Qj.G_Pp_over_unit on the registered covariates, b_K > 0)",
    "O2 regression (gap(S)/unit) on the registered covariates, registered estimate",
]
RECORD_PARTS = [
    "H2 power rule record (item 11, --h2-power)",
    "seed rule from the seed-correlation check (item 13, --f12)",
]
# the registered outcome, bootstrap size, seeds, and the spec file committed with configs/b1. The
# fixtures' tail is the registered one and their B1 seeds are 0, 1, 2, 3; _ps runs 40 resamples
# and names no committed spec, so those two parts are missing.
NETWORK_PART = "network outcome tail3 at steps 105,000, 107,500, 109,375 with final_on_curve"
N_BOOT_PART = "2,000 bootstrap resamples"
SEEDS_PART = ps.SEEDS_PART  # "seeds 0, 1, 2, 3 for every prior ..."
SPEC_PART = "the analysis spec is configs/b1/analysis_spec.json, tracked and unmodified (SHA-256)"
RUN_PARTS = [N_BOOT_PART, SPEC_PART]  # what _ps's runs lack
# SPEC has no "inference": "seed_t", so its runs also lack the seed-t part; tests/test_seed_t.py
# runs the seed-t spec, and the full registered run below names it. H2 and H3 are on B1's four
# seeds (3 df), H4 on B2's three (2 df)
SEED_T_PART = ps.SEED_T_PART
# the collapse diagnostic and the sensitivity analyses (a) and (b), present only with
# --collapse-ref (tests/test_collapse_ref.py)
COLLAPSE_PART = ps.COLLAPSE_PART
# a registered analysis only from a clean tree; _ps runs with --allow-dirty, so the part is
# missing unless --testing-dirty-ok (a test device, recorded)
CLEAN_PART = ps.CLEAN_PART


def _f12(work):
    path = work / "f12_seed_corr.json"
    path.write_text(json.dumps(F12_SHARED))
    return path


def test_the_registered_covariates_have_one_definition():
    assert prior_exp.REGISTERED_COVARIATES == tuple(REG_COV)
    assert ps.REGISTERED_H3 == {"outcome": "Qj.G_Pp_over_unit", "covariates": REG_COV,
                                "coefficient": "K", "side": "greater",
                                "family_term": "singleton"}  # fmt: skip


def test_the_power_record_must_be_for_this_ci_csv(work, evalsets):
    low = _power(work, 0.001, "low.json")
    assert json.loads(low.read_text())["inputs"]["b0_ci_sha256"] == run_meta.sha256_file(
        work / "ci.csv")  # fmt: skip
    # another ci.csv for the same design.json: one more near pair
    _ci_csv(work / "ci.csv", near=NEAR | {("W", "S")})
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, _h2spec(True), "--h2-power", low)
    assert "ci.csv" in str(e.value.code) and "b0_ci_sha256" in str(e.value.code)


def test_the_power_record_must_have_the_analysis_seed_count(work, evalsets):
    out = work / "two_seeds.json"
    ps.main(["--power", "--design", str(work / "design.json"), "--b0-ci", str(work / "ci.csv"),
             "--sd", "Qj=0.001:1", "--sd", "Pp=0.001:1", "--sd", "S=0.001:0", "--taus", "0",
             "--seeds", "0,1", "--out", str(out)])  # fmt: skip
    assert json.loads(out.read_text())["n_seeds"] == 2
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, _h2spec(True), "--h2-power", out)
    assert "n_seeds" in str(e.value.code)


def test_registered_complete_asks_for_the_power_and_seed_rule_records(work, evalsets):
    spec = _h2spec(True)
    summ = _ps(work, evalsets, spec)  # neither --h2-power nor --f12: H2 is in Holm unchecked
    missing = summ["registered_complete"]["missing"]
    assert set(RECORD_PARTS) <= set(missing)
    summ = _ps(work, evalsets, spec, "--h2-power", _power(work, 0.001), "--f12", _f12(work))
    missing = summ["registered_complete"]["missing"]
    assert not set(RECORD_PARTS) & set(missing)


def test_registered_complete_pins_the_registered_h3_and_o2():
    reg = {"outcome": "Qj.G_Pp_over_unit", "covariates": REG_COV, "coefficient": "K",
           "side": "greater", "family_term": "singleton", "sensitivity": {"fixed_effect": {}}}  # fmt: skip
    o2 = {"outcome": "S.gap_over_unit", "covariates": REG_COV, "family_term": "none"}

    def missing(h3, est):
        summ = {"confirmatory": {"h3": h3, "estimates": {"O2": est}}}
        return ps.registered_complete(SPEC, summ)["missing"]

    assert not set(STATEMENT_PARTS) & set(missing(reg, o2))
    for change in ({"covariates": ["K"]}, {"outcome": "Qj.gap_over_unit"}, {"side": "less"},
                   {"coefficient": "d_rel"}, {"family_term": "fixed_effect"}):  # fmt: skip
        assert STATEMENT_PARTS[0] in missing({**reg, **change}, o2), change
    for change in ({"covariates": REG_COV[:-1]}, {"outcome": "S.delta_N_over_unit"}):
        assert STATEMENT_PARTS[1] in missing(reg, {**o2, **change}), change


@pytest.fixture
def full_registered(registered_model, tmp_path):
    """The 15-pair design with B0's ci.csv (near pairs at K = 1, 2, 3), B2's runs, the power
    record and the seed rule's output: every input of the registered analysis."""
    src, evalsets = registered_model
    work = tmp_path / "w"
    shutil.copytree(src, work)
    (tmp_path / "sets_link").symlink_to(evalsets)
    _ci_csv(work / "ci.csv", PAIRS5, {("S", "V4e1.6"), ("S", "D1_0.2"), ("W+S", "M"),
                                       ("S+D1_0.2", "V4e1.6"), ("W+S+V4e1.6", "M")})  # fmt: skip
    cells = write_b2_configs(work / "configs" / "b2", BANK5)
    write_b2_runs(work / "runs", evalsets, cells)
    return work, evalsets


def _committed_repo(root, spec):
    """A git repository with configs/b1/analysis_spec.json committed: stands for the checkout's
    committed spec; the tests point ps.COMMITTED_SPEC at it."""
    root.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]  # fmt: skip
    subprocess.run([*git, "init", "-q"], check=True)
    f = root / "configs" / "b1" / "analysis_spec.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(spec))
    subprocess.run([*git, "add", "configs/b1/analysis_spec.json"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "spec"], check=True)
    return f


def _collapse_ref(work, evalsets):
    """The collapse reference of the eval sets (scripts/collapse_ref.py build), with
    --allow-dirty (the tests may run from a dirty tree)."""
    out = work / "collapse_ref.json"
    r = _run(REPO / "scripts" / "collapse_ref.py", "build", "--evalsets", evalsets, "--out", out,
             "--allow-dirty")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return out


def test_the_full_registered_analysis_to_one_json(full_registered, tmp_path, monkeypatch):
    work, evalsets = full_registered
    ref = _collapse_ref(work, evalsets)
    _b2(work, "--collapse-ref", ref)
    power = _power(work, 0.001)
    assert json.loads(power.read_text())["decision"]["h2_exploratory"] is False
    spec = json.loads(json.dumps(SPEC))
    spec["inference"] = "seed_t"  # the registered test
    spec["h3"]["covariates"] = REG_COV
    spec["estimates"][0]["covariates"] = REG_COV
    committed = _committed_repo(tmp_path / "repo", spec)  # configs/b1/analysis_spec.json
    monkeypatch.setattr(ps, "COMMITTED_SPEC", committed)
    summ = _ps(work, evalsets, spec, "--b2-summary", work / "b2out" / "b2_summary.json",
               "--h2-power", power, "--f12", _f12(work), "--n-boot", "2000",
               "--committed-spec", committed, "--collapse-ref", ref,
               "--testing-dirty-ok")  # fmt: skip
    # --testing-dirty-ok: the tests may run from a dirty tree; recorded
    assert summ["testing_dirty_ok"] is True
    assert summ["n_boot"] == 2000 and summ["seeds"] == [0, 1, 2, 3]
    assert summ["analysis_spec"]["matches_committed"] is True
    assert summ["analysis_spec"]["registered"] is True
    assert len(summ["pairs"]) == len(PAIRS5) and summ["skipped"] == []
    c = summ["confirmatory"]
    assert len(c["h2"]["near_pairs"]) == 5 and set(c["h2"]["by_measure"]) == {"Pp", "Qj", "S"}
    # H2's p is the IUT over the measures' seed-t TOSTs; the joint
    # bootstrap's TOST per measure stays beside it (by_measure, p_bootstrap), descriptive
    assert c["inference"] == "seed_t" and set(c["h2"]["seed_t"]["by_measure"]) == {"Pp", "Qj", "S"}
    assert c["h2"]["p"] == max(r["p"] for r in c["h2"]["seed_t"]["by_measure"].values())
    assert c["h2"]["p_bootstrap"] == max(r["p"] for r in c["h2"]["by_measure"].values())
    assert c["h3"]["covariates"] == REG_COV and c["h3"]["fit"]["rank"] == 7
    # H2 and H3 on B1's four seeds (3 df), H4 on B2's three (2 df)
    assert c["h3"]["p"] == c["h3"]["seed_t"]["p"] and c["h3"]["seed_t"]["df"] == 3
    assert c["h2"]["seed_t"]["df"] == 3 and c["h4"]["seed_t"]["df"] == 2
    assert c["h4"]["p"] == c["h4"]["seed_t"]["p"]
    assert c["estimates"]["O2"]["covariates"] == REG_COV
    assert c["h4"]["confirmatory"] is True
    assert set(c["holm"]) == {"H2", "H3", "H4"}
    assert c["holm"]["H2"]["p"] == c["h2"]["p"] and c["holm"]["H3"]["p"] == c["h3"]["p"]
    assert c["holm"]["H4"]["p"] == c["h4"]["p"]
    assert summ["seed_rule"]["seed_mode"] == "shared" and summ["h2_power"]["n_seeds"] == 4
    assert summ["descriptive"]["named_contrast"]["status"] == "computed"
    n_priors = len(json.loads((work / "design.json").read_text())["priors"])
    assert summ["collapse"]["n_collapsed"] == 0 and summ["collapse"]["n_runs"] == 4 * n_priors
    assert summ["registered_complete"]["missing"] == []


# The registered outcome, resamples, seeds and committed spec ------------------------------------


def test_prior_summary_pins_near_max_and_shares_the_training_code():
    """NEAR_MAX is H2's registered near level (0.1 R(f_P')) and TRAINING_CODE is run_meta's one
    definition, not a copy."""
    assert ps.NEAR_MAX == 0.1
    assert ps.TRAINING_CODE is run_meta.TRAINING_CODE


def _run_summary(**change):
    """A summary that holds the four registered run parts."""
    s = {"network_outcome": {"kind": "tail3", "steps": [105000, 107500, 109375],
                             "spec": {"kind": "tail3", "final_on_curve": True}},
         "n_boot": 2000, "seeds": list(B1_SEEDS),
         "analysis_spec": {"matches_committed": True, "registered": True}}  # fmt: skip
    for k, v in change.items():
        s[k] = v
    return s


def test_registered_complete_asks_for_the_registered_outcome_resamples_seeds_and_spec():
    """A run with --outcome final, final_on_curve false, another tail, --n-boot 50, other seeds,
    or a spec other than the committed configs/b1/analysis_spec.json names the part missing."""
    four = [NETWORK_PART, N_BOOT_PART, SEEDS_PART, SPEC_PART]
    got = ps.registered_complete(SPEC, _run_summary())["missing"]
    assert not set(four) & set(got)
    tail = [105000, 107500, 109375]
    cases = [
        (NETWORK_PART, {"network_outcome": {"kind": "final", "steps": None,
                                            "spec": {"kind": "final"}}}),
        (NETWORK_PART, {"network_outcome": {"kind": "tail3", "steps": tail,
                                            "spec": {"kind": "tail3", "final_on_curve": False}}}),
        (NETWORK_PART, {"network_outcome": {"kind": "tail3", "steps": [102500, 105000, 107500],
                                            "spec": {"kind": "tail3", "final_on_curve": True}}}),
        (N_BOOT_PART, {"n_boot": 50}),
        (SEEDS_PART, {"seeds": [0, 1]}),
        (SEEDS_PART, {"seeds": [0, 1, 3]}),
        (SEEDS_PART, {"seeds": [0, 1, 2]}),  # three seeds
        (SEEDS_PART, {"seeds": [0, 1, 2, 4]}),
        (SPEC_PART, {"analysis_spec": {"matches_committed": False}}),
        (SPEC_PART, {"analysis_spec": {"matches_committed": True, "registered": False}}),
        (SPEC_PART, {"analysis_spec": None}),
    ]  # fmt: skip
    for part, change in cases:
        got = ps.registered_complete(SPEC, _run_summary(**change))["missing"]
        assert part in got, (part, change)
        assert not (set(four) - {part}) & set(got), (part, change)


def test_the_spec_is_compared_with_the_committed_one(work, evalsets):
    """--committed-spec (default configs/b1/analysis_spec.json in the checkout, when it exists)
    is recorded with both SHA-256; a different file is recorded as not matching. A matching file
    that is not configs/b1/analysis_spec.json (tracked, unmodified) leaves the part missing
    (test_only_the_tracked_unmodified_configs_b1_spec_counts covers the other side)."""
    spec = {k: v for k, v in SPEC.items() if k != "h4"}
    same = work / "committed.json"
    same.write_text(json.dumps(spec))
    summ = _ps(work, evalsets, spec, "--committed-spec", same)
    rec = summ["analysis_spec"]
    assert rec["matches_committed"] is True and rec["committed"] == str(same)
    assert rec["sha256"] == rec["committed_sha256"] == run_meta.sha256_file(same)
    assert rec["registered"] is False and SPEC_PART in summ["registered_complete"]["missing"]
    other = work / "other.json"
    other.write_text(json.dumps({**spec, "ci": "joint"}))
    summ = _ps(work, evalsets, spec, "--committed-spec", other)
    assert summ["analysis_spec"]["matches_committed"] is False
    assert SPEC_PART in summ["registered_complete"]["missing"]
    with pytest.raises(SystemExit) as e:
        _ps(work, evalsets, spec, "--committed-spec", work / "absent.json")
    assert "absent.json" in str(e.value.code)


def test_a_spec_compared_with_itself_is_not_the_committed_spec(work, evalsets):
    """--analysis X --committed-spec X matches (same SHA-256) but does not make the spec part
    present for any spec; only configs/b1/analysis_spec.json, tracked and unmodified, counts."""
    spec = {k: v for k, v in SPEC.items() if k != "h4"}
    summ = _ps(work, evalsets, spec, "--committed-spec", work / "spec.json")
    rec = summ["analysis_spec"]
    assert rec["matches_committed"] is True
    assert rec["committed_is_configs_b1"] is False and rec["registered"] is False
    assert SPEC_PART in summ["registered_complete"]["missing"]


def test_only_the_tracked_unmodified_configs_b1_spec_counts(work, evalsets, tmp_path, monkeypatch):
    """The committed path must be configs/b1/analysis_spec.json (ps.COMMITTED_SPEC),
    tracked by git (ls-files --error-unmatch) and unmodified against HEAD (diff --quiet)."""
    spec = {k: v for k, v in SPEC.items() if k != "h4"}
    committed = _committed_repo(tmp_path / "repo", spec)
    monkeypatch.setattr(ps, "COMMITTED_SPEC", committed)
    for extra in ((), ("--committed-spec", committed)):  # the default and the explicit path
        summ = _ps(work, evalsets, spec, *extra)
        rec = summ["analysis_spec"]
        assert rec["committed_is_configs_b1"] is True and rec["tracked_unmodified"] is True
        assert rec["registered"] is True
        assert SPEC_PART not in summ["registered_complete"]["missing"]
    # an uncommitted edit of the committed file, equal to --analysis
    edited = {**spec, "ci": "joint"}
    committed.write_text(json.dumps(edited))
    summ = _ps(work, evalsets, edited)
    rec = summ["analysis_spec"]
    assert rec["matches_committed"] is True and rec["tracked_unmodified"] is False
    assert rec["registered"] is False and SPEC_PART in summ["registered_complete"]["missing"]
    # a file at that path that git does not track
    untracked = tmp_path / "repo2" / "configs" / "b1" / "analysis_spec.json"
    _committed_repo(tmp_path / "repo2", {"other": 1})
    subprocess.run(["git", "-C", str(tmp_path / "repo2"), "rm", "-q", "--cached",
                    "configs/b1/analysis_spec.json"], check=True)  # fmt: skip
    untracked.write_text(json.dumps(spec))
    monkeypatch.setattr(ps, "COMMITTED_SPEC", untracked)
    summ = _ps(work, evalsets, spec)
    assert summ["analysis_spec"]["tracked_unmodified"] is False
    assert SPEC_PART in summ["registered_complete"]["missing"]
