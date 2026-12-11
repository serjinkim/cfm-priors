"""scripts/prior_summary.py: run checks and the registered pipeline.

Every run that enters B1's analysis must be a B1 run of the design, trained by one version of
the training code:
- resolved_task.json, meta.json, config.json and eval_summary.json are required;
- the config is the B1 cell for its prior (exp b1, run_name, the task: families, uniform
  weights, the design's bank, no label token; the gate cell's model and training), and its
  resolved task is the one that task resolves to; a resumed config changes only what a resume
  may change;
- meta.json names the run's seed and run_name; eval_summary's steps_done is S;
- no training segment ran from a dirty tree, and all segments of all runs ran the same training
  code (src/ and scripts/train.py); the input commits are recorded (--allow-dirty accepts both);
- every eval set's DesignSpec (design_json) is the run's;
- the two priors of a pair have the registered seed list, else the pair is skipped and listed;
- the script refuses a dirty tree unless --allow-dirty, which it records.
The network outcome is the mean over the last three curve points, read from the curve
predictions of the cell's curve sets; rule 1.4 is reported per run on its own sets and the
stratified risk, with a sensitivity analysis that removes the unstable runs and any pair left
without a stable run in one of its priors.
"""

import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import b1_design, bayes_map
from cpfn.pfns.tasks import build_task
from cpfn.priors.families import mix_experts
from cpfn.utils import run_meta

REPO = Path(__file__).resolve().parents[1]
FAMS = ("S", "V2e0.4", "D1_0.2", "I0.237")
SEEDS = (0, 1, 2)
S_BUDGET = b1_design.step_budget()
EVERY = 2500
CURVE_STEPS = [S_BUDGET - S_BUDGET % EVERY - EVERY * i for i in range(7, -1, -1)]
PAIRS = [(["S"], "D1_0.2"), (["S"], "I0.237"), (["S", "D1_0.2"], "I0.237")]
# The spec pins the network outcome and the seed mode
PINS = {"network_outcome": {"kind": "tail3", "final_on_curve": False}, "seed_mode": "shared"}


def _load_script():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "prior_summary", REPO / "scripts" / "prior_summary.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = _load_script()


def _run(*args):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True)  # fmt: skip


@pytest.fixture(scope="module")
def evalsets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "earlier", 60)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", root / "evalsets", 60, "--pool", "--allow-dirty", "--families",
             ",".join(FAMS), "--earlier-dir", root / "earlier")  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root / "evalsets"


def _design():
    pairs = [{"S": S, "j": j, "Pp": S + [j], "K": len(S)} for S, j in PAIRS]
    priors = sorted({tuple(p["S"]) for p in pairs} | {tuple(p["Pp"]) for p in pairs}, key=len)
    return {"bank": list(FAMS), "pairs": pairs, "priors": [list(p) for p in priors],
            "n_priors": len(priors), "rng": {"tag": 0, "seed": 0}}  # fmt: skip


def _cell(prior):
    gate = json.loads((REPO / "configs" / "run0" / "k1_strong_L8.json").read_text())
    curve = sorted(set(prior) | {j for S, j in PAIRS if S == prior} | {"S", "D1_0.2"})
    return {
        "exp": "b1",
        "run_name": "b1/" + "+".join(prior),
        "_comment": "test cell",
        "task": {
            "setting": "family_mixture",
            "families": list(prior),
            "weights": "uniform",
            "bank": list(FAMS),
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
            "sets": [f"fam_{k}" for k in FAMS],
            "risk": "stratified",
            "curve_sets": [f"fam_{k}" for k in curve],
        },
    }


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], np.full(len(prior), 1 / len(prior)))[
        "f"
    ]


def write_runs(root, evalsets, design, unstable=(), final_on_curve=False):
    sets, pool, man = bayes_map.load_sets(evalsets, families=list(FAMS))
    sha = {e["family"]: e["sha256"] for e in man["sets"]}
    head = run_meta.git_state()[0]
    rng = np.random.default_rng(0)
    steps = CURVE_STEPS + [S_BUDGET] if final_on_curve else CURVE_STEPS  # the curve contract
    for prior in design["priors"]:
        cfg = _cell(prior)
        for s in SEEDS:
            rd = root / "+".join(prior) / f"seed{s}"
            (rd / "curve").mkdir(parents=True)
            (rd / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
            (rd / "resolved_task.json").write_text(json.dumps(build_task(cfg["task"]).resolved()))
            (rd / "meta.json").write_text(json.dumps({
                "exp": "b1", "run_name": cfg["run_name"], "seed": s, "git_hash": head,
                "git_dirty": False, "git_status": [], "device": "cuda",
                "device_name": "NVIDIA L40S"}))  # fmt: skip
            ev, lines = {}, []
            bad = ("+".join(prior), s) in unstable
            for k in FAMS:
                f = _fP(sets[k], pool, prior)
                np.save(rd / f"pred_fam_{k}.npy", f + 0.05 * rng.normal(size=60))
                ev[f"fam_{k}"] = {"evalset_sha256": sha[k], "ratio_P": 2.0 if bad else 1.05}
                if f"fam_{k}" in cfg["eval"]["curve_sets"]:
                    for st in steps:
                        np.save(rd / "curve" / f"pred_fam_{k}_step{st}.npy",
                                f + 0.05 * rng.normal(size=60))  # fmt: skip
                        lines.append({"step": st, "evalset": f"fam_{k}", "evalset_sha256": sha[k],
                                      "ratio": 1.05})  # fmt: skip
            for st in steps:
                lines.append({"step": st, "evalset": "stratified", "ratio": 1.05})
            ev["stratified"] = {"ratio": 2.0 if bad else 1.05}
            (rd / "eval_curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            (rd / "eval_summary.json").write_text(json.dumps({"steps_done": S_BUDGET, "eval": ev}))
    return sets, pool


@pytest.fixture(scope="module")
def pristine(tmp_path_factory, evalsets):
    root = tmp_path_factory.mktemp("b1")
    design = _design()
    (root / "design.json").write_text(json.dumps(design))
    write_runs(root / "runs", evalsets, design)
    return root


@pytest.fixture
def work(tmp_path, pristine):
    shutil.copytree(pristine, tmp_path / "w")
    return tmp_path / "w"


def _main(work, evalsets, *extra, allow_dirty=True):
    # this file's tree has three seeds per prior, named by --seeds: the run checks do not depend
    # on the seed count, and --seeds defaults to B1's registered four
    # (tests/test_b2_h4_and_family_term.py runs them). A --seeds in extra comes later and wins.
    argv = ["--runs", str(work / "runs"), "--design", str(work / "design.json"), "--evalsets",
            str(evalsets), "--n-boot", "40", "--out", str(work / "out"),
            "--seeds", ",".join(map(str, SEEDS)), *map(str, extra)]  # fmt: skip
    if allow_dirty:
        argv.append("--allow-dirty")
    ps.main(argv)
    return json.loads((work / "out" / "prior_summary.json").read_text())


def _refused(work, evalsets, match, *extra):
    with pytest.raises(SystemExit) as e:
        _main(work, evalsets, *extra)
    assert e.value.code not in (0, None) and match in str(e.value.code), e.value.code


def _edit(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


# End to end ----------------------------------------------------------------------------------


@pytest.mark.git
def test_end_to_end_tail_outcome_provenance_and_joint(work, evalsets):
    summ = _main(work, evalsets)
    assert len(summ["pairs"]) == 3 and summ["skipped"] == []
    head = run_meta.git_state()[0]
    assert summ["inputs"]["training_commits"] == [head] and summ["inputs"]["n_runs"] == 12
    assert summ["git"]["allow_dirty"] is True
    assert summ["network_outcome"] == {"kind": "tail3", "steps": CURVE_STEPS[-3:], "spec": None}
    assert summ["seeds"] == list(SEEDS)
    p0 = summ["pairs"][0]
    assert p0["seeds"] == {"P": list(SEEDS), "Pp": list(SEEDS)}
    assert set(p0["outcomes"]) == {"primary", "descriptive", "exploratory"}
    # E_j by hand from the curve predictions of the last three points
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(FAMS))
    tau = sets["D1_0.2"]["tau"]
    tail = np.stack([np.stack([np.load(work / "runs" / "S+D1_0.2" / f"seed{s}" / "curve" /
                                       f"pred_fam_D1_0.2_step{st}.npy") for st in CURVE_STEPS[-3:]])
                     for s in SEEDS])  # fmt: skip
    want = np.mean((tail - tau) ** 2) - np.mean(
        (_fP(sets["D1_0.2"], pool, ["S", "D1_0.2"]) - tau) ** 2
    )
    assert p0["Qj"]["G_Pp"] == pytest.approx(want, rel=1e-10)
    assert summ["stability"]["unstable"] == []
    assert len(summ["stability"]["runs"]) == 12
    J = summ["joint"]
    assert J["n_boot"] == 40 and J["seeds"] == list(SEEDS) and J["seed_mode"] == "shared"
    assert J["families"] == ["D1_0.2", "I0.237", "S"]
    assert J["analysis_set"] == "design pairs" and len(J["pairs"]) == 3
    assert (
        "G_Pp" in J["pairs"][0]["ci"]["Qj"] and "G_Pp" in J["pairs"][0]["ci_seed_corrected"]["Qj"]
    )
    assert "confirmatory" not in summ  # no registered analysis spec given
    with open(work / "out" / "pairs.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and {"G_P", "G_Pp", "gap_over_unit", "G_Pp_over_unit"} <= set(rows[0])


def test_final_outcome_reads_the_final_predictions(work, evalsets):
    summ = _main(work, evalsets, "--outcome", "final")
    assert summ["network_outcome"] == {"kind": "final", "steps": None, "spec": None}
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(FAMS))
    tau = sets["D1_0.2"]["tau"]
    fin = np.stack([np.load(work / "runs" / "S+D1_0.2" / f"seed{s}" / "pred_fam_D1_0.2.npy")
                    for s in SEEDS])  # fmt: skip
    want = np.mean((fin - tau) ** 2) - np.mean(
        (_fP(sets["D1_0.2"], pool, ["S", "D1_0.2"]) - tau) ** 2
    )
    assert summ["pairs"][0]["Qj"]["G_Pp"] == pytest.approx(want, rel=1e-10)


def test_registered_analysis_h2_h3_and_holm(work, evalsets):
    spec = {
        "h2": {
            "measures": ["Pp", "Qj", "S"],
            "margin": 0.1,
            "combine": "iut",
            "confirmatory": True,
        },
        "h3": {
            "outcome": "Qj.G_Pp_over_unit",
            "covariates": ["K"],
            "coefficient": "K",
            "side": "greater",
            # this design has no singleton priors {D1_0.2}, {I0.237}; the singleton term is
            # tested in tests/test_b2_h4_and_family_term.py
            "family_term": "none",
        },
        "h4": {"confirmatory": False},
        "ci": "joint",
        **PINS,
    }
    (work / "spec.json").write_text(json.dumps(spec))
    rows = [{"S": "+".join(S), "j": j, "dB_Pp_hi": "0.0001" if j == "D1_0.2" else "1.0",
             "R_Pp_fPp": "1.0"} for S, j in PAIRS]  # fmt: skip
    with open(work / "ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = _main(work, evalsets, "--analysis", work / "spec.json", "--b0-ci", work / "ci.csv")
    c = summ["confirmatory"]
    assert c["h2"]["near_pairs"] == [["S", "D1_0.2"]]
    assert set(c["h2"]["by_measure"]) == {"Pp", "Qj", "S"}
    assert c["h2"]["p"] == max(m["p"] for m in c["h2"]["by_measure"].values())
    assert set(c["holm"]) == {"H2", "H3"}  # H4 is not confirmatory here
    h3 = c["h3"]
    assert h3["outcome"] == "Qj.G_Pp_over_unit" and h3["side"] == "greater"
    assert 0 < h3["p"] <= 1 and h3["p"] == h3["fit"]["p_greater"]["K"]
    assert "cluster" in h3 and c["holm"]["H3"]["p"] == h3["p"]
    # H2 needs B0's CIs
    with pytest.raises(SystemExit) as e:
        _main(work, evalsets, "--analysis", work / "spec.json")
    assert "--b0-ci" in str(e.value.code)


def test_unstable_runs_are_reported_with_a_sensitivity_analysis(tmp_path, evalsets):
    # rule 1.4: the sensitivity analysis removes every unstable run; the prior keeps its stable
    # seeds, so no pair is lost here
    design = _design()
    (tmp_path / "design.json").write_text(json.dumps(design))
    write_runs(tmp_path / "runs", evalsets, design, unstable={("S+I0.237", 1)})
    summ = _main(tmp_path, evalsets)
    assert [u["run"] for u in summ["stability"]["unstable"]] == ["S+I0.237/seed1"]
    assert len(summ["pairs"]) == 3  # reported, never dropped
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_runs"] == ["S+I0.237/seed1"]
    assert sens["excluded_pairs"] == []
    assert sens["joint"]["seed_groups"] == {"seeds": 3, "S+I0.237": 2}
    assert len(sens["joint"]["pairs"]) == 3
    # the pair (S, I0.237) is read from S+I0.237's seeds 0 and 2 in the sensitivity analysis
    sets, pool, _ = bayes_map.load_sets(evalsets, families=list(FAMS))
    tau = sets["I0.237"]["tau"]
    rd = tmp_path / "runs" / "S+I0.237"
    tail = summ["network_outcome"]["steps"]
    risk = np.mean([np.mean((np.load(rd / f"seed{s}" / "curve" / f"pred_fam_I0.237_step{st}.npy")
                             - tau) ** 2) for s in (0, 2) for st in tail])  # fmt: skip
    want = risk - np.mean((_fP(sets["I0.237"], pool, ["S", "I0.237"]) - tau) ** 2)
    got = next(p for p in sens["joint"]["pairs"] if p["S"] == ["S"] and p["j"] == "I0.237")
    assert got["point"]["Qj"]["G_Pp"] == pytest.approx(want, rel=1e-10)


def test_a_prior_without_a_stable_run_loses_its_pairs_in_the_sensitivity(tmp_path, evalsets):
    design = _design()
    (tmp_path / "design.json").write_text(json.dumps(design))
    write_runs(tmp_path / "runs", evalsets, design,
               unstable={("S+I0.237", s) for s in SEEDS})  # fmt: skip
    summ = _main(tmp_path, evalsets)
    assert len(summ["pairs"]) == 3
    sens = summ["sensitivity_excluding_unstable"]
    assert sens["excluded_runs"] == [f"S+I0.237/seed{s}" for s in SEEDS]
    assert sens["excluded_pairs"] == [["S", "I0.237"]]
    assert len(sens["joint"]["pairs"]) == 2


# Refusals -----------------------------------------------------------------------------------


def test_missing_resolved_task_is_refused(work, evalsets):
    (work / "runs" / "S" / "seed0" / "resolved_task.json").unlink()
    _refused(work, evalsets, "no resolved_task.json")


def test_missing_meta_is_refused(work, evalsets):
    (work / "runs" / "S" / "seed1" / "meta.json").unlink()
    _refused(work, evalsets, "no meta.json")


def test_wrong_run_name_is_refused(work, evalsets):
    _edit(work / "runs" / "S" / "seed0" / "meta.json", lambda d: d.update(run_name="b1/W"))
    _refused(work, evalsets, "run_name 'b1/S' (config) / 'b1/W' (meta.json)")


def test_wrong_seed_is_refused(work, evalsets):
    _edit(work / "runs" / "S" / "seed2" / "meta.json", lambda d: d.update(seed=7))
    _refused(work, evalsets, "meta.json names seed 7, not 2")


def test_steps_done_other_than_S_is_refused(work, evalsets):
    _edit(work / "runs" / "S" / "seed0" / "eval_summary.json",
          lambda d: d.update(steps_done=S_BUDGET + 5000))  # fmt: skip
    _refused(work, evalsets, f"steps_done {S_BUDGET + 5000} is not B1's S")


@pytest.mark.parametrize("change", [{"label_token": True}, {"weights": [0.25, 0.75]}])
def test_another_task_under_a_b1_name_is_refused(work, evalsets, change):
    rd = work / "runs" / "S+D1_0.2" / "seed0"
    cfg = json.loads((rd / "config.json").read_text())
    cfg["task"].update(change)
    (rd / "config.json").write_text(json.dumps(cfg))
    (rd / "resolved_task.json").write_text(json.dumps(build_task(cfg["task"]).resolved()))
    _refused(work, evalsets, "task is not B1's task for b1/S+D1_0.2")


def test_a_resolved_task_that_differs_from_the_config_is_refused(work, evalsets):
    _edit(work / "runs" / "S" / "seed0" / "resolved_task.json", lambda d: d.update(rng_tag=999))
    _refused(work, evalsets, "resolved_task.json differs from the task its config resolves to")


def test_a_resume_that_changed_the_model_is_refused(work, evalsets):
    rd = work / "runs" / "S" / "seed0"
    cfg = json.loads((rd / "config.json").read_text())
    cfg["model"]["n_layer"] = 4
    (rd / "config.resume1.json").write_text(json.dumps(cfg))
    _refused(work, evalsets, "config.resume1.json differs from config.json in model.n_layer")


def _strict(work, evalsets, match, monkeypatch):
    """Without --allow-dirty, from a checkout that git reports clean: the runs are refused."""
    head = run_meta.git_state()[0]
    monkeypatch.setattr(ps.run_meta, "git_state", lambda: (head, []))
    with pytest.raises(SystemExit) as e:
        _main(work, evalsets, allow_dirty=False)
    assert e.value.code not in (0, None) and match in str(e.value.code), e.value.code


@pytest.mark.git
def test_mixed_training_code_is_refused_unless_allow_dirty(work, evalsets, monkeypatch):
    def resume(d):
        d["resumes"] = [{**{k: d[k] for k in ("git_dirty", "git_status", "device")},
                         "git_hash": "0" * 40}]  # fmt: skip

    _edit(work / "runs" / "S" / "seed0" / "meta.json", resume)
    summ = _main(work, evalsets)  # --allow-dirty accepts the runs
    assert len(summ["pairs"]) == 3 and summ["skipped"] == []
    _strict(work, evalsets, "cannot verify the training code of commit", monkeypatch)


def test_a_dirty_segment_is_refused_unless_allow_dirty(work, evalsets, monkeypatch):
    _edit(work / "runs" / "S" / "seed0" / "meta.json", lambda d: d.update(git_dirty=True))
    summ = _main(work, evalsets)  # --allow-dirty accepts the runs
    assert len(summ["pairs"]) == 3 and summ["skipped"] == []
    _strict(work, evalsets, "a training segment ran from a dirty tree", monkeypatch)


def test_a_set_built_with_another_design_is_refused(work, evalsets, monkeypatch):
    real = ps.set_designs

    def other(evalsets_dir, man, fams):
        out = real(evalsets_dir, man, fams)
        out["D1_0.2"] = {**out["D1_0.2"], "sig_Y": 2 * out["D1_0.2"]["sig_Y"]}
        return out

    monkeypatch.setattr(ps, "set_designs", other)
    _refused(work, evalsets, "the set of D1_0.2 was built with another DesignSpec")


def test_a_missing_tail_point_is_refused(work, evalsets):
    rd = work / "runs" / "S" / "seed0"
    rows = [json.loads(x) for x in (rd / "eval_curve.jsonl").read_text().splitlines()]
    rows = [r for r in rows if not (r["evalset"] == "fam_I0.237" and r["step"] >= CURVE_STEPS[-2])]
    (rd / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _refused(work, evalsets, "the curve of fam_I0.237: the last curve point")


def test_another_set_version_is_refused(work, evalsets):
    _edit(work / "runs" / "S" / "seed0" / "eval_summary.json",
          lambda d: d["eval"]["fam_S"].update(evalset_sha256="0" * 64))  # fmt: skip
    _refused(work, evalsets, "fam_S SHA-256 000000000000 differs from the manifest")


def test_seed_lists_that_differ_skip_the_pair(work, evalsets):
    shutil.rmtree(work / "runs" / "S+I0.237" / "seed2")
    summ = _main(work, evalsets)
    assert len(summ["pairs"]) == 2
    (sk,) = summ["skipped"]
    assert (
        sk["S"] == ["S"]
        and sk["j"] == "I0.237"
        and "has seeds [0, 1], not the registered seeds [0, 1, 2]" in sk["why"]
    )


def test_a_dirty_tree_is_refused_unless_allowed(work, evalsets, monkeypatch):
    head = run_meta.git_state()[0]
    monkeypatch.setattr(ps.run_meta, "git_state", lambda: (head, [" M src/x.py"]))
    with pytest.raises(SystemExit) as e:
        _main(work, evalsets, allow_dirty=False)
    assert "--allow-dirty" in str(e.value.code)
    summ = _main(work, evalsets)
    assert summ["git"] == {"commit": head, "dirty": True, "allow_dirty": True}


def test_training_code_same(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True,
                              text=True).stdout.strip()  # fmt: skip

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "docs" / "n.md").write_text("a\n")
    git("add", "-A")
    git("commit", "-qm", "one")
    h1 = git("rev-parse", "HEAD")
    (tmp_path / "docs" / "n.md").write_text("b\n")
    git("commit", "-qam", "docs")
    h2 = git("rev-parse", "HEAD")
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    git("commit", "-qam", "code")
    h3 = git("rev-parse", "HEAD")
    assert ps.training_code_same(h1, h1, repo=tmp_path)
    assert ps.training_code_same(h1, h2, repo=tmp_path)
    assert not ps.training_code_same(h2, h3, repo=tmp_path)
    assert ps.training_code_same(h1, "f" * 40, repo=tmp_path) is None  # cannot be verified


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (
            {
                "h3": {
                    "outcome": "Qj.G_Pp",
                    "covariates": ["K"],
                    "coefficient": "K",
                    "side": "greater",
                },
                **PINS,
            },
            "ci",
        ),
        ({"ci": "joint", "h2": {"measures": ["Pp"], "margin": 0.1}, **PINS}, "h2.combine"),
        (
            {"ci": "joint", "h3": {"outcome": "Qj.G_Pp", "covariates": ["K"]}, **PINS},
            "h3.coefficient",
        ),
        ({"ci": "both", **PINS}, "ci"),
        ({"ci": "joint", "seed_mode": "shared"}, "network_outcome"),
        ({"ci": "joint", "network_outcome": PINS["network_outcome"]}, "seed_mode"),
        ({"ci": "joint", **PINS, "network_outcome": {"kind": "tail3"}}, "final_on_curve"),
        ({"ci": "joint", **PINS, "network_outcome": {"kind": "last"}}, "network_outcome.kind"),
        ({"ci": "joint", **PINS, "seed_mode": "pooled"}, "seed_mode"),
    ],
)
def test_an_incomplete_analysis_spec_is_refused(work, evalsets, spec, match):
    (work / "spec.json").write_text(json.dumps(spec))
    (work / "ci.csv").write_text("S,j,dB_Pp_hi,R_Pp_fPp\n")
    with pytest.raises(SystemExit) as e:
        _main(work, evalsets, "--analysis", work / "spec.json", "--b0-ci", work / "ci.csv")
    assert "analysis spec" in str(e.value.code) and match in str(e.value.code), e.value.code


def test_h2_without_near_pairs_is_not_tested(work, evalsets):
    spec = {
        "ci": "joint",
        "h2": {"measures": ["Qj"], "margin": 0.1, "combine": "iut", "confirmatory": True},
        **PINS,
    }
    (work / "spec.json").write_text(json.dumps(spec))
    rows = ["S,j,dB_Pp_hi,R_Pp_fPp"] + [f"{'+'.join(S)},{j},1.0,1.0" for S, j in PAIRS]
    (work / "ci.csv").write_text("\n".join(rows) + "\n")
    summ = _main(work, evalsets, "--analysis", work / "spec.json", "--b0-ci", work / "ci.csv")
    h2 = summ["confirmatory"]["h2"]
    assert h2["near_pairs"] == [] and h2["p"] == 1.0 and "no near pair" in h2["note"]
    assert summ["confirmatory"]["holm"]["H2"]["p_holm"] == 1.0


# Seed lists, spec pins, the final step, named contrasts -----------------------------------------


def test_the_seed_list_is_compared_as_a_set(work, evalsets):
    summ = _main(work, evalsets, "--seeds", "2,0,1")
    assert len(summ["pairs"]) == 3 and summ["skipped"] == []
    assert summ["seeds"] == [0, 1, 2]
    _refused(work, evalsets, "--seeds lists seed 0 twice", "--seeds", "0,0,1")


def _near_ci(work):
    rows = ["S,j,dB_Pp_hi,R_Pp_fPp"] + [f"{'+'.join(S)},{j},1.0,1.0" for S, j in PAIRS]
    (work / "ci.csv").write_text("\n".join(rows) + "\n")


def test_the_spec_pins_the_network_outcome_and_the_seed_mode(work, evalsets):
    spec = {
        "ci": "joint",
        "h2": {"measures": ["Qj"], "margin": 0.1, "combine": "iut", "confirmatory": True},
        **PINS,
    }
    (work / "spec.json").write_text(json.dumps(spec))
    _near_ci(work)
    args = ("--analysis", work / "spec.json", "--b0-ci", work / "ci.csv")
    _refused(work, evalsets, "--outcome final differs from the spec's network_outcome tail3",
             *args, "--outcome", "final")  # fmt: skip
    _refused(work, evalsets, "--seed-mode independent differs from the spec's seed_mode shared",
             *args, "--seed-mode", "independent")  # fmt: skip
    summ = _main(work, evalsets, *args)
    assert summ["network_outcome"]["spec"] == PINS["network_outcome"]
    assert summ["joint"]["seed_mode"] == "shared"


def test_final_on_curve_requires_the_final_step_in_the_tail(work, tmp_path, evalsets):
    spec = {"ci": "joint", "h2": {"measures": ["Qj"], "margin": 0.1, "combine": "iut",
             "confirmatory": True}, **PINS,
            "network_outcome": {"kind": "tail3", "final_on_curve": True}}  # fmt: skip
    (work / "spec.json").write_text(json.dumps(spec))
    _near_ci(work)
    args = ("--analysis", work / "spec.json", "--b0-ci", work / "ci.csv")
    _refused(work, evalsets, f"the final step {S_BUDGET} is not a curve point", *args)
    w2 = tmp_path / "w2"
    design = _design()
    w2.mkdir()
    (w2 / "design.json").write_text(json.dumps(design))
    write_runs(w2 / "runs", evalsets, design, final_on_curve=True)
    (w2 / "spec.json").write_text(json.dumps(spec))
    _near_ci(w2)
    summ = _main(w2, evalsets, "--analysis", w2 / "spec.json", "--b0-ci", w2 / "ci.csv")
    assert summ["network_outcome"]["steps"] == [CURVE_STEPS[-2], CURVE_STEPS[-1], S_BUDGET]


def test_named_contrasts_from_the_spec(work, evalsets):
    spec = {"ci": "joint", **PINS, "contrasts": [
        {"name": "D1 vs I0.237 added to S", "a": {"S": ["S"], "j": "D1_0.2"},
         "b": {"S": ["S"], "j": "I0.237"}, "outcome": "Qj.gap_over_unit"}]}  # fmt: skip
    (work / "spec.json").write_text(json.dumps(spec))
    summ = _main(work, evalsets, "--analysis", work / "spec.json")
    (c,) = summ["confirmatory"]["contrasts"]
    assert c["name"] == "D1 vs I0.237 added to S" and c["a"] == ["S", "D1_0.2"]
    assert c["role"] == "named contrast; not in the Holm family"
    assert "H_D1 vs I0.237 added to S" not in summ["confirmatory"]["holm"]
    spec["contrasts"][0]["b"] = {"S": ["W"], "j": "S"}
    (work / "spec.json").write_text(json.dumps(spec))
    _refused(work, evalsets, "contrast 'D1 vs I0.237 added to S': W + S is not in the analysed "
             "pairs", "--analysis", work / "spec.json")  # fmt: skip
    del spec["contrasts"][0]["outcome"]
    (work / "spec.json").write_text(json.dumps(spec))
    _refused(work, evalsets, "contrasts[0].outcome missing", "--analysis", work / "spec.json")
