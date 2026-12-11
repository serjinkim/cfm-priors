"""The trainer's side of the B1 curve contract, and the set design check, on CPU with small
family sets.

Contract: a cell may carry eval.curve_sets, an ordered list of family names scored at every
eval-curve point, and eval.curve_tasks, the tasks per set on the curve (absent: all). Without
curve_sets the trainer behaves as before. The final evaluation always scores every set in
eval.sets. The registered network outcome is the mean risk over the last three curve points
with the final point included, so with curve_sets the curve also gets a point at train_steps.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.pfns.evaluate import family_reference
from cpfn.pfns.train import curve_steps, train

REPO = Path(__file__).resolve().parents[1]
FAMS = ("I0.237", "I0.75", "D1_0.2", "V1e0.4")  # no W, M, S: no earlier sets needed
N = 40


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpfn_data")
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_evalsets.py"), str(root / "evalsets"),
         str(N), "--pool", "--families", ",".join(FAMS), "--allow-dirty"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return root


def _cfg(families=("I0.75", "D1_0.2"), train_steps=7, eval_every=3, label=False, sets=FAMS, **ev):
    task = {"setting": "family_mixture", "families": list(families), "weights": "uniform",
            "bank": list(FAMS)}  # fmt: skip
    if label:
        task["label_token"] = True
    return {
        "exp": "test",
        "run_name": "unit_curve",
        "task": task,
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {"task_budget": "online", "train_steps": train_steps, "batch_size": 8,
                     "learning_rate": 1e-3, "save_every_steps": 4, "keep_every_steps": 0,
                     "log_every_steps": 1, "eval_every_steps": eval_every,
                     "curriculum": {"points": {"start": 6, "end": 12, "inc": 2, "interval": 3}}},
        "eval": {"sets": [f"fam_{k}" for k in sets], "risk": "stratified", **ev},
    }  # fmt: skip


def _curve(run_dir):
    rows = [json.loads(x) for x in (Path(run_dir) / "eval_curve.jsonl").read_text().splitlines()]
    by_step = {}
    for r in rows:
        by_step.setdefault(r["step"], {})[r["evalset"]] = r
    return by_step


def _E(root, k):
    return np.load(root / "evalsets" / f"fam_{k}.npz")


def test_curve_steps():
    assert curve_steps(7, 3) == [3, 6]
    assert curve_steps(7, 3, final=True) == [3, 6, 7]
    assert curve_steps(9, 3, final=True) == [3, 6, 9]
    assert curve_steps(109_375, 2_500, final=True)[-3:] == [105_000, 107_500, 109_375]
    assert curve_steps(10, None) == []


def test_without_curve_sets_the_curve_is_unchanged(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run = train(_cfg(), 0, run_dir=tmp_path / "run", device="cpu")["run_dir"]
    curve = _curve(run)
    assert sorted(curve) == [3, 6]  # no extra point at train_steps
    for at in curve.values():
        assert set(at) == {f"fam_{k}" for k in FAMS} | {"stratified"}
        assert all("n_tasks" not in r for r in at.values())


def test_curve_sets_choose_the_curve_and_add_the_final_point(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg(curve_sets=["I0.75", "D1_0.2", "V1e0.4"])
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    curve = _curve(run)
    assert sorted(curve) == [3, 6, 7]
    for step, at in curve.items():
        assert set(at) == {"fam_I0.75", "fam_D1_0.2", "fam_V1e0.4", "stratified"}, step
        assert (run / "curve" / f"pred_fam_V1e0.4_step{step}.npy").exists()
        assert not (run / "curve" / f"pred_fam_I0.237_step{step}.npy").exists()
        st = at["stratified"]
        assert st["R_net"] == pytest.approx(
            0.5 * (at["fam_I0.75"]["R_net"] + at["fam_D1_0.2"]["R_net"])
        )
    summ = json.loads((run / "eval_summary.json").read_text())["eval"]
    assert set(summ) == {f"fam_{k}" for k in FAMS} | {"stratified"}  # all sets at the end
    for k in ("I0.75", "D1_0.2", "V1e0.4"):  # the final curve point is the final model
        assert curve[7][f"fam_{k}"]["R_net"] == pytest.approx(summ[f"fam_{k}"]["risk"], rel=1e-12)
        assert curve[7][f"fam_{k}"]["n_tasks"] == N


def test_curve_sets_accept_set_names_and_keep_their_order(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg(curve_sets=["fam_D1_0.2", "I0.75"])
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    rows = [json.loads(x) for x in (run / "eval_curve.jsonl").read_text().splitlines()]
    assert [r["evalset"] for r in rows if r["step"] == 3] == [
        "fam_D1_0.2",
        "fam_I0.75",
        "stratified",
    ]


def test_curve_tasks_score_the_first_tasks_of_each_set(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg(curve_sets=["I0.75", "D1_0.2", "I0.237"], curve_tasks=10)
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    curve = _curve(run)
    for step in (3, 6, 7):
        for k in ("I0.75", "D1_0.2", "I0.237"):
            E = _E(data_root, k)
            f = np.load(run / "curve" / f"pred_fam_{k}_step{step}.npy")
            r = curve[step][f"fam_{k}"]
            assert f.shape == (10,) and r["n_tasks"] == 10
            assert r["R_net"] == pytest.approx(np.mean((f - E["tau"][:10]) ** 2), rel=1e-12)
            fP = family_reference(E, ["I0.75", "D1_0.2"], [0.5, 0.5])[:10]
            assert r["R_bayes"] == pytest.approx(np.mean((fP - E["tau"][:10]) ** 2), rel=1e-12)
    assert np.load(run / "pred_fam_I0.75.npy").shape == (N,)  # the final evaluation: all tasks
    summ = json.loads((run / "eval_summary.json").read_text())["eval"]
    assert summ["fam_I0.75"]["n_tasks"] == N


def test_tail_keeps_curve_predictions_of_the_last_three_points_only(
    data_root, monkeypatch, tmp_path
):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg(train_steps=13, curve_sets=["I0.75", "D1_0.2"], curve_predictions="tail")
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    assert sorted(_curve(run)) == [3, 6, 9, 12, 13]  # risks at every point
    kept = sorted(
        int(p.stem.split("step")[1]) for p in (run / "curve").glob("pred_fam_I0.75_*.npy")
    )
    assert kept == [9, 12, 13]


@pytest.mark.parametrize(
    "change, match",
    [
        ({"curve_sets": ["I0.75"]}, "prior's families"),
        ({"curve_sets": ["I0.75", "D1_0.2", "W"]}, "eval.sets"),
        ({"curve_sets": ["I0.75", "D1_0.2", "nope"]}, "eval.sets"),
        ({"curve_sets": ["I0.75", "D1_0.2", "fam_I0.75"]}, "twice"),
        ({"curve_sets": "I0.75"}, "list"),
        ({"curve_sets": ["I0.75", "D1_0.2"], "curve_tasks": 0}, "curve_tasks"),
        ({"curve_sets": ["I0.75", "D1_0.2"], "curve_tasks": "10"}, "curve_tasks"),
        ({"curve_sets": ["I0.75", "D1_0.2"], "curve_tasks": True}, "curve_tasks"),
        ({"curve_sets": ["I0.75", "D1_0.2"], "curve_predictions": "some"}, "curve_predictions"),
        ({"curve_tasks": 10}, "curve_sets"),
        ({"curve_predictions": "tail"}, "curve_sets"),
    ],
)
def test_bad_curve_contracts_are_refused_before_anything_is_written(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        train(_cfg(**change), 0, run_dir=tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_curve_sets_need_at_least_three_curve_points(tmp_path):
    with pytest.raises(ValueError, match="eval_every_steps"):
        train(_cfg(eval_every=None, curve_sets=["I0.75", "D1_0.2"]), 0, run_dir=tmp_path / "a",
              device="cpu")  # fmt: skip
    with pytest.raises(ValueError, match="three"):
        train(_cfg(train_steps=5, curve_sets=["I0.75", "D1_0.2"]), 0, run_dir=tmp_path / "b",
              device="cpu")  # fmt: skip


def test_curve_sets_are_for_family_runs(tmp_path):
    cfg = _cfg(curve_sets=["S"])
    cfg["task"] = {"setting": "confounding", "spec": {}, "alpha": 0.5}
    cfg["eval"] = {"sets": ["conf_s00.1_strong"], "curve_sets": ["S"]}
    with pytest.raises(ValueError, match="family_mixture"):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")


# The task's design must be the design the sets were built with --------------------------------


def test_a_task_with_another_design_is_not_scored_on_the_pool_sets(
    data_root, monkeypatch, tmp_path
):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    cfg = _cfg()
    cfg["task"]["design"] = {"sig_Y": 2.0}  # same s and w for every family, other noise
    with pytest.raises(ValueError, match="design"):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")


def test_the_summary_names_its_bayes_reference(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run = Path(train(_cfg(train_steps=3), 0, run_dir=tmp_path / "a", device="cpu")["run_dir"])
    summ = json.loads((run / "eval_summary.json").read_text())["eval"]
    assert all(summ[f"fam_{k}"]["bayes_reference"] == "f_P" for k in FAMS)
    cfg = _cfg(train_steps=3, label=True, sets=("I0.75", "D1_0.2"))
    run = Path(train(cfg, 0, run_dir=tmp_path / "b", device="cpu")["run_dir"])
    summ = json.loads((run / "eval_summary.json").read_text())["eval"]
    assert summ["fam_I0.75"]["bayes_reference"] == "f_k"


# The trainer reads the pool manifest of the sets it scores -----------------------------------


def test_the_summary_records_the_pool_manifest(data_root, monkeypatch, tmp_path):
    monkeypatch.setenv("CPFN_DATA", str(data_root))
    run = Path(train(_cfg(train_steps=3), 0, run_dir=tmp_path / "a", device="cpu")["run_dir"])
    inputs = json.loads((run / "eval_summary.json").read_text())["inputs"]["pool_manifest"]
    man = json.loads((data_root / "evalsets" / "pool_manifest.json").read_text())
    assert inputs["git"] == man["git"] and inputs["problems"] == []
    assert inputs["sets"] == [f"fam_{k}" for k in FAMS]


def test_a_b1_run_records_a_dirty_pool_manifest_without_refusing(data_root, monkeypatch, tmp_path):
    man = json.loads((data_root / "evalsets" / "pool_manifest.json").read_text())
    dirty = tmp_path / "data"
    (dirty / "evalsets").mkdir(parents=True)
    for e in man["sets"]:
        (dirty / "evalsets" / e["file"]).symlink_to(data_root / "evalsets" / e["file"])
    man["git"] = {"commit": "abc", "dirty": True, "allow_dirty": True}
    for b in man.get("builds", []):  # a merged manifest is checked build by build
        b["git"] = man["git"]
    (dirty / "evalsets" / "pool_manifest.json").write_text(json.dumps(man))
    monkeypatch.setenv("CPFN_DATA", str(dirty))
    cfg = _cfg(train_steps=3)
    cfg["exp"] = "b1"
    run = Path(train(cfg, 0, run_dir=tmp_path / "run", device="cpu")["run_dir"])
    inputs = json.loads((run / "eval_summary.json").read_text())["inputs"]["pool_manifest"]
    assert inputs["clean"] is False and inputs["git"] == man["git"]
