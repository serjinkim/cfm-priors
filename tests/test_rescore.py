"""scripts/rescore.py and cpfn.eval.rescore.

Saved snapshots are scored on other eval sets. Use: the K = 1 gate
cell (run0_k1_strong_L8, step 110,000) and the pilot runs, trained before the family
sets existed, scored on them as B1's reference points. The tests pin:
1. a snapshot (model_<step>.pt, or the final model in state.pt) is scored on family sets;
2. a family set with the same tasks as an earlier set (pool_manifest same_tasks_as: W, M, S)
   reuses the run's saved predictions on the earlier set at that step, which equal a fresh
   scoring exactly; other sets are scored;
3. outputs go under the given root (default $CPFN_DATA/rescore), never into the run's folder:
   nothing is created there, and a destination inside the run's runs root is refused;
4. an earlier task (CausalLinear) maps to its family prior (W, S, weights 1 - alpha, alpha),
   whose Bayes estimator gives each set's ratio and the stratified ratio;
5. the script end to end;
6. the reuse guard: saved predictions are reused only when the run
   scored the very earlier set the manifest records. A changed SHA-256 on either side
   (the run's eval_summary.json or eval_curve.jsonl, or the manifest's same_tasks_as), or
   an inequality flag in the manifest, means a fresh scoring; a family set whose own
   SHA-256 differs from the manifest is refused.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cpfn.eval import rescore
from cpfn.pfns.evaluate import family_reference
from cpfn.pfns.train import train

REPO = Path(__file__).resolve().parents[1]
N = 48


def _run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True,
                          text=True, env=env)  # fmt: skip


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    """An earlier data root (conf_* sets, a CausalLinear run scored on them) and a new one
    (family sets W, S, D1_0.2 with the earlier sets' tasks for W and S)."""
    old, new = tmp_path_factory.mktemp("old_root"), tmp_path_factory.mktemp("new_root")
    r = _run(REPO / "scripts" / "make_evalsets.py", old / "evalsets", N)
    assert r.returncode == 0, r.stderr
    r = _run(REPO / "scripts" / "make_evalsets.py", new / "evalsets", N, "--pool", "--allow-dirty", "--families",
             "W,S,D1_0.2", "--earlier-dir", old / "evalsets")  # fmt: skip
    assert r.returncode == 0, r.stderr
    cfg = {
        "exp": "test",
        "run_name": "pilot_like",
        "task": {"setting": "confounding", "spec": {}, "alpha": 0.05},
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {"task_budget": "online", "train_steps": 8, "batch_size": 8,
                     "learning_rate": 1e-3, "save_every_steps": 4, "keep_every_steps": 4,
                     "eval_every_steps": 4, "log_every_steps": 1,
                     "curriculum": {"points": {"start": 6, "end": 12, "inc": 2, "interval": 3}}},
        "eval": {"sets": ["conf_s00.1_strong", "conf_s00.1_weak"], "alpha": 0.05},
    }  # fmt: skip
    mp = pytest.MonkeyPatch()
    mp.setenv("CPFN_DATA", str(old))
    run_dir = Path(train(cfg, 0, device="cpu")["run_dir"])
    mp.undo()
    return {"old": old, "new": new, "run": run_dir}


def _files(d):
    return sorted(str(p.relative_to(d)) for p in Path(d).rglob("*"))


@pytest.mark.parametrize("step", [4, None])  # a curve point and its snapshot; the final model
def test_rescore_reuses_equal_tasks_and_scores_the_rest(roots, step, tmp_path):
    run = roots["run"]
    before = _files(run)
    sets = ["fam_W", "fam_S", "fam_D1_0.2"]
    out = rescore.rescore(run, sets, step=step, evalsets_dir=roots["new"] / "evalsets",
                          out_root=tmp_path / "rescore", device="cpu")  # fmt: skip
    k = 4 if step == 4 else 8
    where = tmp_path / "rescore" / "pilot_like" / "seed0" / f"step{k}"
    assert out["dir"] == str(where) and (where / "rescore.json").exists()
    assert _files(run) == before  # nothing written into the run's folder
    assert out["sets"]["fam_W"]["reused_from"].endswith(
        "pred_conf_s00.1_weak.npy" if step is None else f"pred_conf_s00.1_weak_step{k}.npy"
    )
    assert out["sets"]["fam_S"]["reused_from"] is not None
    assert out["sets"]["fam_D1_0.2"]["reused_from"] is None
    fresh = rescore.rescore(run, sets, step=step, evalsets_dir=roots["new"] / "evalsets",
                            out_root=tmp_path / "fresh", device="cpu", reuse=False)  # fmt: skip
    for name in sets:
        a = np.load(where / f"pred_{name}.npy")
        b = np.load(Path(fresh["dir"]) / f"pred_{name}.npy")
        np.testing.assert_array_equal(a, b)
    assert out["step"] == k and out["prior"] == {"families": ["W", "S"], "weights": [0.95, 0.05]}
    E = np.load(roots["new"] / "evalsets" / "fam_S.npz")
    fS = np.load(where / "pred_fam_S.npy")
    r_net = np.mean((fS - E["tau"]) ** 2)
    r_b = np.mean((family_reference(E, ["W", "S"], [0.95, 0.05]) - E["tau"]) ** 2)
    s = out["sets"]["fam_S"]
    assert s["R_net"] == pytest.approx(r_net, rel=1e-12)
    assert s["R_bayes_P"] == pytest.approx(r_b, rel=1e-12)
    st = out["stratified"]
    w = {"fam_W": 0.95, "fam_S": 0.05}
    assert st["R_net"] == pytest.approx(sum(v * out["sets"][n]["R_net"] for n, v in w.items()))
    assert st["ratio"] == pytest.approx(st["R_net"] / st["R_bayes"])


def test_a_destination_inside_the_runs_root_is_refused(roots):
    run = roots["run"]
    for bad in (run, run.parent, run.parents[1]):
        with pytest.raises(ValueError, match="runs root"):
            rescore.rescore(run, ["fam_W"], evalsets_dir=roots["new"] / "evalsets", out_root=bad,
                            device="cpu")  # fmt: skip


def test_a_missing_snapshot_is_an_error(roots, tmp_path):
    with pytest.raises(FileNotFoundError, match="step 6"):
        rescore.rescore(roots["run"], ["fam_W"], step=6, evalsets_dir=roots["new"] / "evalsets",
                        out_root=tmp_path, device="cpu")  # fmt: skip


@pytest.mark.parametrize(
    "task, prior",
    [
        ({"setting": "confounding", "spec": {"s0": 0.1, "s1": 1.0}, "alpha": 0.05},
         {"families": ["W", "S"], "weights": [0.95, 0.05]}),
        ({"setting": "confounding", "spec": {"s0": 0.1, "s1": 1.0}, "alpha": 1.0},
         {"families": ["S"], "weights": [1.0]}),
        ({"setting": "confounding", "spec": {"s0": 0.5, "s1": 1.0}, "alpha": 0.0},
         {"families": ["M"], "weights": [1.0]}),
        ({"setting": "family_mixture", "families": [{"name": "S"}, {"name": "D1_0.2"}],
          "weights": [0.5, 0.5]}, {"families": ["S", "D1_0.2"], "weights": [0.5, 0.5]}),
    ],
)  # fmt: skip
def test_family_prior_of_a_run(task, prior):
    from cpfn.pfns.tasks import build_task

    if task["setting"] == "confounding":
        task = build_task(task).resolved()
    assert rescore.family_prior_of(task) == prior


def test_a_confounding_scale_outside_the_pool_has_no_family_prior():
    from cpfn.pfns.tasks import build_task

    task = build_task({"setting": "confounding", "spec": {"s0": 0.3}, "alpha": 0.5}).resolved()
    with pytest.raises(ValueError, match="pool"):
        rescore.family_prior_of(task)


@pytest.mark.git
def test_script(roots, tmp_path):
    env = {**__import__("os").environ, "CPFN_DATA": str(roots["new"])}
    r = _run(REPO / "scripts" / "rescore.py", "--runs", roots["run"].parent, "--sets",
             "fam_W,fam_D1_0.2", "--step", 4, "--device", "cpu", env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr
    got = json.loads((roots["new"] / "rescore" / "pilot_like" / "seed0" / "step4"
                      / "rescore.json").read_text())  # fmt: skip
    assert set(got["sets"]) == {"fam_W", "fam_D1_0.2"} and got["git"]["commit"]
    assert got["model_file"].endswith("model_4.pt") and len(got["model_sha256"]) == 64


# 6. The reuse guard ---------------------------------------------------------------------


def _copy_run(roots, tmp_path):
    """A copy of the run, in a folder outside any runs root (no "runs" in its path)."""
    dst = tmp_path / "copy" / "pilot_like" / "seed0"
    shutil.copytree(roots["run"], dst)
    return dst


def _copy_sets(roots, tmp_path):
    dst = tmp_path / "evalsets"
    shutil.copytree(roots["new"] / "evalsets", dst)
    return dst


def _edit_manifest(sets, family, edit):
    path = sets / "pool_manifest.json"
    man = json.loads(path.read_text())
    edit(next(e for e in man["sets"] if e["family"] == family))
    path.write_text(json.dumps(man))


@pytest.mark.parametrize("step", [4, None])
def test_no_reuse_when_the_run_scored_another_version_of_the_earlier_set(roots, step, tmp_path):
    run = _copy_run(roots, tmp_path)
    summ = json.loads((run / "eval_summary.json").read_text())
    summ["eval"]["conf_s00.1_weak"]["evalset_sha256"] = "0" * 64
    (run / "eval_summary.json").write_text(json.dumps(summ))
    rows = [json.loads(x) for x in (run / "eval_curve.jsonl").read_text().splitlines()]
    for r in rows:
        if r["evalset"] == "conf_s00.1_weak":
            r["evalset_sha256"] = "0" * 64
    (run / "eval_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = rescore.rescore(run, ["fam_W", "fam_S"], step=step,
                          evalsets_dir=roots["new"] / "evalsets", out_root=tmp_path / "out",
                          device="cpu")  # fmt: skip
    assert out["sets"]["fam_W"]["reused_from"] is None  # scored afresh
    assert out["sets"]["fam_S"]["reused_from"] is not None  # its record is unchanged
    fresh = rescore.rescore(run, ["fam_W"], step=step, evalsets_dir=roots["new"] / "evalsets",
                            out_root=tmp_path / "fresh", device="cpu", reuse=False)  # fmt: skip
    np.testing.assert_array_equal(np.load(Path(out["dir"]) / "pred_fam_W.npy"),
                                  np.load(Path(fresh["dir"]) / "pred_fam_W.npy"))  # fmt: skip


@pytest.mark.parametrize("edit", ["sha256", "equal"])
def test_no_reuse_when_the_manifest_records_another_earlier_set(roots, edit, tmp_path):
    sets = _copy_sets(roots, tmp_path)

    def change(e):
        if edit == "sha256":
            e["same_tasks_as"]["sha256"] = "0" * 64
        else:
            e["same_tasks_as"]["equal"]["tau"] = False

    _edit_manifest(sets, "W", change)
    out = rescore.rescore(roots["run"], ["fam_W", "fam_S"], evalsets_dir=sets,
                          out_root=tmp_path / "out", device="cpu")  # fmt: skip
    assert out["sets"]["fam_W"]["reused_from"] is None
    assert out["sets"]["fam_S"]["reused_from"] is not None


def test_a_set_whose_sha256_differs_from_the_manifest_is_refused(roots, tmp_path):
    sets = _copy_sets(roots, tmp_path)
    _edit_manifest(sets, "D1_0.2", lambda e: e.update(sha256="0" * 64))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        rescore.rescore(roots["run"], ["fam_D1_0.2"], evalsets_dir=sets,
                        out_root=tmp_path / "out", device="cpu")  # fmt: skip


# rescore checks the run's design against each family set's, with the trainer's helper --------


def _copy_run_edited(run, dest, edit):
    import shutil

    d = dest / "pilot_like" / "seed0"
    shutil.copytree(run, d)
    cfg = json.loads((d / "config.json").read_text())
    edit(cfg)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_a_run_with_another_design_is_not_rescored_on_family_sets(roots, tmp_path):
    def noisier(cfg):
        cfg["task"]["spec"]["sig_Y"] = 2.0  # same beta scales, so the same family prior names

    run = _copy_run_edited(roots["run"], tmp_path / "a" / "runs", noisier)
    with pytest.raises(ValueError, match="differs from the run's design"):
        rescore.rescore(run, ["fam_D1_0.2"], step=4, evalsets_dir=roots["new"] / "evalsets",
                        out_root=tmp_path / "b", device="cpu")  # fmt: skip


def test_the_helper_is_shared_with_the_trainer():
    import inspect

    from cpfn.pfns import train as train_mod

    assert "family_sets.check_design" in inspect.getsource(rescore.rescore)
    assert "family_sets.check_design" in inspect.getsource(train_mod._family_set)


def test_rescore_json_names_its_bayes_reference(roots, tmp_path):
    out = rescore.rescore(roots["run"], ["fam_W", "fam_D1_0.2"], step=4,
                          evalsets_dir=roots["new"] / "evalsets", out_root=tmp_path,
                          device="cpu")  # fmt: skip
    assert out["sets"]["fam_W"]["bayes_reference"] == "f_P"
    assert out["sets"]["fam_D1_0.2"]["design_checked"] is True
