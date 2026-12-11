"""Trainer, tasks, and run metadata, on CPU."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from cpfn.models.gpt2 import TransformerModel
from cpfn.pfns import tasks as tasks_mod
from cpfn.pfns.train import train, train_step
from cpfn.utils import run_meta
from cpfn.utils.rng import stream
from cpfn.utils.run_meta import sha256_file

D = 5


def _cfg(train_steps=8, **training):
    return {
        "exp": "test",
        "run_name": "unit",
        "task": {"setting": "confounding", "spec": {}, "alpha": 0.5},
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {
            "task_budget": "online",
            "train_steps": train_steps,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "save_every_steps": 4,
            "keep_every_steps": 0,
            "log_every_steps": 1,
            "curriculum": {"points": {"start": 6, "end": 12, "inc": 2, "interval": 3}},
            **training,
        },
    }


def _losses(run_dir):
    return [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines()]


def test_overfit_one_batch():
    torch.manual_seed(0)
    task = tasks_mod.build_task({"alpha": 0.05})
    b = tasks_mod.to_tensors(task.sample(10, 16, np.random.default_rng(0)), "cpu")
    model = TransformerModel(D + 1, 11, n_embd=32, n_layer=2, n_head=2)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = task.get_training_metric()
    losses = [train_step(model, b["xs"], b["ys"], b["target"], opt, loss_fn)[0] for _ in range(400)]
    assert losses[-1] < 0.02 * losses[0], (losses[0], losses[-1])


def test_resume_exact(tmp_path):
    cfg = _cfg()
    a, b = tmp_path / "a", tmp_path / "b"
    train(cfg, 3, run_dir=a, device="cpu")
    assert train(cfg, 3, run_dir=b, device="cpu", stop_after=5)["steps_done"] == 5
    train(cfg, 3, run_dir=b, device="cpu")
    sa = torch.load(a / "state.pt")
    sb = torch.load(b / "state.pt")
    assert sa["train_step"] == sb["train_step"] == 7
    assert sa["curriculum"] == sb["curriculum"]
    for k, v in sa["model_state_dict"].items():
        assert torch.equal(v, sb["model_state_dict"][k]), k
    for k, st in sa["optimizer_state_dict"]["state"].items():
        for name, v in st.items():
            assert torch.equal(v, sb["optimizer_state_dict"]["state"][k][name]), (k, name)
    la, lb = _losses(a), _losses(b)
    assert [r["step"] for r in lb] == list(range(1, 9))
    assert [(r["loss"], r["n_points"]) for r in la] == [(r["loss"], r["n_points"]) for r in lb]
    assert len(json.loads((b / "meta.json").read_text())["resumes"]) == 1


def test_task_rng_comes_from_seed_and_step():
    task = tasks_mod.build_task({"alpha": 0.5, "mix_level": "batch"})
    first = task.sample(12, 32, stream(task.rng_tag, 4, 17))
    again = task.sample(12, 32, stream(task.rng_tag, 4, 17))
    other = task.sample(12, 32, stream(task.rng_tag, 4, 18))
    assert all(np.array_equal(first[k], again[k]) for k in first)
    assert not np.array_equal(first["xs"], other["xs"])
    assert len(set(first["K"])) == 1  # mix_level "batch": one family per batch


def test_target_is_the_noise_free_mean():
    task = tasks_mod.build_task({"alpha": 0.05, "spec": {"sig_Y": 0.5}})
    b = task.sample(40, 256, np.random.default_rng(0))
    assert np.std(b["ys"] - b["target"]) == pytest.approx(0.5, rel=0.02)
    noisy = tasks_mod.build_task({"alpha": 0.05, "target": "noisy"})
    bn = noisy.sample(40, 8, np.random.default_rng(0))
    assert np.array_equal(bn["target"], bn["ys"])


def test_run_metadata(tmp_path):
    cfg = _cfg(train_steps=2)
    train(cfg, 0, run_dir=tmp_path, device="cpu")
    assert json.loads((tmp_path / "config.json").read_text()) == cfg
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["seed"] == 0 and meta["exp"] == "test"
    assert {"numpy", "scipy", "torch", "transformers"} <= set(meta["versions"])
    assert "git_hash" in meta and "git_dirty" in meta


def test_a_dirty_tree_trains_and_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setattr(run_meta, "git_state", lambda: ("abc123", [" M src/x.py"]))
    cfg = _cfg(train_steps=2)
    cfg["exp"] = "b1"
    train(cfg, 0, run_dir=tmp_path, device="cpu")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["git_hash"] == "abc123" and meta["git_dirty"] is True
    assert meta["git_status"] == [" M src/x.py"]


def test_null_train_steps_is_refused(tmp_path):
    with pytest.raises(ValueError, match="step budget S"):
        train(_cfg(train_steps=None), 0, run_dir=tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_linear_regression_run_reports_nmse_and_least_squares(tmp_path):
    cfg = {
        "exp": "test",
        "run_name": "unit_lr",
        "task": {"setting": "linear_regression", "n_dims": 5, "n_positions": 11},
        "model": {"n_layer": 1, "n_embd": 16, "n_head": 2},
        "training": {
            "task_budget": "online",
            "train_steps": 5,
            "batch_size": 8,
            "save_every_steps": 5,
            "keep_every_steps": 0,
            "log_every_steps": 1,
            "curriculum": {"points": {"start": 11, "end": 11, "inc": 2, "interval": 2000}},
        },
        "eval": {"linear_regression": {"n_tasks": 64, "seed": 0}},
    }
    result = train(cfg, 0, run_dir=tmp_path, device="cpu")
    lr = result["eval"]["linear_regression"]
    assert len(lr["nmse_model"]) == len(lr["nmse_least_squares"]) == 11
    assert lr["n_context"] == list(range(11))  # the error per context length n
    # noise-free: least squares is exact once it has more than d = 5 pairs
    assert max(lr["nmse_least_squares"][6:]) < 1e-10 and lr["nmse_least_squares"][0] > 0.5
    assert np.load(tmp_path / "pred_linear_regression.npy").shape == (64, 11)
    assert result["train_wall_seconds"] > 0 and result["device"] == "cpu"


def test_resolved_task_records_the_whole_spec(tmp_path):
    from dataclasses import fields

    from cpfn.priors.linear import ConfoundingSpec

    train(_cfg(train_steps=2), 0, run_dir=tmp_path, device="cpu")
    resolved = json.loads((tmp_path / "resolved_task.json").read_text())
    assert set(resolved["spec"]) == {f.name for f in fields(ConfoundingSpec)}
    assert resolved["spec"]["s1"] == 1.0 and resolved["alpha"] == 0.5
    assert resolved["rng_tag"] == tasks_mod.CausalLinear(ConfoundingSpec(), 0.5).rng_tag


def test_resume_refuses_a_changed_prior(tmp_path):
    train(_cfg(), 0, run_dir=tmp_path, device="cpu", stop_after=4)
    path = tmp_path / "resolved_task.json"
    resolved = json.loads(path.read_text())
    resolved["spec"]["s1"] = 2.0  # as if ConfoundingSpec's default had changed
    path.write_text(json.dumps(resolved))
    with pytest.raises(RuntimeError, match="resolved task differs"):
        train(_cfg(), 0, run_dir=tmp_path, device="cpu")


def test_resume_to_more_steps_records_the_new_config(tmp_path):
    train(_cfg(train_steps=6), 0, run_dir=tmp_path, device="cpu")
    train(_cfg(train_steps=10), 0, run_dir=tmp_path, device="cpu")
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["resumes"][0]["config_changed"] == "config.resume1.json"
    assert (
        json.loads((tmp_path / "config.resume1.json").read_text())["training"]["train_steps"] == 10
    )
    assert torch.load(tmp_path / "state.pt")["train_step"] == 9
    with pytest.raises(RuntimeError, match="only increase"):
        train(_cfg(train_steps=4), 0, run_dir=tmp_path, device="cpu")


def test_judge_step_matches_a_run_that_stops_there(tmp_path, monkeypatch):
    """At step T, a run with train_steps = 2T is bit for bit the run with train_steps = T.

    This is what lets a run be judged at an eval-curve step of a longer run. It fails
    if the learning rate, the curriculum, or the eval-curve timing ever depends on
    train_steps.
    """
    monkeypatch.setenv("CPFN_DATA", str(tmp_path / "data"))
    make_evalsets = Path(__file__).resolve().parents[1] / "scripts" / "make_evalsets.py"
    out = str(tmp_path / "data" / "evalsets")
    subprocess.run([sys.executable, str(make_evalsets), out, "32"], check=True, capture_output=True)

    def cfg(steps):
        c = _cfg(train_steps=steps, save_every_steps=4, eval_every_steps=3)
        c["eval"] = {"sets": ["conf_s00.1_mix"], "alpha": 0.5}
        return c

    T, short, long = 6, tmp_path / "short", tmp_path / "long"
    train(cfg(T), 1, run_dir=short, device="cpu")
    train(cfg(2 * T), 1, run_dir=long, device="cpu", stop_after=T)
    a, b = torch.load(short / "state.pt"), torch.load(long / "state.pt")
    assert a["train_step"] == b["train_step"] == T - 1
    assert a["curriculum"] == b["curriculum"] and torch.equal(a["torch_rng"], b["torch_rng"])
    for k, v in a["model_state_dict"].items():
        assert torch.equal(v, b["model_state_dict"][k]), k
    oa, ob = a["optimizer_state_dict"], b["optimizer_state_dict"]
    assert oa["param_groups"] == ob["param_groups"]
    for k, st in oa["state"].items():
        for name, v in st.items():
            assert torch.equal(v, ob["state"][k][name]), (k, name)
    keys = ("step", "loss", "n_points")
    assert [[r[k] for k in keys] for r in _losses(short)] == [
        [r[k] for k in keys] for r in _losses(long)
    ]
    keys = ("step", "evalset", "R_net", "R_bayes", "ratio")
    curve = [[json.loads(line)[k] for k in keys] for line in (short / "eval_curve.jsonl").open()]
    assert [c[0] for c in curve] == [3, 6]
    assert curve == [
        [json.loads(line)[k] for k in keys] for line in (long / "eval_curve.jsonl").open()
    ]
    pred = "curve/pred_conf_s00.1_mix_step6.npy"
    assert np.load(short / pred).tobytes() == np.load(long / pred).tobytes()
    # every curve row and the final summary record the eval set's SHA-256
    sha = sha256_file(tmp_path / "data" / "evalsets" / "conf_s00.1_mix.npz")
    rows = [json.loads(line) for line in (short / "eval_curve.jsonl").open()]
    assert {r["evalset_sha256"] for r in rows} == {sha}
    summary = json.loads((short / "eval_summary.json").read_text())
    assert summary["eval"]["conf_s00.1_mix"]["evalset_sha256"] == sha


def test_train_time_excludes_eval_curve_scoring(tmp_path, monkeypatch):
    """train_wall_seconds (the GPU-hour record) leaves out the eval-curve scoring time."""
    import cpfn.pfns.train as train_mod

    def slow_curve(model, task, cfg, run_dir, device, step, train_seconds, contract=None):
        time.sleep(1.0)
        return [{"step": step, "evalset": "fake", "train_wall_seconds": train_seconds}]

    monkeypatch.setattr(train_mod, "evaluate_curve", slow_curve)
    result = train(_cfg(train_steps=6, eval_every_steps=3), 0, run_dir=tmp_path, device="cpu")
    rows = [json.loads(line) for line in (tmp_path / "eval_curve.jsonl").open()]
    assert [r["step"] for r in rows] == [3, 6] and result["curve_eval_seconds"] >= 2.0
    # two 1 s scorings ran before the end of training; neither counts as training time
    assert rows[0]["train_wall_seconds"] <= rows[1]["train_wall_seconds"]
    assert rows[1]["train_wall_seconds"] <= result["train_wall_seconds"] < 1.0


@pytest.mark.parametrize(
    "budget, error, match",
    [(None, ValueError, "task_budget"), ("pool", NotImplementedError, "pool"),
     ("fresh", ValueError, "unknown task_budget")],
)  # fmt: skip
def test_config_must_state_what_the_task_budget_counts(tmp_path, budget, error, match):
    cfg = _cfg()
    if budget is None:
        del cfg["training"]["task_budget"]
    else:
        cfg["training"]["task_budget"] = budget
    with pytest.raises(error, match=match):
        train(cfg, 0, run_dir=tmp_path / "run", device="cpu")
    assert not (tmp_path / "run").exists()


def test_training_reaches_the_readout_query_position():
    """An eval task with n_max context pairs is read out at position n_max, so training must
    reach n_max + 1 points; the sampler pads to it without changing the draws."""
    from cpfn.priors.linear import ConfoundingSpec

    spec = ConfoundingSpec(n_min=10, n_max=12)
    task = tasks_mod.CausalLinear(spec, 0.5)
    assert task.n_positions == 13
    b = task.sample(13, 4, stream(task.rng_tag, 0, 1))
    assert b["xs"].shape == (4, 13, spec.d + 1)
    short = task.sample(12, 4, stream(task.rng_tag, 0, 1))
    again = tasks_mod.CausalLinear(spec, 0.5).sample(12, 4, stream(task.rng_tag, 0, 1))
    assert all(np.array_equal(short[k], again[k]) for k in short)
    assert task.resolved()["spec"]["n_max"] == 12
    with pytest.raises(ValueError, match="exceeds"):
        task.sample(14, 4, stream(task.rng_tag, 0, 1))


def test_a_run_trains_to_n_max_plus_one_points(tmp_path):
    cfg = _cfg(curriculum={"points": {"start": 11, "end": 13, "inc": 2, "interval": 2}})
    cfg["task"]["spec"] = {"n_min": 10, "n_max": 12}
    train(cfg, 0, run_dir=tmp_path, device="cpu")
    assert [r["n_points"] for r in _losses(tmp_path)][-1] == 13


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda c: c["model"].update(n_head=1), "model.n_head"),
        (lambda c: c["training"].update(batch_size=4), "training.batch_size"),
        (lambda c: c["training"].update(learning_rate=1e-2), "training.learning_rate"),
        (lambda c: c["training"]["curriculum"]["points"].update(interval=5), "curriculum"),
        (lambda c: c["task"].update(alpha=0.05), "task.alpha"),
    ],
)
def test_resume_refuses_a_changed_run(tmp_path, change, match):
    """A resume continues the same run: the optimizer state would silently keep the old
    learning rate, and head count or batch size would change the computation."""
    train(_cfg(), 0, run_dir=tmp_path, device="cpu", stop_after=4)
    cfg = _cfg()
    change(cfg)
    with pytest.raises(RuntimeError, match=match):
        train(cfg, 0, run_dir=tmp_path, device="cpu")


def test_resume_refuses_another_seed_and_allows_output_settings(tmp_path):
    train(_cfg(), 0, run_dir=tmp_path, device="cpu", stop_after=4)
    with pytest.raises(RuntimeError, match="seed 0, not 1"):
        train(_cfg(), 1, run_dir=tmp_path, device="cpu")
    cfg = _cfg(log_every_steps=2, save_every_steps=2)
    cfg["_comment"] = "longer logging interval"
    train(cfg, 0, run_dir=tmp_path, device="cpu")
    assert torch.load(tmp_path / "state.pt")["train_step"] == 7


def test_every_training_segment_records_its_device_and_tree(tmp_path):
    """meta.json records device, device_name, and git_dirty for the start and each resume,
    so a reader can check where and from which tree every segment ran."""
    train(_cfg(), 0, run_dir=tmp_path, device="cpu", stop_after=4)
    train(_cfg(), 0, run_dir=tmp_path, device="cpu")
    meta = json.loads((tmp_path / "meta.json").read_text())
    for seg in [meta, *meta["resumes"]]:
        assert seg["device"] == "cpu" and seg["device_name"] == "cpu"
        assert isinstance(seg["git_dirty"], bool)
    assert len(meta["resumes"]) == 1
