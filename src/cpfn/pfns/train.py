# Ported from icl-bayesian-prism/src/train.py@3134708 (MIT). Changes: train_step and the main loop only; JSON cells and --seed instead of Quinine and wandb; causal tasks with a noise-free target; task RNG from (seed, step); $CPFN_DATA paths and run metadata; resume also restores the curriculum; step time split into sampling and compute; family-prior runs scored with the stratified risk; the eval curve's curve contract (eval.curve_sets, curve_tasks, curve_predictions); the set design check; resumes refuse other training code in clean-tree sweeps; Study 2's optional gradient clipping (training.grad_clip_norm), Adam beta2 (training.adam_beta2) and full-task curve steps (eval.curve_full_steps).
#
# MIT License
#
# Copyright (c) 2024 Madhur Panwar, Kabir Ahuja, Navin Goyal
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# icl-bayesian-prism derives from in-context-learning (Garg et al., MIT); its notice:
#
# MIT License
#
# Copyright (c) 2022 Dimitris Tsipras, Shivam Garg
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Trainer for the GPT-2 in-context model, after Panwar et al.'s train.py.

A run is one JSON config cell plus a seed. Outputs go to $CPFN_DATA/runs/<run_name>/
seed<s>/: config.json, meta.json, train_log.jsonl, state.pt (resume), model_<k>.pt
snapshots, and after training pred_<set>.npy and eval_summary.json for each eval set.
The task RNG of step i is the stream [task tag, seed, i] (cpfn.utils.rng), so a resumed
run draws the same tasks as an uninterrupted one.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from cpfn.models.gpt2 import build_model, count_params
from cpfn.pfns.curriculum import Curriculum
from cpfn.pfns.evaluate import family_reference, stratified, summarize, summarize_family
from cpfn.pfns.readout import predict_evalset, shuffle_sensitivity, tokens
from cpfn.pfns.tasks import FamilyMixture, LinearRegression, build_task, to_tensors
from cpfn.priors import family_sets
from cpfn.utils import paths, run_meta
from cpfn.utils import rng as rng_streams

# Panwar et al.'s conf/base.yaml and conf/linear_regression.yaml
TRAINING_DEFAULTS = {
    "batch_size": 64,
    "learning_rate": 1e-4,
    "save_every_steps": 1000,
    "keep_every_steps": 100000,
    "log_every_steps": 100,
    "eval_every_steps": None,  # ours: score the eval sets during training (eval_curve.jsonl)
    "curriculum": {"points": {"start": 11, "end": 41, "inc": 2, "interval": 2000}},
}
CURVE_PREDICTIONS = ("all", "tail")  # eval.curve_predictions: which curve points keep pred files
TAIL_POINTS = 3  # the registered network outcome: mean risk over the last three curve points


def train_step(model, xs, ys, target, optimizer, loss_func, clip=None):
    """One optimizer step. With clip (Study 2's training.grad_clip_norm) the global gradient norm
    is clipped to clip before the step and the pre-clip norm is returned as a third value;
    without it the step and its return value are Study 1's."""
    optimizer.zero_grad()
    output = model(xs, ys)
    loss = loss_func(output, target)
    loss.backward()
    if clip is None:
        optimizer.step()
        return loss.detach().item(), output.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    return loss.detach().item(), output.detach(), float(norm)


def get_training_optimizer(model, training):
    """Adam at training's learning rate. With training.adam_beta2 (Study 2's pilot setting C3)
    betas = (0.9, adam_beta2); without it torch's default betas, Study 1's optimizer."""
    params = [p for p in model.parameters() if p.requires_grad]
    beta2 = training.get("adam_beta2")
    if beta2 is None:
        return torch.optim.Adam(params, lr=training["learning_rate"])
    return torch.optim.Adam(params, lr=training["learning_rate"], betas=(0.9, beta2))


def _atomic_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _training_cfg(cfg):
    tr = {**TRAINING_DEFAULTS, **cfg.get("training", {})}
    if tr.get("task_budget") is None:
        raise ValueError(
            "config training.task_budget must state what the task budget N counts: "
            "'online' (fresh tasks every step) or 'pool' (a fixed task pool)"
        )
    if tr["task_budget"] == "pool":
        raise NotImplementedError("a fixed task pool is not implemented yet")
    if tr["task_budget"] != "online":
        raise ValueError(f"unknown task_budget {tr['task_budget']!r}")
    if tr.get("train_steps") is None:
        raise ValueError("config training.train_steps is not set; choose the step budget S first")
    clip = tr.get("grad_clip_norm")  # Study 2; absent in Study 1
    if clip is not None and (
        isinstance(clip, bool) or not isinstance(clip, (int, float)) or not clip > 0
    ):
        raise ValueError(f"training.grad_clip_norm must be a positive number, not {clip!r}")
    beta2 = tr.get("adam_beta2")  # Study 2; absent in Study 1
    if beta2 is not None and (
        isinstance(beta2, bool) or not isinstance(beta2, (int, float)) or not 0 < beta2 < 1
    ):
        raise ValueError(f"training.adam_beta2 must be a number in (0, 1), not {beta2!r}")
    return tr


def curve_steps(train_steps, eval_every, final=False):
    """The eval-curve steps: every eval_every steps up to train_steps, and with final also
    train_steps itself (the curve contract adds the final model as the last curve point)."""
    if not eval_every:
        return []
    steps = list(range(eval_every, train_steps + 1, eval_every))
    if final and (not steps or steps[-1] != train_steps):
        steps.append(train_steps)
    return steps


def curve_contract(task, cfg, tr):
    """The validated curve contract of a cell, or None without eval.curve_sets.

    eval.curve_sets: an ordered list of family names (set names fam_<k> are accepted too)
    scored at every eval-curve point instead of all of eval.sets. Each must be among eval.sets
    (the final evaluation still scores every set there), and the prior's own families must be
    among them (the stratified row and the instability check read them). eval.curve_tasks: score
    only each set's first curve_tasks tasks on the curve (absent: all). eval.curve_predictions:
    "all" (default) keeps the per-task curve predictions of every point, "tail" only those of
    the last TAIL_POINTS points. With curve_sets the curve also scores the final step, and it
    must have at least TAIL_POINTS points. Returns {sets, tasks, predictions, steps}."""
    ev = cfg.get("eval") or {}
    names = ev.get("curve_sets")
    if names is None:
        extra = [k for k in ("curve_tasks", "curve_predictions", "curve_full_steps") if k in ev]
        if extra:
            raise ValueError(f"eval.{extra[0]} needs eval.curve_sets")
        return None
    if not isinstance(task, FamilyMixture):
        msg = "eval.curve_sets is for family_mixture runs (family sets) only"
        raise ValueError(msg)  # noqa: TRY004 (a bad config cell, like every check here)
    if not isinstance(names, list) or not all(isinstance(k, str) for k in names):
        msg = f"eval.curve_sets must be a list of family names, not {names!r}"
        raise ValueError(msg)
    sets = [k if k.startswith("fam_") else f"fam_{k}" for k in names]
    twice = sorted({s for s in sets if sets.count(s) > 1})
    if twice:
        raise ValueError(f"eval.curve_sets names {twice} twice")
    final = set(ev.get("sets") or [])
    outside = [s for s in sets if s not in final]
    if outside:
        raise ValueError(f"eval.curve_sets {outside} are not among eval.sets")
    own = [f"fam_{k}" for k in task.families if f"fam_{k}" not in sets]
    if own:
        raise ValueError(f"eval.curve_sets lack {own}, the prior's families")
    n = ev.get("curve_tasks")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise ValueError(f"eval.curve_tasks must be a positive integer, not {n!r}")
    mode = ev.get("curve_predictions", "all")
    if mode not in CURVE_PREDICTIONS:
        raise ValueError(f"eval.curve_predictions must be one of {CURVE_PREDICTIONS}, not {mode!r}")
    if not tr["eval_every_steps"]:
        raise ValueError("eval.curve_sets needs training.eval_every_steps")
    steps = curve_steps(tr["train_steps"], tr["eval_every_steps"], final=True)
    if len(steps) < TAIL_POINTS:
        raise ValueError(
            f"eval.curve_sets needs at least three curve points ({TAIL_POINTS}); "
            f"the curve has {steps}"
        )
    full = _full_steps(ev, n, steps)
    return {"sets": sets, "tasks": n, "predictions": mode, "steps": steps, "full_steps": full}


def _full_steps(ev, n, steps):
    """eval.curve_full_steps (Study 2): the curve steps scored on
    every task while the other curve points score only the first curve_tasks tasks (a cheap probe
    for the collapse diagnostic). They must be curve steps and hold the last TAIL_POINTS curve
    steps, so the registered tail is scored on every task. None without the key (Study 1)."""
    if "curve_full_steps" not in ev:
        return None
    full = ev["curve_full_steps"]
    if not isinstance(full, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) for s in full
    ):
        raise ValueError(f"eval.curve_full_steps must be a list of steps, not {full!r}")
    if n is None:
        raise ValueError("eval.curve_full_steps needs eval.curve_tasks (the probe's task count)")
    if len(set(full)) != len(full):
        raise ValueError(f"eval.curve_full_steps names a step twice: {full}")
    if outside := [s for s in full if s not in steps]:
        raise ValueError(f"eval.curve_full_steps {outside} are not curve steps ({steps})")
    if missing := [s for s in steps[-TAIL_POINTS:] if s not in full]:
        raise ValueError(
            f"eval.curve_full_steps must hold the last three curve steps; {missing} missing"
        )
    return sorted(full)


def train(cfg, seed, run_dir=None, device=None, stop_after=None):
    """Train one cell with one seed; resume from run_dir/state.pt if it exists.

    stop_after: stop once this many steps are done (after saving state), as if the job
    had been preempted. Used by the resume test.

    With training.eval_every_steps, the eval sets are scored every that many steps:
    eval_curve.jsonl gets R(net), R(Bayes), and their ratio per set (with the training
    time so far), and curve/pred_<set>_step<k>.npy the per-task tau_hat. This time is
    excluded from train_wall_seconds. A family-prior run (FamilyMixture) is scored on family
    sets against its prior's Bayes estimator, and each curve point adds a row "stratified":
    the prior-weighted risks over its families' sets.
    A family run's cell may narrow the curve with eval.curve_sets (curve_contract); the
    final evaluation always scores every set in eval.sets.
    """
    tr = _training_cfg(cfg)  # check the config before anything is written
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(run_dir) if run_dir is not None else paths.run_dir(cfg["run_name"], seed)
    task = build_task(cfg["task"])
    inputs = {}
    if isinstance(task, FamilyMixture):
        _check_family_eval(task, cfg)
        sets = (cfg.get("eval") or {}).get("sets") or []
        if sets:  # the manifest behind the family sets, recorded before any write
            inputs["pool_manifest"] = run_meta.pool_manifest_inputs(
                paths.evalsets_dir(), sets, cfg.get("exp")
            )
    contract = curve_contract(task, cfg, tr)
    resumed = run_meta.check_resume(run_dir, cfg, seed, TRAINING_DEFAULTS)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_meta.save_run_meta(run_dir, cfg, seed, device, task.resolved(), extra=resumed)

    torch.manual_seed(seed)
    model = build_model(cfg["model"], n_dims=task.n_dims, n_positions=task.n_positions)
    model.to(device)
    model.train()
    optimizer = get_training_optimizer(model, tr)
    curriculum = Curriculum(tr["curriculum"])

    starting_step = 0
    wall_before = 0.0  # wall time of earlier segments of this run
    curve = {"seconds": 0.0}  # time spent on eval-curve points, excluded from training time
    state_path = run_dir / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        curriculum.load_state_dict(state["curriculum"])
        torch.set_rng_state(state["torch_rng"].cpu())
        starting_step = state["train_step"] + 1
        wall_before = state["wall_seconds"]
        curve["seconds"] = state["curve_seconds"]
    if starting_step > tr["train_steps"]:
        raise RuntimeError(
            f"{run_dir} is already at step {starting_step}, past train_steps = "
            f"{tr['train_steps']}; use a new run_name for a shorter run"
        )
    t_segment = time.perf_counter()

    def wall_seconds():
        return wall_before + time.perf_counter() - t_segment

    def train_seconds():
        return wall_seconds() - curve["seconds"]

    def save_state(i):
        training_state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_step": i,  # 0-indexed because this is used while resuming the training
            "curriculum": curriculum.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "wall_seconds": wall_seconds(),
            "curve_seconds": curve["seconds"],
        }
        _atomic_save(training_state, state_path)

    def curve_point(step):
        t = time.perf_counter()
        rows = evaluate_curve(model, task, cfg, run_dir, device, step, train_seconds(), contract)
        with open(run_dir / "eval_curve.jsonl", "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        curve["seconds"] += time.perf_counter() - t

    bsize = tr["batch_size"]
    loss_func = task.get_training_metric()
    log_every = tr["log_every_steps"]
    clip = tr.get("grad_clip_norm")
    norms = []  # pre-clip gradient norms of the log window (with clip only)
    eval_every = tr["eval_every_steps"]
    final_curve = contract is not None  # the curve contract adds the final step
    window = {"loss": 0.0, "t_sample": 0.0, "t_compute": 0.0, "steps": 0}
    with open(run_dir / "train_log.jsonl", "a") as log:
        for i in range(starting_step, tr["train_steps"]):
            t0 = time.perf_counter()
            batch = task.sample(
                curriculum.n_points, bsize, rng_streams.stream(task.rng_tag, seed, i)
            )
            b = to_tensors(batch, device)
            _sync(device)
            t1 = time.perf_counter()
            if clip is None:
                loss, _ = train_step(model, b["xs"], b["ys"], b["target"], optimizer, loss_func)
            else:
                loss, _, norm = train_step(
                    model, b["xs"], b["ys"], b["target"], optimizer, loss_func, clip=clip
                )
                norms.append(norm)
            _sync(device)
            t2 = time.perf_counter()
            window["loss"] += loss
            window["t_sample"] += t1 - t0
            window["t_compute"] += t2 - t1
            window["steps"] += 1

            one_indexed_steps = i + 1
            if one_indexed_steps % log_every == 0 or one_indexed_steps == tr["train_steps"]:
                k = window["steps"]
                row = {
                    "step": one_indexed_steps,
                    "loss": window["loss"] / k,
                    "n_points": curriculum.n_points,
                    "t_sample_ms": 1e3 * window["t_sample"] / k,
                    "t_compute_ms": 1e3 * window["t_compute"] / k,
                }
                if clip is not None:
                    row["grad_norm_mean"] = float(np.mean(norms))
                    row["grad_norm_max"] = float(np.max(norms))
                    row["clipped_share"] = float(np.mean([x > clip for x in norms]))
                    norms = []
                log.write(json.dumps(row) + "\n")
                log.flush()
                window = dict.fromkeys(window, 0.0)
                window["steps"] = 0

            curriculum.update()

            last = one_indexed_steps == tr["train_steps"]
            if eval_every and (one_indexed_steps % eval_every == 0 or (final_curve and last)):
                curve_point(one_indexed_steps)
            stop = stop_after is not None and one_indexed_steps >= stop_after
            if (
                one_indexed_steps % tr["save_every_steps"] == 0
                or one_indexed_steps == tr["train_steps"]
                or stop
            ):
                save_state(i)
            if tr["keep_every_steps"] > 0 and one_indexed_steps % tr["keep_every_steps"] == 0:
                torch.save(model.state_dict(), run_dir / f"model_{one_indexed_steps}.pt")
            if stop:
                return {"run_dir": str(run_dir), "steps_done": one_indexed_steps}

    train_wall = train_seconds()
    t_eval = time.perf_counter()
    evaluation = evaluate_run(model, task, cfg, run_dir, device, seed)
    result = {
        "run_dir": str(run_dir),
        "steps_done": tr["train_steps"],
        "n_params": count_params(model),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "train_wall_seconds": train_wall,
        "curve_eval_seconds": curve["seconds"],
        "eval_seconds": time.perf_counter() - t_eval,
        "eval": evaluation,
    }
    if inputs:
        result["inputs"] = inputs
    (run_dir / "eval_summary.json").write_text(json.dumps(result, indent=1))
    return result


def _check_family_eval(task, cfg):
    """A family-prior run is scored with the stratified risk, so its eval sets must hold the
    set of every family of its prior."""
    ev = cfg.get("eval") or {}
    if not ev.get("sets"):
        return
    if ev.get("risk", "stratified") != "stratified":
        raise ValueError(f"a family_mixture run is scored stratified, not {ev['risk']!r}")
    missing = [f"fam_{k}" for k in task.families if f"fam_{k}" not in ev["sets"]]
    if missing:
        raise ValueError(f"the eval sets lack {missing}, needed for the stratified risk")
    if task.label_token:  # the oracle arm has a label only for its prior's families
        outside = [s for s in ev["sets"] if s not in {f"fam_{k}" for k in task.families}]
        if outside:
            raise ValueError(f"a label_token run is scored on its prior's sets only, not {outside}")


def _family_target(task, E):
    """(label or None, families, weights) of the Bayes reference on family set E: the prior's
    Bayes estimator, or for a label_token run the set's family expert f_k."""
    if not task.label_token:
        return None, task.families, task.weights
    k = str(E["family"])
    return task.label_of(k), [k], [1.0]


def _family_set(name, task):
    """A family set, checked against the task's pool definitions and its design (DesignSpec:
    d, noise, n range, ...)."""
    path = _evalset_path(name)
    E = np.load(path)
    names = [str(x) for x in E["pool_names"]]
    for k in task.families:
        i = names.index(k) if k in names else None
        spec = task.pool[k]
        if i is None or E["pool_s"][i] != spec.s or list(E["pool_w"][i]) != list(spec.w):
            raise ValueError(f"{path}: family {k} differs from families.candidate_pool")
    family_sets.check_design(E, task.prior.design, str(path))
    return path, E


def _family_curve(model, task, cfg, run_dir, device, step, train_seconds, contract=None):
    rows, per_set = [], {}
    names = cfg["eval"]["sets"] if contract is None else contract["sets"]
    n = None if contract is None else contract["tasks"]
    full = None if contract is None else contract.get("full_steps")
    if full is not None and step in full:
        n = None  # Study 2: a full step scores every task
    keep = contract is None or contract["predictions"] == "all"
    keep = keep or step in contract["steps"][-TAIL_POINTS:]
    for name in names:
        path, E = _family_set(name, task)
        label, fams, weights = _family_target(task, E)
        f = predict_evalset(model, path, device, label=label, n_tasks=n)
        if keep:
            np.save(run_dir / "curve" / f"pred_{name}_step{step}.npy", f)
        tau = E["tau"][: len(f)]
        r_net = float(np.mean((f - tau) ** 2))
        fP = family_reference(E, fams, weights)[: len(f)]
        r_bayes = float(np.mean((fP - tau) ** 2))
        per_set[name] = {"R_net": r_net, "R_bayes": r_bayes}
        rows.append({"step": step, "evalset": name, "evalset_sha256": run_meta.sha256_file(path),
                     "R_net": r_net, "R_bayes": r_bayes, "ratio": r_net / r_bayes,
                     "train_wall_seconds": train_seconds})  # fmt: skip
        if contract is not None:
            rows[-1]["n_tasks"] = len(f)
        if full is not None:  # Study 2: the risk of tau_hat = 0 on the tasks scored
            rows[-1]["R_zero"] = float(np.mean(tau.astype(np.float64) ** 2))
    st = stratified(per_set, task.families, task.weights, "R_net", "R_bayes")
    rows.append({"step": step, "evalset": "stratified", **st,
                 "train_wall_seconds": train_seconds})  # fmt: skip
    return rows


def evaluate_curve(model, task, cfg, run_dir, device, step, train_seconds, contract=None):
    """One eval-curve point: R(net), R(Bayes) = risk of fP_alpha, and their ratio per set.
    contract: a family run's curve contract (curve_contract), or None for every eval set."""
    ev = cfg.get("eval") or {}
    if isinstance(task, LinearRegression) or not ev.get("sets"):
        return []
    if isinstance(task, FamilyMixture):
        (run_dir / "curve").mkdir(exist_ok=True)
        return _family_curve(model, task, cfg, run_dir, device, step, train_seconds, contract)
    alpha = ev.get("alpha", cfg["task"]["alpha"])
    (run_dir / "curve").mkdir(exist_ok=True)
    rows = []
    for name in ev["sets"]:
        path = _evalset_path(name)
        f = predict_evalset(model, path, device)
        np.save(run_dir / "curve" / f"pred_{name}_step{step}.npy", f)
        E = np.load(path)
        r_net = float(np.mean((f - E["tau"]) ** 2))
        r_bayes = float(np.mean((E[f"fP_{alpha:g}"] - E["tau"]) ** 2))
        rows.append(
            {
                "step": step,
                "evalset": name,
                "evalset_sha256": run_meta.sha256_file(path),
                "R_net": r_net,
                "R_bayes": r_bayes,
                "ratio": r_net / r_bayes,
                "train_wall_seconds": train_seconds,
            }
        )
    return rows


def _evalset_path(name):
    path = paths.evalsets_dir() / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; build it with python scripts/make_evalsets.py "
            f"{paths.evalsets_dir()}"
        )
    return path


def evaluate_run(model, task, cfg, run_dir, device, seed):
    """Two-query tau_hat on each eval set in cfg["eval"]["sets"]; saves per-task predictions.

    A LinearRegression run is evaluated on fixed prompts instead (cfg["eval"]["linear_regression"]).
    """
    ev = cfg.get("eval")
    if not ev:
        return {}
    if isinstance(task, LinearRegression):
        lr = ev["linear_regression"]
        return {"linear_regression": evaluate_linear_regression(model, task, lr, run_dir, device)}
    if isinstance(task, FamilyMixture):
        out = {}
        for name in ev["sets"]:
            path, E = _family_set(name, task)
            label, fams, weights = _family_target(task, E)
            f = predict_evalset(model, path, device, label=label)
            np.save(run_dir / f"pred_{name}.npy", f)
            s = summarize_family(E, f, fams, weights)
            s["bayes_reference"] = family_sets.bayes_reference(task.label_token)
            s["n_tasks"] = len(f)
            s["evalset_sha256"] = run_meta.sha256_file(path)
            s["shuffle_sensitivity"] = _shuffle_sensitivity(model, path, device, seed, label)
            out[name] = s
        out["stratified"] = stratified(out, task.families, task.weights, "risk", "R_bayes_P")
        return out
    alpha = ev.get("alpha", cfg["task"]["alpha"])
    out = {}
    for name in ev["sets"]:
        path = _evalset_path(name)
        f = predict_evalset(model, path, device)
        np.save(run_dir / f"pred_{name}.npy", f)
        s = summarize(path, f, alpha)
        s.pop("gate_curve", None)
        s["n_tasks"] = len(f)
        s["evalset_sha256"] = run_meta.sha256_file(path)
        s["shuffle_sensitivity"] = _shuffle_sensitivity(model, path, device, seed)
        out[name] = s
    return out


@torch.no_grad()
def evaluate_linear_regression(model, task, ev, run_dir, device, chunk=256):
    """Squared error / d at every prompt position on fixed prompts, next to least squares.

    Position k (0-based) predicts the (k + 1)-th y from the first k pairs; least squares is
    the minimum-norm fit to those k pairs (0 at k = 0). Saves pred_linear_regression.npy.
    """
    n_tasks, eval_seed = ev.get("n_tasks", 1280), ev.get("seed", 0)
    b = task.sample(task.n_positions, n_tasks, rng_streams.stream(rng_streams.EVAL_TAG, eval_seed))
    xs, ys = b["xs"], b["ys"]
    model.eval()
    pred = np.concatenate(
        [
            model(
                torch.from_numpy(xs[i : i + chunk]).to(device),
                torch.from_numpy(ys[i : i + chunk]).to(device),
            )
            .cpu()
            .numpy()
            for i in range(0, n_tasks, chunk)
        ]
    )
    model.train()
    np.save(run_dir / "pred_linear_regression.npy", pred)
    X, Y = xs.astype(float), ys.astype(float)
    ls = np.zeros_like(Y)
    for k in range(1, X.shape[1]):
        w = np.linalg.pinv(X[:, :k]) @ Y[:, :k, None]
        ls[:, k] = np.einsum("bd,bd->b", X[:, k], w[..., 0])
    d = task.n_dims
    return {
        "n_tasks": n_tasks,
        "eval_seed": eval_seed,
        "n_context": list(range(X.shape[1])),  # in-context pairs before each position
        "nmse_model": (((pred - Y) ** 2).mean(0) / d).tolist(),
        "nmse_least_squares": (((ls - Y) ** 2).mean(0) / d).tolist(),
    }


def _shuffle_sensitivity(model, path, device, seed, label=None, n_tasks=256):
    E = np.load(path)
    d = int(E["d"]) if "d" in E.files else E["raw"].shape[-1] - 2  # family sets: [X, T, Y]
    raw = torch.from_numpy(E["raw"][:n_tasks]).to(device)
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    xs, ys = tokens(raw, d, label)
    value = shuffle_sensitivity(model, xs, ys, E["n"][:n_tasks], gen)
    model.train()
    return value
