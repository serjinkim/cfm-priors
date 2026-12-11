"""Score saved snapshots on other eval sets.

Use: the K = 1 gate cell (run0_k1_strong_L8, step 110,000) and the RUN-1 pilot runs, trained
before the family sets existed, scored on the family sets as descriptive anchors and pipeline
checks, not rows of B1's registered fits.
- The snapshot of step k is model_<k>.pt (keep_every_steps), or the final model in state.pt.
- Outputs go to <out_root>/<run_name>/seed<s>/step<k>/ (default out_root
  $CPFN_DATA/rescore): pred_<set>.npy and rescore.json. Nothing is written into the run's
  folder. A destination inside the run's runs root, or inside another data root than
  $CPFN_DATA, is refused.
- A family set with the same tasks as an earlier set (pool_manifest.json same_tasks_as: W, M,
  S, equal in raw, n, tau) reuses the run's saved predictions on the earlier set at that step
  (pred_<old>.npy for the final model, curve/pred_<old>_step<k>.npy for a curve point), when the
  run scored the very earlier set the manifest records (same SHA-256). They equal a fresh
  scoring exactly (tested). A SHA-256 that differs on either side (the run's record or the
  manifest's same_tasks_as), or an inequality flag, means a fresh scoring; a set whose own
  SHA-256 differs from pool_manifest.json is refused (both tested).
- The run's prior as a family prior (family_prior_of: an earlier CausalLinear task is W or M
  with S, weights 1 - alpha and alpha) gives each family set's Bayes reference, the ratio
  R(net)/R(f_P), and the stratified risks over its families' sets when all were scored.
- A label_token run (the oracle arm) is scored with each set's family label, only on its
  prior's family sets, against the family expert f_k.
- A family set is scored only if the run's design (DesignSpec; for an earlier CausalLinear task,
  the one its ConfoundingSpec spells) equals the set's (family_sets.check_design, the trainer's
  check). Each family set's entry names its reference (bayes_reference: "f_P"
  or "f_k").
"""

import json
from pathlib import Path

import numpy as np
import torch

from cpfn.eval.curves import _curve
from cpfn.models.gpt2 import build_model
from cpfn.pfns.evaluate import family_reference
from cpfn.pfns.readout import predict_evalset
from cpfn.pfns.tasks import build_task
from cpfn.priors import family_sets
from cpfn.priors.families import DesignSpec, candidate_pool
from cpfn.utils import paths, run_meta


def family_prior_of(resolved):
    """{"families", "weights"} of a run's resolved task (resolved_task.json)."""
    if resolved["setting"] == "family_mixture":
        return {"families": [f["name"] for f in resolved["families"]],
                "weights": list(resolved["weights"])}  # fmt: skip
    if resolved["setting"] != "confounding":
        raise ValueError(f"no family prior for a {resolved['setting']!r} task")
    spec, design = resolved["spec"], DesignSpec()
    shared = {"d": design.d, "s_tau": design.s_tau, "sig_T": design.sig_T, "sig_Y": design.sig_Y,
              "n_min": design.n_min, "n_max": design.n_max}  # fmt: skip
    if any(spec[k] != v for k, v in shared.items()) or not (
        spec["s_gamma0"] == spec["s_gamma1"] == design.s_gamma
    ):
        raise ValueError("the task's design differs from the pool's (families.DesignSpec)")
    iso = {f.s: name for name, f in candidate_pool().items() if all(w == 1.0 for w in f.w)}
    names = []
    for s in (spec["s0"], spec["s1"]):
        if s not in iso:
            raise ValueError(f"beta scale {s} is not an isotropic family of the pool")
        names.append(iso[s])
    pairs = [(n, w) for n, w in zip(names, (1 - resolved["alpha"], resolved["alpha"])) if w > 0]
    return {"families": [n for n, _ in pairs], "weights": [float(w) for _, w in pairs]}


def design_of(task):
    """The DesignSpec a run's task was trained with, or None if it has none: a family_mixture
    task's own, or for an earlier CausalLinear task the one its ConfoundingSpec spells (needs
    s_gamma0 = s_gamma1)."""
    prior = getattr(task, "prior", None)
    if prior is not None and hasattr(prior, "design"):
        return prior.design
    spec = getattr(task, "spec", None)
    if spec is None or spec.s_gamma0 != spec.s_gamma1:
        return None
    return DesignSpec(d=spec.d, s_tau=spec.s_tau, s_gamma=spec.s_gamma0, sig_T=spec.sig_T,
                      sig_Y=spec.sig_Y, n_min=spec.n_min, n_max=spec.n_max)  # fmt: skip


def _final_step(run_dir):
    summ = run_dir / "eval_summary.json"
    if summ.exists():
        return json.loads(summ.read_text())["steps_done"]
    state = run_dir / "state.pt"
    if state.exists():
        return torch.load(state, map_location="cpu")["train_step"] + 1
    raise FileNotFoundError(f"{run_dir} has neither eval_summary.json nor state.pt")


def _snapshot(run_dir, step, final):
    path = run_dir / f"model_{step}.pt"
    if path.exists():
        return path, torch.load(path, map_location="cpu")
    if step == final and (run_dir / "state.pt").exists():
        path = run_dir / "state.pt"
        return path, torch.load(path, map_location="cpu")["model_state_dict"]
    raise FileNotFoundError(f"no snapshot of step {step} in {run_dir} (model_{step}.pt)")


def _saved(run_dir, step, final, old, old_sha):
    """The run's saved predictions on the earlier set `old` at `step`, if it scored that very
    set (old_sha); else None."""
    if step == final and (run_dir / f"pred_{old}.npy").exists():
        summ = json.loads((run_dir / "eval_summary.json").read_text())
        if summ.get("eval", {}).get(old, {}).get("evalset_sha256") == old_sha:
            return run_dir / f"pred_{old}.npy"
    path = run_dir / "curve" / f"pred_{old}_step{step}.npy"
    if path.exists() and (run_dir / "eval_curve.jsonl").exists():
        row = _curve(run_dir, old).get(step)
        if row is not None and row["evalset_sha256"] == old_sha:
            return path
    return None


def _check_destination(out, run_dir, run_name, seed):
    """Refuse a destination inside the run's runs root (<runs>/<run_name>/seed<s>: <runs>; the
    run's own folder if it does not follow that layout) or inside another data root."""
    real_out, real_run = out.resolve(), run_dir.resolve()
    parts = Path(run_name).parts
    layout = real_run.name == f"seed{seed}" and real_run.parent.parts[-len(parts) :] == parts
    runs_root = real_run.parents[len(parts)] if layout else real_run
    if real_out == runs_root or runs_root in real_out.parents:
        raise ValueError(f"{out} is inside the run's runs root {runs_root}; write elsewhere")
    if "runs" in real_run.parts:
        i = len(real_run.parts) - 1 - real_run.parts[::-1].index("runs")
        root = Path(*real_run.parts[:i])
        if root != paths.data_root().resolve() and (real_out == root or root in real_out.parents):
            raise ValueError(f"{out} is inside the run's data root {root}, not $CPFN_DATA")


def rescore(run_dir, sets, step=None, evalsets_dir=None, out_root=None, device="cpu", reuse=True):
    """Score run_dir's snapshot of `step` (default: the final model) on `sets` (names of
    eval sets in evalsets_dir, default $CPFN_DATA/evalsets); returns rescore.json's content."""
    run_dir = Path(run_dir)
    evalsets_dir = Path(evalsets_dir) if evalsets_dir else paths.evalsets_dir()
    out_root = Path(out_root) if out_root else paths.data_root() / "rescore"
    cfg = json.loads((run_dir / "config.json").read_text())
    resolved = json.loads((run_dir / "resolved_task.json").read_text())
    seed = json.loads((run_dir / "meta.json").read_text())["seed"]
    final = _final_step(run_dir)
    step = final if step is None else int(step)
    out = out_root / cfg["run_name"] / f"seed{seed}" / f"step{step}"
    _check_destination(out, run_dir, cfg["run_name"], seed)
    model_path, state = _snapshot(run_dir, step, final)
    task = build_task(cfg["task"])
    model = build_model(cfg["model"], n_dims=task.n_dims, n_positions=task.n_positions)
    model.load_state_dict(state)
    model.to(device)
    man_path = evalsets_dir / "pool_manifest.json"
    man = {e["file"][:-4]: e for e in json.loads(man_path.read_text())["sets"]} if (
        man_path.exists()) else {}  # fmt: skip
    try:
        prior = family_prior_of(resolved)
    except ValueError:
        prior = None
    out.mkdir(parents=True, exist_ok=True)
    result = {"run_dir": str(run_dir), "run_dir_real": str(run_dir.resolve()),
              "run_name": cfg["run_name"], "seed": seed, "step": step,
              "model_file": str(model_path), "model_sha256": run_meta.sha256_file(model_path),
              "evalsets": str(evalsets_dir), "device": str(device), "prior": prior,
              "sets": {}, "stratified": None}  # fmt: skip
    for name in sets:
        path = evalsets_dir / f"{name}.npz"
        sha = run_meta.sha256_file(path)
        entry = man.get(name)
        if entry is not None and entry["sha256"] != sha:
            raise ValueError(f"{path}: SHA-256 differs from {man_path}")
        E = np.load(path)
        family_set = "pool_names" in E.files
        if family_set:
            design = design_of(task)
            if design is None:
                raise ValueError(f"{name}: the run's design cannot be matched to a family set")
            family_sets.check_design(E, design, str(path))
        label, fams, weights = None, (prior or {}).get("families"), (prior or {}).get("weights")
        if getattr(task, "label_token", False):
            if "family" not in E.files:
                raise ValueError(f"{name} is not a family set; a label_token run needs labels")
            label, fams, weights = task.label_of(str(E["family"])), [str(E["family"])], [1.0]
        src = None
        same = (entry or {}).get("same_tasks_as")
        if reuse and same and all(same["equal"].values()) and label is None:
            src = _saved(run_dir, step, final, same["name"], same["sha256"])
        f = np.load(src) if src else predict_evalset(model, path, device, label=label)
        np.save(out / f"pred_{name}.npy", f)
        s = {"sha256": sha, "n_tasks": len(f), "reused_from": None if src is None else str(src),
             "R_net": float(np.mean((f - E["tau"]) ** 2)), "design_checked": family_set,
             "bayes_reference": None}  # fmt: skip
        if prior and family_set:
            s["bayes_reference"] = family_sets.bayes_reference(label is not None)
            fP = family_reference(E, fams, weights)
            s["R_bayes_P"] = float(np.mean((fP - E["tau"]) ** 2))
            s["ratio_P"] = s["R_net"] / s["R_bayes_P"]
        result["sets"][name] = s
    if prior and all(f"fam_{k}" in result["sets"] for k in prior["families"]):
        pairs = list(zip(prior["families"], prior["weights"]))
        r_net = sum(w * result["sets"][f"fam_{k}"]["R_net"] for k, w in pairs)
        r_b = sum(w * result["sets"][f"fam_{k}"]["R_bayes_P"] for k, w in pairs)
        result["stratified"] = {**prior, "R_net": r_net, "R_bayes": r_b, "ratio": r_net / r_b}
    commit, status = run_meta.git_state()
    result["git"] = {"commit": commit, "dirty": bool(status)}
    result["versions"] = run_meta.package_versions()
    result["dir"] = str(out)
    (out / "rescore.json").write_text(json.dumps(result, indent=1))
    return result
