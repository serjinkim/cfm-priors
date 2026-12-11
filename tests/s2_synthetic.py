"""A synthetic Study 2 run tree for the analysis tests: runs written as the trainer writes them,
with the prior's Bayes estimator plus noise as the network's predictions."""

import json
from pathlib import Path

import numpy as np

from cpfn.eval import bayes_map
from cpfn.pfns.tasks import build_task
from cpfn.priors.families import mix_experts
from cpfn.utils import run_meta

PROBE_COLLAPSE_STEPS = (60_000, 62_500, 65_000)  # a collapse seen on probe rows only
TAIL_COLLAPSE_FROM = 95_000  # tau_hat = 0 from here to the end (probes and the full tail)
SPIKE = 4.0  # the noise factor of the final step's predictions (rule 1.4's unstable run)
PLANTS = ("probe_collapse", "tail_collapse", "unstable")


def read_cells(cells_dir):
    """{prior name: cell} of a Study 2 cells folder (make_s2_configs.py main)."""
    out = {}
    for p in sorted(Path(cells_dir).glob("[0-9]*.json")):
        c = json.loads(p.read_text())
        out[c["run_name"].split("/", 1)[1]] = c
    return out


def _fP(E, pool, prior):
    cols = [list(pool).index(k) for k in prior]
    w = np.full(len(prior), 1 / len(prior))
    return mix_experts(E["f"][:, cols], E["logm"][:, cols], w)["f"]


def _meta(cell, s, git_hash):
    return {"exp": cell["exp"], "run_name": cell["run_name"], "seed": s, "git_hash": git_hash,
            "git_dirty": False, "git_status": [], "device": "cuda",
            "device_name": "NVIDIA L40S"}  # fmt: skip


def write_s2_runs(root, evalsets, cells, seeds, plants=None, rng_seed=0, state_pt=True):
    """The synthetic runs of cells ({prior name: Study 2 cell}) for seeds under root/<prior>/seed<s>,
    as the trainer writes a Study 2 run (src/cpfn/pfns/train.py's family curve): every curve step
    of the cell (every eval_every_steps and the final step) scores each curve set on its first
    eval.curve_tasks tasks (a probe) or, at eval.curve_full_steps, on every task, each row with
    n_tasks and R_zero = mean(tau^2) over the tasks scored, plus the stratified row; the tail
    predictions (the last three steps, all full) are saved; eval_summary.json has steps_done, each
    curve set's SHA-256 and final ratio_P, and the stratified ratio. A run's predictions are the
    prior's Bayes estimator plus noise 0.03 (|prior| + 3 on a set outside the prior).

    plants: {(prior name, seed): kind}, kind in PLANTS: "probe_collapse" puts R_net at R_zero
    (+0.4%) on the prior's own sets at PROBE_COLLAPSE_STEPS (probe rows only); "tail_collapse"
    makes the network tau_hat = 0 on every curve set from TAIL_COLLAPSE_FROM to the end (its tail
    predictions zero, so R_net = R_zero exactly); "unstable" multiplies the final step's noise by
    SPIKE. Returns {"collapsed": [...], "unstable": [...]} (run names prior/seed<s>)."""
    plants = plants or {}
    root = Path(root)
    fams = sorted({k.removeprefix("fam_") for c in cells.values() for k in c["eval"]["curve_sets"]})
    sets, pool, man = bayes_map.load_sets(evalsets, families=fams)
    sha = {e["family"]: e["sha256"] for e in man["sets"]}
    git_hash = run_meta.git_state()[0]
    rng = np.random.default_rng(rng_seed)
    for name, cell in cells.items():
        prior = list(cell["task"]["families"])
        tr, ev = cell["training"], cell["eval"]
        S, every = tr["train_steps"], tr["eval_every_steps"]
        steps = list(range(every, S + 1, every))
        if steps[-1] != S:
            steps.append(S)
        full, probe = set(ev["curve_full_steps"]), ev["curve_tasks"]
        tail = set(steps[-3:])
        curve = [k.removeprefix("fam_") for k in ev["curve_sets"]]
        resolved = json.dumps(build_task(cell["task"]).resolved())
        ref = {}
        for k in curve:
            tau = np.asarray(sets[k]["tau"], dtype=np.float64)
            fP = _fP(sets[k], pool, prior)
            ref[k] = {"tau": tau, "fP": fP, "zero": {}, "bayes": {}}
            for n in {len(tau), min(probe, len(tau))}:
                ref[k]["zero"][n] = float(np.mean(tau[:n] ** 2))
                ref[k]["bayes"][n] = float(np.mean((fP[:n] - tau[:n]) ** 2))
        for s in seeds:
            kind = plants.get((name, s))
            if kind is not None and kind not in PLANTS:
                raise ValueError(f"unknown plant {kind!r}")
            rd = root / name / f"seed{s}"
            (rd / "curve").mkdir(parents=True)
            (rd / "config.json").write_text(json.dumps(cell, indent=1, sort_keys=True))
            (rd / "resolved_task.json").write_text(resolved)
            (rd / "meta.json").write_text(json.dumps(_meta(cell, s, git_hash)))
            lines, final = [], {}
            for st in steps:
                per = {}
                for k in curve:
                    r = ref[k]
                    n = len(r["tau"]) if st in full else min(probe, len(r["tau"]))
                    sd = 0.03 * (len(prior) + (0 if k in prior else 3))
                    if kind == "unstable" and st == S:
                        sd *= SPIKE
                    if kind == "tail_collapse" and st >= TAIL_COLLAPSE_FROM:
                        pred = np.zeros(n)
                    else:
                        pred = r["fP"][:n] + sd * rng.normal(size=n)
                    if st in tail:
                        np.save(rd / "curve" / f"pred_fam_{k}_step{st}.npy", pred)
                    R_net = float(np.mean((pred - r["tau"][:n]) ** 2))
                    R_zero, R_b = r["zero"][n], r["bayes"][n]
                    if kind == "probe_collapse" and st in PROBE_COLLAPSE_STEPS and k in prior:
                        R_net = R_zero * 1.004
                    per[k] = (R_net, R_b)
                    lines.append({"step": st, "evalset": f"fam_{k}", "evalset_sha256": sha[k],
                                  "R_net": R_net, "R_bayes": R_b, "ratio": R_net / R_b,
                                  "train_wall_seconds": 0.0, "n_tasks": n, "R_zero": R_zero})  # fmt: skip
                w = 1.0 / len(prior)
                rn = sum(w * per[k][0] for k in prior)
                rb = sum(w * per[k][1] for k in prior)
                lines.append({"step": st, "evalset": "stratified", "families": prior,
                              "weights": [w] * len(prior), "R_net": rn, "R_bayes": rb,
                              "ratio": rn / rb, "train_wall_seconds": 0.0})  # fmt: skip
                if st == S:
                    final = {"per": per, "strat": (rn, rb)}
            (rd / "eval_curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            evs = {f"fam_{k}": {"evalset_sha256": sha[k], "risk": final["per"][k][0],
                                "R_bayes_P": final["per"][k][1],
                                "ratio_P": final["per"][k][0] / final["per"][k][1]}
                   for k in curve}  # fmt: skip
            rn, rb = final["strat"]
            evs["stratified"] = {"R_net": rn, "R_bayes": rb, "ratio": rn / rb}
            (rd / "eval_summary.json").write_text(json.dumps({"steps_done": S, "eval": evs,
                                                              "curve_eval_seconds": 0.0}))  # fmt: skip
            if state_pt:
                (rd / "state.pt").write_bytes(b"synthetic placeholder")
    return {"collapsed": sorted(f"{n}/seed{s}" for (n, s), k in plants.items()
                                if k in ("probe_collapse", "tail_collapse") and s in seeds),
            "unstable": sorted(f"{n}/seed{s}" for (n, s), k in plants.items()
                               if k == "unstable" and s in seeds)}  # fmt: skip
