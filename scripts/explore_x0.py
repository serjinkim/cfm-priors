"""X0: B3's data for the cross-block alpha N axis. A data export, with no test and no resampling.
It runs from a clean checkout, reads the runs where they were trained and writes small text files.

The runs:

- the 20 trajectory runs of B3 (W and M with S at alpha in {0.02, 0.05, 0.1, 0.25, 0.5}, seeds 0
  and 1, P10, to 220,000 steps; block b3_traj);
- the 4 alpha = 0 runs (W and M alone; b3_alpha0);
- the 18 dilution runs (S at 1/3, 1/5, 1/7, seeds 0 to 2, the gate cell's curriculum, 109,375
  steps; b3_dilution).

The runs are read from configs/b3 and configs/b3/dilution. The P10 reference cell is not
included.

Outputs (the folder given by --out; committed as results/b3/xblock/):

1. curve_rows.csv.gz: one row per (run, seed, step, evalset) of eval_curve.jsonl, with the last row
   kept per step after resumes. The stratified rows are kept, with no SHA-256. The columns are
   CURVE_COLS. alpha is the exact task.weights[1]. git_commit lists every training segment's
   commit, in order, joined by ";". training_code_src and training_code_train_py are the last
   segment's git object ids (meta.json).
2. budget_readout.csv: one row per (run, seed, budget, evalset in {fam_S, fam_<parent>}). The
   budgets are 27,500, 55,000, 110,000 and 220,000 for B3, and 109,375 for the dilution control.
   The columns are BUDGET_COLS:
   - tail_steps: the last three curve points <= N (b2_b4_design.tail_mean's steps), with R_net at
     each.
   - R_net_tail: their mean. R_bayes: the mean of the rows' R_bayes (R(f_P'(alpha)) on the set).
     E = R_net_tail - R_bayes.
   - R_f_set: the set's own expert risk (eval_summary's bayes_risk), and E_over_Rf_set.
     E_over_RfS: E / R(f_S), on fam_S rows only.
   - collapse (the registered scan; any of the run's own sets):
     - collapsed_run;
     - collapsed_steps;
     - collapsed_in_tail;
     - steps_since_last_collapsed_point_at_N (empty if none <= N).
   - unstable_at_N: the instability rule (rule 1.4, curves.stability) with the curve point at N
     as the final point, on
     each of the run's own family sets and the stratified risk. The sets that flag are in
     unstable_sets_at_N.
   - flat_at_N and last_quarter_slope: the P10 convergence criterion (b2_b4_design.flat_rule,
     last_quarter_slope) on this set's ratio curve, with the run's full-context step.
   - below_S_P10: true unless configs/b3/p10_check.json says P10 converged within S and N is at
     least S_P10 (P10 did not converge, so every row is true).
   - A_final, I_final (optional): from the final eval_summary.json, on the row whose N
     is the run's steps_done; empty elsewhere.
3. manifest.json. It includes:
   - the script's git state;
   - the runs root as a label (never the path);
   - the inputs with their SHA-256s;
   - the run list with its training-code ids;
   - the eval-set SHA-256s;
   - every output's size and SHA-256.

   n_boot, stream and seed are null, since nothing is resampled.

No .npy or .npz file is read or written. Nothing here changes src/ or scripts/train.py. The tree
must be clean (--allow-dirty is for tests).

Usage (from a clean checkout):
  python scripts/explore_x0.py --runs "$CPFN_DATA/runs" --collapse "$CPFN_DATA/collapse/b3.json" \
      --out "$CPFN_DATA/explore/x0"
"""

import argparse
import csv
import gzip
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from cpfn.eval import b2_b4_design as d
from cpfn.eval.curves import stability
from cpfn.utils import run_meta

ANALYSIS_ID = "X0"
QUESTION = (
    "Section 4.4's request: B3's curve rows and budget readout for the cross-block alpha N axis"
)
J = "S"
TAIL_POINTS = 3
LABEL = "[descriptive, exploratory]"
CURVE_COLS = (
    "block", "run_name", "seed", "parent", "j", "alpha", "matches_K", "curriculum_interval",
    "step", "evalset", "evalset_sha256", "R_net", "R_bayes", "ratio", "n_tasks", "git_commit",
    "training_code_src", "training_code_train_py",
)  # fmt: skip
BUDGET_COLS = (
    "block", "run_name", "seed", "parent", "j", "alpha", "matches_K", "curriculum_interval",
    "full_context_step", "budget", "evalset", "evalset_sha256", "tail_steps", "R_net_at_tail",
    "R_net_tail", "R_bayes", "E", "R_f_set", "E_over_Rf_set", "E_over_RfS", "collapsed_run",
    "collapsed_steps", "collapsed_in_tail", "steps_since_last_collapsed_point_at_N",
    "unstable_at_N", "unstable_sets_at_N", "flat_at_N", "flat_rel_change", "last_quarter_slope",
    "last_quarter_n_points", "below_S_P10", "A_final", "I_final",
)  # fmt: skip


# Inputs -------------------------------------------------------------------------------------


def _git(*args):
    r = subprocess.run(["git", "-C", str(run_meta.REPO), *args], capture_output=True, text=True,
                       check=False)  # fmt: skip
    return r.stdout.strip() if r.returncode == 0 else None


def _weights(task):
    w = task["weights"]
    if w == "uniform":
        return [1 / len(task["families"])] * len(task["families"])
    return [float(x) for x in w]


def cells_from_configs(cfg_dir):
    """(manifest, cells, config files): every trajectory, alpha = 0 and dilution cell of B3, with
    its block, parent, alpha (task.weights[1]), curriculum, budgets, own sets and seeds."""
    cfg_dir = Path(cfg_dir)
    man = json.loads((cfg_dir / "manifest.json").read_text())
    files = sorted(cfg_dir.glob("[0-9]*.json")) + sorted((cfg_dir / "dilution").glob("[0-9]*.json"))
    cells = []
    for p in files:
        c = json.loads(p.read_text())
        b = c.get("b3") or {}
        if "alpha" not in b:
            continue
        tr = c["training"]
        w = _weights(c["task"])
        alpha = w[1] if len(w) > 1 else 0.0
        parent = b["S"][0]
        if b.get("dilution"):
            block, budgets = "b3_dilution", [tr["train_steps"]]
            seeds = (man.get("dilution") or {}).get("seeds") or d.SEEDS["b3_dil"]
        else:
            block = "b3_traj" if alpha > 0 else "b3_alpha0"
            budgets, seeds = list(b.get("budgets") or man["budgets"]), man["seeds"]
        own = [f"fam_{f}" for f, x in zip(c["task"]["families"], w, strict=True) if x > 0]
        cells.append({"config": str(p), "block": block, "run_name": c["run_name"],
                      "parent": parent, "j": b.get("j", J), "alpha": alpha,
                      "matches_K": b.get("matches_K"), "curriculum": tr["curriculum"],
                      "interval": tr["curriculum"]["points"]["interval"],
                      "full_context_step": d.full_context_step(tr["curriculum"]),
                      "train_steps": tr["train_steps"], "budgets": budgets,
                      "own_sets": own, "seeds": list(seeds)})  # fmt: skip
    return man, cells, files


def read_curve(run_dir):
    """{(step, evalset): row} of eval_curve.jsonl; a step logged twice (a resume) keeps its last
    row."""
    out = {}
    with open(Path(run_dir) / "eval_curve.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(int(r["step"]), r["evalset"])] = r
    return out


def by_set(rows, evalset, key="R_net"):
    return {s: r[key] for (s, e), r in rows.items() if e == evalset}


def meta_record(run_dir):
    """{git_commit, training_code_src, training_code_train_py, n_segments} from meta.json."""
    meta = json.loads((Path(run_dir) / "meta.json").read_text())
    segs = [meta, *meta.get("resumes", [])]
    commits = []
    for s in segs:
        h = s.get("git_hash")
        if h and h not in commits:
            commits.append(h)
    last = segs[-1]
    code = last.get("training_code") or run_meta.training_code_id(last.get("git_hash")) or {}
    return {"git_commit": ";".join(commits), "training_code_src": code.get("src"),
            "training_code_train_py": code.get("scripts/train.py"),
            "n_segments": len(segs),
            "dirty_segment": any(s.get("git_dirty") for s in segs)}  # fmt: skip


def collapse_index(path):
    """({run relative to runs/b3: sorted collapsed steps on any of its sets}, a record)."""
    data = json.loads(Path(path).read_text())
    idx = {r["run"]: sorted({int(p["step"]) for p in r["points"]}) for r in data["runs"]}
    rec = {"path": str(path), "sha256": run_meta.sha256_file(path), "git": data.get("git"),
           "n_runs": data.get("n_runs"), "n_collapsed": data.get("n_collapsed")}  # fmt: skip
    return idx, rec


# Rows ---------------------------------------------------------------------------------------


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return ";".join(str(_fmt(x)) for x in v)
    return v


def _common(cell, seed):
    return {"block": cell["block"], "run_name": cell["run_name"], "seed": seed,
            "parent": cell["parent"], "j": cell["j"], "alpha": cell["alpha"],
            "matches_K": cell["matches_K"],
            "curriculum_interval": cell["interval"]}  # fmt: skip


def curve_rows(cell, seed, rows, meta):
    out = []
    for (step, ev), r in sorted(rows.items()):
        out.append({**_common(cell, seed), "step": step, "evalset": ev,
                    "evalset_sha256": r.get("evalset_sha256"), "R_net": r["R_net"],
                    "R_bayes": r["R_bayes"], "ratio": r["ratio"], "n_tasks": r.get("n_tasks"),
                    "git_commit": meta["git_commit"],
                    "training_code_src": meta["training_code_src"],
                    "training_code_train_py": meta["training_code_train_py"]})  # fmt: skip
    return out


def unstable_at(rows, sets, N):
    """Rule 1.4 with the curve point at N (or the last before it) as the final point."""
    flagged, checked = [], 0
    for s in [*sets, "stratified"]:
        ratio = by_set(rows, s, "ratio")
        steps = sorted(k for k in ratio if k <= N)
        if not steps:
            continue
        st = stability(ratio[steps[-1]], [ratio[k] for k in steps[:-1]])
        if st is None:
            continue
        checked += 1
        if st["unstable"]:
            flagged.append(s)
    return (None if checked == 0 else bool(flagged)), flagged


def budget_rows(cell, seed, rows, summ, coll_steps, p10):
    out = []
    ev = summ["eval"]
    r_fS = ev.get(f"fam_{J}", {}).get("bayes_risk")
    for name in (f"fam_{J}", f"fam_{cell['parent']}"):
        net, bay = by_set(rows, name), by_set(rows, name, "R_bayes")
        ratio = by_set(rows, name, "ratio")
        sha = next((r.get("evalset_sha256") for (_, e), r in rows.items() if e == name), None)
        r_f = ev.get(name, {}).get("bayes_risk")
        for N in cell["budgets"]:
            steps = sorted(k for k in net if k <= N)[-TAIL_POINTS:]
            if len(steps) < TAIL_POINTS:
                raise SystemExit(f"{cell['run_name']}/seed{seed}: fewer than {TAIL_POINTS} "
                                 f"curve points on {name} up to {N}")  # fmt: skip
            tail = float(np.mean([net[k] for k in steps]))
            assert tail == d.tail_mean(net, N, TAIL_POINTS)
            rb = float(np.mean([bay[k] for k in steps]))
            E = tail - rb
            before = [k for k in coll_steps if k <= N]
            uns, uns_sets = unstable_at(rows, cell["own_sets"], N)
            flat = d.flat_rule(ratio, N)
            lq = d.last_quarter_slope(ratio, N, cell["full_context_step"])
            below = not (p10.get("converged") and p10.get("S_p10") is not None
                         and N >= p10["S_p10"])  # fmt: skip
            final = N == summ["steps_done"] and name in ev
            out.append({**_common(cell, seed), "full_context_step": cell["full_context_step"],
                        "budget": N, "evalset": name, "evalset_sha256": sha,
                        "tail_steps": steps, "R_net_at_tail": [net[k] for k in steps],
                        "R_net_tail": tail, "R_bayes": rb, "E": E, "R_f_set": r_f,
                        "E_over_Rf_set": None if not r_f else E / r_f,
                        "E_over_RfS": E / r_fS if name == f"fam_{J}" and r_fS else None,
                        "collapsed_run": bool(coll_steps), "collapsed_steps": coll_steps,
                        "collapsed_in_tail": any(k in coll_steps for k in steps),
                        "steps_since_last_collapsed_point_at_N": N - before[-1] if before else None,
                        "unstable_at_N": uns, "unstable_sets_at_N": uns_sets,
                        "flat_at_N": flat["flat"], "flat_rel_change": float(flat["rel_change"]),
                        "last_quarter_slope": lq["slope"],
                        "last_quarter_n_points": lq["n_points"], "below_S_P10": below,
                        "A_final": ev[name].get("A") if final else None,
                        "I_final": ev[name].get("I") if final else None})  # fmt: skip
    return out


# Output -------------------------------------------------------------------------------------


def _csv_text(rows, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: _fmt(r.get(c)) for c in cols})
    return buf.getvalue()


def write_outputs(out_dir, curve, budget):
    """Writes the two tables; the gzip header carries no time or name, so equal rows give equal
    bytes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = _csv_text(curve, CURVE_COLS).encode()
    with (
        open(out_dir / "curve_rows.csv.gz", "wb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g,
    ):
        g.write(raw)
    (out_dir / "budget_readout.csv").write_text(_csv_text(budget, BUDGET_COLS))
    return ["curve_rows.csv.gz", "budget_readout.csv"]


def _file_rec(path):
    p = Path(path)
    return {"file": p.name, "bytes": p.stat().st_size, "sha256": run_meta.sha256_file(p)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="the runs root ($CPFN_DATA/runs)")
    ap.add_argument(
        "--runs-label",
        default="$CPFN_DATA/runs",
        help="how the manifest names the runs root (never the path itself)",
    )
    ap.add_argument("--configs", default="configs/b3")
    ap.add_argument("--collapse", required=True, help="the collapse scan of runs/b3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    git = run_meta.script_git_state("explore_x0.py", args.allow_dirty)
    _, cells, cfg_files = cells_from_configs(args.configs)
    p10_path = Path(args.configs) / "p10_check.json"
    p10 = json.loads(p10_path.read_text()) if p10_path.exists() else {}
    coll, coll_rec = collapse_index(args.collapse)
    root = Path(args.runs)

    curve, budget, runs, problems = [], [], [], []
    evalsets, r_fS = {}, []
    for c in cells:
        for s in c["seeds"]:
            rd = root / c["run_name"] / f"seed{s}"
            summ = json.loads((rd / "eval_summary.json").read_text())
            if summ.get("steps_done") != c["train_steps"]:
                raise SystemExit(f"{c['run_name']}/seed{s} is not finished "
                                 f"({summ.get('steps_done')} of {c['train_steps']} steps)")  # fmt: skip
            rows = read_curve(rd)
            meta = meta_record(rd)
            if meta["dirty_segment"]:
                problems.append(
                    f"{c['run_name']}/seed{s}: a training segment ran from a dirty tree"
                )
            rel = c["run_name"].split("/", 1)[1] + f"/seed{s}"
            curve += curve_rows(c, s, rows, meta)
            budget += budget_rows(c, s, rows, summ, coll.get(rel, []), p10)
            for (_, e), r in rows.items():
                if r.get("evalset_sha256"):
                    evalsets.setdefault(e, set()).add(r["evalset_sha256"])
            if (v := summ["eval"].get(f"fam_{J}", {}).get("bayes_risk")) is not None:
                r_fS.append(v)
            runs.append({"run": f"{c['run_name']}/seed{s}", "block": c["block"], "seed": s,
                         "steps_done": summ["steps_done"], **{k: meta[k] for k in (
                             "git_commit", "training_code_src", "training_code_train_py",
                             "n_segments")}})  # fmt: skip
    for e, v in evalsets.items():
        if len(v) > 1:
            problems.append(f"{e}: the runs scored different files ({sorted(v)})")

    outs = write_outputs(args.out, curve, budget)
    manifest = {
        "id": ANALYSIS_ID, "question": QUESTION, "family": None, "role": "exploratory",
        "label": LABEL, "added_after_results": False, "seen_before_plan": True,
        "tool": "scripts/explore_x0.py",
        "git": git, "runs_root": args.runs_label,
        "configs": [{"path": str(p), "sha256": run_meta.sha256_file(p)} for p in cfg_files]
                   + [{"path": str(Path(args.configs) / "manifest.json"),
                       "sha256": run_meta.sha256_file(Path(args.configs) / "manifest.json")}],
        "p10_check": None if not p10 else {"path": str(p10_path),
                                           "sha256": run_meta.sha256_file(p10_path),
                                           "converged": p10.get("converged"),
                                           "S_p10": p10.get("S_p10")},
        "collapse_scan": {k: coll_rec[k] for k in ("sha256", "git", "n_runs", "n_collapsed")},
        "evalsets": {e: sorted(v) for e, v in sorted(evalsets.items())},
        "R_f_S": {"min": min(r_fS), "max": max(r_fS), "n_runs": len(r_fS)} if r_fS else None,
        "n_boot": None, "stream": None, "seed": None,
        "resampling": "none (a data export)",
        "tail_points": TAIL_POINTS,
        "n_runs": len(runs), "n_curve_rows": len(curve), "n_budget_rows": len(budget),
        "by_block": {b: sum(r["block"] == b for r in runs)
                     for b in ("b3_traj", "b3_alpha0", "b3_dilution")},
        "problems": problems, "runs": runs,
        "outputs": [_file_rec(Path(args.out) / o) for o in outs],
    }  # fmt: skip
    Path(args.out, "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"X0: {len(runs)} runs ({manifest['by_block']}), {len(curve)} curve rows, "
        f"{len(budget)} budget rows; problems: {len(problems)}"
    )
    for p in problems:
        print("  problem:", p)
    if manifest["R_f_S"]:
        print(
            f"  R(f_S) from eval_summary: {manifest['R_f_S']['min']:.7f} to "
            f"{manifest['R_f_S']['max']:.7f}"
        )
    print("  eval sets:", {e: [h[:12] for h in v] for e, v in manifest["evalsets"].items()})


if __name__ == "__main__":
    main()
