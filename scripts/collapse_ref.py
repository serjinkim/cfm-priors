"""The collapse reference and diagnostic.

Usage: python scripts/collapse_ref.py build [--evalsets DIR] [--extra-dir DIR] [--sets a,b]
           --out FILE [--allow-dirty]
       python scripts/collapse_ref.py scan --runs ROOT --ref FILE --out FILE [--allow-dirty]

A network can collapse to the constant predictor tau_hat = 0: its readout stops depending on t. A
collapsed curve point then has R_net equal to R0 = mean(tau^2) over the set's scored tasks (any
constant predictor's risk is within 0.02% of that on the registered sets). Rule 1.4's instability
test (final ratio >= 1.2 x the median of the five points before it) misses a collapse that spans
the tail, since the final point and the points before it are then equal.

The registered definition:
- reference (Bayes side): for each eval set X, R0(X) = the mean of tau^2 over all of the set's tasks
  (B1 to B4 curves score every task), in float64, recorded with the file's SHA-256 (`build`);
- collapsed point: a curve row of a run at step >= COLLAPSE_FIRST_STEP (27,500) on one of the run's
  own family sets (fam_<k> for each family k of its prior) with |R_net - R0(X)| <= COLLAPSE_BAND
  (0.01) x R0(X); the stratified row, out-of-prior sets and steps before 27,500 are not used;
- collapsed run: a run with at least one collapsed point (anywhere from step 27,500 on);
- diagnostic: reported for every run, never used to drop a run from the registered analysis;
  scripts/prior_summary.py and scripts/b2_summary.py (--collapse-ref) add the sensitivity analyses
  (a) without the collapsed runs and (b) without the union of rule 1.4's unstable runs and the
  collapsed runs, by the mechanics of rule 1.4's sensitivity analysis.

`build` writes the reference: every fam_* set that evalsets/pool_manifest.json lists (each set's
SHA-256 must equal the manifest's; a set the manifest does not list is refused) and
conf_s00.1_strong and conf_s00.5_strong when found in --evalsets or --extra-dir (the gate cell's
sets), or only the sets --sets names. It refuses a tree with uncommitted changes unless
--allow-dirty, which it records (as scripts/make_evalsets.py --pool does). --evalsets defaults to
$CPFN_DATA/evalsets (cpfn.utils.paths).

`scan` is the diagnostic of any runs tree (used for B2 to B4; B3 and B4 have no readout script):
every <ROOT>/**/seed<s>/eval_curve.jsonl is a run; its own sets are fam_<k> for each
family k of config.json's task.families, or, for a run without task.families (e.g. the gate cell),
its eval.sets. It writes the collapsed runs with their points, tail-3 ratios and rule 1.4's flag
(prior_exp.run_stability, for a family run with eval_summary.json; null otherwise), the counts by
prior size (number of families; "none" without task.families) and by seed number, and the two
interpretation sentences. It refuses a tree with uncommitted changes unless --allow-dirty.

Other scripts import this file (sys.path.insert of scripts/, as b2_summary.py imports
prior_summary).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from cpfn.eval import prior_exp
from cpfn.eval.curves import _curve
from cpfn.utils import paths, run_meta

# The registered collapse definition
COLLAPSE_BAND = 0.01  # |R_net - R0| <= 0.01 R0
COLLAPSE_FIRST_STEP = 27_500  # curve rows before this step are not used
TAIL_POINTS = prior_exp.TAIL_POINTS  # the tail-3 ratio of a collapsed run (its network outcome's)
CONF_SETS = ("conf_s00.1_strong", "conf_s00.5_strong")  # the gate cell's sets, when present
RULE = (
    "a collapsed point is a curve row at step "
    ">= 27,500 on one of the run's own family sets with |R_net - R0| <= 0.01 R0, R0 = mean(tau^2) "
    "over the set's tasks (the risk of the constant predictor tau_hat = 0); the stratified row and "
    "out-of-prior sets are not used; a collapsed run has at least one collapsed point; the "
    "diagnostic is reported for every run and never drops a run from the registered analysis; the "
    "sensitivity analyses rerun the registered analysis (a) without the collapsed runs and (b) "
    "without the union of rule 1.4's unstable runs and the collapsed runs, by the mechanics of rule "
    "1.4's sensitivity analysis; no confirmatory reading changes"
)
INTERPRETATION = (
    (
        "If the collapsed runs concentrate in some K, sensitivity analyses (a) and (b) remove pairs "
        "selectively by K and can bias H3 (and H2's near set), so they are read beside the main "
        "analysis, not in place of it."
    ),
    (
        "The collapse rate across priors is itself a result: a training instability that depends "
        "on the prior."
    ),
)
SEED_DIR = re.compile(r"seed(\d+)")


# The reference -----------------------------------------------------------------------------------


def set_reference(path):
    """R0 = mean(tau^2) of one eval set (.npz with key "tau"), in float64 over all its tasks, with
    its SHA-256, task count, mean of tau and R_mean = mean((tau - mean_tau)^2) (the best constant
    predictor's risk, beside R0)."""
    with np.load(path) as E:
        tau = np.asarray(E["tau"], dtype=np.float64)
    m = float(np.mean(tau))
    return {"file": str(path), "sha256": run_meta.sha256_file(path), "n_tasks": int(tau.size),
            "R0": float(np.mean(tau**2)), "mean_tau": m,
            "R_mean": float(np.mean((tau - m) ** 2))}  # fmt: skip


def _find(name, dirs):
    for d in dirs:
        if d is not None and (Path(d) / f"{name}.npz").is_file():
            return Path(d) / f"{name}.npz"
    return None


def build(evalsets_dir, names=None, extra_dir=None, allow_dirty=False):
    """The collapse reference record: R0 per eval set. names defaults to every
    fam_* set listed in evalsets_dir/pool_manifest.json plus CONF_SETS when found in evalsets_dir or
    extra_dir. A fam_ set whose SHA-256 differs from the manifest's, or that the manifest does not
    list, is refused (SystemExit naming it); so is a tree with uncommitted changes unless
    allow_dirty (recorded in git)."""
    git = run_meta.script_git_state("collapse_ref.py build", allow_dirty)
    ev = Path(evalsets_dir)
    man_path = ev / "pool_manifest.json"
    man = json.loads(man_path.read_text())
    listed = {Path(e["file"]).stem: e for e in man["sets"]}
    if names is None:
        names = [n for n in listed if n.startswith("fam_")]
        names += [n for n in CONF_SETS if _find(n, (ev, extra_dir)) is not None]
    sets = {}
    for name in names:
        path = _find(name, (ev, extra_dir))
        if path is None:
            raise SystemExit(f"{name}.npz is in neither {ev} nor {extra_dir}")
        rec = set_reference(path)
        if name.startswith("fam_"):
            if name not in listed:
                raise SystemExit(f"{name} is not listed in {man_path}")
            if rec["sha256"] != listed[name]["sha256"]:
                raise SystemExit(f"{name}: SHA-256 {rec['sha256'][:12]} differs from {man_path}'s "
                                 f"{listed[name]['sha256'][:12]} (a set rebuilt after the manifest)")  # fmt: skip
        sets[name] = rec
    return {"rule": RULE, "git": git, "versions": run_meta.package_versions(),
            "evalsets": str(ev), "extra_dir": None if extra_dir is None else str(extra_dir),
            "pool_manifest_sha256": run_meta.sha256_file(man_path), "band": COLLAPSE_BAND,
            "first_step": COLLAPSE_FIRST_STEP, "sets": sets}  # fmt: skip


def load(path):
    """The reference record written by `build`, after its checks: a non-empty "sets" whose entries
    each have R0 > 0, a SHA-256 and n_tasks, and band and first_step equal to the registered
    COLLAPSE_BAND and COLLAPSE_FIRST_STEP (else SystemExit)."""
    ref = json.loads(Path(path).read_text())
    if ref.get("band") != COLLAPSE_BAND:
        raise SystemExit(f"{path}: band {ref.get('band')!r} is not the registered {COLLAPSE_BAND}")
    if ref.get("first_step") != COLLAPSE_FIRST_STEP:
        raise SystemExit(f"{path}: first_step {ref.get('first_step')!r} is not the registered "
                         f"{COLLAPSE_FIRST_STEP}")  # fmt: skip
    sets = ref.get("sets")
    if not isinstance(sets, dict) or not sets:
        raise SystemExit(f"{path}: no sets (collapse_ref.py build's output)")
    for name, s in sets.items():
        R0 = s.get("R0")
        if not (isinstance(R0, (int, float)) and np.isfinite(R0) and R0 > 0):
            raise SystemExit(f"{path}: {name} has R0 {R0!r}, not a positive number")
        if not isinstance(s.get("sha256"), str) or not isinstance(s.get("n_tasks"), int):
            raise SystemExit(f"{path}: {name} lacks its sha256 or n_tasks")
    return ref


def reference_record(path):
    """{"path", "sha256"} of the reference file, as the summaries record it."""
    return {"path": str(path), "sha256": run_meta.sha256_file(path)}


# The diagnostic ----------------------------------------------------------------------------------


def collapsed_points(run_dir, set_names, ref):
    """The collapsed points of one run on set_names (its own family sets): every curve row at step
    >= COLLAPSE_FIRST_STEP with |R_net - R0| <= COLLAPSE_BAND x R0, as [{"step", "set", "R_net",
    "R0", "rel" = R_net/R0 - 1}] sorted by step, then set. A set missing from the reference, a row
    whose evalset_sha256 or n_tasks differs from the reference's (it was built for other files),
    or a row without R_net raises ValueError. Study 2: a probe row (n_tasks below the
    reference's) that carries R_zero, the risk of tau_hat = 0 on its own tasks, is read against
    that R_zero; a full row's R_zero must equal the reference's R0. The curve is read with
    run0._curve (the last row of a step logged twice)."""
    rd = Path(run_dir)
    if not (rd / "eval_curve.jsonl").exists():
        raise ValueError(f"{rd}: no eval_curve.jsonl")
    out = []
    for name in set_names:
        if name not in ref["sets"]:
            raise ValueError(f"{name} is not in the collapse reference")
        r = ref["sets"][name]
        for step, row in _curve(rd, name).items():
            if step < COLLAPSE_FIRST_STEP:
                continue
            got = row.get("evalset_sha256")
            if got is not None and got != r["sha256"]:
                raise ValueError(f"{rd}: {name} at step {step} was scored on SHA-256 {got[:12]}, the "
                                 f"collapse reference was built for {r['sha256'][:12]}")  # fmt: skip
            probe = "n_tasks" in row and row["n_tasks"] != r["n_tasks"]
            if probe and row.get("R_zero") is None:
                raise ValueError(f"{rd}: {name} at step {step} scored n_tasks {row['n_tasks']}, the "
                                 f"collapse reference has {r['n_tasks']} (R0 is over every task)")  # fmt: skip
            if row.get("R_net") is None:
                raise ValueError(f"{rd}: {name} at step {step} has no R_net")
            R_net, R0 = float(row["R_net"]), float(r["R0"])
            # Study 2: a full row's own R_zero must be the reference's R0 (the same tasks)
            full_zero = row.get("R_zero") is not None and not probe
            if full_zero and abs(float(row["R_zero"]) - R0) > 1e-9 * R0:
                raise ValueError(f"{rd}: {name} at step {step} has R_zero {row['R_zero']}, the "
                                 f"collapse reference R0 {R0} (other tasks?)")  # fmt: skip
            if probe:  # Study 2's probe rows: R0 of the tasks the row scored
                R0 = float(row["R_zero"])
            if abs(R_net - R0) <= COLLAPSE_BAND * R0:
                pt = {"step": step, "set": name, "R_net": R_net, "R0": R0, "rel": R_net / R0 - 1}
                if row.get("R_zero") is not None:  # Study 2 rows only; Study 1's points unchanged
                    pt["n_tasks"] = row["n_tasks"]
                    pt["R0_source"] = "row" if probe else "reference"
                out.append(pt)
    return sorted(out, key=lambda p: (p["step"], p["set"]))


def tail_ratio(run_dir, set_names, steps=None, steps_done=None, n=TAIL_POINTS):
    """{set: the mean curve ratio at steps} of one run; steps defaults to the set's last n curve
    steps (at or before steps_done when given). A set with no curve row at a step gives None."""
    out = {}
    for name in set_names:
        rows = _curve(Path(run_dir), name)
        st = steps
        if st is None:
            st = sorted(s for s in rows if steps_done is None or s <= steps_done)[-n:]
        vals = [rows[s].get("ratio") for s in st if s in rows]
        out[name] = (float(np.mean(vals)) if st and len(vals) == len(st)
                     and None not in vals else None)  # fmt: skip
    return out


def run_record(run, prior, n_families, seed, points, tail3, unstable):
    """One run's diagnostic record; "steps" and "sets" list its collapsed points' unique steps and
    sets."""
    return {"run": run, "prior": prior, "n_families": n_families, "seed": seed,
            "steps": sorted({p["step"] for p in points}),
            "sets": sorted({p["set"] for p in points}), "points": points,
            "tail3_ratio": tail3, "unstable": unstable}  # fmt: skip


def _key_order(kv):
    k = kv[0]
    return (0, int(k), "") if k.isdigit() else (1, 0, k)


def summarize(records, reference, ref, set_names):
    """The collapse block from every run's record (run_record): the collapsed runs, their counts by
    prior size (n_families; "none" when None) and by seed number, the sets used (their SHA-256,
    n_tasks and R0 from the reference) and the interpretation sentences."""
    by_size, by_seed = {}, {}
    for r in records:
        size = "none" if r["n_families"] is None else str(r["n_families"])
        for d, key in ((by_size, size), (by_seed, str(r["seed"]))):
            e = d.setdefault(key, {"runs": 0, "collapsed": 0})
            e["runs"] += 1
            e["collapsed"] += int(bool(r["points"]))
    collapsed = [r for r in records if r["points"]]
    used = {n: {k: ref["sets"][n][k] for k in ("sha256", "n_tasks", "R0")}
            for n in sorted(set(set_names))}  # fmt: skip
    return {"rule": RULE, "reference": reference, "band": COLLAPSE_BAND,
            "first_step": COLLAPSE_FIRST_STEP, "n_runs": len(records),
            "n_collapsed": len(collapsed), "runs": collapsed,
            "by_prior_size": dict(sorted(by_size.items(), key=_key_order)),
            "by_seed": dict(sorted(by_seed.items(), key=_key_order)), "sets_used": used,
            "interpretation": list(INTERPRETATION)}  # fmt: skip


def excluded_pairs_by_K(items):
    """{K: {"excluded", "total", "pairs"}} of a sensitivity analysis, over the analysed pairs (K =
    |S|; every K of them, in numeric order). items: (K, pair, excluded) per analysed pair, in the
    analysis' order; "pairs" lists the excluded ones as given."""
    out = {}
    for K, pair, excluded in items:
        d = out.setdefault(str(K), {"excluded": 0, "total": 0, "pairs": []})
        d["total"] += 1
        if excluded:
            d["excluded"] += 1
            d["pairs"].append(pair)
    return dict(sorted(out.items(), key=_key_order))


# The scan of a runs tree --------------------------------------------------------------------------


def scan(root, ref):
    """Every run under root (<root>/**/seed<s>/eval_curve.jsonl): its record (run_record) on its
    own sets, from config.json's task.families (fam_<k>) or, without them, its eval.sets."""
    root = Path(root)
    records, names = [], set()
    for curve in sorted(root.rglob("eval_curve.jsonl")):
        rd = curve.parent
        m = SEED_DIR.fullmatch(rd.name)
        if not m:
            continue
        cfg = json.loads((rd / "config.json").read_text()) if (rd / "config.json").exists() else {}
        fams = (cfg.get("task") or {}).get("families")
        own = (
            [f"fam_{k}" for k in fams] if fams else list((cfg.get("eval") or {}).get("sets") or [])
        )
        run = rd.relative_to(root).as_posix()
        try:
            pts = collapsed_points(rd, own, ref)
        except ValueError as e:
            raise SystemExit(f"collapse diagnostic, {run}: {e}") from None
        summ_path = rd / "eval_summary.json"
        done = json.loads(summ_path.read_text()).get("steps_done") if summ_path.exists() else None
        unstable = (prior_exp.run_stability(rd, fams)["unstable"]
                    if fams and summ_path.exists() else None)  # fmt: skip
        tail = tail_ratio(rd, own, steps_done=done) if pts else None  # collapsed runs only
        records.append(run_record(run, list(fams) if fams else None, len(fams) if fams else None,
                                  int(m.group(1)), pts, tail, unstable))  # fmt: skip
        names.update(own)
    return records, names


def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the reference R0 per eval set")
    b.add_argument("--evalsets", default=None, help="default $CPFN_DATA/evalsets")
    b.add_argument("--extra-dir", default=None, help="another folder searched for the conf sets")
    b.add_argument("--sets", default=None, help="comma-separated set names (default: see above)")
    b.add_argument("--out", required=True)
    b.add_argument("--allow-dirty", action="store_true")
    s = sub.add_parser("scan", help="the diagnostic of a runs tree")
    s.add_argument("--runs", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--allow-dirty", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse(argv)
    if args.cmd == "build":
        ev = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
        names = args.sets.split(",") if args.sets else None
        ref = build(ev, names, args.extra_dir, allow_dirty=args.allow_dirty)
        Path(args.out).write_text(json.dumps(ref, indent=1) + "\n")
        print(f"collapse reference: {len(ref['sets'])} sets; wrote {args.out}")
        return
    git = run_meta.script_git_state("collapse_ref.py scan", args.allow_dirty)
    ref = load(args.ref)
    records, names = scan(args.runs, ref)
    out = {"git": git, "runs_root": str(args.runs),
           **summarize(records, reference_record(args.ref), ref, names)}  # fmt: skip
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{out['n_collapsed']} of {out['n_runs']} runs collapsed; wrote {args.out}")


if __name__ == "__main__":
    main()
