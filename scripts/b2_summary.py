"""B2's H4 from saved predictions.

Usage: python scripts/b2_summary.py --runs DIR --configs DIR --out DIR [--evalsets DIR]
           (--status-only | --status OUT/b2_status.json)
           [--n-boot 2000] [--seed 0] [--seed-mode shared|independent] [--ci corrected|joint]
           [--collapse-ref REF.json] [--allow-dirty]

--configs is B2's cell folder (scripts/make_b2_configs.py: manifest.json and 00.json, 01.json,
...); its manifest names the pairs, the cells (run names) and the seeds. --runs is the runs root
($CPFN_DATA/runs): each registered run is <runs>/<run_name>/seed<s>, run_name b2/<k>_add_<j>/<arm>.

**The deadline rule** (the registered cutoff is prior_exp.H4_CUTOFF, with no command-line
option): H4 is confirmatory only if every registered B2 run (every pair, arm and seed of the
manifest) finished its step budget and passed the run checks by the cutoff. A run's finishing
time is eval_summary.json's "finished_at" if the trainer wrote one, else the file's modification
time on the file system that holds the run (the trainer writes eval_summary.json last, after the
final evaluation; a copy that does not keep mtimes cannot be judged, so the status is computed
where the runs were trained). --status-only writes OUT/b2_status.json from completion alone: it
reads config.json, meta.json, resolved_task.json and eval_summary.json's steps_done, and opens no
prediction and no risk. The file records when it was written ("written_at") and whether its
outcome is final ("final"): it is once every registered run finished by the cutoff (confirmatory),
once a run finished after the cutoff (late), or once it was written at or after the cutoff; a
record written earlier without either may still change.

**The cutoff record is the deadline.** The full analysis
takes the b2_status.json written at the cutoff (--status, required) and uses its deadline. It
refuses a record that is not final, whose cutoff is not prior_exp.H4_CUTOFF, or whose pairs or
seeds are not the manifest's; it recomputes the status from the runs and refuses when the two
disagree on whether H4 is confirmatory (e.g. a file time changed after the record was written).
The summary keeps both ("deadline" from the record, "deadline_recheck" recomputed).

**Failed run checks.** --status-only records a run that fails its run checks in
deadline.failed_checks (its name) and in its runs entry ("failed": the reason). When runs failed
their checks and none is missing or incomplete, the full analysis does not stop: it checks the
deadline record as always (final, the registered cutoff, the manifest's pairs and seeds, the same
confirmatory flag as the runs) and requires it to list the same failed runs, leaves it as written
at the cutoff, and writes OUT/b2_summary.json without H4 ("h4": {"computed": false, ...}, the
deadline, the record, "failed_runs" with each reason): the failed runs are treated like unfinished
runs, so H4 is not computable, exploratory and outside Holm, and B1's analysis reads the deadline
record with prior_summary.py --b2-status (prior_summary.py --b2-summary refuses this file). A
missing or incomplete run still stops the full analysis (B1's analysis then reads the deadline
record with --b2-status). A run check that only the full analysis makes (the eval sets' SHA-256 against the pool
manifest, the tail's curve points, the prediction files) still stops it: the deadline record does
not list such a run.

**A stop on a check only the full analysis makes.** When the full analysis stops on
such a check of a run (FULL_CHECKS: the eval set's SHA-256 against the pool manifest at the final
evaluation or at a tail curve point, the tail's curve points, a prediction file), it first writes
OUT/b2_full_failure.json (the stop message, the run and the check, the time, the git state, B2's
pairs and seeds, and the path, written_at and SHA-256 of the --status record it ran with, which has
passed its checks) and says so on stderr; the exit status stays non-zero. A b2_summary.json left in
OUT by an earlier run is removed (recorded as removed_summary), and a successful full analysis
removes a b2_full_failure.json left in OUT (recorded as removed_full_failure), so that OUT holds one
outcome. B1's analysis then proceeds without a B2 summary: prior_summary.py --b2-status
OUT/b2_status.json --b2-failure OUT/b2_full_failure.json, and H4 is not computable (exploratory,
outside Holm). The status-level stops (the record itself, a missing or incomplete run, mixed
training code) and a failure to load the eval sets themselves write no failure record.

Run checks (as for B1, prior_summary.py): config.json equals its cell except what a resume may
change (a config.resume<k>.json likewise); resolved_task.json is the task the config resolves to;
meta.json names the run's seed and run_name; steps_done is the cell's train_steps; no training
segment ran from a dirty tree, every segment has a commit, and all runs ran the same training code;
every eval set's DesignSpec is the run's; in the full analysis also every set's SHA-256 against the
pool manifest, at the final evaluation and at the tail's curve points.

**H4** (registered; K = 1, the excess scale): r = sum_pairs (E_j,rep - E_j,acc) / sum_pairs
E_j,rep on Q_j against f_P', tested one-sided against H0: r <= 1/2. A run's network risk is the
mean of its risks at its last three curve points up to its budget (B2 scores every 3,125 steps, so
rep's tail is 103,125 to 109,375 and acc's 212,500 to 218,750). The joint bootstrap
(prior_exp.joint_bootstrap, as for B1): one task-index vector per family set, shared by the pairs
that score it (the anchors ({W}, S) and ({M}, S) share fam_S), and one seed draw for every run
(--seed-mode shared, the default) or one per pair (independent: the pair's rep and acc runs of a
seed are one trajectory up to S, so they share the pair's draw and c_stat keeps the same-seed
pairing). --seed-mode is B1's, set by B1's seed rule (prior_summary.py refuses a B2 summary with
another mode); B2 is operationalized to use B1's mode. The output gives r's interval and p-value
for both the plain ("joint") and the S/(S - 1)-corrected draws; prior_summary.py reads the p-value
of its spec's ci from OUT/b2_summary.json (spec "h4": {"source": "b2_summary"}, --b2-summary).
H4's bootstrap is B2's own, analysed block by block rather than on B1's resamples: Holm needs only
each hypothesis' p-value at its marginal level, not common resamples with B1. The output's h4.ci
([lo, hi]) and h4.p are those of --ci; ci_by_kind and p_by_kind hold both kinds.

**H4's deciding test**: the seed-replicate t, h4.seed_t (h4_seed_t). r_s is r on B2's runs of seed number s alone (each pair's rep and acc runs
of that seed), the point is the mean of the r_s, SE^2 = var(r_s)/n + the task-only bootstrap
variance of that mean (prior_summary.per_seed_joint: tasks resampled per family set, seeds
fixed), and p is the one-sided t test of r > 1/2 on n - 1 df. The pooled r, its interval and its
bootstrap p above (h4.r, h4.ci, h4.p, ci_by_kind, p_by_kind) keep their meaning and are reported
beside it as descriptive (h4.bootstrap_role). The instability rule's sensitivity analysis
recomputes the seed-t without the unstable rep and acc runs (a pair leaves only the seed whose run
was removed).

Also reported (descriptive): the three costs of Prop. 4 at the point on both sets of each pair
(b2_b4_design.three_costs, with the oracle arm); the instability rule (rule 1.4) per run (each own
set and the stratified risk), with H4 recomputed without the unstable runs as a
sensitivity analysis; per run, the flat rule and the last-quarter slope of its stratified ratio
(never used to drop a run). The script refuses a tree with uncommitted changes unless
--allow-dirty, which it records.

**Collapse to a constant predictor.** With --collapse-ref (scripts/collapse_ref.py build's reference,
R0 = mean(tau^2) per eval set), the full analysis reports for every run of every arm (rep, acc,
orc) its collapsed points on the cell's own family sets (task.families; a curve row at step >=
27,500 with |R_net - R0| <= 0.01 R0), as "collapse" (collapsed runs with their points, tail-3
ratios at the arm's tail steps and the instability flag; the counts by prior size, the number of
families, and by seed; the two interpretation sentences). It drops no run from H4. H4 is
recomputed by the instability rule's mechanics without the collapsed rep and acc runs
(sensitivity_excluding_collapsed, (a)) and without the union of the unstable and the collapsed ones
(sensitivity_excluding_unstable_or_collapsed, (b)); collapsed orc runs are listed, and as in the
instability rule's analysis they do not enter H4. prior_summary.py --collapse-ref reads (a) and (b) for H4.
--status-only ignores --collapse-ref (it reads no risk).
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from cpfn.eval import b2_b4_design, bayes_map, prior_exp
from cpfn.eval.curves import _curve
from cpfn.utils import paths, run_meta
from cpfn.utils.run_meta import changed_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collapse_ref  # the collapse reference and diagnostic
import prior_summary as ps

ARMS = ("rep", "acc", "orc")
SEED_T_ROLE = (
    "the deciding test of H4: r_s per seed number from B2's own runs (each pair's rep "
    "and acc runs of that seed), point = mean of the r_s, SE^2 = var(r_s)/n + the task-only "
    "bootstrap variance of their mean, one-sided t of r > 1/2 on n - 1 df"
)
BOOTSTRAP_ROLE = (
    "descriptive: the pooled r (ratio of the seed-averaged "
    "sums), its percentile interval and its one-sided bootstrap p (h4.r, h4.ci, h4.p, ci_by_kind, "
    "p_by_kind) are reported beside the seed-replicate t (h4.seed_t), which decides"
)


def h4_seed_t(inputs, seeds, n_boot, seed, dropped=None):
    """H4's seed-replicate t: per seed number s, r_s = sum_pairs
    (E_j,rep - E_j,acc) / sum_pairs E_j,rep on seed s's runs (prior_exp.h4_share on
    prior_summary.per_seed_joint's task-only bootstrap of seed s), then prior_summary.seed_t_test
    of the mean of the r_s against 1/2, one-sided ("greater"), with the task-only draws of that
    mean. dropped: {run name: seeds} of a sensitivity analysis (a pair whose rep or acc
    run of seed s was removed is left out of r_s); fewer than two seeds: not tested."""
    vals, draws, used, npairs, fams = [], [], [], {}, set()
    for s in seeds:
        keep, J = ps.per_seed_joint(inputs, None, s, n_boot, seed, dropped)
        npairs[str(s)] = len(keep)
        if J is None:
            continue
        fams.add(tuple(J["families"]))
        vals.append(prior_exp.h4_share(J, kind="joint")["r"])
        draws.append(sum(o["joint"]["Qj"]["delta_N"] for o in J["pairs"])
                     / sum(o["joint"]["Qj"]["G_P"] for o in J["pairs"]))  # fmt: skip
        used.append(s)
    base = {"role": SEED_T_ROLE, "statistic": "r_s per seed; point = mean of the r_s",
            "seeds_used": used, "n_pairs_per_seed": npairs,
            "task_draws_shared_across_seeds": len(fams) == 1, "device": ps.SEED_T_DEVICE}  # fmt: skip
    if len(used) < 2:
        return {**base, "computed": False, "p": None,
                "note": "fewer than two seeds have a B2 pair: not tested"}  # fmt: skip
    return {**base, "computed": True,
            **ps.seed_t_test(vals, np.mean(draws, axis=0), null=prior_exp.H4_NULL,
                             side="greater")}  # fmt: skip


class RunError(ValueError):
    """A B2 run that may not enter the analysis; check names a check only the full analysis makes
    (FULL_CHECKS), None for the status-level checks (check_b2_run)."""

    def __init__(self, msg, check=None):
        super().__init__(msg)
        self.check = check


# the run checks only the full analysis makes: the deadline record does not list a run that
# fails one
CHECK_SHA_FINAL = "eval-set SHA-256 against the pool manifest (final evaluation)"
CHECK_SHA_CURVE = "eval-set SHA-256 against the pool manifest (a tail curve point)"
CHECK_TAIL = "the tail's curve points"
CHECK_PRED = "prediction file"
FULL_CHECKS = (CHECK_SHA_FINAL, CHECK_SHA_CURVE, CHECK_TAIL, CHECK_PRED)
FULL_FAILURE = "b2_full_failure.json"


def load_configs(d):
    """(manifest, [cells]) of B2's cell folder; the cells in manifest order."""
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text())
    cells = [json.loads(p.read_text()) for p in sorted(d.glob("[0-9][0-9].json"))]
    if [c["run_name"] for c in cells] != list(man["cells"]):
        sys.exit(f"{d}: the cells do not match manifest.json's cell list")
    for c in cells:
        if c.get("exp") != "b2" or c.get("b2", {}).get("arm") not in ARMS:
            sys.exit(f"{d}: {c.get('run_name')} is not a B2 cell")
    return man, cells


def finished_at(rd, summ=None):
    """(ISO time with offset, source) of a run's end: eval_summary.json's finished_at, else its
    modification time."""
    if summ and summ.get("finished_at"):
        return summ["finished_at"], "eval_summary.json finished_at"
    ts = (rd / "eval_summary.json").stat().st_mtime
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds"), (
        "eval_summary.json mtime"
    )


def check_b2_run(rd, cell, seed, ctx):
    """(latest config, eval_summary, segments) of a finished B2 run, after the run checks."""
    from cpfn.pfns.tasks import build_task  # torch-backed

    if missing := [f for f in ps.RUN_FILES if not (rd / f).exists()]:
        raise RunError(f"{rd}: no {', '.join(missing)}")
    cfg, meta, resolved, summ = (json.loads((rd / f).read_text()) for f in ps.RUN_FILES)
    name = cell["run_name"]
    if cfg.get("run_name") != name or meta.get("run_name") != name:
        raise RunError(f"{rd}: run_name {cfg.get('run_name')!r} (config) / "
                       f"{meta.get('run_name')!r} (meta.json), not {name!r}")  # fmt: skip
    if meta.get("seed") != seed:
        raise RunError(f"{rd}: meta.json names seed {meta.get('seed')}, not {seed}")
    if bad := [p for p in changed_paths(cell, cfg) if not ps._allowed(p)]:
        raise RunError(f"{rd}: config.json differs from its cell in {', '.join(bad)}")
    latest = cfg
    for c in sorted(rd.glob("config.resume*.json")):
        new = json.loads(c.read_text())
        if bad := [p for p in changed_paths(cfg, new) if not ps._allowed(p)]:
            raise RunError(f"{rd}: {c.name} differs from config.json in {', '.join(bad)}")
        latest = new
    if resolved != json.loads(json.dumps(build_task(cfg["task"]).resolved())):
        raise RunError(f"{rd}: resolved_task.json differs from the task its config resolves to")
    for k, d in ctx["designs"].items():
        if k in cfg["task"]["families"] and d != resolved.get("design"):
            raise RunError(f"{rd}: the set of {k} was built with another DesignSpec")
    if summ.get("steps_done") != cell["training"]["train_steps"]:
        raise RunError(f"{rd}: steps_done {summ.get('steps_done')} is not the cell's "
                       f"train_steps {cell['training']['train_steps']}")  # fmt: skip
    segments = [meta, *meta.get("resumes", [])]
    if not ps.ALLOW_DIRTY_RUNS and any(seg.get("git_dirty") for seg in segments):
        raise RunError(f"{rd}: a training segment ran from a dirty tree (--allow-dirty accepts it)")
    if not ps.ALLOW_DIRTY_RUNS and any(not seg.get("git_hash") for seg in segments):
        raise RunError(f"{rd}: a training segment has no git commit (--allow-dirty accepts it)")
    return latest, summ, segments


def run_status(rd, cell, seed, ctx):
    """One run's completion record for the deadline rule (no prediction or risk is read)."""
    name = f"{cell['run_name']}/seed{seed}"
    if not rd.exists():
        return None
    if not (rd / "eval_summary.json").exists():
        return {"run": name, "complete": False, "why": "no eval_summary.json"}
    steps = json.loads((rd / "eval_summary.json").read_text()).get("steps_done")
    if steps != cell["training"]["train_steps"]:
        return {"run": name, "complete": False, "why": f"steps_done {steps}"}
    when, source = finished_at(rd, json.loads((rd / "eval_summary.json").read_text()))
    rec = {"run": name, "complete": True, "finished_at": when, "finished_at_source": source}
    try:
        _, _, segments = check_b2_run(rd, cell, seed, ctx)
        rec["commits"] = [seg["git_hash"] for seg in segments]
    except RunError as e:
        rec["failed"] = str(e)
    return rec


def status(runs, cells, seeds, ctx, cutoff):
    recs, expected = [], []
    for c in cells:
        for s in seeds:
            expected.append(f"{c['run_name']}/seed{s}")
            r = run_status(Path(runs) / c["run_name"] / f"seed{s}", c, s, ctx)
            if r is not None:
                recs.append(r)
    commits = sorted({h for r in recs for h in r.get("commits", []) if h})
    same = True
    for h in [] if ps.ALLOW_DIRTY_RUNS else commits[1:]:
        if ps.training_code_same(commits[0], h) is not True:
            same = False
    deadline = prior_exp.h4_deadline(recs, expected, cutoff)
    deadline["training_commits"] = commits
    deadline["training_code_same"] = same
    if not same:
        deadline["confirmatory"] = False
    return recs, deadline


def record_final(deadline, written_at):
    """Whether a deadline status written at written_at (ISO with offset) can no longer change:
    every run finished by the cutoff, a run finished after it, or written at or after it."""
    cut = datetime.fromisoformat(deadline["cutoff"])
    return bool(deadline["confirmatory"] or deadline["late"]
                or datetime.fromisoformat(written_at) >= cut)  # fmt: skip


def read_record(path, head, recheck, why=""):
    """The cutoff record (b2_status.json), after its checks against the registration, the manifest
    and the recomputed status. why: a prefix for every refusal (the failed run checks, when the
    full analysis reads the record for them)."""
    raw = Path(path).read_bytes()
    rec = json.loads(raw)
    dl = rec.get("deadline", {})
    if dl.get("cutoff") != prior_exp.H4_CUTOFF:
        sys.exit(f"{why}{path}: deadline cutoff {dl.get('cutoff')!r} is not the registered "
                 f"{prior_exp.H4_CUTOFF}")  # fmt: skip
    for key in ("pairs", "seeds"):
        if rec.get(key) != head[key]:
            sys.exit(f"{why}{path}: its {key} {rec.get(key)} are not the manifest's {head[key]}")
    if not rec.get("written_at") or not record_final(dl, rec["written_at"]):
        sys.exit(f"{why}{path} is not final: written {rec.get('written_at')}, before the cutoff "
                 "with a run not yet finished (rerun --status-only at or after the cutoff)")  # fmt: skip
    if dl.get("confirmatory") != recheck["confirmatory"]:
        sys.exit(f"{why}{path} and the runs disagree: the record says H4 confirmatory "
                 f"{dl.get('confirmatory')}, the runs now say {recheck['confirmatory']} (late "
                 f"{recheck['late']}); a file time or a run changed after the record")  # fmt: skip
    return dl, {
        "path": str(path),
        "written_at": rec["written_at"],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


H4_FAILED_ROLE = (
    "not computable: B2 runs failed their run checks, treated like unfinished runs; exploratory, "
    "outside Holm"
)
FAILED_NOTE = (
    "B2's runs that failed their run "
    "checks (none missing or incomplete) are treated like unfinished runs; H4 is not computable, "
    "exploratory and outside Holm, and B1's analysis reads the deadline record (b2_status.json, "
    "written at the cutoff, which lists them) with prior_summary.py --b2-status. This file holds "
    "no H4, no costs and no per-run diagnostics (they would read the failed runs' outputs)"
)


def failed_runs(recs):
    """[{"run", "why"}] of the runs whose run checks failed, from the status records."""
    return [{"run": r["run"], "why": r["failed"]} for r in recs if r.get("failed")]


def not_computable(args, out, head, recs, deadline):
    """The full analysis when B2's runs failed their run checks and none is missing or incomplete
    (they are treated like unfinished runs): the deadline record (--status) is checked as always and must list the same failed runs (so that prior_summary.py --b2-status reads it);
    it is left as written at the cutoff (its SHA-256 and written_at are the deadline), and
    OUT/b2_summary.json is written without H4, naming the failed runs."""
    failed = failed_runs(recs)
    why = "; ".join(f"{f['run']}: {f['why']}" for f in failed)
    dl, record = read_record(args.status, head, deadline, why=f"run check failed ({why}): ")
    if sorted(dl.get("failed_checks") or []) != sorted(deadline["failed_checks"]):
        sys.exit(f"run check failed ({why}), but the deadline record {args.status} lists the failed "
                 f"runs {dl.get('failed_checks')}, the runs now {deadline['failed_checks']}: a run "
                 "changed after the record")  # fmt: skip
    h4 = {"computed": False, "confirmatory": False, "role": H4_FAILED_ROLE,
          "failed_runs": failed, "rule": FAILED_NOTE}  # fmt: skip
    summary = {**head, "versions": run_meta.package_versions(), "n_boot": args.n_boot,
               "seed": args.seed, "seed_mode": args.seed_mode, "ci": args.ci, "deadline": dl,
               "deadline_record": record, "deadline_recheck": deadline, "runs": recs,
               "failed_runs": failed, "h4": h4, "note": FAILED_NOTE}  # fmt: skip
    (out / "b2_summary.json").write_text(json.dumps(summary, indent=1, default=ps._json))
    print(f"H4 not computable: B2 runs failed their run checks ({why}); B1's analysis reads "
          f"{args.status} with prior_summary.py --b2-status; wrote {out / 'b2_summary.json'}")  # fmt: skip


def tail_preds(rd, k, cfg, summ, sha):
    """(tail steps, (C, N) predictions on fam_k at the last three curve points up to the run's
    budget), with the SHA-256 checks. Each failure is a RunError naming its check (FULL_CHECKS);
    a missing eval key, a corrupt eval_curve.jsonl or an unreadable prediction file is one too
    (prior_summary.eval_sha, curve_rows, load_pred)."""
    try:
        got = ps.eval_sha(rd, summ, k)
    except ps.RunError as e:
        raise RunError(str(e), CHECK_SHA_FINAL) from None
    if got != sha:
        raise RunError(f"{rd}: fam_{k} SHA-256 {got[:12]} differs from the manifest",
                       CHECK_SHA_FINAL)  # fmt: skip
    try:
        rows = ps.curve_rows(rd, f"fam_{k}")
    except ps.RunError as e:
        raise RunError(str(e), CHECK_TAIL) from None
    try:
        steps = prior_exp.tail_steps(rows, summ["steps_done"],
                                     cfg["training"]["eval_every_steps"], require_final=True)  # fmt: skip
    except ValueError as e:
        raise RunError(f"{rd}: the curve of fam_{k}: {e}", CHECK_TAIL) from None
    for st in steps:
        if rows[st].get("evalset_sha256") != sha:
            raise RunError(f"{rd}: fam_{k} SHA-256 at curve step {st} differs from the manifest",
                           CHECK_SHA_CURVE)  # fmt: skip
    try:
        preds = [ps.load_pred(rd, rd / "curve" / f"pred_fam_{k}_step{st}.npy") for st in steps]
    except ps.RunError as e:
        raise RunError(str(e), CHECK_PRED) from None
    return steps, np.stack(preds)


FULL_FAILURE_RULE = (
    "scripts/b2_summary.py's full analysis stopped on a run check that only the full analysis "
    "makes (the eval sets' SHA-256 against the pool manifest, the tail's curve points, a "
    "prediction file), which the deadline record (b2_status.json) does not list; B1's analysis "
    "proceeds without a B2 summary, on the deadline record (prior_summary.py --b2-status with "
    "--b2-failure, this file), and H4 is not computable, exploratory and outside Holm"
)


def full_failure(out, head, record, run, err, message):
    """Write OUT/b2_full_failure.json for a stop on a check only the full analysis makes: the stop
    message, the run and the check, the time, the git state,
    B2's pairs and seeds, and the --status record (path, written_at, SHA-256) the analysis ran
    with; a b2_summary.json left in OUT is removed (removed_summary). Says so on stderr."""
    path = out / FULL_FAILURE
    rec = {"kind": "b2_full_failure", "message": message, "run": run, "check": err.check,
           "detail": str(err),
           "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "git": head["git"], "configs": head["configs"],
           "rule_registered": head["rule_registered"], "pairs": head["pairs"],
           "seeds": head["seeds"], "status_record": record, "rule": FULL_FAILURE_RULE}  # fmt: skip
    stale = out / "b2_summary.json"
    if stale.exists():
        rec["removed_summary"] = {"path": str(stale), "sha256": run_meta.sha256_file(stale)}
        stale.unlink()
    path.write_text(json.dumps(rec, indent=1))
    print(f"b2_summary.py: the full analysis stopped on a check only it makes ({err.check}, "
          f"{run}); wrote {path}. B1's analysis reads the deadline record with prior_summary.py "
          f"--b2-status {record['path']} --b2-failure {path} (H4 not computable)", file=sys.stderr)  # fmt: skip


def diagnostics(rd, cell, S):
    """Per-run convergence diagnostics on the stratified ratio (reported, never used to drop)."""
    rows = _curve(rd, "stratified") if (rd / "eval_curve.jsonl").exists() else {}
    curve = {s: r["ratio"] for s, r in rows.items()}
    budget = cell["training"]["train_steps"]
    fc = b2_b4_design.full_context_step(b2_b4_design.P10_CURRICULUM)
    out = {"last_quarter_slope": b2_b4_design.last_quarter_slope(curve, budget, fc), "flat": {}}
    for b in sorted({budget, S}):
        try:
            out["flat"][str(b)] = b2_b4_design.flat_rule(curve, b)
        except (ValueError, IndexError, KeyError) as e:
            out["flat"][str(b)] = {"flat": None, "why": f"not computed: {e}"}
    return out


def sensitivity_h4(key, removed, inputs, seeds, args, h4_block):
    """One sensitivity analysis of H4 by the instability rule's mechanics: removed, [(run name,
    seed)] of any arm, are listed; their rep and acc runs leave H4 (each arm keeps its other seeds
    as its own seed group), and a pair whose rep or acc arm has none left is removed. key:
    ps.SENS_UNSTABLE (the unstable runs; its block has no rule or by-K entries),
    ps.SENS_COLLAPSED ((a): the collapsed runs) or ps.SENS_UNION ((b): both), whose blocks also
    carry the rule and excluded_pairs_by_K (every B2 pair is K = 1)."""
    gone = {}
    for name, s in removed:
        gone.setdefault(name, set()).add(s)
    keep = [i for i, inp in enumerate(inputs)
            if all(len(gone.get(g, ())) < len(seeds) for g in inp["groups"].values())]  # fmt: skip
    drop = [(n, s) for n, s in removed if n.endswith(("/rep", "/acc"))]
    sens = {} if key == ps.SENS_UNSTABLE else {"rule": ps.SENS_RULES[key]}
    sens.update({"excluded_runs": [f"{n}/seed{s}" for n, s in sorted(removed)],
                 "excluded_pairs": [list(inputs[i]["S"]) + [inputs[i]["j"]]
                                    for i in range(len(inputs)) if i not in keep]})  # fmt: skip
    if key != ps.SENS_UNSTABLE:
        sens["excluded_pairs_by_K"] = collapse_ref.excluded_pairs_by_K(
            [(len(inp["S"]), list(inp["S"]) + [inp["j"]], i not in keep)
             for i, inp in enumerate(inputs)])  # fmt: skip
    if drop and keep:
        J2 = prior_exp.joint_bootstrap([inputs[i] for i in keep], seeds, n_boot=args.n_boot,
                                       seed=args.seed, seed_mode=args.seed_mode, drop_runs=drop)  # fmt: skip
        dropped = {}
        for name, s in drop:
            dropped.setdefault(name, set()).add(s)
        sens["h4"] = h4_block(J2, [inputs[i] for i in keep], dropped)
    return sens


def _parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-mode", choices=list(prior_exp.SEED_MODES), default="shared")
    ap.add_argument("--ci", choices=["corrected", "joint"], default="corrected")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--status", default=None, help="the b2_status.json written at the cutoff")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--collapse-ref", default=None,
                    help="scripts/collapse_ref.py build's reference: the collapse diagnostic of "
                    "every B2 run and H4's sensitivity analyses (a) and (b) (the full analysis "
                    "only)")  # fmt: skip
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse(argv)
    commit, dirty = run_meta.git_state()
    if dirty and not args.allow_dirty:
        sys.exit("b2_summary.py refuses a tree with uncommitted changes (--allow-dirty to "
                 "override; the flag is recorded)")  # fmt: skip
    ps.ALLOW_DIRTY_RUNS = bool(args.allow_dirty)
    man, cells = load_configs(args.configs)
    seeds = [int(s) for s in man["seeds"]]
    runs = Path(args.runs) if args.runs else paths.runs_dir()
    evalsets = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fams = sorted({k for c in cells for k in c["task"]["families"]})
    pool_man = json.loads((evalsets / "pool_manifest.json").read_text())
    ctx = {"designs": ps.set_designs(evalsets, pool_man, fams)}
    recs, deadline = status(runs, cells, seeds, ctx, prior_exp.H4_CUTOFF)
    head = {
        "git": {"commit": commit, "dirty": bool(dirty), "allow_dirty": args.allow_dirty},
        "configs": str(args.configs),
        "rule_registered": man.get("rule_registered"),
        "pairs": man["pairs"],
        "seeds": seeds,
    }
    if args.status_only:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        final = record_final(deadline, now)
        (out / "b2_status.json").write_text(json.dumps({**head, "written_at": now, "final": final,
                                                        "deadline": deadline, "runs": recs},
                                                       indent=1))  # fmt: skip
        print(f"H4 confirmatory: {deadline['confirmatory']} (final: {final}); wrote "
              f"{out / 'b2_status.json'}")  # fmt: skip
        return
    # the collapse reference, read before any run; the full analysis only (--status-only reads no
    # risk)
    ref = collapse_ref.load(args.collapse_ref) if args.collapse_ref else None
    if args.status is None:
        sys.exit("the full analysis needs --status, the b2_status.json that --status-only wrote at "
                 "the cutoff (the deadline record)")  # fmt: skip

    bad = deadline["missing"] + deadline["incomplete"]
    if bad:
        sys.exit(f"B2 is not complete: {', '.join(bad)} (the analysis needs every registered run)")
    if deadline["failed_checks"]:
        # failed runs are treated like unfinished runs; the analysis does not stop, and H4 is not
        # computable
        return not_computable(args, out, head, recs, deadline)
    if not deadline["training_code_same"]:
        sys.exit(f"the B2 runs mix training code: commits {deadline['training_commits']}")
    recheck = deadline
    deadline, record = read_record(args.status, head, recheck)
    try:
        sets, pool, pman = bayes_map.load_sets(evalsets, families=fams)
    except ValueError as e:
        sys.exit(str(e))
    sha = {e["family"]: e["sha256"] for e in pman["sets"]}
    S = int(man["S"])
    preds, tails, stab, diag, unstable = {}, {}, [], [], []
    records, own_sets, collapsed = [], set(), []  # the collapse diagnostic
    for c in cells:
        arm, fam = c["b2"]["arm"], c["task"]["families"]
        for s in seeds:
            rd = runs / c["run_name"] / f"seed{s}"
            try:
                cfg, summ, _ = check_b2_run(rd, c, s, ctx)
                for k in fam:
                    steps, p = tail_preds(rd, k, cfg, summ, sha[k])
                    preds.setdefault((c["run_name"], k), []).append(p)
                    if tails.setdefault(arm, steps) != steps:
                        raise RunError(f"{rd}: the tail of fam_{k} is {steps}, other {arm} runs' "
                                       f"{tails[arm]}", CHECK_TAIL)  # fmt: skip
            except RunError as e:
                msg = f"SHA-256 or run check failed: {e}"
                if e.check in FULL_CHECKS:  # a check only the full analysis makes
                    full_failure(out, head, record, f"{c['run_name']}/seed{s}", e, msg)
                sys.exit(msg)
            st = prior_exp.run_stability(rd, fam)
            stab.append({"run": f"{c['run_name']}/seed{s}", **st})
            if st["unstable"]:
                unstable.append((c["run_name"], s))
            diag.append({"run": f"{c['run_name']}/seed{s}", **diagnostics(rd, c, S)})
            if ref is not None:  # the collapse diagnostic: every arm, on its own family sets
                own = [f"fam_{k}" for k in fam]
                own_sets.update(own)
                try:
                    pts = collapse_ref.collapsed_points(rd, own, ref)
                except ValueError as e:
                    sys.exit(f"collapse diagnostic: {e}")
                tail = collapse_ref.tail_ratio(rd, own, steps=tails[arm]) if pts else None
                records.append(collapse_ref.run_record(f"{c['run_name']}/seed{s}", list(fam),
                                                       len(fam), s, pts, tail, st["unstable"]))  # fmt: skip
                if pts:
                    collapsed.append((c["run_name"], s))
    P = {k: np.stack(v) for k, v in preds.items()}

    def arrs(p, arm, k):
        return P[(f"b2/{p['S'][0]}_add_{p['j']}/{arm}", k)]

    inputs, costs = [], []
    for p in man["pairs"]:
        if len(p["S"]) != 1:
            sys.exit(f"B2 pair {p} has K = {len(p['S'])}; H4 is a K = 1 statement")
        k, j = p["S"][0], p["j"]
        inputs.append(prior_exp.b2_pair_input(sets, pool, k, j,
                                              {"rep": arrs(p, "rep", j), "acc": arrs(p, "acc", j)},
                                              seeds))  # fmt: skip
        by = {}
        for q in (k, j):
            tau = sets[q]["tau"]
            fPp = prior_exp._reference(sets[q], pool, (k, j))
            fk = sets[q]["f"][:, list(pool).index(q)]
            R = {a: float(prior_exp._net_err(arrs(p, a, q), tau).mean()) for a in ARMS}
            R_fPp, R_fk = float(np.mean((fPp - tau) ** 2)), float(np.mean((fk - tau) ** 2))
            by[q] = {"R_rep": R["rep"], "R_acc": R["acc"], "R_orc": R["orc"], "R_fPp": R_fPp,
                     "R_fk": R_fk, **b2_b4_design.three_costs(R["rep"], R["acc"], R["orc"],
                                                               R_fPp, R_fk)}  # fmt: skip
        costs.append({"pair": [k, j], "role": p.get("role"), "by_set": by,
                      "full_context_steps": {c["b2"]["arm"]: c["b2"]["full_context_steps"]
                                             for c in cells
                                             if c["b2"]["S"] == [k] and c["b2"]["j"] == j}})  # fmt: skip

    def h4_block(J, pairs, dropped=None):
        res = {kind: prior_exp.h4_share(J, kind=kind) for kind in ("joint", "corrected")}
        return {"r": res[args.ci]["r"], "null": prior_exp.H4_NULL,
                "n_pairs": res[args.ci]["n_pairs"], "ci_kind": args.ci,
                "ci": res[args.ci]["ci"], "p": res[args.ci]["p"],
                "ci_by_kind": {kind: r["ci"] for kind, r in res.items()},
                "p_by_kind": {kind: r["p"] for kind, r in res.items()},
                "pairs": res[args.ci]["pairs"], "bootstrap_role": BOOTSTRAP_ROLE,
                "seed_t": h4_seed_t(pairs, seeds, args.n_boot, args.seed, dropped)}  # fmt: skip

    J = prior_exp.joint_bootstrap(inputs, seeds, n_boot=args.n_boot, seed=args.seed,
                                  seed_mode=args.seed_mode)  # fmt: skip
    role = ("confirmatory (deadline met)" if deadline["confirmatory"] else
            "exploratory: B2 missed the deadline rule")  # fmt: skip
    h4 = {"confirmatory": deadline["confirmatory"], "role": role, **h4_block(J, inputs),
          "tail_steps": tails, "seed_groups": J["seed_groups"],
          "resampling": "B2's own joint bootstrap (task indices per family set, the seed draw of "
          "--seed-mode), not B1's resamples",
          "definition": "r = sum_pairs (E_j,rep - E_j,acc) / sum_pairs E_j,rep on Q_j against "
          "f_P', H0: r <= 1/2, one-sided"}  # fmt: skip
    # the instability rule's sensitivity analysis: unstable rep or acc runs removed (each arm keeps its stable
    # seeds as its own seed group); a pair whose rep or acc arm has none left is removed
    sens = sensitivity_h4(ps.SENS_UNSTABLE, unstable, inputs, seeds, args, h4_block)
    summary = {
        **head,
        "versions": run_meta.package_versions(),
        "evalsets": str(evalsets),
        "sets": [{"family": k, "sha256": sha[k]} for k in fams],
        "n_boot": args.n_boot,
        "seed": args.seed,
        "seed_mode": args.seed_mode,
        "seed_mode_reading": "B2 uses B1's seed mode, set by item 13's rule (an "
        "operationalization). In independent mode a pair's rep and acc runs share the pair's seed "
        "draw.",
        "ci": args.ci,
        "deadline": deadline,
        "deadline_record": record,
        "deadline_recheck": recheck,
        "runs": recs,
        "h4": h4,
        "costs": costs,
        "costs_note": "Prop. 4's three costs at the point (descriptive)",
        "stability": {
            "rule": "each own set and the stratified risk; reported, never dropped",
            "runs": stab,
            "unstable": [x["run"] for x in stab if x["unstable"]],
        },
        "diagnostics": diag,
        "sensitivity_excluding_unstable": sens,
        "missing": [
            "percentile CIs of the descriptive split c_gate and c_comp (point estimates only)",
            "the P10 reference cell's check (make_b3_configs.py --check-p10), run separately",
        ],
    }
    if ref is not None:
        # the collapse diagnostic, and H4's sensitivity analyses (a) without the collapsed runs and (b) without the unstable or collapsed runs
        summary["collapse"] = collapse_ref.summarize(
            records, collapse_ref.reference_record(args.collapse_ref), ref, own_sets
        )
        union = unstable + [r for r in collapsed if r not in unstable]
        for key, removed in ((ps.SENS_COLLAPSED, collapsed), (ps.SENS_UNION, union)):
            summary[key] = sensitivity_h4(key, removed, inputs, seeds, args, h4_block)
    stale = out / FULL_FAILURE  # one outcome in OUT
    if stale.exists():
        summary["removed_full_failure"] = {"path": str(stale),
                                           "sha256": run_meta.sha256_file(stale)}  # fmt: skip
        stale.unlink()
    (out / "b2_summary.json").write_text(json.dumps(summary, indent=1, default=ps._json))
    print(f"H4: r = {h4['r']:.4f}, p ({args.ci}) = {h4['p']:.4g}, "
          f"{'confirmatory' if deadline['confirmatory'] else 'exploratory'}; wrote "
          f"{out / 'b2_summary.json'}")  # fmt: skip


if __name__ == "__main__":
    main()
