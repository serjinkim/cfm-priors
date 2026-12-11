"""Study 2's pilot selection rule, applied with no human decision.

Usage:
  python scripts/s2_select.py --pilot-cells DIR --runs ROOT [ROOT ...] \
      --ref results/b1/collapse_ref.json --out CHOICE --deadline ISO [--wait] [--allow-dirty]

Reads the pilot's manifest.json (scripts/make_s2_configs.py pilot), finds each (setting, prior,
seed) run under any --runs root (<root>/s2_pilot/<setting>/<prior>/seed<k>), and per setting counts
the finished runs, the collapsed runs (scripts/collapse_ref.py's registered definition, on the
prior's own family sets; probe rows against their own R_zero), the pooled between-seed SD of
the tail-3 stratified ratio, and the median tail-3 stratified ratio. The selection rule,
registered before the pilot:
  1. a setting is eligible when every one of its runs finished by the deadline (its
     eval_summary.json written at or before --deadline); a candidate is also eligible only
     if its median tail ratio is at most NONINF x the control's (C0, Study 1's setting);
  2. lowest number of collapsed runs (equal denominators);
  3. among those, the settings whose pooled SD is within SD_TIE of the lowest are tied;
  4. among tied settings, the one closest to Study 1's setting, in the registered order C0 (Study
     1's setting), C1 (clipping), C2 (lr 3e-4), C3 (Adam beta2 0.95);
  5. if C0 itself is not eligible (a run unfinished at the deadline), or nothing is eligible, the
     choice is Study 1's setting (C0).
Since C0 is among the settings, a candidate is chosen only if it is not worse than Study 1's
setting under steps 2 to 4. A run whose tail-3 stratified ratio is not finite (a diverged run)
counts as collapsed and is left out of the median and the SD. With --wait the script waits
(polling every 5 minutes, never past the deadline) until every pilot run has finished or the
deadline has passed, then applies the rule to the runs finished by the deadline; each run's
finishing time is in the table. A half-written eval_summary.json is "not finished yet". CHOICE is
never overwritten: an existing file stops the script, and --rewrite-if-same rewrites it only if the
new choice and training keys equal the old.
Writes CHOICE: the chosen setting, its training keys (for make_s2_configs.py main), the table, the
rule, the inputs' record and the git state, and prints its SHA-256 ("choice SHA-256 <hex>").
A --runs root whose s2_pilot folder cannot be read stops the script before anything is written
(never a silent selection on fewer runs). --fallback-own-seeds (fallback A, when the part_b pilot
runs cannot be read) applies the same rule, thresholds unchanged, to the seeds of the manifest's
seed_split["part_a"] only; the choice records it ("fallback": "A", "seeds_read").
--solo is path (ii): every pilot run under one --runs root, all eight seeds, the rule unchanged.
The choice records "path": "i" or "ii" and "fallback": null or "A"; the log prints both.
"""

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collapse_ref as cr

from cpfn.utils import run_meta

CONTROL = "C0"
CLOSENESS = ("C0", "C1", "C2", "C3")  # closest to Study 1 first
NONINF = 1.05  # a candidate's median tail ratio at most 5% above the control's
SD_TIE = 0.10  # pooled SDs within 10% of the lowest are tied
POLL_SECONDS = 300
RULE = __doc__.split("registered before the pilot:")[1].split("Since C0")[0].strip()


def run_dir(roots, setting, prior, seed):
    for r in roots:
        d = Path(r) / "s2_pilot" / setting / prior / f"seed{seed}"
        if d.exists():
            return d
    return None


def finished(d, steps, deadline):
    """(finished by the deadline, finishing time): eval_summary.json says steps_done == steps and
    was written (mtime) at or before deadline (a POSIX time; None: no deadline). A missing or
    half-written file is not finished yet."""
    f = d / "eval_summary.json" if d else None
    if not f or not f.exists():
        return False, None
    try:
        done = json.loads(f.read_text()).get("steps_done") == steps
        t = f.stat().st_mtime
    except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
        return False, None
    if not done:
        return False, None
    return (deadline is None or t <= deadline), t


def sleep_seconds(now, until):
    """The next poll's sleep: POLL_SECONDS, never past until."""
    return max(0.0, min(float(POLL_SECONDS), until - now))


def run_record(d, prior, ref):
    own = [f"fam_{k}" for k in prior.split("+")]
    pts = cr.collapsed_points(d, own, ref)
    tail = cr.tail_ratio(d, ["stratified"])["stratified"]
    bad = tail is not None and not math.isfinite(tail)
    return {"collapsed": bool(pts) or bad, "collapsed_steps": sorted({p["step"] for p in pts}),
            "tail3_stratified": None if bad else tail, "nonfinite_tail": bad}  # fmt: skip


def pooled_sd(by_prior):
    """sqrt(mean over priors of the between-seed variance of the tail ratio), finished runs."""
    v = [statistics.variance(x) for x in by_prior.values() if len(x) >= 2]
    return math.sqrt(sum(v) / len(v)) if v else None


def check_readable(roots):
    """Every --runs root's s2_pilot folder must be readable, or SystemExit (fail loudly)."""
    for r in roots:
        d = Path(r) / "s2_pilot"
        try:
            ok = d.is_dir() and os.access(d, os.R_OK | os.X_OK)
            if ok:
                list(d.iterdir())
        except OSError:
            ok = False
        if not ok:
            sys.exit(f"cannot read {d}: the selection needs every pilot root (fallback A is "
                     "--fallback-own-seeds, run only on purpose)")  # fmt: skip


def evaluate(manifest, roots, ref, steps, seeds=None, deadline=None):
    table = {}
    seeds = manifest["seeds"] if seeds is None else seeds
    for setting, training in manifest["settings"].items():
        runs, by_prior, tails = [], {}, []
        for prior in manifest["priors"]:
            for seed in seeds:
                d = run_dir(roots, setting, prior, seed)
                ok, t = finished(d, steps, deadline)
                rec = {"prior": prior, "seed": seed, "dir": str(d) if d else None,
                       "finished": ok, "after_deadline": t is not None and not ok,
                       "finished_at": (dt.datetime.fromtimestamp(t).astimezone()
                                       .isoformat(timespec="seconds") if t else None)}  # fmt: skip
                if rec["finished"]:
                    rec.update(run_record(d, prior, ref))
                    if rec["tail3_stratified"] is not None:
                        by_prior.setdefault(prior, []).append(rec["tail3_stratified"])
                        tails.append(rec["tail3_stratified"])
                runs.append(rec)
        table[setting] = {
            "training": training,
            "n_runs": len(runs),
            "n_finished": sum(r["finished"] for r in runs),
            "n_collapsed": sum(bool(r.get("collapsed")) for r in runs),
            "pooled_sd": pooled_sd(by_prior),
            "median_tail3": statistics.median(tails) if tails else None,
            "closeness_rank": CLOSENESS.index(setting),
            "runs": runs,
        }
    return table


def choose(table):
    """The registered rule on the table; returns (chosen, reasons)."""
    reasons = []
    c0 = table[CONTROL]
    if c0["n_finished"] < c0["n_runs"] or c0["median_tail3"] is None:
        return CONTROL, ["the control has unfinished runs: Study 1's setting is kept (step 5)"]
    elig = []
    for s, t in table.items():
        if t["n_finished"] < t["n_runs"] or t["pooled_sd"] is None:
            reasons.append(f"{s}: not eligible, {t['n_finished']} of {t['n_runs']} runs finished")
            continue
        if s != CONTROL and t["median_tail3"] > NONINF * c0["median_tail3"]:
            reasons.append(f"{s}: not eligible, median tail ratio {t['median_tail3']:.4f} > "
                           f"{NONINF} x the control's {c0['median_tail3']:.4f}")  # fmt: skip
            continue
        elig.append(s)
    low = min(table[s]["n_collapsed"] for s in elig)
    best = [s for s in elig if table[s]["n_collapsed"] == low]
    reasons.append(f"fewest collapsed runs ({low}): {best}")
    sd = min(table[s]["pooled_sd"] for s in best)
    tied = [s for s in best if table[s]["pooled_sd"] <= (1 + SD_TIE) * sd]
    reasons.append(f"pooled SD within {SD_TIE:.0%} of {sd:.4f}: {tied}")
    chosen = min(tied, key=CLOSENESS.index)
    reasons.append(f"closest to Study 1's setting among them: {chosen}")
    return chosen, reasons


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot-cells", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", required=True, help="ISO time with offset")
    ap.add_argument("--wait", action="store_true", help="poll until all finished or the deadline")
    ap.add_argument("--rewrite-if-same", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument(
        "--solo",
        action="store_true",
        help="path (ii): all 96 pilot runs under one --runs root",
    )
    ap.add_argument("--fallback-own-seeds", action="store_true",
                    help="fallback A: the part_a pilot seeds only")  # fmt: skip
    a = ap.parse_args(argv)
    if a.solo and (a.fallback_own_seeds or len(a.runs) != 1):
        sys.exit("--solo (path ii) takes one --runs root and no fallback")
    commit, status = run_meta.git_state()
    dirty = bool(status)
    if dirty and not a.allow_dirty:
        sys.exit("s2_select.py runs from a clean tree (or pass --allow-dirty, recorded)")
    out_path = Path(a.out)
    old = None
    if out_path.exists():
        if not a.rewrite_if_same:
            sys.exit(f"{out_path} exists: the choice is never overwritten; submit the main cells "
                     "from it with scripts/slurm/train_array.sbatch")  # fmt: skip
        old = json.loads(out_path.read_text())
    deadline = dt.datetime.fromisoformat(a.deadline)
    if deadline.tzinfo is None:
        sys.exit(f"--deadline {a.deadline} needs a UTC offset")
    cells = Path(a.pilot_cells)
    manifest = json.loads((cells / "manifest.json").read_text())
    steps = json.loads((cells / "00.json").read_text())["training"]["train_steps"]
    check_readable(a.runs)
    ref = cr.load(a.ref)
    seeds = manifest["seed_split"]["part_a"] if a.fallback_own_seeds else manifest["seeds"]
    want = len(manifest["settings"]) * len(manifest["priors"]) * len(seeds)
    until = deadline.timestamp()
    while a.wait and time.time() < until:
        n = sum(finished(run_dir(a.runs, s, p, k), steps, until)[0] for s in manifest["settings"]
                for p in manifest["priors"] for k in seeds)  # fmt: skip
        print(f"{dt.datetime.now().astimezone().isoformat(timespec='seconds')}: {n} of {want} "
              "finished", flush=True)  # fmt: skip
        if n == want:
            break
        time.sleep(sleep_seconds(time.time(), until))
    table = evaluate(manifest, a.runs, ref, steps, seeds, until)
    chosen, reasons = choose(table)
    if old is not None and (old.get("chosen"), old.get("training")) != (
        chosen,
        manifest["settings"][chosen],
    ):
        sys.exit(f"{out_path} differs from the new choice ({old.get('chosen')} against {chosen}); "
                 "not rewritten")  # fmt: skip
    out = {
        "what": "Study 2's pilot selection",
        "chosen": chosen,
        "training": manifest["settings"][chosen],
        "reasons": reasons,
        "rule": RULE,
        "constants": {"control": CONTROL, "noninf": NONINF, "sd_tie": SD_TIE,
                      "closeness": list(CLOSENESS)},
        "path": "ii" if a.solo else "i",
        "fallback": "A" if a.fallback_own_seeds else None,
        "deadline": a.deadline,
        "seeds_read": list(seeds),
        "table": table,
        "inputs": {"pilot_manifest_sha256": hashlib.sha256(
            (cells / "manifest.json").read_bytes()).hexdigest(),
            "collapse_ref": cr.reference_record(a.ref), "runs_roots": a.runs},
        "git": {"commit": commit, "dirty": dirty, "allow_dirty": a.allow_dirty},
        "written_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }  # fmt: skip
    # atomic: a watcher may copy the file as soon as it exists
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    if old is None:
        with contextlib.suppress(FileExistsError):
            os.link(tmp, out_path)  # never replaces a file written meanwhile
        if (
            hashlib.sha256(out_path.read_bytes()).digest()
            != hashlib.sha256(tmp.read_bytes()).digest()
        ):
            tmp.unlink()
            sys.exit(f"{out_path} appeared while selecting; not overwritten")
        tmp.unlink()
    else:
        os.replace(tmp, out_path)
    print(f"choice SHA-256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()} {a.out}")
    print(f"path {out['path']}, fallback {out['fallback'] or 'none'}")
    print(f"chosen {chosen}: {manifest['settings'][chosen]}")
    for r in reasons:
        print(" ", r)


if __name__ == "__main__":
    main()
