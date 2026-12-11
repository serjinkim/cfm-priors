"""B0, the exact Bayes map over the family pool (a CPU job).

Usage:
  python scripts/b0_map.py a [--evalsets DIR] [--out DIR] [--bank-size 12] [--allow-dirty]
                           [--partial-pool]
  python scripts/b0_map.py b --bank A,B,... [--kmax 6] [--workers 16]
                           [--evalsets DIR] [--out DIR] [--allow-dirty]
  python scripts/b0_map.py ci --design DESIGN.json [--n-boot 2000] [--seed 0]
                           [--evalsets DIR] [--out DIR] [--allow-dirty]

Reads the pool sets listed in DIR/pool_manifest.json (default $CPFN_DATA/evalsets) and checks
each set's SHA-256 against it. Writes to --out (default $CPFN_DATA/runs/b0/stage_a, or
stage_b for b and ci):
- a: table.csv, one row per ordered pair (S = {k}, j) of the pool (cpfn.eval.bayes_map),
  and proposed_bank.json, a candidate bank with a reason per family. Stage a needs a set
  for every pool family: it refuses a manifest that lists fewer (a partial build) unless
  --partial-pool, which the summary records with the missing families;
- b: table.csv.gz, point estimates for every S within --bank with |S| <= --kmax and every j
  not in S, written as the rows come (--workers processes; the rows and their order do not
  depend on it). No CIs: they are computed for the B1 design's pairs only;
- ci: ci.csv, point estimates, paired bootstrap CIs, and the measurable rule for the pairs of
  a B1 design (design.json of scripts/make_b1_configs.py; its bank must have sets). Pairs
  with K > --kmax of stage b (|S| = 7 to 8) appear only here, not in table.csv.gz;
- summary.json (summary_ci.json for ci): the git commit, package versions, the sets and their
  SHA-256, the settings, counts, for stage a the noise check of P3 to P6 (bayes_map.noise_check)
  and of (Ckappa) (bayes_map.kappa_check), and the largest per-task residual of Lemma 1's
  identity, which must be finite and <= 1e-10. The residual checks the code's arithmetic and
  Assumption A (uniform weights, P' restricted to S proportional to P), not the references: a
  wrong reference passes it too. A non-finite value in a set or a row fails.
Refuses a tree with uncommitted changes, and pool sets whose pool_manifest.json was built from
one (or has no commit), unless --allow-dirty; the summary records both (git, and
inputs.pool_manifest_git: the commit the sets were built at).
Set OMP_NUM_THREADS=1 with --workers > 1, so the processes do not oversubscribe the cores.
"""

import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

from cpfn.eval import bayes_map
from cpfn.utils import paths, run_meta

RESID_MAX = 1e-10


def worse_resid(a, b):
    """The larger residual, NaN if either is NaN (max(0.0, nan) would return 0.0)."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return max(a, b)


def check_resid(resid):
    """Exit unless Lemma 1's largest per-task residual is finite and <= RESID_MAX."""
    if not resid <= RESID_MAX:  # also catches NaN
        sys.exit(f"Lemma 1's per-task identity is off by {resid:.3g}")


def _fmt(r):
    return {k: (f"{v:.7g}" if isinstance(v, float) else v) for k, v in r.items()}


def _max_resid(rows):
    resid = 0.0
    for r in rows:
        resid = worse_resid(resid, r["lemma_resid"])
    return resid


def write_table(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(_fmt(r))


def stream_table(rows, path, kmax):
    """Write rows to a gzipped CSV as they come; return the counts the summary needs."""
    n, resid, by_K = 0, 0.0, {str(K): [0, 0] for K in range(1, kmax + 1)}
    with gzip.open(path, "wt", newline="") as f:
        w = None
        for r in rows:
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r))
                w.writeheader()
            w.writerow(_fmt(r))
            n += 1
            resid = worse_resid(resid, r["lemma_resid"])
            by_K[str(r["K"])][0] += bool(r["point_measurable"])
            by_K[str(r["K"])][1] += 1
    return n, resid, by_K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["a", "b", "ci"])
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--bank-size", type=int, default=12)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--design", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--partial-pool", action="store_true", help="stage a on a partial pool")
    args = ap.parse_args()

    git = run_meta.script_git_state("b0_map.py", args.allow_dirty)
    if args.stage == "b" and not args.bank:
        sys.exit("stage b needs --bank, the bank fixed after stage a")
    if args.stage == "ci" and not args.design:
        sys.exit("stage ci needs --design, a B1 design.json")
    evalsets = Path(args.evalsets) if args.evalsets else paths.evalsets_dir()
    man_path = evalsets / "pool_manifest.json"
    if not man_path.exists():
        sys.exit(f"{man_path} is missing; build the pool sets with make_evalsets.py --pool")
    sets_git = run_meta.input_git(json.loads(man_path.read_text()), str(man_path), args.allow_dirty)
    sub = "stage_a" if args.stage == "a" else "stage_b"
    out = Path(args.out) if args.out else paths.runs_dir() / "b0" / sub
    design = json.loads(Path(args.design).read_text()) if args.design else None
    bank = design["bank"] if design else (args.bank.split(",") if args.bank else None)

    t0 = time.perf_counter()
    try:
        sets, pool, man = bayes_map.load_sets(evalsets, families=bank)
    except ValueError as e:
        sys.exit(str(e))
    print(f"loaded {len(sets)} sets from {evalsets} ({time.perf_counter() - t0:.0f} s)", flush=True)
    missing = [k for k in pool if k not in sets] if args.stage == "a" else []
    if missing and not args.partial_pool:
        sys.exit(f"stage a needs a set for every pool family; {len(missing)} have none in "
                 f"{evalsets / 'pool_manifest.json'} (--partial-pool to run on the rest)")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)  # only after every refusal, so none leaves a folder

    summary = {
        "stage": args.stage,
        "git": git,
        "inputs": {"pool_manifest_git": sets_git},
        "versions": run_meta.package_versions(),
        "evalsets": str(evalsets),
        "N": man["N"],
        "sets": [
            {"family": e["family"], "file": e["file"], "sha256": e["sha256"]}
            for e in man["sets"]
            if e["family"] in sets
        ],
        "delta_b_min": bayes_map.DELTA_B_MIN,
    }
    if args.stage == "a":
        summary["partial_pool"], summary["missing_families"] = bool(missing), missing
        rows = bayes_map.pairs_table(sets, pool)
        prop = bayes_map.propose_bank(rows, {k: pool[k] for k in pool if k in sets},
                                      size=args.bank_size)  # fmt: skip
        (out / "proposed_bank.json").write_text(
            json.dumps({"bank": prop, "size": args.bank_size}, indent=1)
        )
        summary["pairs"] = len(rows)
        summary["point_measurable"] = sum(r["point_measurable"] for r in rows)
        summary["proposed_bank"] = [p["family"] for p in prop]
        summary["noise_check"] = bayes_map.noise_check(rows)
        summary["kappa_check"] = bayes_map.kappa_check(rows)
    elif args.stage == "b":
        n, resid, by_K = stream_table(
            bayes_map.subsets_points(sets, pool, bank, kmax=args.kmax, workers=args.workers),
            out / "table.csv.gz", args.kmax,
        )  # fmt: skip
        summary.update(bank=bank, kmax=args.kmax, workers=args.workers, pairs=n,
                       point_measurable_by_K=by_K, lemma_resid_max=resid,
                       seconds=time.perf_counter() - t0)  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"wrote {n} rows to {out / 'table.csv.gz'} ({summary['seconds']:.0f} s)")
        check_resid(resid)
        return
    else:
        rows = bayes_map.pairs_ci(sets, pool, design["pairs"], n_boot=args.n_boot,
                                  seed=args.seed)  # fmt: skip
        summary.update(bank=bank, design=str(args.design), design_n_priors=design["n_priors"],
                       design_rng=design["rng"], n_boot=args.n_boot, seed=args.seed,
                       pairs=len(rows), measurable=sum(r["measurable"] for r in rows))  # fmt: skip
        summary["lemma_resid_max"] = _max_resid(rows)
        summary["seconds"] = time.perf_counter() - t0
        write_table(rows, out / "ci.csv")
        (out / "summary_ci.json").write_text(json.dumps(summary, indent=1))
        print(f"wrote {len(rows)} rows to {out / 'ci.csv'} ({summary['seconds']:.0f} s)")
        check_resid(summary["lemma_resid_max"])
        return
    summary["lemma_resid_max"] = _max_resid(rows)
    summary["seconds"] = time.perf_counter() - t0
    write_table(rows, out / "table.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {len(rows)} rows to {out} ({summary['seconds']:.0f} s)")
    check_resid(summary["lemma_resid_max"])


if __name__ == "__main__":
    main()
