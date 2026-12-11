"""Score saved snapshots on other eval sets (cpfn.eval.rescore).

Usage: python scripts/rescore.py (--run SEED_DIR | --runs DIR) [--step K] [--sets fam_A,...]
                                 [--evalsets DIR] [--out DIR] [--device cuda] [--no-reuse]

--run is one seed<s>/ directory; --runs scores every seed*/ in DIR. --step defaults to the
final model. --sets defaults to the bank's family sets (fam_<k> for k in b1_design.BANK).
Writes <out>/<run_name>/seed<s>/step<k>/pred_<set>.npy and rescore.json (default out
$CPFN_DATA/rescore), never into the run's folder.
Family sets W, M, S reuse the run's predictions on the earlier conf_* sets with the same tasks
when it scored them (pool_manifest.json same_tasks_as); --no-reuse scores them afresh.
"""

import argparse
import sys
from pathlib import Path

from cpfn.eval import rescore
from cpfn.eval.b1_design import BANK


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--runs")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--sets", default=",".join(f"fam_{k}" for k in BANK))
    ap.add_argument("--evalsets", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-reuse", action="store_true")
    args = ap.parse_args()
    runs = [Path(args.run)] if args.run else sorted(Path(args.runs).glob("seed*"),
                                                    key=lambda p: int(p.name[4:]))  # fmt: skip
    if not runs:
        sys.exit(f"no seed*/ runs in {args.runs}")
    for rd in runs:
        try:
            r = rescore.rescore(rd, args.sets.split(","), step=args.step,
                                evalsets_dir=args.evalsets, out_root=args.out,
                                device=args.device, reuse=not args.no_reuse)  # fmt: skip
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"{rd}: {e}")
        reused = sum(s["reused_from"] is not None for s in r["sets"].values())
        st = r["stratified"]
        tail = f", stratified ratio {st['ratio']:.4f}" if st else ""
        print(f"{rd} step {r['step']}: {len(r['sets'])} sets ({reused} reused){tail} -> {r['dir']}")


if __name__ == "__main__":
    main()
