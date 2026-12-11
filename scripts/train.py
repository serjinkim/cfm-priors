"""Train the GPT-2 in-context model on one config cell.

Usage: python scripts/train.py --config configs/smoke/00.json --seed 0 [--device cpu] [--skip-done]

Configs are cells without a seed; the seed comes from --seed. Outputs go to
$CPFN_DATA/runs/<run_name>/seed<s>/, and rerunning the same command resumes from state.pt.
--skip-done exits without training when the run already finished its train_steps, so a
requeued job retrains only the unfinished runs.
"""

import argparse
import json
from pathlib import Path

from cpfn.pfns.train import train
from cpfn.utils import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if "seed" in cfg:
        raise SystemExit("configs are cells without a seed; pass --seed instead")
    done = paths.run_dir(cfg["run_name"], args.seed) / "eval_summary.json"
    steps = cfg.get("training", {}).get("train_steps")
    if args.skip_done and done.exists() and json.loads(done.read_text())["steps_done"] == steps:
        print(f"{done.parent} already finished {steps} steps; skipped")
        return
    result = train(cfg, args.seed, device=args.device)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
