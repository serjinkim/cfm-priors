# Reproducing the paper

There are two levels. The first rebuilds every figure, table and number of the paper from the
committed results on a laptop, in a few minutes. The second reruns everything from the evaluation
sets, which needs a GPU cluster (about 1,100 training runs of about 1.2 GPU-hours each on an
NVIDIA L40S).

Every command runs from the repository root, in the environment of the README.

## 1. From the committed results (CPU)

```bash
scripts/download_assets.sh      # results/b0/stage_b/table.csv.gz, the exact Bayes map (148 MB)
scripts/reproduce_figures.sh    # everything below, into outputs/
```

| Paper element | Output | Command (inside `reproduce_figures.sh`) |
| --- | --- | --- |
| Fig. 1, the Bayes map with the trained additions | `outputs/fig1/fig1_b0_map_s2b.pdf` | `analysis/explore/fig1.py --study s2b` |
| Fig. 2 (new-family excess by prior size), Fig. 3 (equivalence by addition), the near-addition tables | `outputs/s2/` | `analysis/make_report.py --s2` |
| Pilot table (Appendix A) | `outputs/s2_pilot/` | `analysis/make_report.py --s2-pilot` |
| Fig. 4 (`outputs/ood_s2/s2_ood.pdf`) and the out-of-prior table (Appendix C) | `outputs/ood_s2/`, `outputs/ood25/`, `outputs/ood7/` | `analysis/explore/s2_ood.py` on `results/ood_inputs/` |
| Bayes-map summaries and regressions (Section 5, Appendix C) | `outputs/b0/`, `outputs/b0_stage_b/` | `analysis/explore/b0.py`, `analysis/make_report.py --b0-b` |
| Earlier experiment, collapse counts, exposure and capacity controls (Appendix C) | `outputs/report/` | `analysis/make_report.py --b1 --b2 ...` |

Each output folder has a `manifest.json` with the SHA-256 of every input and output. The CSV and
TeX tables equal the committed ones in `results/`; manifests differ in their git fields, and PDFs
in their creation date. The paper's Figs. 1 and 3 were rendered with matplotlib 3.10.8; with it they are
pixel-identical to the paper, and with the pinned 3.11.2 only the text rendering differs slightly.

Numbers quoted in the text come from these files:

| Paper | Study name in the code | Source |
| --- | --- | --- |
| Bayes map (Section 5) | `b0` | `results/b0/stage_b/summary.json`, `descriptive_p23_p25.json`, `results/explore/B0/` |
| Near additions (Sections 6.1, 6.2) | `s2` | `results/s2/summary/prior_summary.json`, `results/s2/report_tables/` |
| Far additions (Section 6.3) | `s2b` | `results/s2b/summary/s2b_summary.json`, `per_pair.csv` |
| Pilot (Appendix A) | `s2` pilot | `results/s2/selection/` |
| Families outside the training prior | `s2`, `s2b` | `results/s2/ood/`, `results/s2b/ood25/`, `results/s2b/ood7/` |
| Earlier experiment (learning rate 1e-3) | `b1` | `results/b1/summary/prior_summary.json`, `results/collapse/b1.json`, `results/explore/b1_data/` |
| Extra-exposure and family-label controls | `b2` | `results/b2/summary/b2_summary.json`, `results/b2/explore/` |
| Trajectory and dilution controls | `b3` | `results/b3/` |
| Capacity control | `b4` | `results/b4/explore/` |
| Collapse diagnostic | all | `results/explore/collapse/`, `results/*/collapse_*.json` |

`results/ood_inputs/` holds the per-run `eval_summary.json` files of the near and far additions (504
runs); the out-of-prior analysis reads only these. The other per-run outputs (learning curves,
predictions, checkpoints; about 2 GB for the earlier experiment alone) are not in the repository.

## 2. From scratch (GPU)

Data goes to `$CPFN_DATA` (default `./data`).

### Evaluation sets and the exact Bayes map (CPU)

```bash
python scripts/make_evalsets.py "$CPFN_DATA/evalsets"            # the K = 1 confounding sets
python scripts/make_evalsets.py "$CPFN_DATA/evalsets" --pool --earlier-dir "$CPFN_DATA/evalsets"   # one set per family (54 sets, 2.8 GB)
python scripts/b0_map.py a                                       # stage a: every pair of the pool
python scripts/b0_map.py b --bank W,I0.237,I0.316,M,I0.75,S,I1.33,I1.78,I2.37,V1e0.4,V1e0.8,V1e1.6,V4e0.8,V4e1.6,D1_0.2,D2_0.2,D3_0.2,D1_0.05,D2_0.05,D3_0.05 \
    --kmax 6 --workers 16                                        # stage b: 875,900 expansions, about 12 CPU-hours
```

The family sets are built from fixed seeds; the committed manifest
`results/evalsets/pool_manifest.json` lists their SHA-256s. A build on another machine may differ
in the last bits of some floats (BLAS), so compare risks, not hashes.

### Training

One run is one config cell and one seed:

```bash
python scripts/train.py --config configs/s2/main/00.json --seed 10
```

`scripts/slurm/train_array.sbatch` runs a folder of cells as a SLURM array, four runs per GPU:

```bash
CFG_DIR=configs/s2/main SEEDS="10 11 12 13" sbatch --array=0-47 scripts/slurm/train_array.sbatch
```

| Study | Cells | Seeds | Runs |
| --- | --- | --- | --- |
| K = 1 reference cell | `configs/run0/k1_strong_L8.json` | 0 to 2 | 3 (200,000 steps) |
| Near additions (`s2`) | `configs/s2/main` (48 priors) | 10 to 17 | 384 |
| Far additions (`s2b`) | `configs/s2b` (15 priors) | 10 to 17 | 120 |
| Earlier experiment (`b1`) | `configs/b1` (99 priors) | 0 to 3 | 396 |
| Controls (`b2`, `b3`, `b4`) | `configs/b2`, `configs/b3`, `configs/b4` | 0 to 2 | 54, 45, 48 |

The config generators (`scripts/make_*_configs.py`) rebuild these folders from the Bayes map and
the design rules; `--help` gives their arguments. The near-addition training setting was chosen by a pilot
(`scripts/make_s2_configs.py pilot`, then `scripts/s2_select.py`); `results/s2/selection/` holds
the pilot's result and the choice.

### Analyses

```bash
python scripts/collapse_ref.py build --out "$CPFN_DATA/collapse_ref.json"   # the constant-predictor reference (committed: results/b1/collapse_ref.json)
python scripts/prior_summary.py --study s2 --runs "$CPFN_DATA/runs/s2_main" \
    --design configs/s2/main/design.json --analysis configs/s2/analysis_spec.json \
    --b0-ci results/b0/stage_b/ci.csv --seed-mode independent --skip-missing \
    --collapse-ref "$CPFN_DATA/collapse_ref.json" --n-boot 2000 --out "$CPFN_DATA/s2/summary"
python scripts/s2b_summary.py --s2-runs "$CPFN_DATA/runs/s2_main" --s2b-runs "$CPFN_DATA/runs/s2b_main" \
    --out "$CPFN_DATA/s2b/summary"
python scripts/prior_summary.py --help   # the earlier experiment (b1), with b2's input from scripts/b2_summary.py
```

Then the commands of `scripts/reproduce_figures.sh`, with its `results/...` inputs replaced by the new summaries.

## Provenance checks

Every run saves its config, git commit, package versions and per-task predictions. The analysis
scripts refuse a checkout with uncommitted changes unless `--allow-dirty`, which they record; with
`--allow-dirty` they also accept runs trained from a modified checkout or outside git.
