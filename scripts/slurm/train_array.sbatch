#!/bin/bash
# Train every (cell, seed) of a config directory as a SLURM array, PER_JOB runs at once per GPU.
#
# The runs are listed cell by cell in numeric order (00 s<first>, 00 s<second>, ..., 01 ...), and
# array task i runs the i-th group of PER_JOB of them in parallel; R runs need
# --array=0-$(( (R + PER_JOB - 1) / PER_JOB - 1 )). Example (Study 2, 48 cells x 8 seeds):
#   sbatch -p <partition> --array=0-95 \
#     --export=ALL,CFG_DIR=configs/s2/main,SEEDS="10 11 12 13 14 15 16 17" \
#     -o "$CPFN_DATA/logs/%x_%A_%a.out" scripts/slurm/train_array.sbatch
# A requeued or resubmitted job resumes every run from its state.pt and skips finished runs
# (--skip-done). Each run logs to $CPFN_DATA/logs/<job>_<array job>_<cell>_s<seed>.out.
# DRY_RUN=1 CFG_DIR=<dir> bash scripts/slurm/train_array.sbatch prints the runs of task
# SLURM_ARRAY_TASK_ID (default 0) without starting them.
#SBATCH -J cpfn_train
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail

export CPFN_DATA=${CPFN_DATA:-$PWD/data}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${CFG_DIR:?set CFG_DIR=<directory of numbered cells 00.json, 01.json, ...>}"
SEEDS=${SEEDS:-"0 1 2 3"}
PER_JOB=${PER_JOB:-4}
TASK=${SLURM_ARRAY_TASK_ID:-0}
DRY_RUN=${DRY_RUN:-}

runs=()
while read -r cfg; do
    for s in $SEEDS; do
        runs+=("$CFG_DIR/$cfg $s")
    done
done < <(ls "$CFG_DIR" | grep -E '^[0-9]+\.json$' | sort -n)
if [ "${#runs[@]}" -eq 0 ]; then
    echo "no numbered cells in $CFG_DIR" >&2
    exit 1
fi
group=("${runs[@]:$((TASK * PER_JOB)):$PER_JOB}")
if [ "${#group[@]}" -eq 0 ]; then
    echo "array task $TASK has no runs: ${#runs[@]} runs, $PER_JOB per job" >&2
    exit 1
fi

if [ -z "$DRY_RUN" ]; then
    mkdir -p "$CPFN_DATA/logs"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv
fi
echo "commit $(git rev-parse HEAD 2>/dev/null || echo none), restart ${SLURM_RESTART_COUNT:-0}," \
    "${#group[@]} runs"
# the job's cores are shared by its runs, so their NumPy samplers do not oversubscribe them
threads=$((${SLURM_CPUS_PER_TASK:-8} / ${#group[@]}))
export OMP_NUM_THREADS=$((threads > 0 ? threads : 1))
pids=()
for r in "${group[@]}"; do
    set -- $r
    cmd=(python scripts/train.py --config "$1" --seed "$2" --skip-done)
    log="$CPFN_DATA/logs/${SLURM_JOB_NAME:-cpfn_train}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_$(basename "$1" .json)_s$2.out"
    echo "${cmd[*]} >> $log"
    if [ -n "$DRY_RUN" ]; then
        continue
    fi
    "${cmd[@]}" >>"$log" 2>&1 &
    pids+=("$!")
done
if [ -n "$DRY_RUN" ]; then
    exit 0
fi
status=0
for p in "${pids[@]}"; do
    wait "$p" || status=1
done
exit "$status"
