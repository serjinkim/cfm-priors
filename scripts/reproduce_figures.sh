#!/usr/bin/env bash
# Rebuild the paper's figures and tables from the committed results, CPU only, into outputs/.
# Needs results/b0/stage_b/table.csv.gz (scripts/download_assets.sh). ALLOW_DIRTY=1 runs from a
# modified checkout (recorded in each manifest).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
OUT=${OUT:-outputs}
T=results/b0/stage_b/table.csv.gz
DIRTY=${ALLOW_DIRTY:+--allow-dirty}
[ -f "$T" ] || { echo "missing $T: run scripts/download_assets.sh" >&2; exit 1; }
export CPFN_DATA=${CPFN_DATA:-$PWD/data}
mkdir -p "$OUT"
N=0
run() {
  N=$((N + 1)); echo "== $1"; shift
  "$@" > "$OUT/log_$N.txt" 2>&1 || { echo "failed (see $OUT/log_$N.txt): $*" >&2; exit 1; }
}

run "Fig. 1: the Bayes map with the trained additions (s2, s2b)" \
  $PY analysis/explore/fig1.py --study s2b --table "$T" --pairs results/s2/summary/pairs.csv \
    --prior-summary results/s2/summary/prior_summary.json \
    --s2b-summary results/s2b/summary/s2b_summary.json --out "$OUT/fig1" $DIRTY
run "Near additions (s2): Figs. 2, 3 and tables" \
  $PY analysis/make_report.py --s2 results/s2/summary/prior_summary.json --out "$OUT/s2"
run "Pilot selection (s2)" \
  $PY analysis/make_report.py --s2-pilot results/s2/selection/choice.json --out "$OUT/s2_pilot"
I=results/ood_inputs; A=results/b0/stage_a/table.csv.gz
run "Out of prior, near additions (s2)" \
  $PY analysis/explore/s2_ood.py --roots $I/s2_main --pairs results/s2/summary/pairs.csv \
    --stage-a "$A" --out "$OUT/ood_s2"
run "Out of prior, s2b (25 pairs)" \
  $PY analysis/explore/s2_ood.py --roots $I/s2_main $I/s2b_main \
    --pairs results/s2b/summary/pairs25.csv --stage-a "$A" --out "$OUT/ood25"
run "Out of prior, s2b (7 far pairs)" \
  $PY analysis/explore/s2_ood.py --roots $I/s2b_main --pairs results/s2b/summary/pairs7.csv \
    --stage-a "$A" --out "$OUT/ood7"
run "The Bayes-map analyses" \
  $PY analysis/explore/b0.py --table "$T" --out "$OUT/b0_full" --results "$OUT/b0" $DIRTY
run "B0 stage b fits and readings" \
  $PY analysis/make_report.py --b0-b "$T" --b0-b-summary results/b0/stage_b/descriptive_p23_p25.json \
    --out "$OUT/b0_stage_b"
run "Earlier experiment (b1), collapse, controls (b2 to b4)" \
  $PY analysis/make_report.py --b1 results/b1/summary/prior_summary.json \
    --b2 results/b2/summary/b2_summary.json --power results/b1/h2_power.json \
    --seed-rule results/b1/seed_rule.json \
    --gate-diagnose results/run0/run0_k1_strong_L8/diagnose_conf_s00.1_strong_step110000.json \
    --collapse-scan b1=results/collapse/b1.json --collapse-scan b2=results/b2/summary/collapse_b2.json \
    --collapse-scan b3=results/b3/collapse_b3.json --collapse-scan b4=results/b4/collapse_b4.json \
    --collapse-ref results/b1/collapse_ref.json --f14 results/b1/checks/f14_per_seed_curves.json \
    --out "$OUT/report"
echo "done: $OUT/"
