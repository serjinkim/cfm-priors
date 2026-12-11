#!/usr/bin/env bash
# Download the release assets that are too large for git and check their SHA-256.
#   results/b0/stage_b/table.csv.gz: the exact Bayes map's point table (875,900 prior expansions).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${CPFN_ASSETS_URL:-https://github.com/serjinkim/cfm-priors/releases/download/v1.0}
get() {  # get NAME DEST SHA256
  if [ -f "$2" ] && echo "$3  $2" | shasum -a 256 -c --status; then
    echo "ok   $2"; return
  fi
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -o "$2.part" "$BASE/$1"
  echo "$3  $2.part" | shasum -a 256 -c --status || { echo "SHA-256 mismatch: $1" >&2; exit 1; }
  mv "$2.part" "$2"
  echo "got  $2"
}
get b0_stage_b_table.csv.gz results/b0/stage_b/table.csv.gz \
  99cfa31c16b4084b4097f770388fb866d4c585cbd2f5d3108bedc673ed1065ec
