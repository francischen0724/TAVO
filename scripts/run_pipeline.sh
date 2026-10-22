#!/usr/bin/env bash
set -euo pipefail
config=${1:?config YAML required}
output=${2:?new output directory required}
budget=${3:?source budget required}
stage=${4:-all}
case "$stage" in all|warmup|evidence|search|train) ;; *) echo "Unknown stage: $stage" >&2; exit 2 ;; esac
python -m tavo_release check --config "$config"
init_seed=$(python -c 'import sys; from tavo_release.protocol import load_config; print(load_config(sys.argv[1])["init_seed"])' "$config")
if [[ "$stage" == all || "$stage" == warmup ]]; then
    test ! -e "$output"
    python -m tavo_release warmup --config "$config" --output "$output/warmup"
fi
if [[ "$stage" == all || "$stage" == evidence ]]; then
    python -m tavo_release extract --config "$config" --checkpoint "$output/warmup/seed${init_seed}/final.pt" --output "$output/evidence.npz"
    python -m tavo_release score --config "$config" --evidence "$output/evidence.npz" --budget "$budget" --output "$output/rankings.json"
fi
if [[ "$stage" == all || "$stage" == search ]]; then
    python -m tavo_release search --config "$config" --rankings "$output/rankings.json" --budget "$budget" --output "$output/search"
fi
if [[ "$stage" == all || "$stage" == train ]]; then
    python -m tavo_release train --config "$config" --selection "$output/search/selection_${budget}.txt" --output "$output/final"
fi
