#!/usr/bin/env bash
set -euo pipefail
root="${1:?usage: bash scripts/run_sweep.sh MVTEC_ROOT CATEGORY OUTPUT}"
category="${2:?category required}"
output="${3:?output directory required}"
for method in pca nearest; do
  for shots in 1 2 4 8; do
    for seed in 17 29 43; do
      subspace-eval "$root" "$category" --method "$method" --shots "$shots" --seed "$seed" \
        --output "$output/$category/$method/shot${shots}_seed${seed}"
    done
  done
done
