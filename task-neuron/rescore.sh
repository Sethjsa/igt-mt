#!/usr/bin/env bash
# task-neuron/rescore.sh — Re-run the scoring step for all existing output directories.
#
# Usage (from repo root):
#   bash task-neuron/rescore.sh
#
# Discovers all output dirs matching the pattern {model}_k{k}_{region},
# parses the model name, k value, and token_region, and calls:
#   python task-neuron/pipeline.py score --model ... --k ... --token_region ...
#
# Does not touch record/select/generate caches — safe to run at any time.

set -euo pipefail

export TOKENIZERS_PARALLELISM=false

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/env.sh

OUTPUTS_DIR="task-neuron/outputs"

for dir in "$OUTPUTS_DIR"/*/; do
    dirname="$(basename "$dir")"

    # Match pattern: {model}_k{k}_{region}  e.g. Qwen3-8B_k0p10_target
    if [[ ! "$dirname" =~ ^(.+)_k([0-9]+p[0-9]+)_(source|target|all)$ ]]; then
        echo "[rescore] Skipping $dirname (no k/region suffix)"
        continue
    fi

    model="${BASH_REMATCH[1]}"
    k_raw="${BASH_REMATCH[2]}"   # e.g. 0p10
    region="${BASH_REMATCH[3]}"

    # Convert 0p10 → 0.10
    k="${k_raw/p/.}"

    echo ""
    echo "================================================================"
    echo "Scoring: model=$model  k=$k  region=$region"
    echo "================================================================"
    python task-neuron/pipeline.py score \
        --model "$model" \
        --k "$k" \
        --token_region "$region"
done

echo ""
echo "Done."
