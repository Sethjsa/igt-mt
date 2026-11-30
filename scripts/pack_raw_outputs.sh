#!/usr/bin/env bash
# scripts/pack_raw_outputs.sh — bundle the git-ignored raw outputs for upload
# (e.g. Zenodo / HuggingFace datasets).
#
#   bash scripts/pack_raw_outputs.sh            # → release/*.tar.gz
#   tar -xzf release/<archive>.tar.gz           # (run from repo root) to restore
#
# Archives:
#   release/bench_generations.tar.gz   results/bench/*/*.jsonl          (RQ1/RQ2 generations + COMET raw)
#   release/ablation_generations.tar.gz task-neuron/outputs/*/*.jsonl  (RQ3 ablated generations)
#   release/neuron_activations.tar.gz  task-neuron/cache/*.pt          (RQ3 activation-frequency tensors)

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p release

pack() {
    local out="$1"; shift
    echo "[pack] $out"
    # shellcheck disable=SC2068
    find $@ -type f | sort > "release/.list"
    tar -czf "$out" -T release/.list
    rm -f release/.list
    ls -lh "$out"
}

pack release/bench_generations.tar.gz    results/bench -name '*.jsonl'
pack release/ablation_generations.tar.gz task-neuron/outputs -name '*.jsonl'
pack release/neuron_activations.tar.gz   task-neuron/cache -name '*.pt'

(cd release && sha256sum ./*.tar.gz > SHA256SUMS)
echo "[pack] done → release/"
