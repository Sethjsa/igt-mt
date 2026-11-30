#!/usr/bin/env bash
# scripts/fetch_raw_outputs.sh — download the raw outputs (git-ignored) from the
# HuggingFace dataset repo into their original paths in this repository.
#
#   bash scripts/fetch_raw_outputs.sh               # everything (~12 GB)
#   bash scripts/fetch_raw_outputs.sh bench         # results/bench/*/*.jsonl        (~8 GB)
#   bash scripts/fetch_raw_outputs.sh ablation      # task-neuron/outputs/*/*.jsonl  (~3.5 GB)
#   bash scripts/fetch_raw_outputs.sh activations   # task-neuron/cache/*.pt         (~50 MB)
#
# None of these is needed for run_analysis.sh. Needed for: re-scoring generations,
# running s1/s2 (they read the model's own b1/b2 outputs), and re-selecting
# RQ3 neurons at a new k without re-recording activations.
#
# Requires huggingface_hub (in requirements.txt). Set HF_TOKEN if the repo is private.

set -euo pipefail
cd "$(dirname "$0")/.."

REPO="${IGT_MT_ARTEFACTS:-sethjsa/artefact0}"
WHAT="${1:-all}"

case "$WHAT" in
    all)         PATTERNS='["results/bench/*/*.jsonl", "task-neuron/outputs/*/*.jsonl", "task-neuron/cache/*.pt"]' ;;
    bench)       PATTERNS='["results/bench/*/*.jsonl"]' ;;
    ablation)    PATTERNS='["task-neuron/outputs/*/*.jsonl"]' ;;
    activations) PATTERNS='["task-neuron/cache/*.pt"]' ;;
    *) echo "usage: $0 [all|bench|ablation|activations]"; exit 1 ;;
esac

python - "$REPO" "$PATTERNS" <<'EOF'
import json, sys
from huggingface_hub import snapshot_download
repo, patterns = sys.argv[1], json.loads(sys.argv[2])
path = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=".",
                         allow_patterns=patterns)
print(f"[fetch] {repo} {patterns} → {path}")
EOF
