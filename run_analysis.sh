#!/usr/bin/env bash
# run_analysis.sh — Reproduce every table and figure of the paper (RQ1–RQ3).
#
# CPU only, a few minutes. Runs entirely from the committed score files:
#   results/bench/<model>/cond_*_scores.json, ppl_scores.json   (RQ1, RQ2)
#   task-neuron/outputs/<model>_k*_*/scores/, overlap_*.json      (RQ3)
#   task-neuron/cache/neurons_*.json, split_*.json                (RQ3)
#
# Outputs → polygloss_bench/analysis/new/   (reference copies are committed)
#
# Usage (from the repository root):
#   bash run_analysis.sh               # everything
#   bash run_analysis.sh --no-comet    # skip the COMET/no-Qwen robustness checks

set -euo pipefail
cd "$(dirname "$0")"

RUN_REBUTTAL=true
[[ "${1:-}" == "--no-comet" ]] && RUN_REBUTTAL=false

echo "### 0. validate model lists against results on disk"
python -m polygloss_bench.new_analysis.config

echo "### 1. build the model × language dataframe (scores + BPC + typology + MPW)"
python polygloss_bench/cond_analysis.py --dataframe_only

echo "### 2. language tables (App. Table 2, Table 3)"
python polygloss_bench/new_analysis/language_table.py
python polygloss_bench/new_analysis/rq3_language_table.py

echo "### 3. RQ1 — co-varying relationship (§3.1)"
python polygloss_bench/new_analysis/rq1.py

echo "### 4. RQ2 — productive relationship (§3.2, App. C)"
python polygloss_bench/new_analysis/rq2.py
python polygloss_bench/new_analysis/rq2_appendix.py

echo "### 5. RQ3 — mechanistic relationship (§3.3, App. D/E)"
python polygloss_bench/new_analysis/rq3.py

if [[ "$RUN_REBUTTAL" == "true" ]]; then
    echo "### 6. robustness: COMET instead of ChrF++, and all findings without Qwen models"
    python -m polygloss_bench.new_analysis.rebuttal
fi

echo "Done → polygloss_bench/analysis/new/"
