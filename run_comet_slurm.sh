#!/bin/bash
# run_comet_slurm.sh — Submit the COMET rebuttal-check scoring as a SLURM GPU
# array job, one task per (model, condition) pair.
#
# Part of the "does the RQ1 MT<->IGT coupling survive with COMET instead of
# ChrF++" rebuttal check (see polygloss_bench/new_analysis/rebuttal.py).
# Each task is fully self-contained: it scores its own (model, condition)
# pair over the frozen high-resource language subset and writes a complete
# cond_<c>_comet_scores.json directly. There is no merge step and no
# cross-job aggregation risk, because no two jobs ever touch the same output
# file.
#
# Model set is config.py's MODELS_RQ12 (all 20 models, results/bench naming) —
# read from there rather than duplicated here, so it can never drift out of
# sync. Jobs for a (model, condition) whose cond_<c>_comet_scores.json already
# exists are skipped, so re-running this script after a partial batch (or
# after adding new models to MODELS_RQ12) only submits what's missing.
#
# Usage:
#   bash run_comet_slurm.sh                  # submit all missing jobs
#   bash run_comet_slurm.sh --dry_run        # print jobs, no submit
#   bash run_comet_slurm.sh --max_concurrent 5
#
# Output per (model, condition):
#   results/bench/<model>/cond_<c>_comet_raw.jsonl     (per-segment scores)
#   results/bench/<model>/cond_<c>_comet_scores.json   (aggregated, per-lang)
#
# After all jobs finish:
#   ls results/bench/*/cond_{b2,g1,s1}_comet_scores.json | wc -l
#   python -m polygloss_bench.new_analysis.rebuttal

set -euo pipefail

mapfile -t MODELS < <(python -c \
    "from polygloss_bench.new_analysis import config as cfg; print('\n'.join(cfg.MODELS_RQ12))" \
    | grep -v '^$')
CONDITIONS=(b2 g1 s1)

MAX_CONCURRENT=8
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --max_concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        --dry_run)        DRY_RUN=true; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# One-time: freeze the language subset before any scoring job reads it, so
# every job — however parallel — scores the identical set of languages.
python -m polygloss_bench.comet_score --select_languages

# ---------------------------------------------------------------------------
# Build job list — one line per (model, condition) with a predictions file
# ---------------------------------------------------------------------------

mkdir -p slurm-out
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="results/bench/comet_score_jobs_${TIMESTAMP}.txt"

N_SKIPPED=0
for MODEL in "${MODELS[@]}"; do
    for COND in "${CONDITIONS[@]}"; do
        PRED="results/bench/${MODEL}/cond_${COND}.jsonl"
        SCORES="results/bench/${MODEL}/cond_${COND}_comet_scores.json"
        if [[ -f "$SCORES" ]]; then
            N_SKIPPED=$((N_SKIPPED + 1))
        elif [[ -f "$PRED" ]]; then
            echo "$MODEL $COND" >> "$JOB_FILE"
        else
            echo "[warn] missing $PRED — skipping"
        fi
    done
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo "=== COMET Rebuttal Scoring ==="
echo "Models: ${#MODELS[@]}  Conditions: ${CONDITIONS[*]}"
echo "Already scored (skipped): $N_SKIPPED"
echo "Jobs to submit: $TOTAL"
echo "Max concurrent: $MAX_CONCURRENT"
[[ -f "$JOB_FILE" ]] && echo "Job file:       $JOB_FILE"
echo "==============================="

if [[ "$DRY_RUN" == "true" ]]; then
    echo "[dry-run] Jobs that would be submitted:"
    [[ -f "$JOB_FILE" ]] && cat "$JOB_FILE"
    echo "[dry-run] Done. No jobs submitted."
    exit 0
fi

if [[ $TOTAL -eq 0 ]]; then
    echo "Nothing to submit — check the model dirs/conditions above exist."
    exit 0
fi

# ---------------------------------------------------------------------------
# Array job script — one GPU per task
# ---------------------------------------------------------------------------

ARRAY_SCRIPT=$(mktemp /tmp/comet_score_array_XXXXXX.sh)
cat > "$ARRAY_SCRIPT" << 'ARRAY_EOF'
#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o slurm-out/comet_score_%A_%a.out
#SBATCH -e slurm-out/comet_score_%A_%a.err

set -euo pipefail

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOB_FILE")
MODEL=$(echo "$LINE" | awk '{print $1}')
COND=$(echo "$LINE" | awk '{print $2}')

# COMET needs its own environment (requirements-extra.txt); default .venv-comet/
IGT_MT_VENV="${IGT_MT_COMET_VENV:-.venv-comet}"
source scripts/env.sh

echo "=== array task ${SLURM_ARRAY_TASK_ID}: ${MODEL} / ${COND} ==="
python -m polygloss_bench.comet_score --model "$MODEL" --condition "$COND"
echo "[comet_score] Done: ${MODEL} / ${COND}"
ARRAY_EOF

sbatch \
    --array="0-$((TOTAL - 1))%${MAX_CONCURRENT}" \
    --export="JOB_FILE=${JOB_FILE}" \
    "$ARRAY_SCRIPT"

echo ""
echo "Submitted ${TOTAL} job(s)."
echo "Monitor with: squeue -u \$USER"
echo ""
echo "Once all jobs finish, verify:"
echo "  ls results/bench/*/cond_{b2,g1,s1}_comet_scores.json | wc -l    # expect $((TOTAL + N_SKIPPED))"
