#!/bin/bash
# run_ppl_scores_all.sh — Submit per-model source-text perplexity jobs to SLURM.
#
# Runs polygloss_bench/perplexity.py for each model, computing ppl (per token)
# and bpc (bits per character) per language. Default split is `test`.
# Output: results/bench/<model_short>/ppl_scores.json
#
# Usage:
#   bash run_ppl_scores_all.sh                          # all models, skip existing
#   bash run_ppl_scores_all.sh --overwrite              # recompute everything
#   bash run_ppl_scores_all.sh --dry_run                # print jobs, no submit
#   bash run_ppl_scores_all.sh --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B
#   bash run_ppl_scores_all.sh --max_concurrent 4
#   bash run_ppl_scores_all.sh --load_in_4bit           # quantise large models
#
# --overwrite is required after any change to the scoring path. The BOS fix in
# perplexity.py invalidated every pre-existing file, most drastically gemma-4's
# (English perplexity was 103,674 instead of 15.0).

set -euo pipefail

# ---------------------------------------------------------------------------
# Model list  — format: "org/model [n_gpus]"  (n_gpus defaults to 1)
# ---------------------------------------------------------------------------

ALL_MODELS=(
    "Qwen/Qwen3-0.6B"
    "Qwen/Qwen3-1.7B"
    "Qwen/Qwen3-4B"
    "Qwen/Qwen3-8B"
    "Qwen/Qwen3-14B"
    "Qwen/Qwen3-32B 2"

    "Qwen/Qwen3.5-0.8B"
    "Qwen/Qwen3.5-2B"
    "Qwen/Qwen3.5-4B"
    "Qwen/Qwen3.5-9B"
    "Qwen/Qwen3.5-27B 2"

    "meta-llama/Llama-3.2-1B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "meta-llama/Llama-3.1-8B-Instruct"

    "utter-project/EuroLLM-1.7B-Instruct"
    "utter-project/EuroLLM-9B-Instruct"
    "utter-project/EuroLLM-22B-Instruct-2512 2"

    "google/gemma-4-E2B-it"
    "google/gemma-4-E4B-it"
    "google/gemma-4-12B-it"
)

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------

MAX_CONCURRENT=24
DRY_RUN=false
OVERWRITE=false
LOAD_IN_4BIT=""
SPLIT="test"
MAX_PER_LANG=2000
MODELS=()
EXTRA_SBATCH_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --max_concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        --dry_run)        DRY_RUN=true; shift ;;
        --overwrite)      OVERWRITE=true; shift ;;
        --load_in_4bit)   LOAD_IN_4BIT="--load_in_4bit"; shift ;;
        --split)          SPLIT="$2"; shift 2 ;;
        --max_per_lang)   MAX_PER_LANG="$2"; shift 2 ;;
        --models)
            shift
            while [[ $# -gt 0 && $1 != --* ]]; do MODELS+=("$1"); shift; done
            ;;
        --sbatch_args)
            shift
            while [[ $# -gt 0 && $1 != --* ]]; do EXTRA_SBATCH_ARGS+=("$1"); shift; done
            ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

[[ ${#MODELS[@]} -eq 0 ]] && MODELS=("${ALL_MODELS[@]}")

# ---------------------------------------------------------------------------
# Build job list — skip models whose ppl_scores.json already exists
# ---------------------------------------------------------------------------

mkdir -p results/bench slurm-out

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="results/bench/ppl_scores_jobs_${TIMESTAMP}.txt"

SKIPPED=0
for MODEL_ENTRY in "${MODELS[@]}"; do
    MODEL=$(echo "$MODEL_ENTRY" | awk '{print $1}')
    NGPU=$( echo "$MODEL_ENTRY" | awk '{print ($2 ? $2 : 1)}')
    MODEL_SHORT="${MODEL##*/}"
    # perplexity.py writes ppl_scores.json with no split suffix; the old check
    # looked for ppl_scores_${SPLIT}.json, which is never produced, so the skip
    # silently never fired.
    OUT="results/bench/${MODEL_SHORT}/ppl_scores.json"
    if [[ -f "$OUT" && "$OVERWRITE" == "false" ]]; then
        echo "[skip] $MODEL — $OUT exists (use --overwrite to recompute)"
        (( SKIPPED++ )) || true
    else
        echo "$MODEL $NGPU" >> "$JOB_FILE"
    fi
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo "=== PolyGloss PPL Scores Submission ==="
echo "Models requested: ${#MODELS[@]}"
echo "Skipped (done):   $SKIPPED"
echo "Jobs to submit:   $TOTAL"
echo "Max concurrent:   $MAX_CONCURRENT"
[[ -f "$JOB_FILE" ]] && echo "Job file:         $JOB_FILE"
echo "========================================"

if [[ "$DRY_RUN" == "true" ]]; then
    echo "[dry-run] Jobs that would be submitted:"
    [[ -f "$JOB_FILE" ]] && cat "$JOB_FILE"
    echo "[dry-run] Done. No jobs submitted."
    exit 0
fi

if [[ $TOTAL -eq 0 ]]; then
    echo "Nothing to submit."
    exit 0
fi

# ---------------------------------------------------------------------------
# Shared array job script
# ---------------------------------------------------------------------------

ARRAY_SCRIPT=$(mktemp /tmp/ppl_scores_array_XXXXXX.sh)
cat > "$ARRAY_SCRIPT" << 'ARRAY_EOF'
#!/bin/bash
#SBATCH -t 8:00:00
#SBATCH -p gpu
#SBATCH --nodes=1
# --gres / --mem / -c are set by the submission loop below
#SBATCH -o slurm-out/ppl_scores_%A_%a.out
#SBATCH -e slurm-out/ppl_scores_%A_%a.err

set -euo pipefail

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOB_FILE")
MODEL=$(echo "$LINE" | awk '{print $1}')

source scripts/env.sh
mkdir -p slurm-out results/bench

MODEL_SHORT="${MODEL##*/}"
OUT="results/bench/${MODEL_SHORT}/ppl_scores.json"

echo "=== array task ${SLURM_ARRAY_TASK_ID}: ${MODEL} (${SPLIT}) ==="

if [[ -f "$OUT" && "${OVERWRITE:-false}" == "false" ]]; then
    echo "[skip] $OUT already exists — nothing to do."
    exit 0
fi

OVERWRITE_ARG=""
[[ "${OVERWRITE:-false}" == "true" ]] && OVERWRITE_ARG="--overwrite"

python polygloss_bench/perplexity.py \
    --model "$MODEL" \
    --split "$SPLIT" \
    --max-per-lang "$MAX_PER_LANG" \
    ${OVERWRITE_ARG} \
    ${LOAD_IN_4BIT}

echo "[ppl] Done: ${MODEL} → ${OUT}"
ARRAY_EOF

# ---------------------------------------------------------------------------
# Group by GPU count and submit one array per group
# ---------------------------------------------------------------------------

UNIQUE_NGPUS=$(awk '{print $2}' "$JOB_FILE" | sort -un)

TOTAL_SUBMITTED=0
for NGPU in $UNIQUE_NGPUS; do
    INDICES=()
    while IFS= read -r IDX; do
        INDICES+=("$IDX")
    done < <(awk -v ng="$NGPU" 'NR>0 && $2==ng {print NR-1}' "$JOB_FILE")

    COUNT=${#INDICES[@]}
    [[ $COUNT -eq 0 ]] && continue

    ARRAY_SPEC=$(printf '%s,' "${INDICES[@]}" | sed 's/,$//')
    MEM=$(( 80 * NGPU ))
    CPUS=$(( 8  * NGPU ))

    echo ""
    echo "Submitting $COUNT job(s) with ${NGPU} GPU(s), ${MEM}G RAM, ${CPUS} CPUs"
    echo "  Array indices: ${ARRAY_SPEC}"

    sbatch \
        --array="${ARRAY_SPEC}%${MAX_CONCURRENT}" \
        --gres="gpu:${NGPU}" \
        --mem="${MEM}G" \
        -c "${CPUS}" \
        --export="JOB_FILE=${JOB_FILE},LOAD_IN_4BIT=${LOAD_IN_4BIT},SPLIT=${SPLIT},MAX_PER_LANG=${MAX_PER_LANG},OVERWRITE=${OVERWRITE}" \
        "${EXTRA_SBATCH_ARGS[@]+"${EXTRA_SBATCH_ARGS[@]}"}" \
        "$ARRAY_SCRIPT"

    TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + COUNT ))
done

echo ""
echo "Submitted ${TOTAL_SUBMITTED} job(s) across $(echo "$UNIQUE_NGPUS" | wc -w) GPU group(s)."
echo "Monitor with: squeue -u \$USER"

# python polygloss_bench/perplexity.py --model "google/gemma-4-E4B-it" --split test