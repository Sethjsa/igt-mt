#!/bin/bash
# run_conditions_all.sh — Submit the 6-condition gloss/MT evaluation to SLURM.
#
# Conditions:
#   b1  : source → gloss          (baseline)
#   b2  : source → MT             (baseline)
#   g1  : source + gold gloss → MT
#   g1l : source + lex-only gold gloss → MT  (gram slots replaced with [UNK])
#   g1g : source + gram-only gold gloss → MT (stem slots replaced with [UNK])
#   g2  : source + gold MT → gloss
#   s1  : source + self-gloss → MT  (depends on b1; auto-detected or --include_s)
#   s2  : source + self-MT → gloss  (depends on b2; auto-detected or --include_s)
#
# Dependency order:
#   b1, b2, g1, g2 — independent, run in parallel
#   s1 requires cond_b1.jsonl  (submit after b1 finishes)
#   s2 requires cond_b2.jsonl  (submit after b2 finishes)
#
# Usage:
#   bash run_conditions_all.sh                          # all models, b/g conditions
#   bash run_conditions_all.sh --include_s              # also submit s1/s2 if b1/b2 exist
#   bash run_conditions_all.sh --dry_run                # print jobs without submitting
#   bash run_conditions_all.sh --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B
#   bash run_conditions_all.sh --conditions b1 b2       # specific conditions only

set -euo pipefail

# ---------------------------------------------------------------------------
# Model list  — format: "org/model [n_gpus]"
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
    "Qwen/Qwen3.5-27B 4"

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

# Conditions that can run without any prerequisite
BASE_CONDITIONS=("b1" "b2" "g1" "g1l" "g1g" "g2")
# Conditions that depend on B outputs
SELF_CONDITIONS=("s1" "s2")

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------

MAX_CONCURRENT=6
DRY_RUN=false
INCLUDE_S=false
OVERWRITE=false
MODELS=()
CONDITIONS=()
EXTRA_SBATCH_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --max_concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        --dry_run)        DRY_RUN=true; shift ;;
        --include_s)      INCLUDE_S=true; shift ;;
        --overwrite)      OVERWRITE=true; shift ;;
        --models)
            shift
            while [[ $# -gt 0 && $1 != --* ]]; do MODELS+=("$1"); shift; done
            ;;
        --conditions)
            shift
            while [[ $# -gt 0 && $1 != --* ]]; do CONDITIONS+=("$1"); shift; done
            ;;
        --sbatch_args)
            shift
            while [[ $# -gt 0 && $1 != --* ]]; do EXTRA_SBATCH_ARGS+=("$1"); shift; done
            ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

[[ ${#MODELS[@]} -eq 0 ]]     && MODELS=("${ALL_MODELS[@]}")
[[ ${#CONDITIONS[@]} -eq 0 ]] && CONDITIONS=("${BASE_CONDITIONS[@]}")
if [[ "$INCLUDE_S" == "true" ]]; then
    CONDITIONS+=("${SELF_CONDITIONS[@]}")
fi

# ---------------------------------------------------------------------------
# Build job list
# ---------------------------------------------------------------------------

mkdir -p results/bench slurm-out

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="results/bench/conditions_jobs_${TIMESTAMP}.txt"

SKIPPED=0
S_BLOCKED=0

for MODEL_ENTRY in "${MODELS[@]}"; do
    MODEL=$(echo "$MODEL_ENTRY" | awk '{print $1}')
    NGPU=$( echo "$MODEL_ENTRY" | awk '{print ($2 ? $2 : 1)}')
    MODEL_SHORT="${MODEL##*/}"

    for COND in "${CONDITIONS[@]}"; do
        OUT="results/bench/${MODEL_SHORT}/cond_${COND}.jsonl"

        if [[ -f "$OUT" && "$OVERWRITE" == "false" ]]; then
            echo "[skip] ${MODEL_SHORT}/${COND} — already exists"
            (( SKIPPED++ )) || true
            continue
        fi

        # S conditions require prerequisite B output
        if [[ "$COND" == "s1" ]]; then
            B_DEP="results/bench/${MODEL_SHORT}/cond_b1.jsonl"
            if [[ ! -f "$B_DEP" ]]; then
                echo "[blocked] ${MODEL_SHORT}/s1 — cond_b1.jsonl not found (run b1 first)"
                (( S_BLOCKED++ )) || true
                continue
            fi
            SELF_PREDS="$B_DEP"
        elif [[ "$COND" == "s2" ]]; then
            B_DEP="results/bench/${MODEL_SHORT}/cond_b2.jsonl"
            if [[ ! -f "$B_DEP" ]]; then
                echo "[blocked] ${MODEL_SHORT}/s2 — cond_b2.jsonl not found (run b2 first)"
                (( S_BLOCKED++ )) || true
                continue
            fi
            SELF_PREDS="$B_DEP"
        else
            SELF_PREDS=""
        fi

        echo "$MODEL $NGPU $COND $SELF_PREDS" >> "$JOB_FILE"
    done
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo ""
echo "=== PolyGloss Conditions Submission ==="
echo "Models:         ${#MODELS[@]}"
echo "Conditions:     ${CONDITIONS[*]}"
echo "Skipped (done): $SKIPPED"
echo "Blocked (deps): $S_BLOCKED"
echo "Jobs to submit: $TOTAL"
echo "Max concurrent: $MAX_CONCURRENT"
[[ -f "$JOB_FILE" ]] && echo "Job file:        $JOB_FILE"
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

ARRAY_SCRIPT=$(mktemp /tmp/conditions_array_XXXXXX.sh)
cat > "$ARRAY_SCRIPT" << 'ARRAY_EOF'
#!/bin/bash
#SBATCH -t 12:00:00
#SBATCH -p gpu
#SBATCH -o slurm-out/conditions_%A_%a.out
#SBATCH -e slurm-out/conditions_%A_%a.err
#SBATCH --nodes=1

set -euo pipefail

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOB_FILE")
MODEL=$(     echo "$LINE" | awk '{print $1}')
NGPU=$(      echo "$LINE" | awk '{print $2}')
COND=$(      echo "$LINE" | awk '{print $3}')
SELF_PREDS=$(echo "$LINE" | awk '{print $4}')

MODEL_SHORT="${MODEL##*/}"
OUT="results/bench/${MODEL_SHORT}/cond_${COND}.jsonl"

source scripts/env.sh
mkdir -p slurm-out results/bench

echo "=== array task ${SLURM_ARRAY_TASK_ID}: ${MODEL_SHORT}/${COND} ==="

if [[ -f "$OUT" && "${OVERWRITE:-false}" == "false" ]]; then
    echo "[skip] $OUT already exists — nothing to do."
    exit 0
fi

SELF_ARG=""
if [[ -n "$SELF_PREDS" && "$SELF_PREDS" != "." ]]; then
    SELF_ARG="--self_predictions $SELF_PREDS"
fi

OVERWRITE_ARG=""
[[ "${OVERWRITE:-false}" == "true" ]] && OVERWRITE_ARG="--overwrite"

python polygloss_bench/generate.py \
    --model "$MODEL" \
    --condition "$COND" \
    --temperature 0.0 \
    --num_fewshot 10 \
    --tensor_parallel_size "$NGPU" \
    ${SELF_ARG} \
    ${OVERWRITE_ARG}

# Score predictions immediately after generation
SCORE_TASK="igt"
if [[ "$COND" == "b2" || "$COND" == "g1" || "$COND" == "g1l" || "$COND" == "g1g" || "$COND" == "s1" ]]; then
    SCORE_TASK="mt"
fi

python polygloss_bench/evaluate.py \
    --predictions "$OUT" \
    --task "$SCORE_TASK"

echo "[done] ${MODEL_SHORT}/${COND} → results/bench/${MODEL_SHORT}/cond_${COND}_scores.json"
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
        --export="JOB_FILE=${JOB_FILE},OVERWRITE=${OVERWRITE}" \
        "${EXTRA_SBATCH_ARGS[@]+"${EXTRA_SBATCH_ARGS[@]}"}" \
        "$ARRAY_SCRIPT"

    TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + COUNT ))
done

echo ""
echo "Submitted ${TOTAL_SUBMITTED} job(s)."
if [[ $S_BLOCKED -gt 0 ]]; then
    echo ""
    echo "Note: ${S_BLOCKED} S-condition job(s) were blocked (B outputs not yet available)."
    echo "      Re-run with --include_s after B jobs complete to submit s1/s2."
fi
echo "Monitor with: squeue -u \$USER"
