#!/usr/bin/env bash
# task-neuron/run_neuron_ablation.sh — Submit neuron identification+ablation experiments.
#
# One SLURM job per (model × k × token_region).
#
# Each job runs the full pipeline independently:
#   split → record → select → overlap → generate → score
#
# Outputs land in:
#   task-neuron/outputs/{model}_k{k}_{region}/          ← Tan selection
#   task-neuron/outputs/{model}_k{k}_{region}_lape/     ← LAPE selection
#
# Usage:
#   bash task-neuron/run_neuron_ablation.sh                        # Tan sweep (default)
#   bash task-neuron/run_neuron_ablation.sh --selection lape       # LAPE sweep
#   bash task-neuron/run_neuron_ablation.sh --dry_run              # print job list only
#   bash task-neuron/run_neuron_ablation.sh --overwrite            # re-run even if scores exist
#   bash task-neuron/run_neuron_ablation.sh --flash_attn           # enable flash_attention_2
#   bash task-neuron/run_neuron_ablation.sh --max_eval 50          # fewer eval examples

set -euo pipefail

# ---------------------------------------------------------------------------
# Experiment parameters — edit these to change the sweep
# ---------------------------------------------------------------------------

ALL_MODELS=(
    "Qwen/Qwen3-8B                     Qwen3-8B       1"
    "Qwen/Qwen3.5-9B                   Qwen3.5-9B     1"
    "meta-llama/Llama-3.1-8B-Instruct  Llama-3.1-8B   1"
    "utter-project/EuroLLM-9B-Instruct EuroLLM-9B     1"
    "google/gemma-4-E4B-it             Gemma4-E4B     1"
)

# Tan selection: k = cumulative mass fraction per layer
# LAPE selection: k = global fraction of ALL neurons  (use LAPE_K_VALUES below)
K_VALUES=(0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.95)

LAPE_K_VALUES=(0.01 0.05 0.10)   # sweep for --selection lape; 0.01 ≈ LAPE paper default

TOKEN_REGIONS=(source target)   # source = headline result; add target for supplementary

# Generation settings
MAX_EVAL_PER_LANG=100   # eval examples per language (disjoint from ID items 1-25)
GEN_BATCH_SIZE=32        # sequences per model.generate call (higher = faster, more VRAM)

# SLURM settings
MAX_CONCURRENT=10       # max simultaneously running array tasks
SLURM_TIME="24:00:00"

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------

DRY_RUN=false
OVERWRITE=false
FLASH_ATTN=false
COMPILE=false
SELECTION="tan"
SKIP_SET_DIFF=false
RANDOM_SEED=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry_run)          DRY_RUN=true;            shift ;;
        --overwrite)        OVERWRITE=true;           shift ;;
        --flash_attn)       FLASH_ATTN=true;          shift ;;
        --compile)          COMPILE=true;             shift ;;
        --max_concurrent)   MAX_CONCURRENT="$2";      shift 2 ;;
        --max_eval)         MAX_EVAL_PER_LANG="$2";   shift 2 ;;
        --batch_size)       GEN_BATCH_SIZE="$2";      shift 2 ;;
        --selection)        SELECTION="$2";           shift 2 ;;
        --skip_set_diff)    SKIP_SET_DIFF=true;       shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Build job list — one line per (model, k, token_region)
# ---------------------------------------------------------------------------

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p task-neuron/cache slurm-out

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="task-neuron/cache/neuron_jobs_${TIMESTAMP}.txt"

SKIPPED=0
# Choose k sweep based on selection method
if [[ "$SELECTION" == "lape" ]]; then
    ACTIVE_K_VALUES=("${LAPE_K_VALUES[@]}")
else
    ACTIVE_K_VALUES=("${K_VALUES[@]}")
fi

for MODEL_ENTRY in "${ALL_MODELS[@]}"; do
    MODEL_HF=$(   echo "$MODEL_ENTRY" | awk '{print $1}')
    MODEL_SHORT=$(echo "$MODEL_ENTRY" | awk '{print $2}')
    NGPU=$(       echo "$MODEL_ENTRY" | awk '{print $3}')
    for K in "${ACTIVE_K_VALUES[@]}"; do
        for REGION in "${TOKEN_REGIONS[@]}"; do
            K_STR=$(printf "%.2f" "$K" | tr '.' 'p')
            if   [[ "$SELECTION" == "contrastive" ]]; then SEL_SUFFIX="_contrastive"
            elif [[ "$SELECTION" == "lape"        ]]; then SEL_SUFFIX="_lape"
            else                                           SEL_SUFFIX=""
            fi
            DONE="${REPO_ROOT}/task-neuron/outputs/${MODEL_SHORT}_k${K_STR}_${REGION}${SEL_SUFFIX}/scores/ablation_scores.json"
            if [[ -f "$DONE" && "$OVERWRITE" == "false" ]]; then
                echo "[skip] ${MODEL_SHORT} k=${K} region=${REGION} selection=${SELECTION} — scores exist"
                (( SKIPPED++ )) || true
                continue
            fi
            printf "%s %s %s %s %s\n" "$MODEL_HF" "$MODEL_SHORT" "$NGPU" "$K" "$REGION" >> "$JOB_FILE"
        done
    done
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo ""
echo "=== Neuron Ablation Experiment ==="
echo "  Models:         $(echo "${ALL_MODELS[@]}" | tr ' ' '\n' | awk 'NR%3==2' | tr '\n' ' ')"
echo "  k values:       ${K_VALUES[*]}"
echo "  Token regions:  ${TOKEN_REGIONS[*]}"
echo "  Selection:      $SELECTION"
echo "  Max eval/lang:  $MAX_EVAL_PER_LANG"
echo "  Gen batch size: $GEN_BATCH_SIZE"
echo "  Flash attn:     $FLASH_ATTN"
echo "  Jobs to submit: $TOTAL  (skipped: $SKIPPED)"
echo "  Max concurrent: $MAX_CONCURRENT"
[[ -f "$JOB_FILE" ]] && echo "  Job file:       $JOB_FILE"
echo "==================================="

if [[ "$DRY_RUN" == "true" ]]; then
    echo ""
    echo "[dry-run] Jobs that would be submitted:"
    [[ -f "$JOB_FILE" ]] && column -t "$JOB_FILE" | sed 's/^/  /'
    echo ""
    echo "[dry-run] Done. No jobs submitted."
    exit 0
fi

if [[ $TOTAL -eq 0 ]]; then
    echo "Nothing to submit."
    exit 0
fi

# ---------------------------------------------------------------------------
# Array job script (single-quoted heredoc — no interpolation at creation time;
# all $VARs are resolved at SLURM execution time via --export)
# ---------------------------------------------------------------------------

ARRAY_SCRIPT=$(mktemp /tmp/neuron_ablation_XXXXXX.sh)
cat > "$ARRAY_SCRIPT" << 'ARRAY_EOF'
#!/bin/bash
#SBATCH -t 24:00:00
#SBATCH -p gpu
#SBATCH -o slurm-out/neuron_%A_%a.out
#SBATCH -e slurm-out/neuron_%A_%a.err
#SBATCH --nodes=1

set -euo pipefail

# Parse this task's parameters from the job file
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOB_FILE")
MODEL_HF=$(   echo "$LINE" | awk '{print $1}')
MODEL_SHORT=$(echo "$LINE" | awk '{print $2}')
NGPU=$(       echo "$LINE" | awk '{print $3}')
K=$(          echo "$LINE" | awk '{print $4}')
REGION=$(     echo "$LINE" | awk '{print $5}')

cd "$REPO_ROOT"
source scripts/env.sh
mkdir -p slurm-out task-neuron/outputs task-neuron/cache

echo "================================================================"
echo "Task ${SLURM_ARRAY_TASK_ID}: ${MODEL_SHORT} | k=${K} | region=${REGION}"
echo "================================================================"

PIPELINE="task-neuron/pipeline.py"
DEVICE="cuda"

# Build optional flag strings
FLASH_ARG=""
[[ "${FLASH_ATTN:-false}" == "true" ]] && FLASH_ARG="--flash_attn"

COMPILE_ARG=""
[[ "${COMPILE:-false}" == "true" ]] && COMPILE_ARG="--compile"

OVERWRITE_ARG=""
[[ "${OVERWRITE:-false}" == "true" ]] && OVERWRITE_ARG="--overwrite"

SELECTION_ARG=""
[[ "${SELECTION:-tan}" != "tan" ]] && SELECTION_ARG="--selection ${SELECTION:-tan}"

SKIP_SET_DIFF_ARG=""
[[ "${SKIP_SET_DIFF:-false}" == "true" ]] && SKIP_SET_DIFF_ARG="--skip_set_difference"

# ------------------------------------------------------------------
# Stage: split
# Stratified seen/unseen split using Qwen3-8B BPC scores.
# Safe to run concurrently — output is deterministic and cached.
# ------------------------------------------------------------------
echo ""
echo "--- split ---"
python "$PIPELINE" split --model "$MODEL_SHORT"

# ------------------------------------------------------------------
# Stage: record
# Teacher-forced forward passes → activation frequency vectors a_t.
# Cache filename includes model_short + token_region, so jobs with
# the same (model, region) but different k share this output safely.
# ------------------------------------------------------------------
echo ""
echo "--- record (model=$MODEL_SHORT region=$REGION) ---"
python "$PIPELINE" record \
    --model      "$MODEL_SHORT" \
    --token_region "$REGION" \
    --device     "$DEVICE" \
    $FLASH_ARG \
    $OVERWRITE_ARG

# ------------------------------------------------------------------
# Stage: select
# Neuron selection: cumulative mass (Tan) or global entropy (LAPE).
# Cache filename includes model_short + k + token_region — unique per job.
# LAPE uses a separate neurons_lape_* cache; Tan uses neurons_* cache.
# ------------------------------------------------------------------
echo ""
echo "--- select (k=$K selection=${SELECTION:-tan}) ---"
python "$PIPELINE" select \
    --model        "$MODEL_SHORT" \
    --k            "$K" \
    --token_region "$REGION" \
    $OVERWRITE_ARG \
    $SELECTION_ARG

# ------------------------------------------------------------------
# Stage: overlap
# Per-layer IoU between MT and IGT neuron sets vs. random baseline.
# Output: iou_plot + overlap JSON in run output dir (selection-specific).
# ------------------------------------------------------------------
echo ""
echo "--- overlap ---"
python "$PIPELINE" overlap \
    --model        "$MODEL_SHORT" \
    --k            "$K" \
    --token_region "$REGION" \
    $OVERWRITE_ARG \
    $SELECTION_ARG

# ------------------------------------------------------------------
# Stage: generate
# 7 ablation conditions × 2 tasks × 2 lang sets (Tan selection);
# 9 conditions when --selection contrastive is passed.
# --skip_positive_control: run all conditions unconditionally so we
# can compare them even when degradation is subtle (small k, dense sets).
# ------------------------------------------------------------------
echo ""
echo "--- generate (batch_size=${GEN_BATCH_SIZE:-8} max_eval=${MAX_EVAL_PER_LANG:-100}) ---"
python "$PIPELINE" generate \
    --model             "$MODEL_SHORT" \
    --k                 "$K" \
    --token_region      "$REGION" \
    --max_eval_per_lang "${MAX_EVAL_PER_LANG:-100}" \
    --batch_size        "${GEN_BATCH_SIZE:-8}" \
    --device            "$DEVICE" \
    --skip_positive_control \
    $FLASH_ARG \
    $COMPILE_ARG \
    $OVERWRITE_ARG \
    $SELECTION_ARG \
    $SKIP_SET_DIFF_ARG

# ------------------------------------------------------------------
# Stage: score
# Computes ChrF++ (MT) and MER+ChrF++ (IGT) per condition.
# Saves ablation_scores.json, ablation_table.csv, ablation_per_lang.csv.
# ------------------------------------------------------------------
echo ""
echo "--- score ---"
python "$PIPELINE" score \
    --model        "$MODEL_SHORT" \
    --k            "$K" \
    --token_region "$REGION" \
    $SELECTION_ARG

echo ""
echo "================================================================"
if   [[ "${SELECTION:-tan}" == "contrastive" ]]; then SEL_SUFFIX="_contrastive"
elif [[ "${SELECTION:-tan}" == "lape"        ]]; then SEL_SUFFIX="_lape"
else                                                  SEL_SUFFIX=""
fi
OUT_DIR="task-neuron/outputs/${MODEL_SHORT}_k$(printf '%.2f' "$K" | tr '.' 'p')_${REGION}${SEL_SUFFIX}"
echo "Done: ${MODEL_SHORT} k=${K} region=${REGION} selection=${SELECTION:-tan}"
echo "  Predictions: ${OUT_DIR}/"
echo "  Scores:      ${OUT_DIR}/scores/"
echo "================================================================"
ARRAY_EOF

chmod +x "$ARRAY_SCRIPT"

# ---------------------------------------------------------------------------
# Group jobs by GPU count and submit one array per group
# ---------------------------------------------------------------------------

UNIQUE_NGPUS=$(awk '{print $3}' "$JOB_FILE" | sort -un)
TOTAL_SUBMITTED=0

for NGPU in $UNIQUE_NGPUS; do
    INDICES=()
    while IFS= read -r IDX; do
        INDICES+=("$IDX")
    done < <(awk -v ng="$NGPU" '$3==ng {print NR-1}' "$JOB_FILE")

    COUNT=${#INDICES[@]}
    [[ $COUNT -eq 0 ]] && continue

    ARRAY_SPEC=$(printf '%s,' "${INDICES[@]}" | sed 's/,$//')
    MEM=$(( 80 * NGPU ))
    CPUS=$(( 8  * NGPU ))

    echo ""
    echo "Submitting $COUNT job(s) | ${NGPU} GPU(s) | ${MEM}G RAM | ${CPUS} CPUs"
    echo "  Array indices: ${ARRAY_SPEC}"

    sbatch \
        --array="${ARRAY_SPEC}%${MAX_CONCURRENT}" \
        --gres="gpu:${NGPU}" \
        --mem="${MEM}G" \
        -c "${CPUS}" \
        -t "$SLURM_TIME" \
        --export="JOB_FILE=${JOB_FILE},REPO_ROOT=${REPO_ROOT},FLASH_ATTN=${FLASH_ATTN},COMPILE=${COMPILE},OVERWRITE=${OVERWRITE},MAX_EVAL_PER_LANG=${MAX_EVAL_PER_LANG},GEN_BATCH_SIZE=${GEN_BATCH_SIZE},SELECTION=${SELECTION},SKIP_SET_DIFF=${SKIP_SET_DIFF}" \
        "$ARRAY_SCRIPT"

    TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + COUNT ))
done

echo ""
echo "Submitted ${TOTAL_SUBMITTED} job(s)."
echo ""
echo "Monitor:  squeue -u \$USER"
echo "Logs:     slurm-out/neuron_<array-id>_<task>.out"
echo "Outputs:  task-neuron/outputs/{model}_k{k}_{region}/"
echo "Scores:   task-neuron/outputs/{model}_k{k}_{region}/scores/ablation_table.csv"



# bash task-neuron/run_neuron_ablation.sh --selection tan --flash_attn --compile --max_eval 100 --batch_size 32 --skip_set_diff --dry_run --overwrite

# python task-neuron/pipeline.py generate \
#     --model             "Qwen3-8B" \
#     --k                 "0.10" \
#     --token_region      "target" \
#     --max_eval_per_lang "100" \
#     --batch_size        "25" \
#     --device            "cuda" \
#     --skip_positive_control \
#     --flash_attn \
#     --compile \
#     --overwrite \
#     --selection lape

for S in 2; do
  python task-neuron/pipeline.py generate \
      --model EuroLLM-9B --k 0.10 --token_region target \
      --random_seed 2 --max_eval_per_lang 100 --batch_size 32 \
      --device cuda --skip_positive_control --flash_attn
done
python task-neuron/pipeline.py score --model EuroLLM-9B --k 0.10 --token_region target