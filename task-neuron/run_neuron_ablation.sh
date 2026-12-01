#!/usr/bin/env bash
# task-neuron/run_neuron_ablation.sh — Submit neuron identification+ablation experiments.
#
# One SLURM job per (model × k × token_region) for legacy regimes (tan / lape / contrastive),
# OR one single-load multi-k SLURM job per (model × token_region) for contrastive_eng
# (avoids concurrent record races and reloads across k ∈ {0.01, 0.02, 0.05}).
#
# Each job runs the full pipeline:
#   split → record → select → overlap → generate → score
#
# Outputs land in:
#   task-neuron/outputs/{model}_k{k}_{region}/                  ← Tan selection
#   task-neuron/outputs/{model}_k{k}_{region}_lape/             ← LAPE selection
#   task-neuron/outputs/{model}_k{k}_{region}_contrastive_eng/  ← Eng-subtracted contrastive
#
# Usage:
#   bash task-neuron/run_neuron_ablation.sh                                           # Tan sweep (default)
#   bash task-neuron/run_neuron_ablation.sh --selection lape                          # LAPE sweep
#   bash task-neuron/run_neuron_ablation.sh --selection contrastive_eng --flash_attn  # RQ3 A6000 sweep (5 jobs)
#   bash task-neuron/run_neuron_ablation.sh --dry_run                                 # print job list only
#   bash task-neuron/run_neuron_ablation.sh --overwrite                               # re-run even if scores exist
#   bash task-neuron/run_neuron_ablation.sh --max_eval 50 --batch_size 64             # override eval/batch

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
K_VALUES=(0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.95)

# LAPE selection: k = global fraction of ALL neurons
LAPE_K_VALUES=(0.01 0.05 0.10)

# Contrastive-Eng selection: equal-budget top-k global fraction per task (p_task - p_eng)
# Ordered with headline k=0.02 first so headline results & scores complete earliest.
CONTRASTIVE_ENG_K_VALUES=(0.02 0.01 0.05)

TOKEN_REGIONS=(source target)   # legacy default; contrastive_eng defaults to (target)

# Generation settings (overridden to 50 / 64 for contrastive_eng unless set explicitly)
MAX_EVAL_PER_LANG=""
GEN_BATCH_SIZE=""
MAX_PROMPT_TOKENS="24576"
MAX_NEW_TOKENS=""               # empty = use task-specific config defaults (96 MT/Eng, 112 IGT/Seg)
RANDOM_SEEDS="42,43,44"
FREQ_MATCHED_RANDOM=false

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
K_OVERRIDE=""
REGION_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry_run)              DRY_RUN=true;                shift ;;
        --overwrite)            OVERWRITE=true;              shift ;;
        --flash_attn)           FLASH_ATTN=true;             shift ;;
        --compile)              COMPILE=true;                shift ;;
        --max_concurrent)       MAX_CONCURRENT="$2";         shift 2 ;;
        --max_eval)             MAX_EVAL_PER_LANG="$2";      shift 2 ;;
        --batch_size)           GEN_BATCH_SIZE="$2";         shift 2 ;;
        --max_prompt_tokens)    MAX_PROMPT_TOKENS="$2";      shift 2 ;;
        --max_new_tokens)       MAX_NEW_TOKENS="$2";         shift 2 ;;
        --random_seeds)         RANDOM_SEEDS="$2";           shift 2 ;;
        --freq_matched_random)  FREQ_MATCHED_RANDOM=true;    shift ;;
        --selection)            SELECTION="$2";              shift 2 ;;
        --k_values)             K_OVERRIDE="$2";             shift 2 ;;
        --regions)              REGION_OVERRIDE="$2";        shift 2 ;;
        --skip_set_diff)        SKIP_SET_DIFF=true;          shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Apply regime-appropriate defaults if user didn't pass explicit overrides
if [[ "$SELECTION" == "contrastive_eng" ]]; then
    : "${MAX_EVAL_PER_LANG:=50}"
    : "${GEN_BATCH_SIZE:=64}"     # safe on 48GB A6000 (~30-34GB peak for 9B bf16)
    ACTIVE_K_VALUES=("${CONTRASTIVE_ENG_K_VALUES[@]}")
    ACTIVE_REGIONS=(target)
elif [[ "$SELECTION" == "lape" ]]; then
    : "${MAX_EVAL_PER_LANG:=100}"
    : "${GEN_BATCH_SIZE:=32}"
    ACTIVE_K_VALUES=("${LAPE_K_VALUES[@]}")
    ACTIVE_REGIONS=("${TOKEN_REGIONS[@]}")
else
    : "${MAX_EVAL_PER_LANG:=100}"
    : "${GEN_BATCH_SIZE:=32}"
    ACTIVE_K_VALUES=("${K_VALUES[@]}")
    ACTIVE_REGIONS=("${TOKEN_REGIONS[@]}")
fi

if [[ -n "$K_OVERRIDE" ]]; then
    IFS=',' read -r -a ACTIVE_K_VALUES <<< "${K_OVERRIDE// /,}"
fi
if [[ -n "$REGION_OVERRIDE" ]]; then
    IFS=',' read -r -a ACTIVE_REGIONS <<< "${REGION_OVERRIDE// /,}"
fi

# ---------------------------------------------------------------------------
# Build job list
# ---------------------------------------------------------------------------

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p task-neuron/cache slurm-out

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="task-neuron/cache/neuron_jobs_${TIMESTAMP}.txt"

sel_suffix() {
    case "$1" in
        contrastive)     echo "_contrastive" ;;
        lape)            echo "_lape" ;;
        contrastive_eng) echo "_contrastive_eng" ;;
        *)               echo "" ;;
    esac
}

format_k_str() {
    python3 -c 'import sys; k=float(sys.argv[1]); print((f"{k:.2f}" if abs(k-round(k,2))<1e-9 else f"{k:g}").replace(".","p"))' "$1"
}

SEL_SUFFIX="$(sel_suffix "$SELECTION")"
SKIPPED=0

for MODEL_ENTRY in "${ALL_MODELS[@]}"; do
    MODEL_HF=$(   echo "$MODEL_ENTRY" | awk '{print $1}')
    MODEL_SHORT=$(echo "$MODEL_ENTRY" | awk '{print $2}')
    NGPU=$(       echo "$MODEL_ENTRY" | awk '{print $3}')

    if [[ "$SELECTION" == "contrastive_eng" ]]; then
        # Pack all k values into 1 single-load job per (model, region) — avoids record races & reloads
        K_SWEEP_CSV=$(IFS=','; echo "${ACTIVE_K_VALUES[*]}")
        for REGION in "${ACTIVE_REGIONS[@]}"; do
            ALL_DONE=true
            for K in "${ACTIVE_K_VALUES[@]}"; do
                K_STR="$(format_k_str "$K")"
                DONE="${REPO_ROOT}/task-neuron/outputs/${MODEL_SHORT}_k${K_STR}_${REGION}${SEL_SUFFIX}/scores/ablation_scores.json"
                if [[ ! -f "$DONE" ]]; then
                    ALL_DONE=false
                    break
                fi
            done
            if [[ "$ALL_DONE" == "true" && "$OVERWRITE" == "false" ]]; then
                echo "[skip] ${MODEL_SHORT} k=${K_SWEEP_CSV} region=${REGION} selection=${SELECTION} — scores exist"
                (( SKIPPED++ )) || true
                continue
            fi
            printf "%s %s %s %s %s\n" "$MODEL_HF" "$MODEL_SHORT" "$NGPU" "$K_SWEEP_CSV" "$REGION" >> "$JOB_FILE"
        done
    else
        for K in "${ACTIVE_K_VALUES[@]}"; do
            for REGION in "${ACTIVE_REGIONS[@]}"; do
                K_STR="$(format_k_str "$K")"
                DONE="${REPO_ROOT}/task-neuron/outputs/${MODEL_SHORT}_k${K_STR}_${REGION}${SEL_SUFFIX}/scores/ablation_scores.json"
                if [[ -f "$DONE" && "$OVERWRITE" == "false" ]]; then
                    echo "[skip] ${MODEL_SHORT} k=${K} region=${REGION} selection=${SELECTION} — scores exist"
                    (( SKIPPED++ )) || true
                    continue
                fi
                printf "%s %s %s %s %s\n" "$MODEL_HF" "$MODEL_SHORT" "$NGPU" "$K" "$REGION" >> "$JOB_FILE"
            done
        done
    fi
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo ""
echo "=== Neuron Ablation Experiment ==="
echo "  Models:         $(printf '%s\n' "${ALL_MODELS[@]}" | awk '{print $2}' | tr '\n' ' ')"
echo "  k values:       ${ACTIVE_K_VALUES[*]}"
echo "  Token regions:  ${ACTIVE_REGIONS[*]}"
echo "  Selection:      $SELECTION"
echo "  Random seeds:   $RANDOM_SEEDS (freq_matched=$FREQ_MATCHED_RANDOM)"
echo "  Max eval/lang:  $MAX_EVAL_PER_LANG"
echo "  Gen batch size: $GEN_BATCH_SIZE (max_prompt_tokens=$MAX_PROMPT_TOKENS)"
echo "  Max new tokens: ${MAX_NEW_TOKENS:-task-default (96 MT/Eng, 112 IGT/Seg)}"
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
    rm -f "$JOB_FILE"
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
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/glossing/src:${PYTHONPATH:-}"
mkdir -p slurm-out task-neuron/outputs task-neuron/cache

echo "================================================================"
echo "Task ${SLURM_ARRAY_TASK_ID}: ${MODEL_SHORT} | k=${K} | region=${REGION} | sel=${SELECTION:-tan}"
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

MAX_NEW_ARG=""
[[ -n "${MAX_NEW_TOKENS:-}" ]] && MAX_NEW_ARG="--max_new_tokens ${MAX_NEW_TOKENS}"

FREQ_RAND_ARG=""
[[ "${FREQ_MATCHED_RANDOM:-false}" == "true" ]] && FREQ_RAND_ARG="--freq_matched_random"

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
# Passing $SELECTION_ARG ensures contrastive_eng also records seg + eng + b1_lex + b1_gram.
# ------------------------------------------------------------------
echo ""
echo "--- record (model=$MODEL_SHORT region=$REGION selection=${SELECTION:-tan}) ---"
python "$PIPELINE" record \
    --model        "$MODEL_SHORT" \
    --token_region "$REGION" \
    --device       "$DEVICE" \
    $SELECTION_ARG \
    $FLASH_ARG \
    $OVERWRITE_ARG

if [[ "${SELECTION:-tan}" == "contrastive_eng" ]]; then
    IFS=',' read -r -a K_LIST <<< "$K"

    for K_ONE in "${K_LIST[@]}"; do
        echo ""
        echo "--- select (k=$K_ONE selection=contrastive_eng) ---"
        python "$PIPELINE" select \
            --model        "$MODEL_SHORT" \
            --k            "$K_ONE" \
            --token_region "$REGION" \
            $OVERWRITE_ARG \
            $SELECTION_ARG

        echo ""
        echo "--- overlap (k=$K_ONE selection=contrastive_eng) ---"
        python "$PIPELINE" overlap \
            --model        "$MODEL_SHORT" \
            --k            "$K_ONE" \
            --token_region "$REGION" \
            $OVERWRITE_ARG \
            $SELECTION_ARG
    done

    echo ""
    echo "--- generate single-load (k_sweep=$K batch_size=${GEN_BATCH_SIZE:-64} max_prompt_tokens=${MAX_PROMPT_TOKENS:-24576} max_eval=${MAX_EVAL_PER_LANG:-50} seeds=${RANDOM_SEEDS:-42,43,44} freq_rand=${FREQ_MATCHED_RANDOM:-false}) ---"
    python "$PIPELINE" generate \
        --model             "$MODEL_SHORT" \
        --k_sweep           "$K" \
        --token_region      "$REGION" \
        --random_seeds      "${RANDOM_SEEDS:-42,43,44}" \
        --max_eval_per_lang "${MAX_EVAL_PER_LANG:-50}" \
        --batch_size        "${GEN_BATCH_SIZE:-64}" \
        --max_prompt_tokens "${MAX_PROMPT_TOKENS:-24576}" \
        --device            "$DEVICE" \
        --skip_positive_control \
        $MAX_NEW_ARG \
        $FREQ_RAND_ARG \
        $FLASH_ARG \
        $COMPILE_ARG \
        $OVERWRITE_ARG \
        $SELECTION_ARG \
        $SKIP_SET_DIFF_ARG

    for K_ONE in "${K_LIST[@]}"; do
        echo ""
        echo "--- score (k=$K_ONE selection=contrastive_eng) ---"
        python "$PIPELINE" score \
            --model        "$MODEL_SHORT" \
            --k            "$K_ONE" \
            --token_region "$REGION" \
            $SELECTION_ARG
    done

    echo ""
    echo "================================================================"
    echo "Done: ${MODEL_SHORT} k_sweep=${K} region=${REGION} selection=contrastive_eng"
    echo "================================================================"
else
    echo ""
    echo "--- select (k=$K selection=${SELECTION:-tan}) ---"
    python "$PIPELINE" select \
        --model        "$MODEL_SHORT" \
        --k            "$K" \
        --token_region "$REGION" \
        $OVERWRITE_ARG \
        $SELECTION_ARG

    echo ""
    echo "--- overlap ---"
    python "$PIPELINE" overlap \
        --model        "$MODEL_SHORT" \
        --k            "$K" \
        --token_region "$REGION" \
        $OVERWRITE_ARG \
        $SELECTION_ARG

    echo ""
    echo "--- generate (batch_size=${GEN_BATCH_SIZE:-32} max_eval=${MAX_EVAL_PER_LANG:-100}) ---"
    python "$PIPELINE" generate \
        --model             "$MODEL_SHORT" \
        --k                 "$K" \
        --token_region      "$REGION" \
        --max_eval_per_lang "${MAX_EVAL_PER_LANG:-100}" \
        --batch_size        "${GEN_BATCH_SIZE:-32}" \
        --max_prompt_tokens "${MAX_PROMPT_TOKENS:-24576}" \
        --device            "$DEVICE" \
        --skip_positive_control \
        $MAX_NEW_ARG \
        $FLASH_ARG \
        $COMPILE_ARG \
        $OVERWRITE_ARG \
        $SELECTION_ARG \
        $SKIP_SET_DIFF_ARG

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
fi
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
        --export="JOB_FILE=${JOB_FILE},REPO_ROOT=${REPO_ROOT},FLASH_ATTN=${FLASH_ATTN},COMPILE=${COMPILE},OVERWRITE=${OVERWRITE},MAX_EVAL_PER_LANG=${MAX_EVAL_PER_LANG},GEN_BATCH_SIZE=${GEN_BATCH_SIZE},MAX_PROMPT_TOKENS=${MAX_PROMPT_TOKENS},MAX_NEW_TOKENS=${MAX_NEW_TOKENS},RANDOM_SEEDS=${RANDOM_SEEDS},FREQ_MATCHED_RANDOM=${FREQ_MATCHED_RANDOM},SELECTION=${SELECTION},SKIP_SET_DIFF=${SKIP_SET_DIFF}" \
        "$ARRAY_SCRIPT"

    TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + COUNT ))
done

echo ""
echo "Submitted ${TOTAL_SUBMITTED} job(s)."
echo ""
echo "Monitor:  squeue -u \$USER"
echo "Logs:     slurm-out/neuron_<array-id>_<task>.out"
echo "Outputs:  task-neuron/outputs/{model}_k{k}_{region}${SEL_SUFFIX}/"
echo "Scores:   task-neuron/outputs/{model}_k{k}_{region}${SEL_SUFFIX}/scores/ablation_table.csv"

# Example commands:
#   # New RQ3 contrastive_eng sweep (5 jobs: 1x A6000 per model, single-load k ∈ {0.01, 0.02, 0.05}, 3 random seeds):
#   bash task-neuron/run_neuron_ablation.sh --selection contrastive_eng --flash_attn --dry_run
#   bash task-neuron/run_neuron_ablation.sh --selection contrastive_eng --flash_attn
#
#   # Legacy Tan / LAPE sweeps:
#   bash task-neuron/run_neuron_ablation.sh --selection tan --flash_attn --max_eval 100 --batch_size 32 --skip_set_diff --dry_run
