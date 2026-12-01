#!/bin/bash
# run_igt_rescore_slurm.sh — Submit the IGT rescore (b1/g2/s2) as a SLURM CPU
# array job, one task per (model, condition) pair.
#
# ⚠ RUN THIS LAST, after every generation job has stopped writing to
# results/bench/*/cond_{b1,g2,s2}.jsonl, because:
#   1. This only covers files that exist at submission time. Anything still
#      generating is silently skipped by the existence check below.
#   2. Reading a cond_*.jsonl while it is still being written produces a
#      partial score file with no error.
# It is CPU-only and cheap, which makes it tempting to run early — don't.
#
# Needed for the glossing/src/glossing/eval.py stem-F1 guard fix to take
# effect (previously a copy-paste bug discarded MER for languages like
# Cupeño whose gold glosses are all-uppercase grammatical labels).
#
# Usage:
#   bash run_igt_rescore_slurm.sh                 # submit all missing pairs
#   bash run_igt_rescore_slurm.sh --dry_run        # print jobs, no submit
#   bash run_igt_rescore_slurm.sh --max_concurrent 16
#
# Output: results/bench/<model>/cond_{b1,g2,s2}_scores.json (overwritten)

set -euo pipefail

CONDITIONS=(b1 g2 s2)

MAX_CONCURRENT=64
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --max_concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
        --dry_run)        DRY_RUN=true; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "⚠ This rescores whatever cond_{b1,g2,s2}.jsonl files exist RIGHT NOW."
echo "  If any generation job is still writing one of those files, stop and"
echo "  wait — see the warning at the top of this script."
echo ""

# ---------------------------------------------------------------------------
# Build job list — one line per (model_dir, condition) with a predictions file
# ---------------------------------------------------------------------------

mkdir -p slurm-out

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
JOB_FILE="results/bench/igt_rescore_jobs_${TIMESTAMP}.txt"

for MODEL_DIR in results/bench/*/; do
    MODEL=$(basename "$MODEL_DIR")
    for COND in "${CONDITIONS[@]}"; do
        [[ -f "${MODEL_DIR}cond_${COND}.jsonl" ]] && echo "$MODEL $COND" >> "$JOB_FILE"
    done
done

TOTAL=0
[[ -f "$JOB_FILE" ]] && TOTAL=$(wc -l < "$JOB_FILE")

echo "=== IGT Rescore Submission ==="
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
    echo "Nothing to submit."
    exit 0
fi

# ---------------------------------------------------------------------------
# Array job script — CPU only, scoring is cheap
# ---------------------------------------------------------------------------

ARRAY_SCRIPT=$(mktemp /tmp/igt_rescore_array_XXXXXX.sh)
cat > "$ARRAY_SCRIPT" << 'ARRAY_EOF'
#!/bin/bash
#SBATCH -t 02:00:00
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o slurm-out/igt_rescore_%A_%a.out
#SBATCH -e slurm-out/igt_rescore_%A_%a.err

set -euo pipefail

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOB_FILE")
MODEL=$(echo "$LINE" | awk '{print $1}')
COND=$(echo "$LINE" | awk '{print $2}')

source scripts/env.sh

PRED="results/bench/${MODEL}/cond_${COND}.jsonl"
echo "=== array task ${SLURM_ARRAY_TASK_ID}: ${MODEL} / ${COND} ==="

python polygloss_bench/evaluate.py --predictions "$PRED" --task igt

echo "[igt_rescore] Done: ${MODEL} / ${COND}"
ARRAY_EOF

sbatch \
    --array="0-$((TOTAL - 1))%${MAX_CONCURRENT}" \
    --export="JOB_FILE=${JOB_FILE}" \
    "$ARRAY_SCRIPT"

echo ""
echo "Submitted ${TOTAL} job(s)."
echo "Monitor with: squeue -u \$USER"
echo ""
echo "After all jobs finish, verify cupe1243 recovered:"
echo '  python -c "'
echo '  import json,glob,os'
echo "  bad=[p for p in glob.glob('results/bench/*/cond_b1_scores.json')"
echo "       if not json.load(open(p))['\''per_lang'\''].get('\''cupe1243'\'',{}).get('\''scores'\'')]"
echo "  print(f'{len(bad)} models still have an empty cupe1243:', [os.path.basename(os.path.dirname(p)) for p in bad])\""
