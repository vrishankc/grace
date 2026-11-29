#!/bin/bash
#SBATCH --job-name=llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-12:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=grace_llm_%x_%A_%a.out
# MedGemma / Gemma 3 zero-shot scoring + frozen embeddings for one (model, window, split), over a GPU array.
# Usually submitted by o2/llm_submit.sh. By hand, FROM THE REPO ROOT, after `sbatch o2/run.sbatch llm-serialize`:
#     MODEL=medgemma-4b WINDOW=6 SPLIT=val N=5000 sbatch o2/llm_infer.sbatch
#     MODEL=gemma3-4b   WINDOW=6 SPLIT=val N=5000 sbatch o2/llm_infer.sbatch
# Check first (model loads, Yes/No tokens, prefix cache == full pass), then a 20-stay smoke test:
#     MODEL=medgemma-4b CHECK=1 sbatch --array=0 --time=0-00:30 o2/llm_infer.sbatch
#     MODEL=medgemma-4b LIMIT=20 sbatch --array=0 --time=0-00:30 o2/llm_infer.sbatch
# Resumable: resubmit the same command; already-scored stays are skipped. Keep --array the same between
# resubmissions (it decides which stays each task owns). LLM_EXTRA="--drop-labs cardiac" / LLM_BLOCKS="..."
# select a variant (own run tag).
# GPU: the 4B models fit any O2 GPU (bf16 on A100/L40S/H100, fp32 on V100). The 27B models need ~55 GB:
#     MODEL=medgemma-27b sbatch --gres=gpu:<a100-type>:1 o2/llm_infer.sbatch     (types: sinfo -p gpu -o "%G")
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
export GRACE_ENV=grace-llm
source o2/env.sh

MODEL="${MODEL:-medgemma-4b}"; WINDOW="${WINDOW:-6}"; SPLIT="${SPLIT:-val}"; N="${N:-5000}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "[$(date)] $MODEL ${WINDOW}h $SPLIT n=$N shard ${SLURM_ARRAY_TASK_ID:-0}/$NUM_SHARDS ${LLM_EXTRA:-}"

TEST_FLAG=""; [ "${EVAL_TEST:-0}" = 1 ] && TEST_FLAG="--eval-test"
if [ "${CHECK:-0}" = 1 ]; then   # CHECK=1: load the model and verify scoring on 3 stays, then stop
    # shellcheck disable=SC2086  # LLM_EXTRA is a list of flags
    python -m grace_models.llm.run check --model "$MODEL" --window "$WINDOW" --offline ${LLM_EXTRA:-} \
        ${LLM_BLOCKS:+--blocks $LLM_BLOCKS}
    exit
fi
# shellcheck disable=SC2086
python -m grace_models.llm.run infer --model "$MODEL" --window "$WINDOW" --split "$SPLIT" --n "$N" --offline \
    --shard-index "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NUM_SHARDS" ${LIMIT:+--limit "$LIMIT"} \
    $TEST_FLAG ${LLM_EXTRA:-} ${LLM_BLOCKS:+--blocks $LLM_BLOCKS}
