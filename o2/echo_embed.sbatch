#!/bin/bash
#SBATCH --job-name=echoclip
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-06:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --array=0-7
#SBATCH --output=grace_echoclip_%A_%a.out
# Frozen EchoCLIP embeddings for the echo DICOMs in the manifest, split over an 8-task GPU array.
# Submit FROM THE REPO ROOT, after `sbatch o2/run.sbatch echo-manifest` and downloading the DICOMs:
#     sbatch o2/echo_embed.sbatch
#     MANIFEST=/path/to/echo_manifest_24h_lb0_ed.csv sbatch o2/echo_embed.sbatch     # another manifest
# Each task writes $GRACE_DERIVED/features/echoclip/part_<task>.parquet. Resumable: resubmit to finish tasks
# that timed out (already-embedded DICOMs are skipped). If you change --array, keep NUM_SHARDS in sync.
# Quick test first:  sbatch --array=0 --time=0-00:20 --export=ALL,LIMIT=20 o2/echo_embed.sbatch
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source o2/env.sh

NUM_SHARDS="${NUM_SHARDS:-8}"
MANIFEST="${MANIFEST:-$GRACE_DERIVED/features/echo_manifest_24h_lb${ECHO_LOOKBACK_H:-8760}_ed.csv}"
[ -f "$MANIFEST" ] || { echo "manifest not found: $MANIFEST (run: sbatch o2/run.sbatch echo-manifest)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m grace_models.encoders.echoclip --manifest "$MANIFEST" --offline \
    --shard-index "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NUM_SHARDS" \
    --batch-dicoms "${BATCH_DICOMS:-8}" ${LIMIT:+--limit "$LIMIT"}
