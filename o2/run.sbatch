#!/bin/bash
#SBATCH --job-name=grace
#SBATCH --partition=short
#SBATCH --time=0-08:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=grace_%x_%j.out
# CPU jobs for the GRACE pipeline. Submit FROM THE REPO ROOT:
#     sbatch --job-name=labels    o2/run.sbatch labels      # build labels/cohorts/splits + verify   (~15 min)
#     sbatch --job-name=baselines o2/run.sbatch baselines   # structured, labs, ECG, combined (ED-only)  (~1-2 h)
#     sbatch --job-name=ablations o2/run.sbatch ablations   # no-cardiac-labs, post-ED comparisons        (~1 h)
#     sbatch --job-name=text      o2/run.sbatch text        # chief complaint + radiology TF-IDF          (~30 min)
#     sbatch --job-name=biowordvec o2/run.sbatch biowordvec # radiology BioWordVec (needs $BIOWORDVEC)    (~1-2 h)
#     sbatch --job-name=echo-man  o2/run.sbatch echo-manifest   # list echo DICOMs to download
#     sbatch --job-name=echo-meas o2/run.sbatch echo-measurements   # XGBoost on structured echo (LVEF ...)
#     sbatch --job-name=echo      o2/run.sbatch echo        # LR on EchoCLIP embeddings (after echo_embed.sbatch)
#     sbatch --job-name=extra     o2/run.sbatch extra       # in-hospital death + LVEF<40 tasks   (~1 h)
#     sbatch --job-name=summary   o2/run.sbatch summarize   # -> $GRACE_DERIVED/models/VAL_RESULTS.md
# Several groups in one job:  sbatch o2/run.sbatch baselines text summarize
# Test split: only when models are frozen, add EVAL_TEST=1:  EVAL_TEST=1 sbatch o2/run.sbatch baselines
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
[ -f o2/env.sh ] || { echo "submit from the repo root (o2/env.sh not found in $PWD)"; exit 1; }
source o2/env.sh
source o2/jobs.sh

[ $# -gt 0 ] || { echo "usage: sbatch o2/run.sbatch <group> [<group> ...]; groups: $(list_groups)"; exit 1; }
echo "[$(date)] host $(hostname), ${SLURM_CPUS_PER_TASK:-?} CPUs, groups: $*"
echo "datasets: $GRACE_DATASETS"; echo "derived:  $GRACE_DERIVED"
for g in "$@"; do
    run_group "$g" || FAILED="$FAILED $g"
done
echo "[$(date)] finished.${FAILED:+ FAILED groups:$FAILED}"
[ -z "$FAILED" ]
