#!/bin/bash
# Submit the whole MedGemma vs Gemma 3 pipeline as a chain of SLURM jobs. Run FROM THE REPO ROOT on a login
# node, after `bash o2/setup_llm_env.sh --download` and the labels job:
#     bash o2/llm_submit.sh
# Jobs:   llm-serialize (CPU)  ->  llm_infer.sbatch arrays: models x windows x {val, train} (GPU)  ->  llm-eval (CPU)
# Settings (environment variables):
#     LLM_MODELS="medgemma-4b gemma3-4b"   LLM_WINDOWS="6 24"   N_VAL=5000   N_TRAIN=10000
#     LLM_EXTRA="--drop-labs cardiac"      # optional variant (own run tag): biomarker ablation; or --allow-post-ed
#     LLM_BLOCKS="triage vitals cc labs ecg ecg_interp radiology"   # optional: which summary blocks (default: no ecg_interp)
#     SKIP_SERIALIZE=1                     # summaries already built for this tag
#     DRY_RUN=1                            # print the sbatch commands only
# N_TRAIN stays only feed the frozen-embedding head; set N_TRAIN=0 for zero-shot only.
set -eo pipefail
[ -f o2/env.sh ] || { echo "run from the repo root"; exit 1; }
LLM_MODELS="${LLM_MODELS:-medgemma-4b gemma3-4b}"
LLM_WINDOWS="${LLM_WINDOWS:-6 24}"
N_VAL="${N_VAL:-5000}"; N_TRAIN="${N_TRAIN:-10000}"
LLM_EMBED=1; [ "$N_TRAIN" -gt 0 ] || LLM_EMBED=0   # no train embeddings -> zero-shot only
export LLM_EXTRA="${LLM_EXTRA:-}" LLM_BLOCKS="${LLM_BLOCKS:-}" LLM_MODELS LLM_WINDOWS LLM_EMBED

sub() {   # sub <sbatch args...>  -> prints the job id
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"; else sbatch --parsable "$@"; fi
}

DEP=""
if [ "${SKIP_SERIALIZE:-0}" != 1 ]; then
    S=$(sub --job-name=llm-serialize o2/run.sbatch llm-serialize)
    echo "llm-serialize: $S"; DEP="--dependency=afterok:$S"
fi

IDS=()
for m in $LLM_MODELS; do
    for w in $LLM_WINDOWS; do
        for sp in val train; do
            n=$N_VAL; [ "$sp" = train ] && n=$N_TRAIN
            [ "$n" -gt 0 ] || continue
            # shellcheck disable=SC2086
            J=$(sub --job-name="llm-$m-${w}h-$sp" $DEP --export=ALL,MODEL="$m",WINDOW="$w",SPLIT="$sp",N="$n" \
                o2/llm_infer.sbatch)
            echo "infer $m ${w}h $sp (n=$n): $J"; IDS+=("$J")
        done
    done
done

E=$(sub --job-name=llm-eval --dependency=afterok:"$(IFS=:; echo "${IDS[*]}")" o2/run.sbatch llm-eval summarize)
echo "llm-eval + summarize: $E"
echo "Watch: squeue -u \$USER ; progress: source o2/env.sh && python -m grace_models.llm.run status"
echo "If an infer array times out, resubmit that one (same MODEL/WINDOW/SPLIT/N); it resumes. Then: sbatch o2/run.sbatch llm-eval summarize"
