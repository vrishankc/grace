# Job groups for o2/run.sbatch (also usable locally: `source o2/env.sh; source o2/jobs.sh; run_group labs`).
# Each command's log goes to $GRACE_DERIVED/models/logs/<group>/<name>.log; a failed command doesn't stop
# the rest of its group, but the group (and the job) is marked failed.

PY="${PY:-python}"
TEST_FLAG=""
[ "${EVAL_TEST:-0}" = "1" ] && TEST_FLAG="--eval-test"

_run() {   # _run <name> <train.py args...>
    local name=$1; shift
    _runmod "$name" grace_models.train "$@" $TEST_FLAG
}

_runmod() {   # _runmod <name> <python module> <args...>
    local name=$1 mod=$2; shift 2
    local log="$LOGDIR/$name.log"
    echo "  [$(date +%H:%M:%S)] $name: $mod $*"
    if $PY -m "$mod" "$@" > "$log" 2>&1; then
        grep -E "^\| val \| y_.* \| admitted" "$log" | awk -F'|' '{printf "      %-7s admitted AUROC %s\n", $3, $7}'
    else
        echo "      FAILED (see $log)"; tail -5 "$log" | sed 's/^/      /'; GROUP_FAILED=1
    fi
}

group_labels() {
    $PY -m grace_data.build_labels_splits > "$LOGDIR/build_labels_splits.log" 2>&1 || { GROUP_FAILED=1; tail "$LOGDIR/build_labels_splits.log"; return; }
    $PY -m grace_data.verify_build | tee "$LOGDIR/verify_build.log" || GROUP_FAILED=1
}

group_baselines() {   # ED-only (default) single-modality and concatenated baselines, both windows
    for w in 6 24; do
        _run structured_$w structured --window $w
        _run labs_$w labs --window $w
        _run ecg_$w ecg --window $w
        _run ecg_interp_$w ecg --window $w --ecg-interp
        _run structured_labs_$w structured-labs --window $w
        _run structured_labs_ecg_$w structured-labs-ecg --window $w
        _run structured_labs_ecg_interp_$w structured-labs-ecg --window $w --ecg-interp
    done
}

group_ablations() {   # how much comes from cardiac biomarkers / from post-ED (inpatient) data
    for w in 6 24; do
        _run labs_nocardiac_$w labs --window $w --drop-labs cardiac
        _run structured_labs_ecg_nocardiac_$w structured-labs-ecg --window $w --drop-labs cardiac
        _run labs_postED_$w labs --window $w --allow-post-ed
        _run labs_nocardiac_postED_$w labs --window $w --drop-labs cardiac --allow-post-ed
        _run structured_labs_ecg_postED_$w structured-labs-ecg --window $w --allow-post-ed
    done
}

group_text() {
    for w in 6 24; do
        _run text_cc_$w text --window $w --source cc
        _run text_radiology_$w text --window $w --source radiology
    done
}

group_biowordvec() {  # export BIOWORDVEC=/path/BioWordVec_PubMed_MIMICIII_d200.vec.bin (13 GB) first
    [ -f "${BIOWORDVEC:-}" ] || { echo "  set BIOWORDVEC to the .vec.bin path"; GROUP_FAILED=1; return; }
    for w in 6 24; do
        _run text_radiology_bwv_$w text --window $w --source radiology --encoder biowordvec --vectors "$BIOWORDVEC"
    done
}

# Echo: lookback in hours for PRIOR echoes (before ED arrival). 8760 = 1 year. Team decision; 0 = only echoes
# done during the ED stay (very few). Override with ECHO_LOOKBACK_H=0 sbatch ...
ECHO_LB="${ECHO_LOOKBACK_H:-8760}"

group_echo-manifest() {
    for w in 6 24; do _run echo_manifest_$w echo-manifest --window $w --lookback-h "$ECHO_LB"; done
    cat "$LOGDIR"/echo_manifest_24.log
}

group_echo-measurements() {
    for w in 6 24; do _run echo_meas_$w echo-measurements --window $w --lookback-h "$ECHO_LB"; done
}

group_echo() {
    for w in 6 24; do _run echo_clip_$w echo --window $w --lookback-h "$ECHO_LB"; done
}

group_extra() {   # extra tasks: in-hospital death + LVEF < 40% (LVEF needs MIMIC-IV-ECHO structured_measurement.csv)
    for w in 6 24; do
        _run extra_structured_$w structured --window $w --targets y_death_hosp y_lvef_lt40
        _run extra_labs_$w labs --window $w --targets y_death_hosp y_lvef_lt40
        _run extra_ecg_$w ecg --window $w --targets y_death_hosp y_lvef_lt40
        _run extra_structured_labs_ecg_$w structured-labs-ecg --window $w --targets y_death_hosp y_lvef_lt40
        # prior echo measurements / EchoCLIP -> LVEF on the next echo (skip silently if echo inputs are missing)
        [ -n "$(find "$GRACE_DATASETS" -path "*mimic-iv-echo*" -name "structured_measurement.csv*" 2>/dev/null | head -1)" ] && \
            _run extra_echo_meas_$w echo-measurements --window $w --lookback-h "$ECHO_LB" --targets y_death_hosp y_lvef_lt40
        [ -d "$GRACE_DERIVED/features/echoclip" ] && \
            _run extra_echo_clip_$w echo --window $w --lookback-h "$ECHO_LB" --targets y_lvef_lt40
    done
}

# MedGemma vs Gemma 3 (CPU parts; GPU inference is o2/llm_infer.sbatch, all chained by o2/llm_submit.sh).
# LLM_EXTRA="--drop-labs cardiac" (or --allow-post-ed) and LLM_BLOCKS="triage vitals ..." select a variant;
# they must match the inference jobs.
LLM_MODELS="${LLM_MODELS:-medgemma-4b gemma3-4b}"
LLM_WINDOWS="${LLM_WINDOWS:-6 24}"

group_llm-serialize() {   # patient summaries (labs/ECG/radiology caches are built on first use)
    for w in $LLM_WINDOWS; do
        # shellcheck disable=SC2086
        _runmod llm_serialize_$w grace_models.llm.run serialize --window $w ${LLM_EXTRA:-} ${LLM_BLOCKS:+--blocks $LLM_BLOCKS}
        tail -1 "$LOGDIR/llm_serialize_$w.log"
    done
}

group_llm-eval() {   # zero-shot metrics, frozen-embedding heads (LLM_EMBED=0: skip), MedGemma-vs-Gemma paired tests
    local tag m w a b
    # shellcheck disable=SC2086
    tag=$($PY -m grace_models.llm.run tag ${LLM_EXTRA:-} ${LLM_BLOCKS:+--blocks $LLM_BLOCKS}) || { GROUP_FAILED=1; return; }
    for w in $LLM_WINDOWS; do
        for m in $LLM_MODELS; do
            # shellcheck disable=SC2086
            _runmod llm_zeroshot_${m}_$w grace_models.llm.run evaluate --model $m --window $w ${LLM_EXTRA:-} \
                ${LLM_BLOCKS:+--blocks $LLM_BLOCKS}
            # shellcheck disable=SC2086
            [ "${LLM_EMBED:-1}" = 1 ] && \
                _run llm_embed_${m}_$w llm-embed --llm $m --llm-layer mid --window $w --targets all ${LLM_EXTRA:-} \
                    ${LLM_BLOCKS:+--llm-blocks $LLM_BLOCKS}
        done
        set -- $LLM_MODELS
        if [ $# -ge 2 ]; then   # first model vs second model on the stays both scored
            _runmod llm_compare_zeroshot_$w grace_models.llm.run compare --window $w \
                --a "llm-zeroshot-$1-$tag" --b "llm-zeroshot-$2-$tag"
            a="llm-embed-$1-mid-${tag}_logreg_ami-ahf-afib-death_hosp-lvef_lt40"
            b="llm-embed-$2-mid-${tag}_logreg_ami-ahf-afib-death_hosp-lvef_lt40"
            cat "$LOGDIR/llm_compare_zeroshot_$w.log"
            if [ "${LLM_EMBED:-1}" = 1 ]; then
                _runmod llm_compare_embed_$w grace_models.llm.run compare --window $w --a "$a" --b "$b"
                cat "$LOGDIR/llm_compare_embed_$w.log"
            fi
        fi
    done
}

group_summarize() {
    $PY -m grace_models.summarize > "$LOGDIR/summarize.log" 2>&1 && echo "  wrote $GRACE_DERIVED/models/VAL_RESULTS.md" \
        || { GROUP_FAILED=1; tail "$LOGDIR/summarize.log"; }
}

list_groups() { declare -F | awk '{print $3}' | grep '^group_' | sed 's/^group_//' | tr '\n' ' '; }

run_group() {
    local g=$1
    declare -F "group_$g" >/dev/null || { echo "unknown group '$g'; choose from: $(list_groups)"; return 1; }
    LOGDIR="$GRACE_DERIVED/models/logs/$g"; mkdir -p "$LOGDIR"
    GROUP_FAILED=0
    echo "== group $g (logs: $LOGDIR)"
    "group_$g"
    return $GROUP_FAILED
}
