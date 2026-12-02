# grace_models: single-modality baselines

Encoders + heads + a shared trainer for the proposal's single-modality baselines (section 3.2). Every model
writes predictions in the same format, so late fusion only needs to join on `stay_id`.

```bash
cd grace                       # repo root. On O2 use the job scripts instead: see o2/README.md
python -m grace_models.train structured --window 6            # XGBoost: triage + ED vitals + chief-complaint tokens
python -m grace_models.train labs --window 6 [--drop-labs cardiac]
python -m grace_models.train ecg --window 6 [--ecg-interp]
python -m grace_models.train structured-labs-ecg --window 6   # all tabular blocks in one XGBoost
python -m grace_models.train text --window 6 --source cc      # TF-IDF + logistic regression on chief complaint
python -m grace_models.train text --window 24 --source radiology
python -m grace_models.train text --window 24 --source radiology --encoder biowordvec --vectors <BioWordVec .bin>
python -m grace_models.train echo-manifest --window 24 --lookback-h 8760
python -m grace_models.encoders.echoclip --manifest <manifest csv>        # GPU; o2/echo_embed.sbatch
python -m grace_models.train echo --window 24 --lookback-h 8760
python -m grace_models.train echo-measurements --window 24 --lookback-h 8760
python -m grace_models.summarize                                 # -> derived/models/VAL_RESULTS.md
python -m grace_models.compare --window 6 --runs <runA> <runB> [<runC> ...] [--ref <runA>]   # paired tests + ROC/PR
python -m grace_models.clinical_eval --window 6 --runs <runA> [<runB> ...]   # rule-out, calibration, DCA, strata
```
Flags: `--admitted-only` (train and evaluate on admitted stays), `--eval-test` (also score **test**; leave it
off during development), `--n-boot`, `--targets`, `--blocks triage vitals cc medrecon`, `--lookback-h`,
`--allow-post-ed` (ablation only, see below), `--drop-labs`.

## Timing rule: ED-only (default since 2026-11-28)
Every input must be available by **`cutoff = min(t_pred, ED departure)`** (`common.cutoff_time`). Labs by
`storetime`, ECGs by acquisition time, radiology by `storetime`, echo by acquisition/measurement time.
Without the `outtime` cap, the 6 h / 24 h window reached past ED departure for most admitted patients and
picked up inpatient labs (incl. serial troponins), ECGs and imaging, which non-admitted patients never have.
`--allow-post-ed` restores the old rule; such runs and caches are tagged `postED`, and the pre-fix results
were renamed to `*-postED_*`. `--lookback-h` additionally allows data from before ED arrival (prior history).

## Tasks
Default targets: `y_ami`, `y_ahf`, `y_afib`. Extra tasks from `grace_data/extra_outcomes.py`, merged into the
cohort by `load_cohort`: **`y_death_hosp`** (in-hospital death; NA if dead by t_pred) and **`y_lvef_lt40`**
(LVEF < 40% on the first echo after t_pred within the encounter; NA without one). Select with `--targets`
(`all` = every task); a non-default task set gets its own run folder (`..._death_hosp-lvef_lt40`). Unlabeled
stays are skipped per task in fitting and metrics; a task with no labels at all is skipped with a warning.

## How a run works (`trainer.fit_eval`)
1. **Inputs** = a table/Series indexed by `stay_id`, built only from data timestamped `<= t_pred`.
   Stays without the modality are absent → no prediction (missing modality, handled at fusion).
2. **Encoder** is fit once on the train split (TF-IDF vocabulary; BioWordVec vocabulary; identity for
   tabular features and precomputed EchoCLIP embeddings).
3. **Head**: one classifier per target. Hyperparameters are picked on an *inner* 15% patient-level
   holdout of **train** (salt `grace-v1-inner`), then refit on all of train. Val is never used for
   fitting or selection, so it stays an honest dev set.
4. **Metrics** (`metrics.py`), on all stays and on **admitted-only** stays (ED-coded negatives are
   near-trivial): AUROC (bootstrap CI + clustered-DeLong CI), AUPRC, Brier, and at two operating points
   chosen on **val** and applied unchanged to every split (`youden`, `sens90`, and `sens99`, the clinical
   rule-out point; each subset, all vs admitted, gets its own val-chosen threshold): sensitivity/recall,
   specificity, PPV/precision, NPV, accuracy, balanced accuracy, F1, rule-out fraction (share of patients
   below the threshold) and missed events per 1000 (`metrics.json` keys `<metric>@<rule>`). Also calibration
   slope / intercept / ECE (`cal_slope`, `cal_intercept`, `ece`). CIs are **patient-clustered** bootstrap 95% CIs. Val numbers
   at val-chosen thresholds are slightly optimistic; test numbers are not.

## Clinical evaluation (`clinical_eval.py`)
`python -m grace_models.clinical_eval --window 6 --runs A [B ...]` re-scores existing `preds.parquet` files
(baselines or LLM, no retraining) the way a clinician would read them: admitted-only first; sens99 / sens95 /
Youden operating points with NPV, rule-out fraction and missed per 1000; calibration (slope, intercept, ECE,
reliability PNG); decision-curve net benefit; the stricter labels (`y_ami_t1`, `y_ami_t1_no28d`,
`y_afib_new`, scored with the primary model's `p_ami` / `p_afib` via `common.LABEL_ALIASES`); and AUROC within
label-quality strata (ICD-9 vs ICD-10 labels, qualified in ED vs only after departure, type-1 vs type-2-only
AMI positives, principal vs secondary AMI code, AF with vs without prior AF). Output:
`derived/models/_clinical/<name>/<W>h/`. `compare.py` and `llm.run evaluate` also accept the stricter labels.

## Comparing models (`compare.py`)
`python -m grace_models.compare --window 6 --runs A B C` restricts all runs to the stays **every** run
scored, then for each target x subset reports the metrics above per run, plus per pair (all pairs, or each
vs `--ref`):
- **DeLong test** of ΔAUROC, using Obuchowski's (1997) *clustered* variance (patients = clusters, since
  stays repeat within patients; `--no-cluster` gives classic DeLong).
- **Paired patient-clustered bootstrap** (`--n-boot`, default 2000) of ΔAUROC, ΔAUPRC, ΔBrier and
  Δspecificity at each model's own 90%-sensitivity point. P-values floor at ~2/n_boot.
- **Holm** adjustment across the pairs (per target, subset and metric).
- ROC and PR curves (`roc_*.png`, `pr_*.png`, `curves_*.csv` on a fixed grid).

Output: `derived/models/_compare/<name>/<W>h/compare_<split>.{md,json}` (aggregate only, shareable).
Treat DeLong as the primary AUROC test; the bootstrap is the check and the only test for the other metrics.
`llm.run compare --a X --b Y` calls the same code. Functions for scripts: `metrics.delong_test`,
`metrics.paired_bootstrap_test`, `metrics.holm`, `metrics.plot_curves`.

Outputs: `derived/models/<run>/<W>h/{preds.parquet, metrics.json, metrics.md, run.json}`;
cached features in `derived/features/`. **Both contain MIMIC data: keep them local.**

## Modalities
| Run | Module | Status |
|---|---|---|
| Structured (triage vitals, ED vitals, chief-complaint tokens; optional home meds) | `features/triage.py` + `heads.gbm` | runs |
| Labs (18 analytes: last/min/max, troponin delta) | `features/labs.py` + `heads.gbm` | runs; `--drop-labs cardiac` ablation |
| ECG machine measurements (+ machine read with `--ecg-interp`) | `features/ecg.py` + `heads.gbm` | runs |
| Combined tabular (`structured-labs`, `structured-labs-ecg`) | joins the tables above | runs |
| Chief complaint / radiology text (TF-IDF or BioWordVec + LR) | `features/notes.py` + `encoders/text.py` | runs (BioWordVec needs the 13 GB vectors) |
| Echo, frozen EchoCLIP + LR | `features/echo.py` + `encoders/echoclip.py` | code tested on synthetic DICOMs; needs MIMIC-IV-ECHO 1.0.1 DICOMs + GPU |
| Echo structured measurements (LVEF etc.) + XGBoost | `features/echo.py` (`build_measurements`) | code tested on synthetic data; needs `structured_measurement.csv` |
| CXR (Kristine) | add `features/cxr.py` returning a stay-indexed table, then call `fit_eval` | — |
| MedGemma vs Gemma 3, text serialization (zero-shot Yes/No + frozen embeddings) | `llm/` (`serialize.py`, `models.py`, `run.py`) | ready for O2 (`o2/README.md` section 7); pipeline tested with a tiny random stand-in model, Gemma weights not yet downloaded or run; needs the `grace-llm` env |

### Foundation models (`grace_models/llm/`)
Each stay is written out as a plain-text clinical summary (triage, ED vitals, chief complaint, labs, last
ECG, radiology reports; same ED-only rule as the baselines) and given to MedGemma 4B or Gemma 3 4B,
**locally** (never an API). One forward pass over the summary is cached and reused for five Yes/No questions
(AMI, AHF, AFib, in-hospital death, LVEF<40), giving zero-shot P(yes) plus mean-pooled hidden states for a
frozen-embedding + logistic head (`train.py llm-embed`). Both models score the same hash-sampled stays
(`--n` per split), so `run compare` gives a paired AUROC test. Inference shards over a SLURM GPU array and
resumes after a timeout. Commands are in the `llm/run.py` docstring; on O2, `bash o2/llm_submit.sh` chains
everything. The ECG machine's text read is opt-in (`--blocks ... ecg_interp`); `--drop-labs cardiac` and
`--allow-post-ed` give the same ablations as the baselines.

## Deliberate exclusions (leakage)
`check_no_leakage` refuses `disposition`, `hadm_id`/`admitted`, `outtime`/ED LOS, `label_source`, `y_*`,
`edcode_*`, `h_to_first_*`. In addition, the structured features do **not** use:
- counts or timing of vital-sign measurements (in the 24 h window these encode ED LOS → disposition);
- `pyxis` (ED-administered meds such as heparin, nitrates, diuretics, rate control are treatment decisions
  that stand in for the diagnosis; use only as a clearly labeled "treatment-aware" ablation);
- `race` (report subgroup performance instead);
- discharge summaries (never read).

`medrecon` (home meds) is opt-in: it is legitimately available, but makes `y_afib` partly a
"known chronic AF" detector (anticoagulants), which matches the label caveat in `grace_data/README.md`.

## Install notes
O2: `bash o2/setup_env.sh` installs everything (see `o2/README.md`). Local Mac (`torch` env):
- `xgboost` is not installed; `heads.gbm()` falls back to sklearn `HistGradientBoostingClassifier`.
  Install with `~/miniconda3/envs/torch/bin/pip install xgboost` to match the proposal.
- `gensim` is broken in this env; BioWordVec is read by a streaming reader (`encoders/text.py`) that
  keeps only the training vocabulary (the full 13 GB file doesn't fit in RAM).
- EchoCLIP: `pip install open_clip_torch pylibjpeg pylibjpeg-libjpeg` (compressed ultrasound DICOMs).
