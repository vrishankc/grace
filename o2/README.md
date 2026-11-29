# Running GRACE on O2

Everything Kristine needs to train the baselines, text, echo and MedGemma / Gemma 3 models on O2. All
commands run **from the repo root** on O2.

> **Data rules still apply on O2.** MIMIC files and everything in `derived/` stay in a folder only you can
> read (`chmod 700`, which `setup_env.sh` does). Never put them in the git repo, a shared lab folder that
> non-credentialed people can read, or any online tool. Job logs print only aggregate metrics.

## 0. What changed on 2026-11-28 (read this)

- **ED-only rule (leakage fix), now the default.** An input counts only if it was available by
  `cutoff = min(t_pred, ED departure)`. Before, a 6 h / 24 h window reached past ED departure and picked up
  **inpatient** labs, ECGs and imaging, which exist almost only for admitted patients (presence encodes
  disposition) and include serial in-hospital troponins. Implemented once in
  `grace_models/common.py` (`cutoff_time`, `attach_events_by_subject`), used by labs, ECG, radiology and
  echo. `--allow-post-ed` restores the old behaviour for comparison; those runs are named `...-postED_...`.
  Triage, ED vitals and chief complaint are charted in the ED, so they're unchanged.
- **Cardiac-biomarker ablation:** `--drop-labs cardiac` removes troponin T/I and NT-proBNP
  (`cardiac+ckmb` also removes CK-MB).
- **Cohort is frozen** to the reference definition (ECG or troponin/BNP within the window). Downloading
  CXR-JPG or ECHO files no longer silently grows the cohort; `--cohort-modalities` changes it on purpose.
- **Echo:** EchoCLIP embedding is sharded for GPU arrays; new `echo-measurements` model on the structured
  echo measurements (LVEF etc.), which covers ~30x more patients than the DICOMs.
- **Two new tasks** (`grace_data/extra_outcomes.py`, built automatically by the labels job):
  `y_death_hosp` = in-hospital death (died in the ED or during the linked admission; stays that died at or
  before t_pred have no label) and `y_lvef_lt40` = LVEF < 40% on the first echo after t_pred during the
  encounter (only stays that got such an echo have a label; needs `structured_measurement.csv`). Use them
  with `--targets y_death_hosp y_lvef_lt40` (or `--targets all`); `sbatch o2/run.sbatch extra` runs them.
- `GRACE_DATASETS` / `GRACE_DERIVED` env vars let data live outside the repo (set in `o2/env.sh`).
- `python -m grace_models.summarize` writes `VAL_RESULTS.md` from every run.

## 1. Setup (once)

```bash
ssh <hms_id>@o2.hms.harvard.edu
git clone <repo url> grace && cd grace
nano o2/env.sh          # check GRACE_SCRATCH (default /n/scratch/users/<k>/<you>/grace) and the conda module line
bash o2/setup_env.sh    # conda env "grace", CUDA torch, xgboost, open_clip, pydicom; caches EchoCLIP weights
```
If `module load miniconda3` fails, run `module spider miniconda3` and put the listed version in `env.sh`.
Scratch is purged when files go unused for a long time (check the current O2 policy); keep the `labels_splits`
outputs somewhere persistent too, or just rebuild them (15 min).

## 2. Data (once; your own PhysioNet credentials)

Download on the **transfer node** (`ssh <hms_id>@transfer.rc.hms.harvard.edu`), into `$GRACE_DATASETS`,
using the exact commands in `ONBOARDING.md` section 2 (run them inside `$GRACE_DATASETS` instead of
`datasets/`). You need:

| for | files |
|---|---|
| labels (required) | MIMIC-IV-ED 2.2 `ed/*`; MIMIC-IV 3.1 `hosp/{patients,admissions,diagnoses_icd,d_icd_diagnoses,labevents,d_labitems}`; ECG-Ext-ICD 1.0.1 `records_w_diag_icd10.csv` |
| radiology text | MIMIC-IV-Note 2.2 `note/radiology.csv.gz` |
| ECG features | MIMIC-IV-ECG 1.0 `machine_measurements.csv`, `record_list.csv` (open access) |
| echo | MIMIC-IV-ECHO **1.0.1** `echo-record-list.csv`, `echo-study-list.csv`, `structured_measurement.csv`; DICOMs only after step 5a |
| BioWordVec (optional) | `BioWordVec_PubMed_MIMICIII_d200.vec.bin` (13 GB) from the BioSentVec project page (NCBI) |

Check checksums as in `ONBOARDING.md` 2.4 (truncated downloads look like normal files).

## 3. Labels, cohorts, splits

```bash
sbatch --job-name=labels o2/run.sbatch labels
```
The job ends with `verify_build`: **all 21 checks must say OK** (incl. in-hospital death counts) (same cohort, splits and positives as
Vrishank's build). If a cohort count is off, check that the input versions match ONBOARDING section 4.

## 4. Baselines (CPU)

```bash
sbatch --job-name=baselines o2/run.sbatch baselines    # structured / labs / ECG / combined, 6 h + 24 h
sbatch --job-name=ablations o2/run.sbatch ablations    # no-cardiac-labs + post-ED comparisons
sbatch --job-name=text      o2/run.sbatch text         # chief complaint + radiology TF-IDF
BIOWORDVEC=/path/BioWordVec_PubMed_MIMICIII_d200.vec.bin sbatch --job-name=bwv o2/run.sbatch biowordvec
```
These can run at the same time *after* the labels job finished (they share feature caches, built on first
use; if two jobs build the same cache at once, one just rebuilds it). The first job that needs labs reads
`labevents` (~10 min). Each run prints its admitted-only val AUROC into the job's `.out` file; full logs are
in `$GRACE_DERIVED/models/logs/<group>/`.

## 4b. Extra tasks: in-hospital death, LVEF < 40%

```bash
sbatch --job-name=extra o2/run.sbatch extra     # structured, labs, ECG, combined (+ echo models if available)
```
Download the MIMIC-IV-ECHO `structured_measurement.csv` **before** the labels job, or rerun
`python -m grace_data.extra_outcomes` afterwards (it only rewrites `outcomes_extra_*.csv`, nothing else).
Without it, LVEF runs print a warning and are skipped; death still runs. LVEF is defined only for stays that
had an echo after t_pred, a population selected by clinicians ordering an echo: say so in the write-up.

## 5. Echo

```bash
# a. which echo studies are usable: prior echoes up to 1 year before arrival (ECHO_LOOKBACK_H, hours)
sbatch --job-name=echo-man o2/run.sbatch echo-manifest
#    -> $GRACE_DERIVED/features/echo_dicoms_to_download_24h_lb8760_ed.txt; download those DICOMs into
#       $GRACE_DATASETS/files/mimic-iv-echo/1.0.1/ on the transfer node:
#       cd $GRACE_DATASETS && sed 's#^#https://physionet.org/files/mimic-iv-echo/1.0.1/#' \
#          $GRACE_DERIVED/features/echo_dicoms_to_download_24h_lb8760_ed.txt > echo_urls.txt && \
#          wget -N -c -x -nH --user <physionet-user> --ask-password -i echo_urls.txt
# b. structured measurements model (no DICOMs needed)
sbatch --job-name=echo-meas o2/run.sbatch echo-measurements
# c. EchoCLIP embeddings on GPUs (8-task array). Test on 20 DICOMs first:
sbatch --array=0 --time=0-00:20 --export=ALL,LIMIT=20 o2/echo_embed.sbatch
sbatch o2/echo_embed.sbatch
# d. linear head on the frozen embeddings
sbatch --job-name=echo o2/run.sbatch echo
```
**Expect small coverage.** DICOMs exist for only 7,228 studies / 4,572 patients (2017-2019), and echoes
are rarely done during the ED stay, so the EchoCLIP model scores few stays (check the coverage line in the
log). Structured measurements cover 206k studies / 91k patients. `ECHO_LOOKBACK_H=0` limits both to echoes
done during the ED stay. Whether prior echoes count is still the team's "prior history" decision.
GPU partition access on O2 may need a request to Research Computing.

## 6. Results

```bash
sbatch --job-name=summary o2/run.sbatch summarize      # -> $GRACE_DERIVED/models/VAL_RESULTS.md
```
`VAL_RESULTS.md` holds aggregate metrics only, so it's fine to copy back to the repo/share with Vrishank.
`preds.parquet` files contain stay IDs and labels: they are MIMIC data (share only machine-to-machine).

**Test split:** only once models are frozen for the report: `EVAL_TEST=1 sbatch o2/run.sbatch baselines`,
then `python -m grace_models.summarize --split test`.

## 7. MedGemma vs Gemma 3 (GPU)

Zero-shot Yes/No scoring and frozen embeddings + logistic head, on a plain-text summary of each stay
(`grace_models/llm/`). Everything runs on O2; no MIMIC text goes to any API. Separate env (`grace-llm`,
newer transformers).

```bash
# a. once, on a login node. First accept the model terms on huggingface.co with your account
#    (google/medgemma-4b-it: Health AI Developer Foundations terms; google/gemma-3-4b-it: Gemma terms),
#    then make a read token and log in:
bash o2/setup_llm_env.sh                       # env only
conda activate grace-llm && hf auth login      # (older hub: huggingface-cli login)
bash o2/setup_llm_env.sh --download            # 4B weights into $HF_HOME (~17 GB); GPU jobs run --offline
# b. after the labels job: build the summaries, then check one model on a GPU and do a 20-stay test
sbatch --job-name=llm-ser o2/run.sbatch llm-serialize
MODEL=medgemma-4b CHECK=1 sbatch --array=0 --time=0-00:30 o2/llm_infer.sbatch
MODEL=medgemma-4b LIMIT=20 sbatch --array=0 --time=0-00:30 o2/llm_infer.sbatch
# c. everything: both models x {6 h, 24 h} x {val 5000, train 10000} on 4-GPU arrays, then metrics + compare
SKIP_SERIALIZE=1 bash o2/llm_submit.sh         # DRY_RUN=1 prints the sbatch commands first
python -m grace_models.llm.run status          # progress (any env)
```
**What the check must show:** `ok=True` for every stay (the summary is encoded once and reused for each
question, and that must give the same logits as a full pass), and `mass` close to 1 (the model's next token
is Yes or No). If `mass` is low the prompt needs a fix before spending GPU hours.

**Outputs:** `llm-zeroshot-<model>-<tag>` and `llm-embed-<model>-mid-<tag>_logreg_...` runs under
`$GRACE_DERIVED/models/` (they show up in `VAL_RESULTS.md`), plus paired MedGemma-minus-Gemma AUROC tests
in `models/logs/llm-eval/llm_compare_*.log`. Zero-shot probabilities are uncalibrated: compare AUROC/AUPRC.
**Variants:** `LLM_EXTRA="--drop-labs cardiac" bash o2/llm_submit.sh` (no troponin/NT-proBNP in the prompt),
`LLM_BLOCKS="triage vitals cc labs ecg ecg_interp radiology"` (adds the ECG machine read, which nearly
states AFib), `N_TRAIN=0` (zero-shot only). Each variant gets its own tag, so outputs never mix.
**GPU and time:** the 4B models fit any O2 GPU (bf16 on A100/L40S/H100, fp32 on V100). Speed is not yet
measured. The first `LIMIT=20` job prints stays/s; multiply by the 15,000 stays per model and window. Raise
`--time` or resubmit (it resumes, same array size). The 27B pair (`MODEL=medgemma-27b` / `gemma3-27b`,
`bash o2/setup_llm_env.sh --download --27b`) needs ~55 GB of GPU memory: request an 80 GB GPU type
(`sinfo -p gpu -o "%G"` lists them) or several GPUs.

## Troubleshooting
| symptom | fix |
|---|---|
| `... not found under [...]` | `GRACE_DATASETS` is wrong or the file isn't downloaded; files must sit at `$GRACE_DATASETS/files/<project>/<version>/...` (or `physionet.org/files/...`) |
| `conda env 'grace' not found` | run `bash o2/setup_env.sh` on a login node |
| job killed, `oom-kill` | raise `--mem` (e.g. `sbatch --mem=96G ...`) |
| EchoCLIP `skip ...: ... decoder` | JPEG-compressed DICOM without a decoder: `pip install pylibjpeg pylibjpeg-libjpeg` in the env |
| EchoCLIP can't download weights on a GPU node | run `bash o2/setup_env.sh` (or the python snippet in it) on a login node first; jobs use `--offline` |
| `train split has only one class` | modality coverage too small for that target (echo with lookback 0) |
| `401` / `GatedRepoError` when downloading Gemma | accept the terms on the model page with the same HF account, then `hf auth login` |
| LLM job: `We couldn't connect to 'https://huggingface.co'` | weights not in `$HF_HOME`: run `bash o2/setup_llm_env.sh --download` on a login node |
| LLM job: `was scored with max_prompt_tokens=...` | a folder is scored with one setting; use the same flags, or a different variant |
| LLM job CUDA out of memory | request a bigger GPU type: `sbatch --gres=gpu:<type>:1 ...` (`sinfo -p gpu -o "%G"`); 4B needs ~10 GB in bf16, ~18 GB in fp32 (V100) |
| run a single model by hand | `srun -p interactive -c 4 --mem 32G -t 2:00:00 --pty bash`, then `source o2/env.sh` and `python -m grace_models.train labs --window 6` |
