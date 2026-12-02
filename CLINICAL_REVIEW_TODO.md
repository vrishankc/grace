# Clinical review: findings, what was fixed, what is deferred

*2026-12-01. Review of labels, features, prompts and evaluation from a cardiology point of view. All numbers
are aggregate counts from the 6 h cohort unless noted (reproduce with `python -m grace_data.extra_outcomes`,
which writes them to `derived/labels_splits/REPORT_extra_outcomes.md`).*

**Rule used to split the work:** anything that only adds labels or changes evaluation was done now, because it
leaves trained models and running LLM jobs valid. Anything that changes model **inputs** (cohort, lab or ECG
features, LLM prompts) is listed below as deferred, so in-flight runs are not mixed with new inputs.

---

## 1. Done (no retraining needed)

| Change | Where | Why |
|---|---|---|
| `y_ami_t1`: AMI without type 2 MI (I21.0–I21.4, I21.9, I22; ICD-9 unchanged) | `grace_data/extra_outcomes.py` | 1,092 of 5,598 AMI positives (19.5%; 29% of ICD-10-era positives) are type-2-only (I21.A1). Type 2 MI is supply–demand mismatch (sepsis, anaemia, tachyarrhythmia), not plaque rupture, and doesn't match the LLM's "STEMI or NSTEMI" question. |
| `y_ami_t1_no28d`: excludes stays ≤ 28 d after an AMI-coded discharge | same | ICD-10 codes I21 for 4 weeks after an MI. 1,374 stays fall in that window (355 AMI-positive). Our ICD-9 rule already drops 410.x2 for the same reason, so the eras were inconsistent. |
| `y_afib_new`: excludes stays with AF/flutter coded on any earlier encounter | same | 62% of AFib positives (14,827 / 23,841) already had AF coded before. The primary AFib task is mostly "known AF". |
| `label_strata_<W>h.csv` (evaluation only) | same | ICD version of the label codes, type-2-only, AMI/AHF code position, prior AMI ≤ 28 d, prior AF, qualified-in-ED. |
| `sens99` operating point; rule-out fraction and missed per 1000; calibration slope / intercept / ECE | `grace_models/metrics.py` | sens90 misses 1 in 10 MIs, which no ED accepts. HEART / ESC 0/1-h pathways target ~99% sensitivity / NPV ≥ 99.5%. Brier alone hides miscalibration. |
| Thresholds chosen separately for all vs admitted stays | `metrics.val_thresholds_by_subset`, trainer, `llm.run evaluate`, `compare.py` | Admitted-only is the primary result, so it needs its own operating point instead of one tuned on all stays. |
| `clinical_eval.py`: admitted-first report, rule-out table, calibration plots, decision curves, strata | `grace_models/clinical_eval.py` | Scores existing `preds.parquet` against the stricter labels (via `common.LABEL_ALIASES`) without retraining. |
| `compare.py` and `llm.run evaluate` accept the stricter labels | same files | LLM zero-shot scores for the AMI/AFib questions are reused, so no new inference is needed. |
| `verify_build` checks the new label counts | `grace_data/verify_build.py` | 27 checks; cohort and split checks are unchanged. |

**Next steps (all cheap):**

```bash
python -m grace_data.extra_outcomes                         # on O2 too, so the new labels exist there
python -m grace_models.clinical_eval --window 6 --runs structured-triage-vitals-cc-labs-ecg_xgboost labs_xgboost ecg-interp_xgboost
python -m grace_models.train structured-labs-ecg --window 6 --targets y_ami_t1 y_ami_t1_no28d y_afib_new   # dedicated heads, minutes
python -m grace_models.llm.run evaluate --model medgemma-4b --window 6 --targets y_ami y_ami_t1 y_afib y_afib_new y_ahf
```

Rerunning existing baselines (same inputs) refreshes `metrics.json` with sens99 and calibration. Predictions don't change.

**First result** (combined tabular XGBoost, 6 h, val, admitted):
- AMI AUROC is 0.930 for `y_ami` and 0.923 for `y_ami_t1`. The AMI results hold up under the stricter label.
- At sens99, 27.5% of admitted patients fall below the threshold, with 0.5 missed MIs per 1000.
- AFib-new AUROC is 0.862 (vs 0.874), and the model overpredicts it (calibration intercept −0.70).

---

## 2. Deferred: costly (change inputs → retrain and/or re-run LLM inference)

Ordered by clinical impact. "Cost" = what must be rerun.

### D1. Prior history block (team decision still open, ONBOARDING §8)
- **Issue:** no prior diagnoses, prior LVEF, prior ECG/troponin, or home meds (`medrecon` is opt-in). No clinician interprets chest pain or dyspnoea without knowing about prior MI/PCI, HF and EF, known AF, CKD, or anticoagulation. The LLM is asked to reason with no medical history.
- **Do:** add a `history` feature block: codes from admissions discharged before `intime` (CAD/MI, HF, AF, CKD, DM, HTN), last LVEF (`--lookback-h 8760` already supports echo), home-med classes. Add the same block to `llm/serialize.py` as a "Past medical history / Home medications" section.
- **Interaction:** with history, `y_afib` becomes nearly trivial. Report `y_afib_new` as the AF result.
- **Cost:** new structured features → retrain tabular models; new prompt → LLM re-inference (one extra tag per model).

### D2. ECG: ischemia information and the machine read
- **Issue:** machine measurements have no ST/J-point values, so the ECG model can't see ischemia without the cart read (AMI 0.72 without, 0.75 with). Excluding the read as "leakage" is clinically backwards: the ECG read is standard-of-care information within minutes of arrival. It only "leaks" the AFib label because AFib is diagnosed from the ECG.
- **Do:** (a) make `--ecg-interp` / `ecg_interp` the default for AMI and AHF, keeping "no read" as the AFib ablation; (b) use the **first** ECG as well as the last (dynamic changes, pre-treatment tracing); (c) add Fridericia QTc (Bazett overcorrects at high HR and in AF); (d) the waveform 1D-CNN from the proposal, or ST deviation at J+60 ms from the waveforms (e.g. neurokit2), for real ischemia features and RR irregularity for AF.
- **Cost:** ECG features → retrain ECG and combined models; (a) for the LLM = new prompt tag → re-inference.

### D3. LLM prompt content (`llm/serialize.py`)
Each item changes the prompt, so do them together in one new tag:
- Troponin "<0.01" is parsed as **0.01**, exactly the assay's 99th-percentile cutoff (cTnT 4th gen, ng/mL, URL 0.01, the only troponin with values here), so an undetectable troponin reads as borderline. Render "<0.01 (undetectable)". In `labs.py`, add a `*_below_lod` flag (feature change → retrain labs).
- Show reference ranges / the `labevents.flag` abnormal marker. NT-proBNP cutoffs are age-dependent (reference limits 229 / 624 / 852 pg/mL in the data).
- Give serial troponins with the time between draws ("0.03 → 0.21 over 3 h"). A delta without the interval is uninterpretable. This is not ED-LOS leakage if expressed relative to the first draw.
- `troponin_i` (itemid 51002) has no numeric values in this build, and 52642 has 668 rows. Drop troponin I from the display or document it.
- Optional: add a "Past medical history" section (D1) and the ECG read (D2a).
- **Cost:** LLM re-inference for every model that should use the new prompt; labs flag → retrain labs models.

### D4. Cohort entry after ED departure
- **Issue:** `h_to_first_*` isn't capped at ED departure. 2,105 stays (1.3%) in the 6 h cohort and 11,382 (6.4%) in the 24 h cohort qualify only through a test done after leaving the ED, and ~95% of those were admitted (selection by disposition).
- **Done instead:** the `qualifies_in_ed` stratum in `clinical_eval` reports results with and without them.
- **Fix if wanted:** cap at `min(intime + W, outtime)` in `build_labels_splits.add_modality_flags`. That changes the frozen cohort → rerun everything and update `verify_build`. Recommend: leave frozen, report as a limitation.

### D5. Present-on-admission / complications
- **Issue:** `diagnoses_icd` has no POA flag, so in-hospital MI after surgery, iatrogenic HF and post-op AF are positives. Only 53% of AMI positives have AMI as the principal diagnosis. In the first result, secondary-code AMI is harder to predict (AUROC 0.899 vs 0.959 for principal).
- **Cheap part done:** principal vs secondary stratum in `clinical_eval`.
- **Costly option:** a label variant restricted to code position ≤ 3, or excluding admissions with a major procedure before the MI code (needs `procedures_icd` timing; not exact). Retrain heads only (cheap) if added as another extra outcome.

### D6. Echo features
- Most recent echo has no "age of study" feature: an 11-month-old echo is weighted like yesterday's. Add `echo_days_before_arrival`.
- EchoCLIP averages every DICOM, including Doppler / M-mode / still frames it wasn't trained on. Filter to B-mode cine views (and resolve the TODO at `encoders/echoclip.py:14`, sector masking) before reporting.
- **Cost:** echo features → retrain echo models; EchoCLIP re-embedding if filtering changes.

### D7. Radiology indication text
- The 0.90 AHF AUROC partly reflects the ordering clinician's indication ("eval for CHF"). Ablation: strip the INDICATION/HISTORY section and keep FINDINGS/IMPRESSION. **Cost:** new text features → retrain text model; new prompt tag for the LLM.

### D8. Proposal scope
Not built: CXR model, ECG waveform CNN, late fusion, KG augmentation, grounded/JSON reasoning, drug repurposing, MIMIC-CXR pretraining-overlap flag. Recommendation: late fusion + CXR are the core baselines; then KG ablation on the 4B pair. Drug repurposing doesn't fit acute MI / AHF / AF at ED triage (mature guideline-directed treatments; link-prediction hypotheses won't be clinically credible). Drop it or limit it to a short discussion section.

---

## 3. Limitations for the write-up (no code)

- Labels are billing codes for the whole encounter, not adjudicated diagnoses at ED arrival (no POA; no troponin-based Universal Definition check). AMI includes type 2 MI unless `y_ami_t1` is used.
- Discharged patients are labeled from ED codes, which almost never use acuity-specific HF codes (only 2 AHF positives among ~50k discharged stays). "All stays" metrics partly measure admission; admitted-only is primary.
- AMI prevalence differs by coding era even for type 1 only (admitted: 3.3% ICD-9 vs 4.8% ICD-10). Report ICD-era strata.
- `y_afib` measures AF documented during the encounter, mostly known AF. `y_afib_new` is "new to BIDMC records"; outside history is invisible.
- Labels co-occur (AMI & AHF 1,793; AHF & AFib 5,866 stays). The three tasks aren't independent.
- The cohort requires an ECG or troponin/BNP (clinician suspicion), and the labs model scores only stays with labs drawn. Compare modalities only on shared stays (`compare.py` does this).
- Troponin is a conventional (not high-sensitivity) cTnT, so hs-troponin 0/1-h algorithms don't transfer directly.
- Single centre (BIDMC), date-shifted; no external validation.
