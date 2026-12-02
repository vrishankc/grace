# grace_data: labels, cohorts, splits

```bash
cd project/grace
~/miniconda3/envs/torch/bin/python -m grace_data.build_labels_splits   # ~15 s; more once labevents is added
```
Rerun whenever new PhysioNet files land in `datasets/physionet.org/files/`. Inputs are found automatically (`paths.py`); missing optional inputs are listed in `derived/labels_splits/REPORT.md`.

**`derived/` contains MIMIC data. Keep it local: never upload it, commit it, or paste it into an LLM.**

## Design decisions
| Topic | Rule |
|---|---|
| Unit | One row per MIMIC-IV-ED stay. All of a patient's stays are kept. |
| Prediction time | `t_pred = intime + W` for W ∈ {6 h, 24 h}. A feature may only use data **available by min(t_pred, ED departure)** (ED-only rule, `grace_models.common.cutoff_time`; for reports and labs, the time the result became available: `storetime`). |
| Admitted (`hadm_id` present) | Label = ICD codes of the linked hospitalization (`hosp/diagnoses_icd`, ICD-9 + ICD-10). If the hadm has no codes, fall back to ED codes (`label_source=ed_fallback`). |
| Not admitted | Label = ED diagnosis ICD codes for that stay (`label_source=ed`). |
| AMI (`y_ami`) | ICD-10 I21*, I22*; ICD-9 410.x0/410.x1 (410.x2 "subsequent episode" excluded) |
| Acute HF (`y_ahf`) | Strict: ICD-10 I50.21/.23/.31/.33/.41/.43/.811/.813; ICD-9 428.21/.23/.31/.33/.41/.43. `y2_hf_broad` = any HF code (I50*, I11.0, I13.0/.2; 428*, 402.x1, 404.x1/x3) for sensitivity analysis |
| AFib (`y_afib`) | ICD-10 I48.0, I48.1*, I48.2*, I48.91; ICD-9 427.31. Flutter is separate (`y2_aflutter`). |
| Cohort(W) | Valid times, age ≥ 18 at arrival, label available, and ≥1 cardiac modality (ECG, CXR, echo, troponin/BNP) timestamped in [intime, intime+W] |
| Cohort modalities | Frozen to ECG + troponin/BNP (`--cohort-modalities`, default `ecg cardiac_lab`) so new CXR/ECHO timing files don't change the cohort. |
| Split | `splits.assign_split(subject_id)`: salted SHA-256 → 70/15/15 train/val/test. Depends only on the patient, so it never changes as labels or cohorts change. **Use it for any extra data too (e.g. encoder pretraining on all MIMIC-CXR/ECG) so test patients never leak into training.** |

## Extra tasks (`extra_outcomes.py`, run at the end of the build)
| Task | Definition |
|---|---|
| `y_death_hosp` | Died in the ED (disposition EXPIRED) or during the linked hospitalization (`admissions.hospital_expire_flag`). NA if death time <= t_pred. |
| `y_lvef_lt40` | LVEF < 40% on the first MIMIC-IV-ECHO structured measurement after t_pred and before hospital discharge (or ED departure if not admitted). LVEF = `biplane_lvef`, else mean(`lvef`, `lvef_upper`), else `lvef_3d`. NA without such an echo. |

| `y_ami_t1` | AMI without type 2 MI: ICD-10 I21.0–I21.4, I21.9, I22.x (I21.A1/I21.A9 alone are negative); ICD-9 as `y_ami`. Matches the LLM's "STEMI or NSTEMI" question. |
| `y_ami_t1_no28d` | `y_ami_t1`, NA for stays within 28 d of an AMI-coded discharge (ICD-10 codes I21 for 4 weeks, so these may be re-coded old MIs). |
| `y_afib_new` | `y_afib`, NA if AF/flutter was coded on any earlier admission or ED stay ("new to BIDMC records", not proven new-onset). |

The three stricter labels come from the clinical review (`CLINICAL_REVIEW_TODO.md`). Existing runs can be scored
against them without retraining (`python -m grace_models.clinical_eval`); `train.py --targets y_ami_t1 ...` trains on them.
`label_strata_<W>h.csv` holds evaluation-only strata (ICD version of the label codes, type-2-only AMI, AMI/AHF code
position, prior AMI ≤28 d, prior AF, qualified-in-ED). Never use them as features.

Stored in `outcomes_extra_<W>h.csv` (never in the cohort CSVs, so adding a task leaves the cohort, splits
and feature caches untouched); counts in `REPORT_extra_outcomes.md`.

## Outputs (`derived/labels_splits/`)
- `cohort_6h.csv`, `cohort_24h.csv`: included stays with split, labels, `t_pred_*`, and modality-availability flags
- `ed_stays_labeled.parquet`: every ED stay, including excluded ones, with `edcode_*` flags (ED-code labels for every stay), `h_to_first_<modality>`, and `label_source`
- `subject_splits.csv`: subject_id → split
- `label_definitions.json`: code lists, salt, windows, and the sources used
- `REPORT.md`: attrition, prevalence per split, coverage, checks

## Never use as features (they leak the outcome)
`disposition`, `hadm_id`/`admitted`, `outtime`/ED length of stay (for the 6 h window), `label_source`, ED diagnosis codes, any hosp diagnosis, discharge summaries, and anything timestamped after `t_pred`.

## Caveats to report
- Patients who were not admitted almost never carry acute ED codes (in the provisional build: 32 AMI and 2 AHF positives among ~50k such stays). They act as easy negatives, so also report metrics on the **admitted-only** subset.
- `y_afib` from hospitalization codes includes prevalent or chronic AF, not just new-onset AF: 62% of AFib
  positives had AF coded on an earlier encounter. Report `y_afib_new` alongside.
- ~20% of `y_ami` positives (29% in the ICD-10 era) are type 2 MI only; AMI prevalence among admitted stays is
  3.3% with ICD-9 vs 6.7% with ICD-10 codes (4.8% for type 1 only). Report `y_ami_t1` and the ICD-era strata.
- Hospital codes have no present-on-admission flag: in-hospital complications count as positives (only 53% of
  AMI positives have AMI as the principal diagnosis).
- MIMIC-CXR overlap with pretrained models: flag test patients who are in public MIMIC-CXR training splits (to do once the `mimic-cxr-jpg` split file is downloaded).
