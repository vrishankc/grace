"""Text serialization of an ED stay (integration strategy 1 in the proposal: measurements and findings
written as structured text in the prompt).

Every block reuses an existing feature builder, so the time rules are the same as the baselines. With the
ED-only rule (default) cutoff = min(t_pred, ED departure); with --allow-post-ed, cutoff = t_pred.
  * triage / arrival / demographics   features.triage.triage_block      (charted at intime)
  * ED vital signs                     features.triage.vitals_block      (ED vitals, charttime <= t_pred)
  * chief complaint                    features.triage.chief_complaint_text
  * labs                               features.labs.build               (storetime <= cutoff)
  * ECG intervals (+ machine read)     features.ecg                      (ecg_time <= cutoff)
  * radiology reports                  features.notes.build("radiology") (signed <= cutoff)

Not serialized, same as the baselines: disposition, admission, ED length of stay, counts or timing of
measurements, ED-administered meds (pyxis), race, discharge summaries. Home meds (medrecon) are not a
block yet. `ecg_interp` (the ECG cart's text read, e.g. "Atrial fibrillation") is OPT-IN because it
nearly states the AFib label. Report with and without it, the same way as `train.py ecg --ecg-interp`.

`drop_labs` (e.g. "cardiac") removes troponin T/I and NT-proBNP from the labs block, for the same biomarker
ablation as `train.py labs --drop-labs cardiac`.

Cache: $GRACE_DERIVED/llm/serialized_<W>h_<run tag>.parquet (contains MIMIC data; never commit or share).
"""
from __future__ import annotations

import math

import pandas as pd

from ..common import DERIVED_ROOT, is_fresh, load_cohort, post_ed_suffix

LLM_DIR = DERIVED_ROOT / "llm"

ALL_BLOCKS = ("triage", "vitals", "cc", "labs", "ecg", "ecg_interp", "radiology")
DEFAULT_BLOCKS = ("triage", "vitals", "cc", "labs", "ecg", "radiology")

# Display name and MIMIC-IV units for features.labs.LAB_SPEC (units as reported in labevents).
LAB_DISPLAY = {
    "troponin_t": ("Troponin T", "ng/mL"),
    "troponin_i": ("Troponin I", "ng/mL"),
    "ntprobnp": ("NT-proBNP", "pg/mL"),
    "ck_mb": ("CK-MB", "ng/mL"),
    "creatinine": ("Creatinine", "mg/dL"),
    "bun": ("BUN", "mg/dL"),
    "potassium": ("Potassium", "mEq/L"),
    "sodium": ("Sodium", "mEq/L"),
    "chloride": ("Chloride", "mEq/L"),
    "bicarbonate": ("Bicarbonate", "mEq/L"),
    "glucose": ("Glucose", "mg/dL"),
    "magnesium": ("Magnesium", "mg/dL"),
    "calcium": ("Calcium", "mg/dL"),
    "lactate": ("Lactate", "mmol/L"),
    "tsh": ("TSH", "uIU/mL"),
    "wbc": ("WBC", "K/uL"),
    "hemoglobin": ("Hemoglobin", "g/dL"),
    "platelets": ("Platelets", "K/uL"),
}
VITAL_DISPLAY = {"temperature": ("Temp", "F", 1), "heartrate": ("HR", "bpm", 0), "resprate": ("RR", "/min", 0),
                 "o2sat": ("SpO2", "%", 0), "sbp": ("SBP", "mmHg", 0), "dbp": ("DBP", "mmHg", 0),
                 "pain": ("Pain", "/10", 0)}
RHYTHM_DISPLAY = {"rh_afib": "atrial fibrillation", "rh_aflutter": "atrial flutter", "rh_paced": "paced",
                  "rh_sinus": "sinus"}
RADIOLOGY_MAX_CHARS = 6000  # most recent text kept; models.py trims further if the prompt is too long


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and not pd.isna(v)


def _num(v, nd: int = 0) -> str:
    return f"{v:.{nd}f}" if nd else f"{v:.0f}"


def _lab_num(v) -> str:
    a = abs(v)
    return f"{v:.2f}" if a < 1 else (f"{v:.1f}" if a < 100 else f"{v:.0f}")


# ---------------------------------------------------------------- per-block text

def _triage_text(r) -> list[str]:
    out = []
    age = f"{r['age']:.0f}-year-old" if _ok(r.get("age")) else "Adult"
    sex = "male" if r.get("male") == 1 else "female"
    arrival = next((k.removeprefix("arrival_").replace("_", " ") for k in
                    ("arrival_ambulance", "arrival_helicopter", "arrival_walk_in", "arrival_other")
                    if r.get(k) == 1), None)
    out.append(f"Patient: {age} {sex}." + (f" Arrived by {arrival}." if arrival else ""))
    v = []
    for k, (name, unit, nd) in VITAL_DISPLAY.items():
        x = r.get(f"tri_{k}")
        if _ok(x):
            v.append(f"{name} {_num(x, nd)}{'' if unit.startswith('/') else ' '}{unit}")
    if _ok(r.get("tri_acuity")):
        v.append(f"ESI acuity {r['tri_acuity']:.0f}")
    if v:
        out.append("Triage: " + ", ".join(v) + ".")
    return out


def _vitals_text(r) -> list[str]:
    v = []
    for k, (name, unit, nd) in VITAL_DISPLAY.items():
        lo, hi, last = r.get(f"vs_{k}_min"), r.get(f"vs_{k}_max"), r.get(f"vs_{k}_last")
        if not _ok(last):
            continue
        rng = f" (range {_num(lo, nd)}-{_num(hi, nd)})" if _ok(lo) and _ok(hi) and lo != hi else ""
        v.append(f"{name} {_num(last, nd)}{rng}")
    out = ["ED vital signs, most recent: " + ", ".join(v) + "."] if v else []
    rh = [txt for k, txt in RHYTHM_DISPLAY.items() if r.get(k) == 1]
    if rh:
        out.append("Nurse-documented rhythm: " + ", ".join(rh) + ".")
    return out


def _labs_text(r) -> list[str]:
    v = []
    for feat, (name, unit) in LAB_DISPLAY.items():
        last = r.get(f"{feat}_last")
        if not _ok(last):
            continue
        s = f"{name} {_lab_num(last)} {unit}"
        lo, hi = r.get(f"{feat}_min"), r.get(f"{feat}_max")
        d = r.get(f"{feat}_delta")
        if _ok(d):
            first = last - d
            s += f" (first {_lab_num(first)}, peak {_lab_num(hi)})"
        elif _ok(lo) and _ok(hi) and lo != hi:
            s += f" (range {_lab_num(lo)}-{_lab_num(hi)})"
        v.append(s)
    return ["Labs resulted so far: " + "; ".join(v) + "."] if v else ["Labs resulted so far: none."]


def _ecg_text(r, with_interp: bool) -> list[str]:
    if not _ok(r.get("ecg_hr")) and not _ok(r.get("ecg_qrs")):
        return ["ECG: none so far."]
    parts = []
    for col, name, unit in (("ecg_hr", "ventricular rate", "bpm"), ("ecg_pr", "PR", "ms"),
                            ("ecg_qrs", "QRS", "ms"), ("ecg_qt", "QT", "ms"), ("ecg_qtc", "QTc", "ms")):
        if _ok(r.get(col)):
            parts.append(f"{name} {r[col]:.0f} {unit}")
    axes = [f"{n} {r[c]:.0f}" for c, n in (("ecg_p_axis", "P"), ("ecg_qrs_axis", "QRS"), ("ecg_t_axis", "T"))
            if _ok(r.get(c))]
    if axes:
        parts.append("axes " + "/".join(axes))
    if r.get("ecg_p_wave_detected") == 0:
        parts.append("no P wave measured")
    out = ["Most recent ECG (machine measurements): " + ", ".join(parts) + "."]
    if with_interp and isinstance(r.get("ecg_read"), str) and r["ecg_read"]:
        out.append(f"ECG machine read: {r['ecg_read']}")
    return out


# ---------------------------------------------------------------- tables

def _ecg_read(cohort: pd.DataFrame, window_h: int, lookback_h: float, ed_only: bool) -> pd.Series:
    from ..features import ecg
    m = ecg.select_last_ecg(cohort, window_h, lookback_h, with_reports=True, ed_only=ed_only)
    rep = m[ecg.REPORT_COLS].apply(lambda row: " ".join(s.strip() for s in row.dropna().astype(str)
                                                        if s.strip()), axis=1)
    return rep.rename("ecg_read")


def run_tag(blocks=DEFAULT_BLOCKS, lookback_h: float = 0.0, ed_only: bool = True, drop_labs=()) -> str:
    """Folder/run-name tag shared by serialize, llm.run and train.py llm-embed, e.g.
    'triage-vitals-cc-labs-ecg-radiology', '..._lb8760', '...-nocardiac', '...-postED'."""
    from ..features.labs import drop_tag
    return (blocks_tag(blocks) + (f"_lb{lookback_h:g}" if lookback_h else "")
            + drop_tag(drop_labs) + post_ed_suffix(ed_only))


def build(window_h: int, blocks=DEFAULT_BLOCKS, lookback_h: float = 0.0, cache: bool = True,
          ed_only: bool = True, drop_labs=()) -> pd.DataFrame:
    """One row per stay of the FULL window cohort: stay_id -> summary (str), radiology (str or "").

    Radiology is kept in its own column so models.py can trim it to fit the context without touching
    the other blocks."""
    unknown = set(blocks) - set(ALL_BLOCKS)
    if unknown:
        raise ValueError(f"unknown blocks {unknown}")
    blocks = tuple(b for b in ALL_BLOCKS if b in blocks)
    path = LLM_DIR / f"serialized_{window_h}h_{run_tag(blocks, lookback_h, ed_only, drop_labs)}.parquet"
    if cache and is_fresh(path, window_h):
        return pd.read_parquet(path)

    from ..features import triage
    co = load_cohort(window_h)
    tables = []
    if "triage" in blocks:
        tables.append(triage.triage_block(co))
    if "vitals" in blocks:
        tables.append(triage.vitals_block(co))
    if "labs" in blocks:
        from ..features import labs
        tables.append(labs.build(co, window_h, lookback_h=lookback_h, ed_only=ed_only, drop=drop_labs))
    if "ecg" in blocks or "ecg_interp" in blocks:
        from ..features import ecg
        tables.append(ecg.build(co, window_h, lookback_h=lookback_h, interp=False, ed_only=ed_only))
    if "ecg_interp" in blocks:
        tables.append(_ecg_read(co, window_h, lookback_h, ed_only).to_frame())
    df = pd.concat([t.reindex(co.index) for t in tables], axis=1) if tables else pd.DataFrame(index=co.index)
    cc = triage.chief_complaint_text(co) if "cc" in blocks else None

    rows = []
    for sid, r in zip(df.index, df.to_dict("records")):
        lines = []
        if "triage" in blocks:
            lines += _triage_text(r)
        if cc is not None and isinstance(cc.get(sid), str) and cc[sid].strip():
            lines.append(f"Chief complaint: {cc[sid].strip()}.")
        if "vitals" in blocks:
            lines += _vitals_text(r)
        if "labs" in blocks:
            lines += _labs_text(r)
        if "ecg" in blocks or "ecg_interp" in blocks:
            lines += _ecg_text(r, with_interp="ecg_interp" in blocks)
        rows.append((sid, "\n".join(lines)))
    out = pd.DataFrame(rows, columns=["stay_id", "summary"]).set_index("stay_id")

    out["radiology"] = ""
    if "radiology" in blocks:
        from ..features import notes
        rad = notes.build(co, window_h, source="radiology", lookback_h=lookback_h, ed_only=ed_only)
        rad = rad.str.strip().str.slice(-RADIOLOGY_MAX_CHARS)   # keep the most recent text
        out.loc[rad.index.intersection(out.index), "radiology"] = rad
    out.attrs["blocks"] = list(blocks)
    if cache:
        LLM_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.parquet")
        out.to_parquet(tmp)
        tmp.replace(path)   # atomic: concurrent GPU array tasks never read a half-written cache
    return out


def blocks_tag(blocks) -> str:
    return "-".join(b for b in ALL_BLOCKS if b in blocks)
