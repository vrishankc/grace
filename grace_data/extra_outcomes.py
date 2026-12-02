"""Extra prediction tasks beyond AMI / AHF / AFib, stored NEXT TO the frozen cohort files.

    python -m grace_data.extra_outcomes        # also run automatically at the end of build_labels_splits

Writes derived/labels_splits/outcomes_extra_<W>h.csv (stay_id + one column per task) and
REPORT_extra_outcomes.md. `grace_models.common.load_cohort` merges the CSV in, so the tasks are usable as
--targets in every model. Keeping them in their own file means adding a task never rewrites
cohort_<W>h.csv (which would invalidate every feature cache) and never changes the cohort or splits.

A task's label is NA for stays where the task is undefined; the trainer and metrics skip those stays for
that task only.

Tasks
-----
y_death_hosp   In-hospital death: died in the ED (disposition EXPIRED; time = ED outtime) or during the
               linked hospitalization (admissions.hospital_expire_flag; time = deathtime, else dischtime).
               NA if the death happened at or before t_pred (nothing left to predict).
y_lvef_lt40    LVEF < 40% on the FIRST echo with structured measurements recorded after t_pred and before
               the end of the encounter (hospital discharge if admitted, else ED departure). NA when the
               encounter has no such echo, so this task covers only stays that got an echo, which is a
               selected population (clinicians ordered one): report that in the write-up.
               LVEF = biplane_lvef, else the midpoint of lvef / lvef_upper, else lvef_3d (MIMIC-IV-ECHO
               1.0.1 structured_measurement.csv). Values outside 5-90 % are ignored.
               Echoes recorded at or before the input cutoff are inputs, never labels, so the two never overlap.

Stricter labels (clinical review, 2026-12-01; see CLINICAL_REVIEW_TODO.md). Same label source as the primary
labels (hospital codes if admitted, else ED codes); only the code rule or the eligible stays differ.
y_ami_t1       AMI excluding type 2 MI: ICD-10 I21.0-I21.4, I21.9, I22.x (I21.A1 type 2 and I21.A9 types 3-5
               are NOT positive on their own); ICD-9 410.x0 / 410.x1 (unchanged). About 29% of ICD-10 y_ami
               positives are type-2-only. Matches the "STEMI or NSTEMI" wording of the LLM question.
y_ami_t1_no28d y_ami_t1, but NA (stay excluded) if the patient was discharged from an AMI-coded admission
               (any I21/I22/410) in the 28 days before ED arrival. ICD-10 codes I21 for 4 weeks after an MI,
               so those stays may carry a re-coded old MI rather than a new one.
y_afib_new     y_afib, but NA (stay excluded) if AF or flutter was coded on any EARLIER admission (discharged
               before arrival) or earlier ED stay. "New to this hospital's records", not proven new-onset:
               history from other health systems is invisible in MIMIC.
These are evaluation-ready for existing runs: grace_models.clinical_eval scores p_ami / p_afib against them
(common.LABEL_ALIASES), and `train.py --targets y_ami_t1 ...` retrains a head on them.

Also written (NOT targets, never loaded as features): label_strata_<W>h.csv with per-stay strata for
stratified evaluation: label_icd_version, ami_type2_only, ami_seq_min, ahf_seq_min, prior_ami_28d, prior_af,
qualifies_in_ed (a cohort-qualifying ECG/troponin/BNP happened before ED departure).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import icd
from .paths import DERIVED, _find, sources

WINDOWS_H = (6, 24)
EXTRA_TARGETS = ["y_death_hosp", "y_lvef_lt40", "y_ami_t1", "y_ami_t1_no28d", "y_afib_new"]
REMI_DAYS = 28
LVEF_CUTOFF = 40.0
LVEF_PREFERENCE = ("biplane_lvef", "lvef_mid", "lvef_3d")   # lvef_mid = mean(lvef, lvef_upper)


def _admissions() -> pd.DataFrame | None:
    p = _find("mimiciv/*/hosp/admissions.csv.gz")
    if p is None:
        return None
    a = pd.read_csv(p, usecols=["hadm_id", "dischtime", "deathtime", "hospital_expire_flag"],
                    parse_dates=["dischtime", "deathtime"])
    return a.set_index("hadm_id")


def death_labels(ed: pd.DataFrame, adm: pd.DataFrame | None) -> pd.DataFrame:
    """-> stay-indexed: died (bool), death_time, encounter_end."""
    out = pd.DataFrame(index=ed.stay_id.values)
    ed_dead = ed.disposition.eq("EXPIRED").to_numpy()
    died = pd.Series(ed_dead, index=out.index)
    t = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    t[ed_dead] = ed.outtime.to_numpy()[ed_dead]
    end = pd.Series(ed.outtime.to_numpy(), index=out.index)
    if adm is not None:
        has = ed.hadm_id.notna().to_numpy() & ed.hadm_id.isin(adm.index).to_numpy()
        a = adm.reindex(ed.hadm_id[has].astype("int64"))
        hosp_dead = (a.hospital_expire_flag.fillna(0).to_numpy() == 1)
        idx = out.index[has]
        died.loc[idx[hosp_dead]] = True
        dt = a.deathtime.fillna(a.dischtime).to_numpy()
        t.loc[idx[hosp_dead]] = dt[hosp_dead]
        # encounter ends at hospital discharge (or death) for admitted stays
        end.loc[idx] = np.maximum(end.loc[idx].to_numpy(), a.dischtime.fillna(a.deathtime).to_numpy())
    out["died"], out["death_time"], out["encounter_end"] = died, t, end
    return out


def _lvef_by_study(path) -> pd.DataFrame:
    """structured_measurement.csv -> one row per study (measurement_id): subject_id, t, lvef."""
    from grace_models.features.echo import parse_result  # same parser as the echo features
    want = {"lvef", "lvef_upper", "biplane_lvef", "lvef_3d"}
    parts = []
    for ch in pd.read_csv(path, usecols=["subject_id", "measurement_id", "measurement_datetime",
                                         "measurement", "result"],
                          dtype={"measurement": "string", "result": "string"}, chunksize=2_000_000):
        ch = ch[ch.measurement.str.lower().str.strip().isin(want)]
        if len(ch):
            parts.append(ch.assign(measurement=ch.measurement.str.lower().str.strip()))
    if not parts:
        return pd.DataFrame(columns=["subject_id", "t", "lvef"])
    d = pd.concat(parts, ignore_index=True)
    d["value"] = parse_result(d.result)
    d = d[d.value.between(5, 90)]
    w = d.pivot_table(index="measurement_id", columns="measurement", values="value", aggfunc="mean")
    for c in want:
        if c not in w:
            w[c] = np.nan
    w["lvef_mid"] = w[["lvef", "lvef_upper"]].mean(axis=1)
    lvef = w["biplane_lvef"]
    for c in LVEF_PREFERENCE[1:]:
        lvef = lvef.fillna(w[c])
    meta = d.drop_duplicates("measurement_id").set_index("measurement_id")
    s = pd.DataFrame({"subject_id": meta.subject_id.reindex(w.index),
                      "t": pd.to_datetime(meta.measurement_datetime.reindex(w.index), errors="coerce"),
                      "lvef": lvef})
    return s.dropna(subset=["t", "lvef"])


def lvef_labels(cohort: pd.DataFrame, enc_end: pd.Series, studies: pd.DataFrame) -> pd.Series:
    """First echo LVEF in (t_pred, encounter_end] per stay -> bool (< LVEF_CUTOFF); NA without one."""
    c = cohort[["subject_id", "t_pred"]].assign(end=enc_end.reindex(cohort.stay_id).to_numpy(),
                                               stay_id=cohort.stay_id.to_numpy())
    m = studies.merge(c, on="subject_id")
    m = m[(m.t > m.t_pred) & (m.t <= m.end)]
    first = m.sort_values("t").drop_duplicates("stay_id").set_index("stay_id").lvef
    y = (first < LVEF_CUTOFF).reindex(cohort.stay_id)
    return y.astype("boolean")


# ---------------------------------------------------------------- stricter cardiac labels + strata

def _code_flags(dx: pd.DataFrame) -> pd.DataFrame:
    """Per diagnosis row: ami_any, ami_t1, ahf, af (AF or flutter), plus seq_num and icd_version."""
    c = icd.normalize(dx["icd_code"])
    v = dx["icd_version"].astype(int)
    base = icd.flag_codes(dx["icd_code"], v)            # primary definitions (410.x2 excluded from ami)
    out = pd.DataFrame(index=dx.index)
    # any AMI incl. 410.x2: used only to find a PRIOR MI admission, where "subsequent episode" still counts
    out["ami_any"] = ((v == 10) & c.str.match(r"^I2[12]")) | ((v == 9) & c.str.startswith("410"))
    out["ami_t1"] = (((v == 10) & (c.str.match(r"^I21[0-49]") | c.str.startswith("I22")))
                     | ((v == 9) & c.str.match(r"^410\d[01]$")))
    out["ami"] = base["ami"]
    out["ahf"] = base["ahf"]
    out["af"] = base["afib"] | base["aflutter"]
    out["seq_num"] = pd.to_numeric(dx.get("seq_num"), errors="coerce")
    out["icd_version"] = v
    return out


def _aggregate(dx: pd.DataFrame, key: str) -> pd.DataFrame:
    f = _code_flags(dx)
    f[key] = dx[key].to_numpy()
    g = f.groupby(key)
    out = g[["ami_any", "ami_t1", "ami", "ahf", "af"]].any()
    out["icd_version"] = g["icd_version"].max()
    out["ami_seq_min"] = f[f.ami].groupby(key)["seq_num"].min()
    out["ahf_seq_min"] = f[f.ahf].groupby(key)["seq_num"].min()
    return out


def _prior_any(stays: pd.DataFrame, events: pd.DataFrame, max_days: float | None) -> pd.Series:
    """stays: stay_id, subject_id, intime, own (id of the stay's own event, excluded).
    events: subject_id, ev_id, t_end. True if an event of the same subject ended at/before intime
    (and within max_days of it, if given)."""
    m = stays.merge(events, on="subject_id")
    ok = (m.ev_id != m.own) & (m.t_end <= m.intime)
    if max_days is not None:
        ok &= (m.intime - m.t_end) <= pd.Timedelta(days=max_days)
    hit = set(m.loc[ok, "stay_id"])
    return stays.stay_id.isin(hit)


def cardiac_labels(ed: pd.DataFrame, log=print) -> pd.DataFrame | None:
    """Stay-indexed table with y_ami_t1, y_ami_t1_no28d, y_afib_new and the strata columns, for every ED
    stay (NA where the label source is unavailable). None if hosp diagnoses are missing."""
    p = sources()
    if p["diagnoses_icd"] is None or p["ed_diagnosis"] is None:
        log("- stricter cardiac labels: **skipped** (hosp diagnoses_icd or ED diagnosis missing)")
        return None
    adm_path = _find("mimiciv/*/hosp/admissions.csv.gz")
    if adm_path is None:
        log("- stricter cardiac labels: **skipped** (hosp admissions.csv.gz missing)")
        return None

    dx_ed = pd.read_csv(p["ed_diagnosis"], usecols=["stay_id", "seq_num", "icd_code", "icd_version"])
    dx_h = pd.read_csv(p["diagnoses_icd"], usecols=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"])
    adm = pd.read_csv(adm_path, usecols=["subject_id", "hadm_id", "dischtime"], parse_dates=["dischtime"])
    by_stay = _aggregate(dx_ed, "stay_id")
    by_hadm = _aggregate(dx_h, "hadm_id")

    e = ed[["stay_id", "subject_id", "hadm_id", "intime", "outtime", "label_source", "y_ami", "y_afib"]].copy()
    e["hadm_id"] = e["hadm_id"].astype("Int64")
    use_h = e.label_source.eq("hosp").to_numpy()
    use_e = e.label_source.isin(["ed", "ed_fallback"]).to_numpy()
    cols = ["ami_t1", "icd_version", "ami_seq_min", "ahf_seq_min"]
    lab = pd.DataFrame(index=e.index, columns=cols, dtype="float64")
    hv = by_hadm.reindex(e.loc[use_h, "hadm_id"].astype("int64"))[cols]
    sv = by_stay.reindex(e.loc[use_e, "stay_id"])[cols]
    lab.loc[use_h, cols] = hv.astype("float64").to_numpy()
    lab.loc[use_e, cols] = sv.astype("float64").to_numpy()
    # ED-labeled stays with no flagged code are negatives, exactly as for the primary labels
    lab["ami_t1"] = lab["ami_t1"].fillna(0.0)
    labeled = use_h | use_e

    y_ami_t1 = pd.Series(pd.NA, index=e.index, dtype="boolean")
    y_ami_t1[labeled] = lab.loc[labeled, "ami_t1"].astype(bool).to_numpy()

    # prior AMI admission discharged within REMI_DAYS before arrival (hospital codes only)
    ami_h = by_hadm.index[by_hadm.ami_any]
    ev_ami = (adm[adm.hadm_id.isin(ami_h)].rename(columns={"hadm_id": "ev_id", "dischtime": "t_end"})
              [["subject_id", "ev_id", "t_end"]])
    st = e[["stay_id", "subject_id", "intime"]].assign(own=e.hadm_id.fillna(-1).astype("int64"))
    prior_ami = _prior_any(st, ev_ami, REMI_DAYS).to_numpy()

    # prior AF: earlier admission (by discharge) or earlier ED stay (by departure) coded AF / flutter
    af_h = by_hadm.index[by_hadm.af]
    ev_af_h = (adm[adm.hadm_id.isin(af_h)].rename(columns={"hadm_id": "ev_id", "dischtime": "t_end"})
               [["subject_id", "ev_id", "t_end"]])
    prior_af_h = _prior_any(st, ev_af_h, None).to_numpy()
    af_s = by_stay.index[by_stay.af]
    ev_af_s = (ed.loc[ed.stay_id.isin(af_s), ["subject_id", "stay_id", "outtime"]]
               .rename(columns={"stay_id": "ev_id", "outtime": "t_end"}))
    st_s = e[["stay_id", "subject_id", "intime"]].assign(own=e.stay_id)
    prior_af_s = _prior_any(st_s, ev_af_s, None).to_numpy()
    prior_af = prior_af_h | prior_af_s

    out = pd.DataFrame(index=pd.Index(e.stay_id.to_numpy(), name="stay_id"))
    out["y_ami_t1"] = y_ami_t1.to_numpy()
    y = y_ami_t1.copy()
    y[prior_ami] = pd.NA
    out["y_ami_t1_no28d"] = y.to_numpy()
    yf = e.y_afib.astype("boolean").copy()
    yf[prior_af] = pd.NA
    out["y_afib_new"] = yf.to_numpy()
    # strata (evaluation only)
    out["label_icd_version"] = lab["icd_version"].astype("Int64").to_numpy()
    out["ami_type2_only"] = (e.y_ami.fillna(False).astype(bool) & ~y_ami_t1.fillna(False).astype(bool)).to_numpy()
    out["ami_seq_min"] = lab["ami_seq_min"].astype("Int64").to_numpy()
    out["ahf_seq_min"] = lab["ahf_seq_min"].astype("Int64").to_numpy()
    out["prior_ami_28d"] = prior_ami
    out["prior_af"] = prior_af
    return out


def qualifies_in_ed(ed: pd.DataFrame, window_h: int) -> pd.Series:
    """True if a cohort-qualifying modality was first seen before min(t_pred, ED departure). Stays that
    qualify only through a test done after leaving the ED are almost all admitted (selection by
    disposition); report results with and without them."""
    meta = DERIVED / "label_definitions.json"
    mods = json.loads(meta.read_text()).get("cardiac_modalities_used", ["ecg", "cardiac_lab"]) if meta.exists() \
        else ["ecg", "cardiac_lab"]
    limit = np.minimum(window_h, ed["ed_los_h"].to_numpy())
    q = np.zeros(len(ed), dtype=bool)
    for m in mods:
        col = f"h_to_first_{m}"
        if col in ed:
            h = ed[col].to_numpy(dtype=float)
            q |= np.nan_to_num(h, nan=np.inf) <= limit
    return pd.Series(q, index=ed.stay_id.to_numpy())


def _strata_report(W: int, co: pd.DataFrame, strata: pd.DataFrame, ed: pd.DataFrame) -> list[str]:
    """Aggregate-only label-quality summary for one window (safe to share)."""
    e = ed.set_index("stay_id").reindex(co.stay_id)
    yb = {t: e[t].fillna(False).astype(bool).to_numpy() for t in ("y_ami", "y_ahf", "y_afib")}
    adm = e.admitted.fillna(False).astype(bool).to_numpy()
    L = ["", f"## Label quality, {W}h cohort ({len(co):,} stays)", ""]
    q = strata["qualifies_in_ed"].fillna(False).astype(bool).to_numpy()
    L.append(f"- Qualify for the cohort only through a test AFTER ED departure: {(~q).sum():,} ({(~q).mean():.1%}); "
             f"admitted among them {adm[~q].mean():.1%} vs {adm[q].mean():.1%} otherwise.")
    if "ami_type2_only" in strata:
        t2 = strata["ami_type2_only"].fillna(False).astype(bool).to_numpy()
        L.append(f"- AMI positives that are type-2/other-only (I21.A*): {t2.sum():,} of {yb['y_ami'].sum():,} "
                 f"({t2.sum() / max(yb['y_ami'].sum(), 1):.1%}).")
        pa = strata["prior_ami_28d"].fillna(False).astype(bool).to_numpy()
        L.append(f"- Stays within {REMI_DAYS} d of an AMI-coded discharge: {pa.sum():,} "
                 f"({yb['y_ami'][pa].sum():,} of them AMI-positive).")
        pf = strata["prior_af"].fillna(False).astype(bool).to_numpy()
        L.append(f"- AFib positives with AF/flutter coded on an earlier encounter: {(pf & yb['y_afib']).sum():,} "
                 f"of {yb['y_afib'].sum():,} ({(pf & yb['y_afib']).sum() / max(yb['y_afib'].sum(), 1):.1%}).")
        seq = strata["ami_seq_min"]
        hs = (e.label_source.eq("hosp").to_numpy()) & yb["y_ami"]
        if hs.any():
            s = seq.to_numpy()[hs]
            L.append(f"- Hospital-coded AMI positives with the AMI code as principal diagnosis: "
                     f"{np.nanmean(np.asarray(s, dtype=float) == 1):.1%}.")
        era = strata["label_icd_version"]
        L += ["", "Admitted-stay prevalence by ICD version of the label codes (label drift check):", "",
              "| ICD version | admitted stays | AMI | AMI type 1 | AHF | AFib |", "|---|---|---|---|---|---|"]
        for v in (9, 10):
            m = adm & (era.to_numpy() == v)
            if m.any():
                ami_t1 = yb["y_ami"][m] & ~strata["ami_type2_only"].fillna(False).astype(bool).to_numpy()[m]
                L.append(f"| {v} | {m.sum():,} | {yb['y_ami'][m].mean():.4f} | {ami_t1.mean():.4f} | "
                         f"{yb['y_ahf'][m].mean():.4f} | {yb['y_afib'][m].mean():.4f} |")
    L += ["", "Label co-occurrence (stays positive for both):", "",
          f"- AMI & AHF: {(yb['y_ami'] & yb['y_ahf']).sum():,} · AHF & AFib: {(yb['y_ahf'] & yb['y_afib']).sum():,} · "
          f"AMI & AFib: {(yb['y_ami'] & yb['y_afib']).sum():,} · any of the three: "
          f"{(yb['y_ami'] | yb['y_ahf'] | yb['y_afib']).sum():,}"]
    return L


def build(ed: pd.DataFrame | None = None, log=print) -> dict[int, pd.DataFrame]:
    """ed: the ed_stays_labeled table (built here from the parquet if not given)."""
    if ed is None:
        ed = pd.read_parquet(DERIVED / "ed_stays_labeled.parquet")
    adm = _admissions()
    dl = death_labels(ed, adm)
    meas_path = sources()["echo_measurements"]
    studies = _lvef_by_study(meas_path) if meas_path is not None else None
    lines = ["# Extra outcomes (grace_data.extra_outcomes)", "",
             f"- in-hospital death: {'admissions + ED disposition' if adm is not None else 'ED disposition only (admissions.csv.gz missing)'}",
             f"- LVEF < {LVEF_CUTOFF:g}%: " + ("MIMIC-IV-ECHO structured_measurement" if studies is not None
                                              else "**not available** (structured_measurement.csv missing): all NA")]
    cl = cardiac_labels(ed, log=lines.append)
    if cl is not None:
        lines.append(f"- y_ami_t1 / y_ami_t1_no28d / y_afib_new: hosp + ED diagnosis codes "
                     f"(re-MI window {REMI_DAYS} d); strata in label_strata_<W>h.csv")
    names = {"y_death_hosp": "death", "y_lvef_lt40": "LVEF<40", "y_ami_t1": "AMI type 1",
             "y_ami_t1_no28d": "AMI t1 no-28d", "y_afib_new": "AFib new"}
    lines += ["", "Cells: labeled stays / positives / prevalence.", "",
              "| window | split | stays | " + " | ".join(names[t] for t in EXTRA_TARGETS) + " |",
              "|---|---|---|" + "---|" * len(EXTRA_TARGETS)]
    strata_lines = []
    out = {}
    for W in WINDOWS_H:
        co = pd.read_csv(DERIVED / f"cohort_{W}h.csv", usecols=["stay_id", "subject_id", "split", f"t_pred_{W}h"],
                         parse_dates=[f"t_pred_{W}h"]).rename(columns={f"t_pred_{W}h": "t_pred"})
        d = dl.reindex(co.stay_id)
        y = pd.Series(d.died.to_numpy(), index=co.stay_id, dtype="boolean")
        dead_before = (d.died & (d.death_time <= co.set_index("stay_id").t_pred)).to_numpy()
        y[dead_before] = pd.NA
        res = pd.DataFrame({"y_death_hosp": y})
        res["y_lvef_lt40"] = (lvef_labels(co, dl.encounter_end, studies).to_numpy() if studies is not None
                              else pd.array([pd.NA] * len(co), dtype="boolean"))
        strata_cols = ["label_icd_version", "ami_type2_only", "ami_seq_min", "ahf_seq_min",
                       "prior_ami_28d", "prior_af"]
        for t in ("y_ami_t1", "y_ami_t1_no28d", "y_afib_new"):
            res[t] = (cl[t].reindex(co.stay_id).to_numpy() if cl is not None
                      else pd.array([pd.NA] * len(co), dtype="boolean"))
        res.index.name = "stay_id"
        out[W] = res
        res.to_csv(DERIVED / f"outcomes_extra_{W}h.csv")
        # strata for stratified evaluation (never features: grace_models.clinical_eval reads them)
        strata = pd.DataFrame(index=res.index)
        if cl is not None:
            strata = cl[strata_cols].reindex(co.stay_id)
            strata.index.name = "stay_id"
        strata["qualifies_in_ed"] = qualifies_in_ed(ed, W).reindex(co.stay_id).to_numpy()
        strata.to_csv(DERIVED / f"label_strata_{W}h.csv")
        sp = co.set_index("stay_id").split
        for s in ("train", "val", "test", "all"):
            r = res if s == "all" else res[sp.reindex(res.index).eq(s).to_numpy()]
            cells = []
            for t in EXTRA_TARGETS:
                lab = r[t].dropna()
                cells.append(f"{len(lab):,} / {int(lab.sum()):,} / {lab.mean():.4f}" if len(lab) else "—")
            lines.append(f"| {W}h | {s} | {len(r):,} | " + " | ".join(cells) + " |")
        lines.append(f"| {W}h | died at/before t_pred (death NA) | {int(dead_before.sum()):,} |" + " |" * len(EXTRA_TARGETS))
        strata_lines += _strata_report(W, co, strata, ed)
    lines += strata_lines
    (DERIVED / "REPORT_extra_outcomes.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        log(line)
    return out


if __name__ == "__main__":
    if not (DERIVED / "ed_stays_labeled.parquet").exists():
        sys.exit("run `python -m grace_data.build_labels_splits` first")
    build()
