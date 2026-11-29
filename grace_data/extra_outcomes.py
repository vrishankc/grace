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
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .paths import DERIVED, _find, sources

WINDOWS_H = (6, 24)
EXTRA_TARGETS = ["y_death_hosp", "y_lvef_lt40"]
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
                                              else "**not available** (structured_measurement.csv missing): all NA"),
             "", "| window | split | stays | death: labeled | death: positives | death: prev | LVEF: labeled | LVEF: positives | LVEF: prev |",
             "|---|---|---|---|---|---|---|---|---|"]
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
        res.index.name = "stay_id"
        out[W] = res
        res.to_csv(DERIVED / f"outcomes_extra_{W}h.csv")
        sp = co.set_index("stay_id").split
        for s in ("train", "val", "test", "all"):
            r = res if s == "all" else res[sp.reindex(res.index).eq(s).to_numpy()]
            cells = []
            for t in EXTRA_TARGETS:
                lab = r[t].dropna()
                cells += [f"{len(lab):,}", f"{int(lab.sum()):,}", f"{lab.mean():.4f}" if len(lab) else "—"]
            lines.append(f"| {W}h | {s} | {len(r):,} | " + " | ".join(cells) + " |")
        lines.append(f"| {W}h | died at/before t_pred (death NA) | {int(dead_before.sum()):,} | | | | | | |")
    (DERIVED / "REPORT_extra_outcomes.md").write_text("\n".join(lines) + "\n")
    for line in lines:
        log(line)
    return out


if __name__ == "__main__":
    if not (DERIVED / "ed_stays_labeled.parquet").exists():
        sys.exit("run `python -m grace_data.build_labels_splits` first")
    build()
