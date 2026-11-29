"""Echo features: (a) frozen EchoCLIP DICOM embeddings and (b) structured echo measurements (LVEF etc.).

MIMIC-IV-ECHO 1.0.1 (credentialed) files used:
  echo-record-list.csv      one row per DICOM: subject_id, study_id, acquisition_datetime, dicom_filepath
                            (files/pNN/pSUBJECT/sSTUDY/STUDY_VVVV.dcm). Only 7,228 TTE studies / 4,572
                            patients (admitted 2017-2019) have DICOMs.
  structured_measurement.csv long format, one row per measurement: subject_id, measurement_id,
                            measurement_datetime, test_type, measurement, measurement_description,
                            result, unit. 206k studies / 91k patients (2008-2022), so far more coverage.
Neither file has a stay_id; events are linked to stays by subject_id + time.

Timing. A DICOM counts if acquisition_datetime is in [intime - lookback_h, cutoff]; a measurement set if
measurement_datetime is. cutoff = min(t_pred, ED departure) under the ED-only rule (default). Echoes are
rarely done in the ED itself, so with lookback_h=0 coverage is small. Prior echoes (e.g.
--lookback-h 8760 = 1 year before arrival) are legitimately known at arrival and are the realistic use;
whether they are allowed is the team's "prior history" decision (ONBOARDING section 8).
Caveat: measurement_datetime is when the measurements were recorded, which may be before the report was
signed. For prior echoes that doesn't matter; for same-visit echoes it's a small optimistic bias.

EchoCLIP workflow (see o2/README.md for the O2 version):
  1. python -m grace_models.train echo-manifest --window 24 --lookback-h 8760
       -> derived/features/echo_manifest_24h_lb8760_ed.csv and echo_dicoms_to_download.txt
  2. download those DICOMs into <datasets>/.../mimic-iv-echo/1.0.1/<dicom_filepath>
  3. python -m grace_models.encoders.echoclip --manifest <manifest> [--shard-index i --num-shards n]
       -> derived/features/echoclip/part_<i>.parquet (one file per shard, so array jobs never collide)
  4. python -m grace_models.train echo --window 24 --lookback-h 8760
Structured measurements need only the CSV:
  python -m grace_models.train echo-measurements --window 24 --lookback-h 8760
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..common import (FEATURES_DIR, attach_events_by_subject, check_no_leakage, is_fresh, load_cohort,
                      sources)

EMB_DIR = FEATURES_DIR / "echoclip"          # part_*.parquet: dicom_filepath, e0..e{d-1}
EMB_FILE = FEATURES_DIR / "echoclip_dicom_embeddings.parquet"  # legacy single-file location, still read
MIN_MEAS_STAYS = 200     # a measurement must appear in >= this many TRAIN stays to become a feature
MAX_MEAS = 150


def _tag(window_h: int, lookback_h: float, ed_only: bool) -> str:
    return f"{window_h}h_lb{lookback_h:g}{'_ed' if ed_only else '_postED'}"


def normalize_relpath(p: pd.Series) -> pd.Series:
    """dicom_filepath relative to the dataset version folder, without a leading slash."""
    return p.astype(str).str.strip().str.lstrip("/")


# ---------------------------------------------------------------- DICOM records / EchoCLIP

def echo_records() -> pd.DataFrame:
    p = sources()["echo_records"]
    if p is None:
        raise FileNotFoundError("mimic-iv-echo echo-record-list.csv not found (set GRACE_DATASETS).")
    r = pd.read_csv(p)
    tcol = next((c for c in ("acquisition_datetime", "dicom_datetime", "study_datetime") if c in r.columns), None)
    if tcol is None:
        raise KeyError(f"no acquisition time column in {p.name}; columns: {list(r.columns)}")
    r["t"] = pd.to_datetime(r[tcol], errors="coerce", utc=False)
    if getattr(r["t"].dt, "tz", None) is not None:
        r["t"] = r["t"].dt.tz_localize(None)
    r["dicom_filepath"] = normalize_relpath(r["dicom_filepath"])
    return r.dropna(subset=["t"])


def manifest(cohort: pd.DataFrame, window_h: int, lookback_h: float = 0.0, ed_only: bool = True) -> pd.DataFrame:
    """One row per (stay, DICOM) usable for that stay's prediction. Built on the full window cohort."""
    full = load_cohort(window_h)
    m = attach_events_by_subject(echo_records(), full, "t", lookback_h=lookback_h, ed_only=ed_only)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tag = _tag(window_h, lookback_h, ed_only)
    out = FEATURES_DIR / f"echo_manifest_{tag}.csv"
    m.to_csv(out, index=False)
    (FEATURES_DIR / f"echo_dicoms_to_download_{tag}.txt").write_text(
        "\n".join(sorted(m.dicom_filepath.unique())) + "\n")
    print(f"{m.stay_id.nunique():,} stays / {m.study_id.nunique():,} studies / {m.dicom_filepath.nunique():,} "
          f"DICOMs within window ({tag}). By split (stays):")
    print(full.loc[m.stay_id.unique()].split.value_counts().to_string())
    print(f"wrote {out}")
    return m


def load_dicom_embeddings() -> pd.DataFrame:
    parts = sorted(EMB_DIR.glob("part_*.parquet")) if EMB_DIR.exists() else []
    if EMB_FILE.exists():
        parts.append(EMB_FILE)
    if not parts:
        raise FileNotFoundError(f"no EchoCLIP embeddings in {EMB_DIR}: run `python -m grace_models.encoders.echoclip`.")
    emb = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    emb["dicom_filepath"] = normalize_relpath(emb["dicom_filepath"])
    return emb.drop_duplicates("dicom_filepath")


def build(cohort: pd.DataFrame, window_h: int, lookback_h: float = 0.0, ed_only: bool = True) -> pd.DataFrame:
    """Stay-level EchoCLIP features: mean of DICOM embeddings over all qualifying DICOMs, L2-renormalized.
    (Each DICOM embedding is itself a mean over sampled frames; see encoders/echoclip.py.)
    No count/timing features: the number of DICOMs is a care-process signal."""
    emb = load_dicom_embeddings()
    m = attach_events_by_subject(echo_records(), cohort, "t", lookback_h=lookback_h, ed_only=ed_only)
    m = m.merge(emb, on="dicom_filepath", how="inner")
    ecols = [c for c in emb.columns if re.fullmatch(r"e\d+", c)]
    X = m.groupby("stay_id")[ecols].mean()
    X = X.div(np.linalg.norm(X.to_numpy(), axis=1, keepdims=True) + 1e-8)
    X.index = X.index.astype("int64")
    check_no_leakage(X)
    print(f"echo (EchoCLIP): {X.shape[1]} dims for {len(X):,}/{len(cohort):,} stays "
          f"({len(X) / max(len(cohort), 1):.1%})", flush=True)
    return X


# ---------------------------------------------------------------- structured measurements

_RANGE = r"^\s*(\d*\.?\d+)\s*(?:-|to)\s*(\d*\.?\d+)\s*%?\s*$"
_SINGLE = r"^\s*[<>]?=?\s*([-+]?\d*\.?\d+)"


def parse_result(s: pd.Series) -> pd.Series:
    """'55' -> 55, '55-60' / '55 to 60' -> 57.5, '>55' / '<= 30' -> 55 / 30, '-1.2' -> -1.2, text -> NaN."""
    s = s.astype("string").str.strip()
    out = pd.to_numeric(s.str.extract(_SINGLE)[0], errors="coerce")
    r = s.str.extract(_RANGE)
    is_rng = r[0].notna()
    out[is_rng] = (pd.to_numeric(r.loc[is_rng, 0]) + pd.to_numeric(r.loc[is_rng, 1])) / 2
    return out.astype("float64")


def _measurements() -> pd.DataFrame:
    p = sources()["echo_measurements"]
    if p is None:
        raise FileNotFoundError("mimic-iv-echo structured_measurement.csv not found (set GRACE_DATASETS).")
    usecols = lambda c: c in {"subject_id", "measurement_id", "measurement_datetime", "test_type",  # noqa: E731
                              "measurement", "result"}
    d = pd.read_csv(p, usecols=usecols, dtype={"measurement": "string", "result": "string",
                                               "test_type": "string"})
    d["t"] = pd.to_datetime(d["measurement_datetime"], errors="coerce")
    d["value"] = parse_result(d["result"])
    d["measurement"] = d["measurement"].str.lower().str.strip()
    return d.dropna(subset=["t", "value", "measurement"])


def build_measurements(cohort: pd.DataFrame, window_h: int, lookback_h: float = 0.0, ed_only: bool = True,
                       cache: bool = True) -> pd.DataFrame:
    """Stay-level structured echo features from the MOST RECENT echo study in [intime - lookback_h, cutoff]:
    one column per measurement (vocabulary = measurements present in >= MIN_MEAS_STAYS TRAIN stays, capped
    at MAX_MEAS), plus one-hot test type (TTE / TEE / stress)."""
    tag = _tag(window_h, lookback_h, ed_only)
    out = FEATURES_DIR / f"echo_meas_{tag}.parquet"
    if cache and is_fresh(out, window_h):
        X = pd.read_parquet(out)
    else:
        full = load_cohort(window_h)
        d = _measurements()
        d = d[d.subject_id.isin(full.subject_id.unique())]
        ev = attach_events_by_subject(d, full, "t", lookback_h=lookback_h, ed_only=ed_only)
        # most recent study per stay (a study = measurement_id)
        last = (ev.sort_values(["stay_id", "t"]).groupby("stay_id")["measurement_id"].last().rename("mid"))
        ev = ev.merge(last, left_on=["stay_id", "measurement_id"], right_on=["stay_id", "mid"])
        train_stays = full.index[full.split == "train"]
        counts = ev[ev.stay_id.isin(train_stays)].drop_duplicates(["stay_id", "measurement"]).measurement.value_counts()
        vocab = list(counts[counts >= MIN_MEAS_STAYS].index[:MAX_MEAS])
        wide = (ev[ev.measurement.isin(vocab)]
                .pivot_table(index="stay_id", columns="measurement", values="value", aggfunc="mean"))
        wide.columns = [f"echo_{re.sub(r'[^a-z0-9]+', '_', c).strip('_')}" for c in wide.columns]
        tt = ev.drop_duplicates("stay_id").set_index("stay_id")["test_type"].fillna("").str.lower()
        types = pd.DataFrame({f"echo_type_{k}": tt.str.contains(k).astype("float32")
                              for k in ("tte", "tee", "stress")})
        X = wide.join(types, how="outer").astype("float32")
        X.index = X.index.astype("int64")
        X.index.name = "stay_id"
        print(f"echo measurements: {len(vocab)} measurements in vocabulary (>= {MIN_MEAS_STAYS} train stays)")
        if cache:
            FEATURES_DIR.mkdir(parents=True, exist_ok=True)
            X.to_parquet(out)
    X = X.loc[X.index.intersection(cohort.index)]
    check_no_leakage(X)
    print(f"echo measurements: {X.shape[1]} features for {len(X):,}/{len(cohort):,} stays "
          f"({len(X) / max(len(cohort), 1):.1%})", flush=True)
    return X
