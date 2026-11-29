"""Locations of raw PhysioNet downloads and derived outputs.

Raw files are discovered by glob so any downloaded version works (highest version wins).
A missing optional source returns None and the pipeline degrades gracefully.

On a cluster (e.g. O2) the data usually lives outside the repo. Override with environment variables:
    GRACE_DATASETS=/n/scratch/users/k/<user>/grace/datasets   # folder holding files/ or physionet.org/files/
    GRACE_DERIVED=/n/scratch/users/k/<user>/grace/derived     # labels, features, model outputs
Both default to <repo>/datasets and <repo>/derived.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

GRACE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("GRACE_DATASETS", GRACE_ROOT / "datasets")).expanduser()
DERIVED_ROOT = Path(os.environ.get("GRACE_DERIVED", GRACE_ROOT / "derived")).expanduser()
# wget without -nH writes datasets/physionet.org/files/...; with -nH it writes datasets/files/...
RAW_ROOTS = [DATASETS / "physionet.org" / "files", DATASETS / "files"]
RAW = RAW_ROOTS[0]  # kept for backwards compatibility
DERIVED = DERIVED_ROOT / "labels_splits"


def _version_key(rel: str):
    # compare version folders numerically ("10.0" > "9.1"), then the rest of the path
    return tuple(tuple(int(x) for x in re.findall(r"\d+", part)) or (part,) for part in rel.split("/"))


def _find(pattern: str) -> Path | None:
    # Search every root; pick the highest version by the path *within* the root so roots don't bias the order.
    hits = [(h.relative_to(root).as_posix(), h) for root in RAW_ROOTS for h in root.glob(pattern)]
    if not hits:
        return None
    return max(hits, key=lambda x: (_version_key(x[0]), x[0]))[1]


def find_required(pattern: str) -> Path:
    p = _find(pattern)
    if p is None:
        raise FileNotFoundError(f"{pattern} not found under {[str(r) for r in RAW_ROOTS]} "
                                "(set GRACE_DATASETS if your data lives elsewhere)")
    return p


def sources() -> dict[str, Path | None]:
    return {
        # required
        "edstays": _find("mimic-iv-ed/*/ed/edstays.csv.gz"),
        "ed_diagnosis": _find("mimic-iv-ed/*/ed/diagnosis.csv.gz"),
        # labels / demographics (MIMIC-IV hosp)
        "patients": _find("mimiciv/*/hosp/patients.csv.gz"),
        "diagnoses_icd": _find("mimiciv/*/hosp/diagnoses_icd.csv.gz"),
        "labevents": _find("mimiciv/*/hosp/labevents.csv.gz"),
        "d_labitems": _find("mimiciv/*/hosp/d_labitems.csv.gz"),
        # modality timing
        "ecg_ext": _find("mimic-iv-ecg-ext-icd-labels/*/records_w_diag_icd10.csv"),
        "ecg_records": _find("mimic-iv-ecg/*/record_list.csv"),
        "cxr_meta": _find("mimic-cxr-jpg/*/mimic-cxr-2.0.0-metadata.csv.gz"),
        "cxr_split": _find("mimic-cxr-jpg/*/mimic-cxr-2.0.0-split.csv.gz"),
        "echo_studies": _find("mimic-iv-echo/*/echo-study-list.csv*"),
        "echo_records": _find("mimic-iv-echo/*/echo-record-list.csv*"),
        "echo_measurements": _find("mimic-iv-echo/*/structured_measurement.csv*"),
        "radiology": _find("mimic-iv-note/*/note/radiology.csv.gz"),
    }
