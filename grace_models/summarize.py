"""Collect every run's metrics.json under derived/models/ into one markdown file.

    python -m grace_models.summarize                 # -> derived/models/VAL_RESULTS.md
    python -m grace_models.summarize --split test    # -> derived/models/TEST_RESULTS.md (once test is scored)

Output: (1) a compact table of admitted-only AUROC [95% CI] per run x window x target, and (2) the full table.
Only aggregate metrics are written (no patient rows), so the output is safe to share. Runs score different
stays when coverage differs (e.g. radiology needs a signed report), so compare runs on the same stays with
`python -m grace_models.compare` (DeLong + bootstrap) before claiming a difference.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import pandas as pd

from .common import ALL_TARGETS, MODELS_DIR


def collect(split: str) -> pd.DataFrame:
    rows = []
    for f in sorted(MODELS_DIR.glob("*/*h/metrics.json")):
        m = json.loads(f.read_text()).get(split)
        if not m:
            continue
        run, w = f.parent.parent.name, int(f.parent.name.rstrip("h"))
        info = f.parent / "run.json"
        built = json.loads(info.read_text()).get("built", "") if info.exists() else ""
        for t in ALL_TARGETS:
            if t not in m:
                continue
            a, d = m[t].get("all", {}), m[t].get("admitted", {})
            rows.append({"run": run, "W": w, "target": t.removeprefix("y_"), "n": a.get("n"),
                         "auroc_all": a.get("auroc"), "auroc_adm": d.get("auroc"), "auroc_adm_ci": d.get("auroc_ci"),
                         "auprc_all": a.get("auprc"), "auprc_adm": d.get("auprc"), "brier_all": a.get("brier"),
                         "built": built})
    return pd.DataFrame(rows)


def _ci(v, ci) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if isinstance(ci, (list, tuple)) else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = collect(a.split)
    if df.empty:
        raise SystemExit(f"no {a.split} metrics under {MODELS_DIR}")
    out = a.out or MODELS_DIR / f"{a.split.upper()}_RESULTS.md"

    lines = [f"# GRACE results: {a.split.upper()} split", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m grace_models.summarize`. "
             "AUROC with patient-clustered bootstrap 95% CI.", "",
             "Inputs follow the ED-only rule (available by min(t_pred, ED departure)) unless the run name contains "
             "`-postED` (old behaviour: inpatient data after ED departure allowed, kept for comparison). "
             "`-nocardiac` = troponin T/I and NT-proBNP removed. Runs with different coverage score different stays; "
             "LVEF<40 is scored only on stays with an echo after t_pred, death only on stays alive at t_pred.",
             "Stricter labels (AMI type 1, AMI t1 no-28d, AFib new) appear only for runs trained on them; to score any "
             "existing run against them without retraining use `python -m grace_models.clinical_eval`.",
             "", "## Admitted-only AUROC (primary)", "",
             "| run | W | stays | AMI | AHF | AFib | death (hosp) | LVEF<40 | AMI type 1 | AMI t1 no-28d | AFib new |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (run, w), g in df.groupby(["run", "W"], sort=True):
        g = g.set_index("target")
        cells = [_ci(g.at[t, "auroc_adm"], g.at[t, "auroc_adm_ci"]) if t in g.index else "—"
                 for t in ("ami", "ahf", "afib", "death_hosp", "lvef_lt40", "ami_t1", "ami_t1_no28d", "afib_new")]
        lines.append(f"| {run} | {w}h | {int(g.n.max()):,} | " + " | ".join(cells) + " |")
    lines += ["", "## All metrics", "",
              "| run | W | target | stays | AUROC all | AUROC admitted [95% CI] | AUPRC all | AUPRC admitted | Brier all | built |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.sort_values(["run", "W", "target"]).itertuples():
        lines.append(f"| {r.run} | {r.W}h | {r.target} | {r.n:,} | {r.auroc_all:.3f} | {_ci(r.auroc_adm, r.auroc_adm_ci)} | "
                     f"{r.auprc_all:.3f} | {r.auprc_adm:.3f} | {r.brier_all:.4f} | {r.built} |")
    out = pd.io.common.stringify_path(out)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:len(lines)]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
