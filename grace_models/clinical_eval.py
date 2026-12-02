"""Clinician-facing evaluation of existing runs (no retraining): rule-out operating points, calibration,
decision curves, the stricter labels, and label-quality strata.

    python -m grace_models.clinical_eval --window 6 --runs structured-triage-vitals-cc-labs-ecg_xgboost labs_xgboost
    python -m grace_models.clinical_eval --window 6 --runs <run> --split test     # once test is scored

Needs grace_data.extra_outcomes to have been run (outcomes_extra_<W>h.csv with y_ami_t1 / y_ami_t1_no28d /
y_afib_new, and label_strata_<W>h.csv). Reads only preds.parquet, so baselines and LLM runs work alike.

Per run x target (primary labels plus the stricter ones; a stricter label reuses the primary prediction, e.g.
p_ami scored against y_ami_t1: common.LABEL_ALIASES):
  1. ADMITTED-ONLY first (primary), then all stays. AUROC [patient-clustered bootstrap CI], AUPRC, Brier,
     calibration slope / intercept / ECE.
  2. Operating points chosen on VAL of the same subset: sens99 (rule-out; HEART / ESC 0-1 h pathways target
     ~99% sensitivity), sens95, youden. Sensitivity, specificity, NPV, PPV, rule-out fraction (share below
     the threshold) and missed events per 1000 patients, with CIs.
  3. Decision curve: net benefit of the model vs treat-all at a few threshold probabilities.
  4. Strata (AUROC): ICD-9 vs ICD-10 era of the label codes (label drift), qualifies-in-ED vs only after ED
     departure (cohort selection), and for AMI: type-1 positives vs type-2-only positives (each vs all
     negatives) and principal- vs secondary-diagnosis positives.
  5. Reliability diagrams (PNG).

Output: derived/models/_clinical/<name>/<W>h/clinical_<split>.{md,json}, calibration_*.png. Aggregate numbers
only (cells with < MIN_CELL positives are suppressed), so the markdown is safe to share.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import metrics as M
from .common import LABELS_DIR, MODELS_DIR, TARGETS, load_cohort, pred_key

RULES = ("sens99", "sens95", "youden")
DCA_PT = (0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_TARGETS = TARGETS + ["y_ami_t1", "y_ami_t1_no28d", "y_afib_new"]
MIN_CELL = 10   # suppress stratum results with fewer positives (small-cell rule + unstable AUROC)


def _fmt(v, ci=None, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:.{nd}f}"
    if ci is not None and not any(np.isnan(c) for c in ci):
        s += f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def load_run(run: str, window: int, co: pd.DataFrame, strata: pd.DataFrame | None) -> pd.DataFrame:
    f = MODELS_DIR / run / f"{window}h" / "preds.parquet"
    if not f.exists():
        raise SystemExit(f"missing {f}")
    p = pd.read_parquet(f).set_index("stay_id")
    p = p[[c for c in p.columns if c.startswith("p_")]]
    lab = co[["subject_id", "split", "admitted"] + [t for t in DEFAULT_TARGETS if t in co]]
    d = lab.join(p, how="inner")
    if strata is not None:
        d = d.join(strata, how="left")
    return d


def prob_col(d: pd.DataFrame, t: str) -> str | None:
    own = f"p_{t.removeprefix('y_')}"
    if own in d:
        return own
    alias = f"p_{pred_key(t)}"
    return alias if alias in d else None


def evaluate_target(d: pd.DataFrame, t: str, pc: str, split: str, n_boot: int) -> dict:
    d = d[d[t].notna()]
    out = {}
    for subset in ("admitted", "all"):
        ds = d if subset == "all" else d[d.admitted.astype(bool)]
        val, ev = ds[ds.split == "val"], ds[ds.split == split]
        y, p, g = ev[t].astype(int).to_numpy(), ev[pc].to_numpy(float), ev.subject_id.to_numpy()
        if len(y) == 0 or y.min() == y.max():
            out[subset] = {"skipped": "one class"}
            continue
        thr = (M.choose_thresholds(val[t].astype(int), val[pc], RULES) if val[t].nunique() == 2 else {})
        r = M.point_metrics(y, p, thr)
        r["auroc_ci_delong"] = M.delong_ci(y, p, g)
        if n_boot:
            ci = M.bootstrap_ci(y, p, g, n_boot=n_boot, thresholds=thr)
            r.update({f"{k}_ci": v for k, v in ci.items()})
        r["dca"] = M.net_benefit(y, p, DCA_PT).to_dict("records")
        r["strata"] = strata_aurocs(ev, t, pc)
        out[subset] = r
    return out


def strata_aurocs(ev: pd.DataFrame, t: str, pc: str) -> dict:
    """AUROC (clustered DeLong CI) within strata; positives-subtype rows compare a subset of positives with
    ALL negatives. Suppressed when a cell has < MIN_CELL positives."""
    res = {}
    y = ev[t].astype(int)
    neg = y == 0

    def add(name, mask):
        s = ev[mask]
        ys = s[t].astype(int).to_numpy()
        if ys.sum() < MIN_CELL or ys.sum() == len(ys):
            res[name] = {"n": int(len(ys)), "n_pos": "<" + str(MIN_CELL) if ys.sum() < MIN_CELL else int(ys.sum()),
                         "auroc": np.nan}
            return
        ps, g = s[pc].to_numpy(float), s.subject_id.to_numpy()
        res[name] = {"n": int(len(ys)), "n_pos": int(ys.sum()), "auroc": M.auroc(ys, ps),
                     "auroc_ci": M.delong_ci(ys, ps, g)}

    if "label_icd_version" in ev:
        for v in (9, 10):
            add(f"ICD-{v} era labels", ev.label_icd_version.eq(v).fillna(False).to_numpy())
    if "qualifies_in_ed" in ev:
        q = ev.qualifies_in_ed.fillna(False).astype(bool).to_numpy()
        add("qualified in ED", q)
        add("qualified only after ED departure", ~q)
    if t in ("y_ami",) and "ami_type2_only" in ev:
        t2 = ev.ami_type2_only.fillna(False).astype(bool).to_numpy()
        add("type-1 AMI positives vs all negatives", neg.to_numpy() | ((y == 1).to_numpy() & ~t2))
        add("type-2-only positives vs all negatives", neg.to_numpy() | ((y == 1).to_numpy() & t2))
    if t.startswith("y_ami") and "ami_seq_min" in ev:
        sq = pd.to_numeric(ev.ami_seq_min, errors="coerce")
        add("AMI principal dx (seq 1) vs all negatives", neg.to_numpy() | ((y == 1) & sq.eq(1)).to_numpy())
        add("AMI secondary dx vs all negatives", neg.to_numpy() | ((y == 1) & sq.gt(1)).to_numpy())
    if t == "y_afib" and "prior_af" in ev:
        pf = ev.prior_af.fillna(False).astype(bool).to_numpy()
        add("AFib positives with prior AF vs all negatives", neg.to_numpy() | ((y == 1).to_numpy() & pf))
        add("AFib positives without prior AF vs all negatives", neg.to_numpy() | ((y == 1).to_numpy() & ~pf))
    return res


def to_markdown(res: dict) -> str:
    L = [f"# Clinical evaluation: {res['split']} split, {res['window_h']}h", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m grace_models.clinical_eval`. Admitted-only is the "
         "primary result (ED-coded negatives of discharged patients are near-trivial). Operating points are chosen "
         "on val of the same subset" + (" (in-sample on val, so slightly optimistic)." if res["split"] == "val" else ".")
         + " Stricter labels reuse the primary prediction (`p_ami` scored against `y_ami_t1`). CIs: patient-clustered "
         f"bootstrap ({res['n_boot']} reps); strata use clustered DeLong. Cells with < {MIN_CELL} positives suppressed.",
         ""]
    for run, by_t in res["runs"].items():
        L += [f"## `{run}`", ""]
        for t, by_s in by_t.items():
            for subset, r in by_s.items():
                if "skipped" in r:
                    continue
                L += [f"### {t.removeprefix('y_')} · {subset} (n={r['n']:,}, positives {r['n_pos']:,}, "
                      f"prevalence {r['prevalence']:.3f}, mean predicted {r['mean_risk']:.3f})", "",
                      f"AUROC {_fmt(r['auroc'], r.get('auroc_ci'))} · AUPRC {_fmt(r['auprc'], r.get('auprc_ci'))} · "
                      f"Brier {_fmt(r['brier'], nd=4)} · calibration slope {_fmt(r['cal_slope'], nd=2)}, "
                      f"intercept {_fmt(r['cal_intercept'], nd=2)}, ECE {_fmt(r['ece'])}", "",
                      "| operating point | threshold | sensitivity | specificity | NPV | PPV | rule-out frac | missed /1000 |",
                      "|---|---|---|---|---|---|---|---|"]
                for rule in RULES:
                    if f"sensitivity@{rule}" not in r:
                        continue
                    c = lambda k, nd=3: _fmt(r[f"{k}@{rule}"], r.get(f"{k}@{rule}_ci"), nd)  # noqa: E731
                    L.append(f"| {rule} | {r[f'threshold@{rule}']:.4g} | {c('sensitivity')} | {c('specificity')} | "
                             f"{c('npv')} | {c('ppv')} | {c('rule_out_frac')} | {c('missed_per_1000', 1)} |")
                L += ["", "Decision curve (net benefit per patient): " + "; ".join(
                    f"pt {x['pt']:.2f}: model {x['nb_model']:.4f} vs treat-all {x['nb_treat_all']:.4f}"
                    for x in r["dca"]), ""]
                if r["strata"]:
                    L += ["| stratum | n | positives | AUROC [DeLong CI] |", "|---|---|---|---|"]
                    for name, s in r["strata"].items():
                        npos = s["n_pos"] if isinstance(s["n_pos"], str) else f"{s['n_pos']:,}"
                        L.append(f"| {name} | {s['n']:,} | {npos} | {_fmt(s['auroc'], s.get('auroc_ci'))} |")
                    L.append("")
        L.append("")
    L += ["Reading guide: sens99 is the rule-out point (missed /1000 is what matters there); rule-out frac is the "
          "share of patients who could skip further workup at that point. Calibration slope < 1 means predictions "
          "are too extreme. A large AUROC gap between ICD-9 and ICD-10 strata, or between type-1 and type-2 "
          "positives, means the label definition (not the model) drives part of the result."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run names under derived/models/")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)

    co = load_cohort(a.window)
    sp = LABELS_DIR / f"label_strata_{a.window}h.csv"
    strata = pd.read_csv(sp, index_col="stay_id") if sp.exists() else None
    if strata is None:
        print(f"note: {sp.name} missing (run `python -m grace_data.extra_outcomes`); strata skipped")
    missing = [t for t in a.targets if t not in co]
    if missing:
        print(f"note: labels not in the cohort (run grace_data.extra_outcomes): {missing}")

    name = a.name or "__".join(a.runs)
    if len(name) > 150:
        name = "clinical-" + hashlib.sha1("|".join(a.runs).encode()).hexdigest()[:10]
    out = MODELS_DIR / "_clinical" / name / f"{a.window}h"
    out.mkdir(parents=True, exist_ok=True)

    res = {"window_h": a.window, "split": a.split, "n_boot": a.n_boot, "runs": {}}
    curves = {}
    for run in a.runs:
        d = load_run(run, a.window, co, strata)
        res["runs"][run] = {}
        for t in a.targets:
            pc = prob_col(d, t) if t in d else None
            if pc is None:
                continue
            res["runs"][run][t] = evaluate_target(d, t, pc, a.split, a.n_boot)
            ev = d[(d.split == a.split) & d[t].notna() & d.admitted.astype(bool)]
            if len(ev) and ev[t].nunique() == 2:
                curves.setdefault(t, {})[run] = (ev[t].astype(int).to_numpy(), ev[pc].to_numpy(float))
        print(f"{run}: {len(res['runs'][run])} targets")
    if not a.no_plots:
        for t, c in curves.items():
            M.plot_calibration(c, out / f"calibration_{t.removeprefix('y_')}_admitted.png",
                               title=f"{t.removeprefix('y_')} · admitted · {a.split} · {a.window}h")
    md = to_markdown(res)
    (out / f"clinical_{a.split}.md").write_text(md)
    (out / f"clinical_{a.split}.json").write_text(json.dumps(res, indent=2, default=float))
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
