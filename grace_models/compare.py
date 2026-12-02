"""Compare several runs on the SAME stays: full metrics, paired DeLong + bootstrap tests, ROC / PR curves.

    python -m grace_models.compare --window 6 --runs structured-triage-vitals-cc_xgboost labs_xgboost ecg_xgboost
    python -m grace_models.compare --window 6 --runs A B C --ref A          # each run vs A only
    python -m grace_models.compare --window 6 --runs A B --split test       # once test is scored (--eval-test)

What it does, per target x subset (all / admitted):
  1. Restricts every run to the stays ALL runs scored (and that have a label). Runs with different
     coverage (e.g. radiology needs a report) are otherwise not comparable.
  2. Per run: AUROC (bootstrap + clustered-DeLong CI), AUPRC, Brier, and sens / spec / PPV / NPV / accuracy /
     balanced accuracy / F1 at operating points chosen on VAL (shared stays) by --rules
     (default: youden, sens90, sens99), each subset at its own val point. On --split val these are in-sample, so slightly optimistic.
  3. Per pair (all pairs, or each run vs --ref): clustered DeLong test of delta-AUROC (Obuchowski 1997, patients
     as clusters) and a paired patient-clustered bootstrap of delta-AUROC, delta-AUPRC, delta-Brier and
     delta-specificity at each model's own sens90 point. P-values are Holm-adjusted within each
     (target, subset, test, metric) family, i.e. across the pairs.
  4. ROC and PR curves (PNG) and the curves on a fixed grid (CSV, aggregate only).

Output: derived/models/_compare/<name>/<W>h/{compare_<split>.md, compare_<split>.json, roc_*.png, pr_*.png, curves_*.csv}.
Only aggregate numbers are written, so compare.md and the plots are safe to share.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import metrics as M
from .common import ALL_TARGETS, MODELS_DIR, load_cohort, pred_key

BOOT_METRICS = ("auroc", "auprc", "brier", "specificity@sens90")


def load_shared(runs: list[str], window: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    preds = {}
    for r in runs:
        f = MODELS_DIR / r / f"{window}h" / "preds.parquet"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        preds[r] = pd.read_parquet(f).set_index("stay_id")
    common = sorted(set.intersection(*(set(p.index) for p in preds.values())))
    base = preds[runs[0]].loc[common]
    return base, {r: p.loc[common] for r, p in preds.items()}


def _fmt(v, ci=None, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:.{nd}f}"
    if ci is not None and not any(np.isnan(c) for c in ci):
        s += f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def _p(p):
    return "—" if p is None or np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def compare(runs, window, split="val", targets=None, subsets=("all", "admitted"), ref=None, n_boot=2000,
            rules=M.THRESHOLD_RULES, cluster=True, seed=0, out=None, plots=True) -> dict:
    base, preds = load_shared(runs, window)
    # labels added after a run was trained (e.g. y_ami_t1) come from the cohort; their predictions fall back
    # to the primary task's column (common.LABEL_ALIASES: p_ami scored against y_ami_t1)
    co = load_cohort(window)
    for t in ALL_TARGETS:
        if t not in base and t in co:
            base[t] = co[t].reindex(base.index)

    def pkey(t, p):
        own = f"p_{t.removeprefix('y_')}"
        return own if own in p else f"p_{pred_key(t)}"
    targets = [t for t in (targets or ALL_TARGETS)
               if t in base and all(pkey(t, p) in p for p in preds.values())]
    pairs = [(ref, r) for r in runs if r != ref] if ref else list(itertools.combinations(runs, 2))
    res = {"runs": runs, "window_h": window, "split": split, "n_shared_stays": int(len(base)),
           "n_shared_by_split": {k: int(v) for k, v in base.split.value_counts().items()},
           "cluster": cluster, "rules": list(rules), "n_boot": n_boot, "targets": {}}
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for t in targets:
        lab = base[t].notna()
        res["targets"][t] = {}
        for subset in subsets:
            # thresholds from val (shared, labeled stays of THIS subset), applied unchanged to `split`
            val = lab & (base.split == "val")
            if subset == "admitted":
                val &= base.admitted.astype(bool)
            thr = {r: (M.choose_thresholds(base.loc[val, t], preds[r].loc[val, pkey(t, preds[r])], rules)
                       if base.loc[val, t].nunique() == 2 else {}) for r in runs}
            m = lab & (base.split == split)
            if subset == "admitted":
                m &= base.admitted.astype(bool)
            y = base.loc[m, t].astype(int).to_numpy()
            g = base.loc[m, "subject_id"].to_numpy() if cluster else None
            if len(y) == 0 or y.min() == y.max():
                res["targets"][t][subset] = {"skipped": "one class"}
                continue
            P = {r: preds[r].loc[m, pkey(t, preds[r])].to_numpy(float) for r in runs}
            per_run = {}
            for i, r in enumerate(runs):
                pm = M.point_metrics(y, P[r], thr[r])
                pm["auroc_ci_delong"] = M.delong_ci(y, P[r], g)
                ci = M.bootstrap_ci(y, P[r], g, n_boot=n_boot, seed=seed + i, thresholds=thr[r])
                pm.update({f"{kk}_ci": v for kk, v in ci.items()})
                per_run[r] = pm
            comps = []
            for a, b in pairs:
                dl = M.delong_test(y, P[a], P[b], g)
                bt = M.paired_bootstrap_test(y, P[a], P[b], g, n_boot=n_boot, seed=seed,
                                             thresholds1=thr[a], thresholds2=thr[b], metrics=BOOT_METRICS)
                comps.append({"a": a, "b": b, "delong": dl, "bootstrap": bt})
            # Holm across pairs, separately for each test/metric
            fams = {"delong": [c["delong"]["p_value"] for c in comps]}
            for met in BOOT_METRICS:
                fams[f"bootstrap:{met}"] = [c["bootstrap"].get(met, {}).get("p_value", np.nan) for c in comps]
            for fam, ps in fams.items():
                for c, padj in zip(comps, M.holm(ps)):
                    tgt = c["delong"] if fam == "delong" else c["bootstrap"].get(fam.split(":", 1)[1])
                    if tgt is not None:
                        tgt["p_holm"] = float(padj)
            res["targets"][t][subset] = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()),
                                         "thresholds": thr, "per_run": per_run, "pairs": comps}
            if out and plots:
                tag = f"{t.removeprefix('y_')}_{subset}"
                title = f"{t.removeprefix('y_')} · {subset} · {split} · {window}h (n={len(y):,})"
                curves = {r: (y, P[r]) for r in runs}
                M.plot_curves(curves, out / f"roc_{tag}.png", "roc", title)
                M.plot_curves(curves, out / f"pr_{tag}.png", "pr", title, prevalence=float(y.mean()))
                cdf = pd.DataFrame({"grid": M.GRID})
                for r in runs:
                    cdf[f"tpr_at_fpr|{r}"] = M.roc_on_grid(y, P[r])
                    cdf[f"precision_at_recall|{r}"] = M.pr_on_grid(y, P[r])
                cdf.to_csv(out / f"curves_{tag}.csv", index=False, float_format="%.4f")
    return res


def to_markdown(res: dict) -> str:
    L = [f"# Model comparison: {res['split']} split, {res['window_h']}h", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m grace_models.compare`. "
         f"{res['n_shared_stays']:,} stays scored by every run ({res['n_shared_by_split']}). "
         f"CIs: patient-clustered bootstrap ({res['n_boot']} reps) unless marked DeLong. "
         f"Thresholds ({', '.join(res['rules'])}) chosen per run on val shared stays"
         + (" (in-sample here, so threshold metrics are slightly optimistic)." if res["split"] == "val" else ".")
         + " Pair tests: DeLong = " + ("clustered (Obuchowski) DeLong" if res["cluster"] else "DeLong")
         + "; boot = paired patient-clustered bootstrap. p_holm = Holm-adjusted across pairs.", "",
         "Runs: " + ", ".join(f"`{r}`" for r in res["runs"]), ""]
    for t, by in res["targets"].items():
        for subset, r in by.items():
            if "skipped" in r:
                continue
            L += [f"## {t.removeprefix('y_')} · {subset} (n={r['n']:,}, positives {r['n_pos']:,}, "
                  f"prevalence {r['prevalence']:.3f})", "",
                  "| run | AUROC [boot CI] | AUROC [DeLong CI] | AUPRC | Brier | cal. slope | cal. intercept |",
                  "|---|---|---|---|---|---|---|"]
            for run, m in r["per_run"].items():
                L.append(f"| {run} | {_fmt(m['auroc'], m.get('auroc_ci'))} | {_fmt(m['auroc'], m['auroc_ci_delong'])} | "
                         f"{_fmt(m['auprc'], m.get('auprc_ci'))} | {_fmt(m['brier'], m.get('brier_ci'), 4)} | "
                         f"{_fmt(m.get('cal_slope'), nd=2)} | {_fmt(m.get('cal_intercept'), nd=2)} |")
            for rule in res["rules"]:
                L += ["", f"At **{rule}** threshold (chosen on val):", "",
                      "| run | thr | sensitivity | specificity | PPV (precision) | NPV | accuracy | bal. acc | F1 | "
                      "rule-out frac | missed /1000 |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
                for run, m in r["per_run"].items():
                    if f"sensitivity@{rule}" not in m:
                        continue
                    c = lambda k: _fmt(m[f"{k}@{rule}"], m.get(f"{k}@{rule}_ci"))  # noqa: E731
                    L.append(f"| {run} | {m[f'threshold@{rule}']:.4g} | {c('sensitivity')} | {c('specificity')} | "
                             f"{c('ppv')} | {_fmt(m[f'npv@{rule}'])} | {_fmt(m[f'accuracy@{rule}'])} | "
                             f"{_fmt(m[f'balanced_accuracy@{rule}'])} | {_fmt(m[f'f1@{rule}'])} | "
                             f"{_fmt(m[f'rule_out_frac@{rule}'])} | {_fmt(m[f'missed_per_1000@{rule}'], nd=1)} |")
            if r["pairs"]:
                L += ["", "| A vs B | ΔAUROC [DeLong CI] | p DeLong (Holm) | ΔAUROC [boot CI] | p boot (Holm) | "
                      "ΔAUPRC [boot CI] | p (Holm) | ΔBrier | p (Holm) | Δspec@sens90 | p (Holm) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
                for c in r["pairs"]:
                    d, b = c["delong"], c["bootstrap"]

                    def bcell(met, nd=3):
                        x = b.get(met)
                        if not x:
                            return "— | —"
                        return f"{_fmt(x['delta'], x['ci'], nd)} | {_p(x['p_value'])} ({_p(x.get('p_holm'))})"
                    L.append(f"| {c['a']} vs {c['b']} | {_fmt(d['delta_auroc'], d['ci'])} | "
                             f"{_p(d['p_value'])} ({_p(d.get('p_holm'))}) | {bcell('auroc')} | {bcell('auprc')} | "
                             f"{bcell('brier', 4)} | {bcell('specificity@sens90')} |")
            L += ["", f"![ROC](roc_{t.removeprefix('y_')}_{subset}.png) ![PR](pr_{t.removeprefix('y_')}_{subset}.png)", ""]
    L += ["Δ = A − B. Positive ΔAUROC/ΔAUPRC/Δspec favour A; negative ΔBrier favours A. Bootstrap p-values "
          "have a floor of about 2/n_boot."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run names under derived/models/ (>= 2)")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--targets", nargs="+", default=None, help="default: every target all runs predict")
    ap.add_argument("--subsets", nargs="+", default=["all", "admitted"], choices=["all", "admitted"])
    ap.add_argument("--ref", default=None, help="compare every run to this one instead of all pairs")
    ap.add_argument("--rules", nargs="+", default=list(M.THRESHOLD_RULES),
                    help="threshold rules: youden, sens90, spec95, or a fixed number like 0.5")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-cluster", action="store_true", help="treat stays as independent (not recommended)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--name", default=None, help="output folder name under derived/models/_compare/")
    a = ap.parse_args(argv)
    if len(a.runs) < 2:
        raise SystemExit("need at least two runs")
    if a.ref and a.ref not in a.runs:
        a.runs = [a.ref] + a.runs
    if "sens90" not in a.rules:
        print("note: specificity@sens90 in the pair tests needs the sens90 rule; adding it")
        a.rules = list(a.rules) + ["sens90"]
    name = a.name or "__vs__".join(a.runs)
    if len(name) > 150:
        name = "compare-" + hashlib.sha1("|".join(a.runs).encode()).hexdigest()[:10]
    out = MODELS_DIR / "_compare" / name / f"{a.window}h"
    res = compare(a.runs, a.window, a.split, a.targets, tuple(a.subsets), a.ref, a.n_boot, tuple(a.rules),
                  cluster=not a.no_cluster, out=out, plots=not a.no_plots)
    md = to_markdown(res)
    (out / f"compare_{a.split}.md").write_text(md)
    (out / f"compare_{a.split}.json").write_text(json.dumps(res, indent=2, default=float))
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
