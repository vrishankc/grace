"""Figures for the MedGemma / Gemma 3 and echo results (slides and report).

Put this file at grace_models/plot_llm_echo.py and run from the repo root on O2 (an interactive node: figures
2, 4 and 5 read preds.parquet and bootstrap):
    python -m grace_models.plot_llm_echo                         # 6 h and 24 h, all five figures
    python -m grace_models.plot_llm_echo --window 6 --n-boot 500 # quicker
    python -m grace_models.plot_llm_echo --out figures --skip-roc

Writes to --out (default: figures/ in the repo), each as .pdf and .png:
    fig1_llm_auroc               MedGemma vs Gemma 3, zero-shot and frozen-embedding + LR, AUROC with 95% CI
    fig2_llm_paired_delta        paired AUROC difference MedGemma - Gemma 3 on identical stays (cluster bootstrap)
    fig3_llm_vs_baselines_<W>h   forest plot: the LLM runs next to the single-modality and combined baselines
    fig4_echo_<W>h               each echo model vs the structured+labs+ECG baseline on the SAME echo-covered stays
    fig5_llm_roc_<W>h            ROC curves of the four LLM runs
    tables_llm_echo.md           every number shown in the figures
Every panel: validation split, admitted stays (as in the README). Only aggregate metrics and curves leave
this script, so the outputs can go on slides and into the repo. .gitignore blocks *.png: commit the PDFs
(or `git add -f` PNGs you have checked).

Runs are found by name under $GRACE_DERIVED/models/ (edit the dicts below if your run names differ). For a
model, every run whose name is the prefix, or the prefix + "_<target set>" (e.g. the `extra` group's
"..._death_hosp-lvef_lt40"), is merged; runs trained on admitted stays only ("_admitted") are skipped.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from .common import GRACE_ROOT, MODELS_DIR  # noqa: E402
from .metrics import evaluate, paired_auroc_test  # noqa: E402

TARGETS = ["y_ami", "y_ahf", "y_afib", "y_death_hosp", "y_lvef_lt40"]
NAMES = {"y_ami": "AMI", "y_ahf": "AHF", "y_afib": "AFib", "y_death_hosp": "In-hospital\ndeath",
         "y_lvef_lt40": "LVEF < 40%"}
DEFAULT_TAG = "triage-vitals-cc-labs-ecg-radiology"   # llm.serialize.run_tag() of the default prompt

# label -> run-name prefix ({tag} = serialization tag)
LLM_RUNS = {
    "MedGemma zero-shot": "llm-zeroshot-medgemma-4b-{tag}",
    "Gemma 3 zero-shot": "llm-zeroshot-gemma3-4b-{tag}",
    "MedGemma embedding + LR": "llm-embed-medgemma-4b-mid-{tag}_logreg",
    "Gemma 3 embedding + LR": "llm-embed-gemma3-4b-mid-{tag}_logreg",
}
PAIRS = {"Zero-shot": ("MedGemma zero-shot", "Gemma 3 zero-shot"),
         "Embedding + LR": ("MedGemma embedding + LR", "Gemma 3 embedding + LR")}
BASELINES = {
    "Structured (triage, vitals, CC)": "structured-triage-vitals-cc_xgboost",
    "Labs": "labs_xgboost",
    "ECG intervals": "ecg_xgboost",
    "Radiology text (TF-IDF)": "text-radiology_tfidf_logreg",
    "Structured + labs + ECG": "structured-triage-vitals-cc-labs-ecg_xgboost",
}
ECHO = {"Echo measurements (XGBoost)": "echo-meas_lb{lb}_xgboost",
        "EchoCLIP embedding (LR)": "echo-echoclip_lb{lb}_logreg"}
REFERENCE = ("Structured + labs + ECG", "structured-triage-vitals-cc-labs-ecg_xgboost")

# Okabe-Ito (colorblind-safe); MedGemma blue, Gemma orange; hollow = zero-shot, filled = embedding head
STYLE = {
    "MedGemma zero-shot": dict(color="#0072B2", marker="o", filled=False, ls="--"),
    "Gemma 3 zero-shot": dict(color="#D55E00", marker="o", filled=False, ls="--"),
    "MedGemma embedding + LR": dict(color="#0072B2", marker="s", filled=True, ls="-"),
    "Gemma 3 embedding + LR": dict(color="#D55E00", marker="s", filled=True, ls="-"),
}
BASE_COLOR, ECHO_COLOR = "0.35", "#009E73"
NAN = float("nan")
MIN_CLASS = 10   # cells with < 10 positives or < 10 negatives are not plotted (unstable, and small cells)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                     "ytick.labelsize": 9.5, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})


# ---------------------------------------------------------------- reading

def runs_for(prefix: str, window: int) -> list[str]:
    """Runs named <prefix> or <prefix>_<suffix> (not admitted-only) with metrics for this window; base run first."""
    found = []
    for d in MODELS_DIR.glob(f"{prefix}*/{window}h"):
        run = d.parent.name
        rest = run[len(prefix):]
        if (rest and not rest.startswith("_")) or "admitted" in rest:
            continue
        if (d / "metrics.json").exists():
            found.append(run)
    return sorted(found, key=lambda r: (len(r), r))


def read_metrics(prefix: str, window: int, split: str = "val", subset: str = "admitted") -> dict:
    """target -> {auroc, lo, hi, n, n_pos, prev, run}; the base run wins when several runs have a target."""
    out = {}
    for run in runs_for(prefix, window):
        m = json.loads((MODELS_DIR / run / f"{window}h" / "metrics.json").read_text()).get(split, {})
        for t in TARGETS:
            r = (m.get(t) or {}).get(subset)
            if t in out or not r or r.get("auroc") is None or np.isnan(r["auroc"]):
                continue
            if not _enough(int(r.get("n_pos", 0)), int(r["n"])):
                continue
            lo, hi = r.get("auroc_ci") or (NAN, NAN)
            out[t] = dict(run=run, auroc=r["auroc"], lo=lo, hi=hi, n=int(r["n"]), n_pos=int(r.get("n_pos", 0)),
                          prev=r.get("prevalence", NAN))
    return out


def read_preds(prefix: str, window: int) -> pd.DataFrame | None:
    """preds.parquet of every matching run, merged by stay_id (columns subject_id, split, admitted, y_*, p_*)."""
    out = None
    for run in runs_for(prefix, window):
        f = MODELS_DIR / run / f"{window}h" / "preds.parquet"
        if not f.exists():
            continue
        p = pd.read_parquet(f).set_index("stay_id")
        if out is None:
            out = p
            continue
        new = [c for c in p.columns if c.startswith("p_") and c not in out.columns]
        ys = [f"y_{c[2:]}" for c in new if f"y_{c[2:]}" in p.columns and f"y_{c[2:]}" not in out.columns]
        if new:
            out = out.join(p[new + ys], how="outer")
            for c in ("subject_id", "split", "admitted"):
                out[c] = out[c].where(out[c].notna(), p[c].reindex(out.index))
    if out is not None:
        out["admitted"] = out["admitted"].astype(bool)
    return out


def _enough(n_pos: int, n: int) -> bool:
    return n_pos >= MIN_CLASS and n - n_pos >= MIN_CLASS


def _pk(t: str) -> str:
    return f"p_{t.removeprefix('y_')}"


# ---------------------------------------------------------------- computations from preds (aggregate output only)

def paired_rows(window, llm_prefix, n_boot):
    rows = []
    for method, (a, b) in PAIRS.items():
        pa, pb = read_preds(llm_prefix[a], window), read_preds(llm_prefix[b], window)
        if pa is None or pb is None:
            print(f"  fig2 {window}h {method}: missing preds for {a if pa is None else b}; skipped")
            continue
        common = pa.index.intersection(pb.index)
        pa, pb = pa.loc[common], pb.loc[common]
        keep = (pa["split"] == "val").to_numpy() & pa["admitted"].to_numpy()
        for t in TARGETS:
            k = _pk(t)
            if t not in pa or k not in pa or k not in pb:
                continue
            m = keep & pa[t].notna().to_numpy()
            y = pa.loc[m, t].astype(int).to_numpy()
            if not _enough(int(y.sum()), len(y)):
                continue
            r = paired_auroc_test(y, pa.loc[m, k].to_numpy(float), pb.loc[m, k].to_numpy(float),
                                  pa.loc[m, "subject_id"].to_numpy(), n_boot=n_boot)
            rows.append(dict(window=window, method=method, target=t, n=int(m.sum()), n_pos=int(y.sum()),
                             delta=r["delta_auroc"], lo=r["ci"][0], hi=r["ci"][1], p=r["p_value"]))
    return rows


def echo_rows(window, lb, n_boot):
    """Each echo model and the reference baseline evaluated on the same val stays (stays both scored)."""
    ref = read_preds(REFERENCE[1], window)
    rows = []
    for label, prefix in ECHO.items():
        e = read_preds(prefix.format(lb=lb), window)
        if e is None:
            print(f"  fig4 {window}h: no run for {label} ({prefix.format(lb=lb)}); skipped")
            continue
        d = e[e["split"] == "val"]
        for t in TARGETS:
            k = _pk(t)
            if t not in d or k not in d:
                continue
            df = d[["subject_id", "admitted", t, k]].copy()
            has_ref = ref is not None and k in ref.columns
            if has_ref:
                df["p_ref"] = ref[k].reindex(df.index)
                df = df[df["p_ref"].notna()]
            re_ = evaluate(df, t, k, n_boot=n_boot)["admitted"]
            if np.isnan(re_["auroc"]) or not _enough(re_["n_pos"], re_["n"]):
                continue
            rr = evaluate(df, t, "p_ref", n_boot=n_boot)["admitted"] if has_ref else {}
            ci_e, ci_r = re_.get("auroc_ci", (NAN, NAN)), rr.get("auroc_ci", (NAN, NAN))
            rows.append(dict(window=window, model=label, target=t, n=re_["n"], n_pos=re_["n_pos"],
                             echo=re_["auroc"], echo_lo=ci_e[0], echo_hi=ci_e[1],
                             ref=rr.get("auroc", NAN), ref_lo=ci_r[0], ref_hi=ci_r[1]))
    return rows


# ---------------------------------------------------------------- plotting helpers

def _point(ax, pos, est, lo, hi, color, marker="o", filled=True, horizontal=False, ms=6.5, **_):
    err = [[est - lo if np.isfinite(lo) else 0], [hi - est if np.isfinite(hi) else 0]]
    kw = dict(fmt=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=1.5, ecolor=color,
              elinewidth=1.4, capsize=3, capthick=1.2, zorder=3)
    if horizontal:
        ax.errorbar(est, pos, xerr=err, **kw)
    else:
        ax.errorbar(pos, est, yerr=err, **kw)


def _handle(label, color, marker="o", filled=True, **_):
    return Line2D([], [], marker=marker, ls="none", ms=7, mfc=color if filled else "white", mec=color, mew=1.5,
                  label=label)


def _footnote(fig, text, y=-0.05):
    fig.text(0.01, y, text, fontsize=7.8, color="0.35", va="top", ha="left", wrap=True)


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png")


CI_NOTE = ("Error bars: 95% CI, patient-clustered bootstrap. Validation split, admitted stays. Cells with "
           f"< {MIN_CLASS} positives or negatives are not shown.")


# ---------------------------------------------------------------- figures

def fig1(llm, windows, out):
    present = [w for w in windows if any(llm.get((w, l)) for l in LLM_RUNS)]
    if not present:
        print("  fig1: no LLM metrics found; skipped")
        return
    fig, axes = plt.subplots(1, len(present), figsize=(5.6 * len(present), 4.4), sharey=True, squeeze=False)
    for ax, w in zip(axes[0], present):
        targets = [t for t in TARGETS if any(t in llm.get((w, l), {}) for l in LLM_RUNS)]
        for j, label in enumerate(LLM_RUNS):
            m = llm.get((w, label), {})
            for i, t in enumerate(targets):
                if t in m:
                    _point(ax, i + (j - 1.5) * 0.17, m[t]["auroc"], m[t]["lo"], m[t]["hi"], **STYLE[label])
        ax.axhline(0.5, color="0.6", lw=0.9, ls=":")
        ax.set_xticks(range(len(targets)), [NAMES[t] for t in targets])
        ax.grid(axis="y", color="0.9", zorder=0)
        n = max((m["n"] for l in LLM_RUNS for m in llm.get((w, l), {}).values()), default=0)
        ax.set_title(f"ED arrival + {w} h  (up to n = {n:,} stays)")
    axes[0][0].set_ylabel("AUROC")
    fig.legend(handles=[_handle(l, **STYLE[l]) for l in LLM_RUNS], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.suptitle("MedGemma vs Gemma 3 (4B): zero-shot and frozen-embedding head", y=1.13, fontsize=13,
                 weight="bold")
    _footnote(fig, CI_NOTE + " Both models scored the same hash-sampled stays (5,000 per window). "
              "LVEF < 40% is defined only for stays with an echo after the prediction time.")
    _save(fig, out, "fig1_llm_auroc")


def fig2(rows, windows, out):
    df = pd.DataFrame(rows)
    if df.empty:
        print("  fig2: no paired comparisons; skipped")
        return
    present = [w for w in windows if (df.window == w).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(5.4 * len(present), 4.0), sharey=True, squeeze=False)
    styles = {"Zero-shot": STYLE["MedGemma zero-shot"], "Embedding + LR": STYLE["MedGemma embedding + LR"]}
    targets = [t for t in TARGETS if t in set(df.target)]
    for ax, w in zip(axes[0], present):
        d = df[df.window == w]
        for j, (method, st) in enumerate(styles.items()):
            for i, t in enumerate(targets):
                r = d[(d.method == method) & (d.target == t)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = len(targets) - 1 - i + (0.15 if j == 0 else -0.15)
                _point(ax, y, r.delta, r.lo, r.hi, horizontal=True, **{**st, "color": "0.25"})
                ax.annotate(f"p = {r.p:.3f}" if r.p >= 0.001 else "p < 0.001", (r.hi, y), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color="0.35")
        ax.axvline(0, color="0.5", lw=1)
        ax.set_yticks(range(len(targets)), [NAMES[t].replace("\n", " ") for t in reversed(targets)])
        ax.set_xlabel("AUROC difference (MedGemma − Gemma 3)")
        ax.set_title(f"ED arrival + {w} h")
        ax.grid(axis="x", color="0.9", zorder=0)
        lim = max(0.05, np.nanmax(np.abs(d[["lo", "hi"]].to_numpy())) * 1.35)
        ax.set_xlim(-lim, lim)
    fig.legend(handles=[_handle(m, **{**s, "color": "0.25"}) for m, s in styles.items()], loc="upper center",
               ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Does medical pretraining help? Paired comparison on identical stays", y=1.12, fontsize=13,
                 weight="bold")
    _footnote(fig, "Right of 0 = MedGemma better. " + CI_NOTE.replace("95% CI", "95% CI of the paired difference")
              + " p: two-sided paired bootstrap.")
    _save(fig, out, "fig2_llm_paired_delta")


def fig3(llm, base, w, out):
    models = [(l, BASE_COLOR, dict(marker="D", filled=True)) for l in BASELINES if base.get((w, l))] + \
             [(l, STYLE[l]["color"], STYLE[l]) for l in LLM_RUNS if llm.get((w, l))]
    if not models:
        print(f"  fig3 {w}h: no runs; skipped")
        return
    metrics = {l: (base.get((w, l)) or llm.get((w, l))) for l, _, _ in models}
    targets = [t for t in TARGETS if any(t in m for m in metrics.values())]
    fig, axes = plt.subplots(1, len(targets), figsize=(2.5 * len(targets) + 2.6, 0.42 * len(models) + 1.8),
                             sharey=True, squeeze=False)
    n_base = sum(1 for l, _, _ in models if l in BASELINES)
    for ax, t in zip(axes[0], targets):
        for i, (l, color, st) in enumerate(models):
            m = metrics[l].get(t)
            if m:
                _point(ax, len(models) - 1 - i, m["auroc"], m["lo"], m["hi"], horizontal=True,
                       **{**st, "color": color})
        if 0 < n_base < len(models):
            ax.axhline(len(models) - n_base - 0.5, color="0.6", ls=":", lw=1)
        ax.set_title(NAMES[t].replace("\n", " "))
        ax.set_xlabel("AUROC")
        ax.grid(axis="x", color="0.9", zorder=0)
    axes[0][0].set_yticks(range(len(models)), [l for l, _, _ in reversed(models)])
    fig.suptitle(f"Foundation models vs baselines, ED arrival + {w} h", fontsize=13, weight="bold", y=1.02)
    _footnote(fig, CI_NOTE + " Baselines are scored on every val stay with that input; the LLMs on 5,000 "
              "hash-sampled val stays; radiology only on stays with a signed report. Exact n per cell: "
              "tables_llm_echo.md. Compare runs on shared stays before claiming a difference.")
    _save(fig, out, f"fig3_llm_vs_baselines_{w}h")


def fig4(rows, w, out):
    df = pd.DataFrame(rows)
    df = df[df.window == w] if not df.empty else df
    if df.empty:
        print(f"  fig4 {w}h: no echo results; skipped")
        return
    models = [m for m in ECHO if (df.model == m).any()]
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.4), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        d = df[df.model == model].set_index("target")
        targets = [t for t in TARGETS if t in d.index]
        for i, t in enumerate(targets):
            r = d.loc[t]
            _point(ax, i - 0.13, r.echo, r.echo_lo, r.echo_hi, color=ECHO_COLOR, marker="o")
            if np.isfinite(r.ref):
                _point(ax, i + 0.13, r.ref, r.ref_lo, r.ref_hi, color=BASE_COLOR, marker="D")
        ax.set_xticks(range(len(targets)),
                      [f"{NAMES[t]}\nn = {int(d.loc[t, 'n']):,}\n({int(d.loc[t, 'n_pos'])} pos.)" for t in targets],
                      fontsize=8.5)
        ax.axhline(0.5, color="0.6", lw=0.9, ls=":")
        ax.grid(axis="y", color="0.9", zorder=0)
        ax.set_title(model)
    axes[0][0].set_ylabel("AUROC")
    fig.legend(handles=[_handle("Echo model", ECHO_COLOR), _handle(f"{REFERENCE[0]} (same stays)", BASE_COLOR,
                                                                    marker="D")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"Prior echocardiogram models, ED arrival + {w} h", y=1.12, fontsize=13, weight="bold")
    _footnote(fig, CI_NOTE + " Only stays with an echo in the year before arrival (up to the prediction time) "
              "and a prediction from both models; EchoCLIP uses the first 10 DICOMs per study. Small n: wide CIs.",
              y=-0.09)
    _save(fig, out, f"fig4_echo_{w}h")


def fig5(llm_prefix, w, out):
    preds = {l: read_preds(p, w) for l, p in llm_prefix.items()}
    preds = {l: p[(p["split"] == "val") & p["admitted"]] for l, p in preds.items() if p is not None}
    if not preds:
        print(f"  fig5 {w}h: no LLM preds; skipped")
        return
    targets = [t for t in TARGETS if any(t in p and _pk(t) in p for p in preds.values())]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 3.7), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for l, p in preds.items():
            if t not in p or _pk(t) not in p:
                continue
            d = p[p[t].notna()]
            y = d[t].astype(int).to_numpy()
            if not _enough(int(y.sum()), len(y)):
                continue
            fpr, tpr, _ = roc_curve(y, d[_pk(t)].to_numpy(float))
            st = STYLE[l]
            ax.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=1.6,
                    label=f"{l.replace(' embedding + LR', ' emb.')} {roc_auc_score(y, d[_pk(t)]):.3f}")
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls=":")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(NAMES[t].replace("\n", " "))
        ax.set_xlabel("False positive rate")
        ax.legend(fontsize=6.8, loc="lower right", frameon=False, title="AUROC", title_fontsize=7)
    axes[0][0].set_ylabel("True positive rate")
    fig.suptitle(f"ROC curves, ED arrival + {w} h", fontsize=13, weight="bold", y=1.03)
    _footnote(fig, "Validation split, admitted stays. Dashed = zero-shot, solid = frozen embedding + logistic "
              "regression.")
    _save(fig, out, f"fig5_llm_roc_{w}h")


# ---------------------------------------------------------------- tables

def _ci(v, lo, hi):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "")


def tables(llm, base, paired, echo, windows, out):
    L = ["# GRACE: foundation-model and echo results (validation split, admitted stays)", "",
         "AUROC [95% patient-clustered bootstrap CI]; n = scored stays with a label (positives).", ""]
    for w in windows:
        L += [f"## ED arrival + {w} h", "", "| model | " + " | ".join(NAMES[t].replace("\n", " ") for t in TARGETS)
              + " |", "|---|" + "---|" * len(TARGETS)]
        for src in (base, llm):
            for (ww, label), m in src.items():
                if ww != w or not m:
                    continue
                cells = [f"{_ci(m[t]['auroc'], m[t]['lo'], m[t]['hi'])}<br>n={m[t]['n']:,} ({m[t]['n_pos']:,})"
                         if t in m else "—" for t in TARGETS]
                L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("")
    if paired:
        L += ["## Paired difference MedGemma − Gemma 3 (same stays)", "",
              "| window | method | target | n (pos.) | ΔAUROC [95% CI] | p |", "|---|---|---|---|---|---|"]
        for r in paired:
            L.append(f"| {r['window']}h | {r['method']} | {NAMES[r['target']].replace(chr(10), ' ')} | "
                     f"{r['n']:,} ({r['n_pos']:,}) | {_ci(r['delta'], r['lo'], r['hi'])} | {r['p']:.3f} |")
        L.append("")
    if echo:
        L += [f"## Echo models vs {REFERENCE[0]} on the same stays", "",
              "| window | echo model | target | n (pos.) | echo AUROC | baseline AUROC |", "|---|---|---|---|---|---|"]
        for r in echo:
            L.append(f"| {r['window']}h | {r['model']} | {NAMES[r['target']].replace(chr(10), ' ')} | "
                     f"{r['n']:,} ({r['n_pos']:,}) | {_ci(r['echo'], r['echo_lo'], r['echo_hi'])} | "
                     f"{_ci(r['ref'], r['ref_lo'], r['ref_hi'])} |")
    (out / "tables_llm_echo.md").write_text("\n".join(L) + "\n")
    print("  wrote tables_llm_echo.md")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, nargs="+", default=[6, 24])
    ap.add_argument("--out", default=str(GRACE_ROOT / "figures"))
    ap.add_argument("--tag", default=DEFAULT_TAG, help="LLM serialization tag (default: the main prompt)")
    ap.add_argument("--echo-lookback-h", type=float, default=8760)
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap reps for figures 2 and 4")
    ap.add_argument("--skip-roc", action="store_true")
    a = ap.parse_args(argv)

    from pathlib import Path
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    llm_prefix = {l: p.format(tag=a.tag) for l, p in LLM_RUNS.items()}
    lb = f"{a.echo_lookback_h:g}"

    llm, base, paired, echo = {}, {}, [], []
    for w in a.window:
        print(f"{w}h runs found:")
        for src, specs in ((llm, llm_prefix), (base, BASELINES)):
            for label, prefix in specs.items():
                src[(w, label)] = read_metrics(prefix, w)
                print(f"  {label:<34} {', '.join(runs_for(prefix, w)) or 'NONE'}")
        for label, prefix in ECHO.items():
            print(f"  {label:<34} {', '.join(runs_for(prefix.format(lb=lb), w)) or 'NONE'}")
        paired += paired_rows(w, llm_prefix, a.n_boot)
        echo += echo_rows(w, lb, a.n_boot)

    print(f"writing to {out}")
    fig1(llm, a.window, out)
    fig2(paired, a.window, out)
    for w in a.window:
        fig3(llm, base, w, out)
        fig4(echo, w, out)
        if not a.skip_roc:
            fig5(llm_prefix, w, out)
    tables(llm, base, paired, echo, a.window, out)


if __name__ == "__main__":
    main()
