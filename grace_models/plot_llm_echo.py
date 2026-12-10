"""Figures for the MedGemma / Gemma 3 and echo results (slides and report).

Put this file at grace_models/plot_llm_echo.py and run from the repo root on O2 (an interactive node: figures
2, 4 and 5 read preds.parquet and bootstrap):
    python -m grace_models.plot_llm_echo                         # 6 h and 24 h, all five figures
    python -m grace_models.plot_llm_echo --window 6 --n-boot 500 # quicker
    python -m grace_models.plot_llm_echo --out figures --skip-roc
    python -m grace_models.plot_llm_echo --split test            # after test is scored: writes *_test files

Writes to --out (default: figures/ in the repo), each as .pdf and .png:
    fig1_llm_auroc               MedGemma vs Gemma 3, zero-shot and frozen-embedding + LR, AUROC with 95% CI
    fig2_llm_paired_delta        paired AUROC difference MedGemma - Gemma 3 on identical stays (cluster bootstrap)
    fig3_llm_vs_baselines_<W>h   forest plot: the LLM runs next to the single-modality and combined baselines
    fig4_echo_<W>h               each echo model vs the structured+labs+ECG baseline on the SAME echo-covered stays
    fig5_llm_roc_<W>h            ROC curves of the four LLM runs
    tables_llm_echo.md           every number shown in the figures
Every panel: admitted stays of --split (default validation; `--split test` writes *_test files). Only aggregate metrics and curves leave
this script, so the outputs can go on slides and into the repo. .gitignore blocks *.png: commit the PDFs
(or `git add -f` PNGs you have checked).

Runs are found by name under $GRACE_DERIVED/models/ (edit the dicts below if your run names differ). For a
model, every run whose name is the prefix, or the prefix + "_<target set>" (e.g. the `extra` group's
"..._death_hosp-lvef_lt40"), is merged; runs trained on admitted stays only ("_admitted") are skipped.
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from .common import GRACE_ROOT, MODELS_DIR  # noqa: E402
from .metrics import evaluate  # noqa: E402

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
FIG1_OFFSET = {"MedGemma zero-shot": -0.28, "MedGemma embedding + LR": -0.12,   # model pairs side by side
               "Gemma 3 zero-shot": 0.12, "Gemma 3 embedding + LR": 0.28}
READOUT = {"MedGemma": ("MedGemma embedding + LR", "MedGemma zero-shot"),   # fig1 test: embedding vs zero-shot
           "Gemma 3": ("Gemma 3 embedding + LR", "Gemma 3 zero-shot")}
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
SPLIT = "val"   # set by --split; "test" only once every model is frozen
SPLIT_NAME = {"val": "Validation", "test": "Test"}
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


def read_metrics(prefix: str, window: int, split: str | None = None, subset: str = "admitted") -> dict:
    """target -> {auroc, lo, hi, n, n_pos, prev, run}; the base run wins when several runs have a target."""
    out = {}
    for run in runs_for(prefix, window):
        m = json.loads((MODELS_DIR / run / f"{window}h" / "metrics.json").read_text()).get(split or SPLIT, {})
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

# ---------------------------------------------------------------- statistics
# Every comparison is PAIRED: the two models are scored on the identical validation stays (admitted only), so
# patient-to-patient variation cancels. Test = patient-clustered bootstrap of the AUROC difference (patients
# resampled with replacement, so repeat visits stay together): 95% CI = percentiles of the bootstrap
# differences; two-sided p = Wald z-test, z = observed difference / bootstrap SE. Within each figure the p
# values are Holm-adjusted for the number of comparisons in that figure, and the stars use the adjusted p.

def _paired(y, s1, s2, groups, n_boot, seed=0):
    """AUROC(s1) - AUROC(s2) on the same stays -> (delta, ci_lo, ci_hi, p)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    by_group = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([by_group[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    diffs = np.asarray(diffs)
    delta = roc_auc_score(y, s1) - roc_auc_score(y, s2)
    se = diffs.std(ddof=1) if len(diffs) > 1 else NAN
    p = math.erfc(abs(delta) / se / math.sqrt(2)) if se > 0 else (1.0 if delta == 0 else 0.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5]) if len(diffs) else (NAN, NAN)
    return float(delta), float(lo), float(hi), float(p)


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p values (step-down, monotone)."""
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def stars(p) -> str:
    return "" if p is None or not np.isfinite(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _fmt_p(p) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def paired_test(pa, ka, pb, kb, t, n_boot):
    """Score column ka of pa minus kb of pb, on stays both scored (val, admitted, labelled). None if too small."""
    if pa is None or pb is None or t not in pa or ka not in pa or kb not in pb:
        return None
    common = pa.index.intersection(pb.index)
    a, b = pa.loc[common], pb.loc[common]
    m = ((a["split"] == SPLIT).to_numpy() & a["admitted"].to_numpy() & a[t].notna().to_numpy()
         & a[ka].notna().to_numpy() & b[kb].notna().to_numpy())
    y = a.loc[m, t].astype(int).to_numpy()
    if not _enough(int(y.sum()), len(y)):
        return None
    delta, lo, hi, p = _paired(y, a.loc[m, ka].to_numpy(float), b.loc[m, kb].to_numpy(float),
                               a.loc[m, "subject_id"].to_numpy(), n_boot)
    return dict(n=int(m.sum()), n_pos=int(y.sum()), delta=delta, lo=lo, hi=hi, p=p)


def readout_rows(window, preds, n_boot):
    """fig1: embedding + LR minus zero-shot, same model, same stays."""
    rows = []
    for model, (emb, zs) in READOUT.items():
        for t in TARGETS:
            r = paired_test(preds.get(emb), _pk(t), preds.get(zs), _pk(t), t, n_boot)
            if r:
                rows.append(dict(fig="fig1", window=window, a=emb, b=zs, model=model, target=t, **r))
    return rows


def paired_rows(window, preds, n_boot):
    """fig2: MedGemma minus Gemma 3, same read-out, same stays."""
    rows = []
    for method, (a, b) in PAIRS.items():
        for t in TARGETS:
            r = paired_test(preds.get(a), _pk(t), preds.get(b), _pk(t), t, n_boot)
            if r:
                rows.append(dict(fig="fig2", window=window, a=a, b=b, method=method, target=t, **r))
    return rows


def base_rows(window, preds, ref, n_boot):
    """fig3: each LLM run minus the combined baseline, on the LLM's sampled stays."""
    rows = []
    for label in LLM_RUNS:
        for t in TARGETS:
            r = paired_test(preds.get(label), _pk(t), ref, _pk(t), t, n_boot)
            if r:
                rows.append(dict(fig="fig3", window=window, a=label, b=REFERENCE[0], target=t, **r))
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
        d = e[e["split"] == SPLIT]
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
            tst = paired_test(e, k, ref, k, t, n_boot) if has_ref else None
            rows.append(dict(window=window, model=label, target=t, n=re_["n"], n_pos=re_["n_pos"],
                             echo=re_["auroc"], echo_lo=ci_e[0], echo_hi=ci_e[1],
                             ref=rr.get("auroc", NAN), ref_lo=ci_r[0], ref_hi=ci_r[1],
                             delta=tst["delta"] if tst else NAN, d_lo=tst["lo"] if tst else NAN,
                             d_hi=tst["hi"] if tst else NAN, p=tst["p"] if tst else NAN))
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
    name = name if SPLIT == "val" else f"{name}_{SPLIT}"   # test figures never overwrite validation ones
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png")


def _ci_note():
    return (f"Error bars: 95% CI, patient-clustered bootstrap. {SPLIT_NAME[SPLIT]} split, admitted stays. "
            f"Cells with < {MIN_CLASS} positives or negatives are not shown.")
TEST_NOTE = ("Test: paired patient-clustered bootstrap of the AUROC difference on identical stays, two-sided Wald p "
             "from the bootstrap SE, Holm-adjusted across the {k} comparisons in this figure.")


def _star_handle(what):
    return Line2D([], [], marker=r"$\ast$", ls="none", ms=8, color="0.2",
                  label=f"* / ** / ***  adjusted p < 0.05 / 0.01 / 0.001: {what}")


def _star(ax, x, y, text, color="0.2", horizontal=False):
    if text:
        if horizontal:
            ax.annotate(text, (x, y), xytext=(4, -1), textcoords="offset points", ha="left", va="center",
                        fontsize=10, color=color, weight="bold")
        else:
            ax.annotate(text, (x, y), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, color=color, weight="bold")


# ---------------------------------------------------------------- figures

def fig1(llm, windows, out, tests):
    present = [w for w in windows if any(llm.get((w, l)) for l in LLM_RUNS)]
    if not present:
        print("  fig1: no LLM metrics found; skipped")
        return
    fig, axes = plt.subplots(1, len(present), figsize=(5.6 * len(present), 4.4), sharey=True, squeeze=False)
    for ax, w in zip(axes[0], present):
        targets = [t for t in TARGETS if any(t in llm.get((w, l), {}) for l in LLM_RUNS)]
        # grouped by model so each star's bracket joins the two read-outs it compares
        for model, (emb, zs) in READOUT.items():
            for i, t in enumerate(targets):
                pts = {}
                for label in (zs, emb):
                    m = llm.get((w, label), {})
                    if t in m:
                        x = i + FIG1_OFFSET[label]
                        _point(ax, x, m[t]["auroc"], m[t]["lo"], m[t]["hi"], **STYLE[label])
                        pts[label] = (x, m[t]["hi"])
                s_ = stars(tests.get((w, emb, t)))
                if s_ and len(pts) == 2:   # bracket over the zero-shot / embedding pair
                    (x0, h0), (x1, h1) = pts[zs], pts[emb]
                    yb = max(h0, h1) + 0.012
                    c = STYLE[emb]["color"]
                    ax.plot([x0, x0, x1, x1], [yb - 0.006, yb, yb, yb - 0.006], color=c, lw=1)
                    _star(ax, (x0 + x1) / 2, yb, s_, c)
        ax.axhline(0.5, color="0.6", lw=0.9, ls=":")
        ax.set_xticks(range(len(targets)), [NAMES[t] for t in targets])
        ax.grid(axis="y", color="0.9", zorder=0)
        ax.margins(y=0.08)
        n = max((m["n"] for l in LLM_RUNS for m in llm.get((w, l), {}).values()), default=0)
        ax.set_title(f"ED arrival + {w} h  (up to n = {n:,} stays)")
    axes[0][0].set_ylabel("AUROC")
    fig.legend(handles=[_handle(l, **STYLE[l]) for l in FIG1_OFFSET], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.legend(handles=[_star_handle("embedding + LR vs zero-shot, same model (bracket)")], loc="upper center",
               frameon=False, bbox_to_anchor=(0.5, 1.065), fontsize=9)
    fig.suptitle("MedGemma vs Gemma 3 (4B): zero-shot and frozen-embedding head", y=1.18, fontsize=13,
                 weight="bold")
    _footnote(fig, _ci_note() + " Both models scored the same hash-sampled stays (5,000 per window). "
              "LVEF < 40% is defined only for stays with an echo after the prediction time. "
              + TEST_NOTE.format(k=tests.get("k", 0)))
    _save(fig, out, "fig1_llm_auroc")


MED_C, GEM_C = STYLE["MedGemma zero-shot"]["color"], STYLE["Gemma 3 zero-shot"]["color"]


def _sig_label(ax, x, y, p_adj, color):
    """Stars for a significant adjusted p, else a grey 'ns', in a column just right of the panel (same row)."""
    st = stars(p_adj)
    ax.text(1.02, y, st or "ns", transform=ax.get_yaxis_transform(), ha="left", va="center", clip_on=False,
            fontsize=10 if st else 7.5, color=color if st else "0.55", weight="bold" if st else "normal")


def _top(fig, inches):
    """Figure-y just above the axes, a fixed distance in inches (so tall and short figures look alike)."""
    fig.canvas.draw()
    return max(a.get_position().y1 for a in fig.axes) + inches / fig.get_figheight()


def fig2(rows, windows, out):
    df = pd.DataFrame(rows)
    if df.empty:
        print("  fig2: no paired comparisons; skipped")
        return
    present = [w for w in windows if (df.window == w).any()]
    targets = [t for t in TARGETS if t in set(df.target)]
    lim = max(0.05, np.nanmax(np.abs(df[["lo", "hi"]].to_numpy()))) * 1.2   # one symmetric scale for all panels
    fig, axes = plt.subplots(1, len(present), figsize=(5.4 * len(present), 0.75 * len(targets) + 2.0),
                             sharey=True, sharex=True, squeeze=False)
    methods = {"Zero-shot": dict(marker="o", filled=False, dy=0.17),
               "Embedding + LR": dict(marker="s", filled=True, dy=-0.17)}
    for ax, w in zip(axes[0], present):
        d = df[df.window == w]
        ax.axvspan(0, lim, color=MED_C, alpha=0.04, zorder=0)
        ax.axvspan(-lim, 0, color=GEM_C, alpha=0.04, zorder=0)
        for method, st in methods.items():
            for i, t in enumerate(targets):
                r = d[(d.method == method) & (d.target == t)]
                if r.empty:
                    continue
                r = r.iloc[0]
                sig = bool(stars(r.p_adj))
                c = (MED_C if r.delta > 0 else GEM_C) if sig else "0.55"
                y = len(targets) - 1 - i + st["dy"]
                _point(ax, y, r.delta, r.lo, r.hi, color=c, marker=st["marker"], filled=st["filled"], horizontal=True)
                _sig_label(ax, r.hi, y, r.p_adj, c)
        ax.axvline(0, color="0.3", lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_yticks(range(len(targets)), [NAMES[t].replace("\n", " ") for t in reversed(targets)])
        ax.set_xlabel("AUROC difference, MedGemma − Gemma 3")
        ax.set_title(f"ED arrival + {w} h", pad=22)
        ax.text(0.98, 1.01, "MedGemma better →", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                color=MED_C)
        ax.text(0.02, 1.01, "← Gemma 3 better", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
                color=GEM_C)
        ax.grid(axis="x", color="0.9", zorder=0)
    handles = [_handle("Zero-shot", "0.45", marker="o", filled=False),
               _handle("Embedding + LR", "0.45", marker="s"),
               _handle("Significant, MedGemma better", MED_C, marker="s"),
               _handle("Significant, Gemma 3 better", GEM_C, marker="s"),
               _star_handle("MedGemma vs Gemma 3 (ns = not significant)")]
    fig.subplots_adjust(wspace=0.3)
    fig.legend(handles=handles[:4], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, _top(fig, 0.75)),
               fontsize=9)
    fig.legend(handles=handles[4:], loc="lower center", frameon=False, bbox_to_anchor=(0.5, _top(fig, 0.5)),
               fontsize=9)
    fig.suptitle("Does medical pretraining help? MedGemma minus Gemma 3 on identical stays", y=_top(fig, 1.15),
                 fontsize=13, weight="bold", va="bottom")
    _footnote(fig, "Each point = difference in AUROC between the two models on the same stays; 0 = no difference. "
              "Error bars: 95% CI of the paired difference. Grey = not significant after correction. "
              f"{SPLIT_NAME[SPLIT]} split, admitted stays. " + TEST_NOTE.format(k=len(df)) + " Exact p: tables_llm_echo.md.")
    _save(fig, out, "fig2_llm_paired_delta")


def fig3(llm, base, w, out, tests):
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
        ref = metrics.get(REFERENCE[0], {}).get(t)
        if ref:   # the combined baseline as a reference line through every row
            ax.axvline(ref["auroc"], color=BASE_COLOR, ls="--", lw=1, zorder=1)
        ax.set_title(NAMES[t].replace("\n", " "))
        ax.set_xlabel("AUROC")
        ax.grid(axis="x", color="0.9", zorder=0)
    axes[0][0].set_yticks(range(len(models)), [l for l, _, _ in reversed(models)])
    fig.legend(handles=[Line2D([], [], color=BASE_COLOR, ls="--", lw=1, label=f"{REFERENCE[0]} baseline")],
               loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    fig.suptitle(f"Foundation models vs baselines, ED arrival + {w} h", fontsize=13, weight="bold", y=1.08)
    _footnote(fig, _ci_note() + " Points: each model on its own stays (baselines: every val stay with that input; "
              "LLMs: 5,000 hash-sampled stays; radiology: stays with a signed report). Significance of each LLM "
              f"run vs the {REFERENCE[0]} baseline on shared stays: figure 3b.")
    _save(fig, out, f"fig3_llm_vs_baselines_{w}h")


def fig3b(rows, windows, out):
    """Paired gap of each LLM run to the combined baseline on the LLM's stays: exactly what the stars test."""
    df = pd.DataFrame(rows)
    if df.empty:
        print("  fig3b: no LLM-vs-baseline comparisons; skipped")
        return
    present = [w for w in windows if (df.window == w).any()]
    targets = [t for t in TARGETS if t in set(df.target)]
    runs = [l for l in LLM_RUNS if l in set(df.a)]
    lo_all, hi_all = np.nanmin(df.lo), np.nanmax(df.hi)
    span = hi_all - lo_all
    fig, axes = plt.subplots(1, len(present), figsize=(5.8 * len(present), 0.3 * len(runs) * len(targets) + 1.6),
                             sharey=True, sharex=True, squeeze=False)
    step = len(runs) + 1
    for ax, w in zip(axes[0], present):
        d = df[df.window == w]
        for i, t in enumerate(targets):
            for j, l in enumerate(runs):
                r = d[(d.a == l) & (d.target == t)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = -(i * step + j)
                _point(ax, y, r.delta, r.lo, r.hi, horizontal=True, **STYLE[l])
                _sig_label(ax, r.hi, y, r.p_adj, STYLE[l]["color"])
        ax.axvline(0, color=BASE_COLOR, ls="--", lw=1.2)
        ax.text(0, 1.01, "baseline", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5,
                color=BASE_COLOR)
        ax.set_xlim(min(lo_all - 0.08 * span, -0.02), max(hi_all + 0.12 * span, 0.03))
        ax.set_yticks([-(i * step + (len(runs) - 1) / 2) for i in range(len(targets))],
                      [NAMES[t].replace("\n", " ") for t in targets])
        ax.tick_params(axis="y", length=0)
        for i in range(1, len(targets)):
            ax.axhline(-(i * step) + 1, color="0.85", lw=0.8)
        ax.set_xlabel(f"AUROC difference, LLM run − {REFERENCE[0]}")
        ax.set_title(f"ED arrival + {w} h", pad=18)
        ax.grid(axis="x", color="0.9", zorder=0)
    fig.subplots_adjust(wspace=0.3)
    fig.legend(handles=[_handle(l, **STYLE[l]) for l in runs], loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, _top(fig, 0.7)), fontsize=9)
    fig.legend(handles=[_star_handle(f"LLM run vs {REFERENCE[0]} baseline (ns = not significant)")],
               loc="lower center", frameon=False, bbox_to_anchor=(0.5, _top(fig, 0.45)), fontsize=9)
    fig.suptitle("How far each foundation-model run is from the best baseline, on the same stays",
                 y=_top(fig, 1.05), fontsize=13, weight="bold", va="bottom")
    _footnote(fig, "Dashed line = the combined baseline; left of it = the LLM run is worse. Each point compares the "
              "LLM run with the baseline on the LLM's 5,000 sampled stays (admitted). Tasks without a baseline "
              "run are not shown. Error bars: 95% CI of the paired difference. " + TEST_NOTE.format(k=len(df)))
    _save(fig, out, "fig3b_llm_minus_baseline")


def fig4(rows, w, out, k_tests=0):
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
            _star(ax, i - 0.13, r.echo_hi, stars(r.get("p_adj", NAN)), ECHO_COLOR)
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
                                                                    marker="D"),
                        _star_handle("echo model vs baseline")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=9)
    fig.suptitle(f"Prior echocardiogram models, ED arrival + {w} h", y=1.12, fontsize=13, weight="bold")
    _footnote(fig, _ci_note() + " Only stays with an echo in the year before arrival (up to the prediction time) "
              "and a prediction from both models; EchoCLIP uses the first 10 DICOMs per study. Small n: wide CIs. "
              + TEST_NOTE.format(k=k_tests),
              y=-0.09)
    _save(fig, out, f"fig4_echo_{w}h")


def fig5(llm_prefix, w, out):
    preds = {l: read_preds(p, w) for l, p in llm_prefix.items()}
    preds = {l: p[(p["split"] == SPLIT) & p["admitted"]] for l, p in preds.items() if p is not None}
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
    _footnote(fig, f"{SPLIT_NAME[SPLIT]} split, admitted stays. Dashed = zero-shot, solid = frozen embedding + logistic "
              "regression.")
    _save(fig, out, f"fig5_llm_roc_{w}h")


# ---------------------------------------------------------------- tables

def _ci(v, lo, hi):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "")


def tables(llm, base, tests, echo, windows, out):
    L = [f"# GRACE: foundation-model and echo results ({SPLIT_NAME[SPLIT].lower()} split, admitted stays)", "",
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
    titles = {"fig1": "Embedding + LR minus zero-shot, same model (figure 1)",
              "fig2": "MedGemma minus Gemma 3, same read-out (figure 2)",
              "fig3": f"LLM run minus the {REFERENCE[0]} baseline, on the LLM's stays (figure 3b)",
              "fig4": f"Echo model minus the {REFERENCE[0]} baseline, same stays (figure 4)"}
    L += ["## Statistical tests", "",
          "Paired, patient-clustered bootstrap of the AUROC difference on identical stays; two-sided Wald p from "
          "the bootstrap SE; Holm adjustment within each figure (adjusted p drives the stars).", ""]
    for f, title in titles.items():
        rows = [r for r in tests if r["fig"] == f]
        if not rows:
            continue
        L += [f"### {title}", "", "| window | A | B | target | n (pos.) | ΔAUROC A − B [95% CI] | p | Holm p | |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['window']}h | {r['a']} | {r['b']} | {NAMES[r['target']].replace(chr(10), ' ')} | "
                     f"{r['n']:,} ({r['n_pos']:,}) | {_ci(r['delta'], r['lo'], r['hi'])} | {r['p']:.4f} | "
                     f"{r['p_adj']:.4f} | {stars(r['p_adj'])} |")
        L.append("")
    if echo:
        L += [f"## Echo models vs {REFERENCE[0]} on the same stays", "",
              "| window | echo model | target | n (pos.) | echo AUROC | baseline AUROC |", "|---|---|---|---|---|---|"]
        for r in echo:
            L.append(f"| {r['window']}h | {r['model']} | {NAMES[r['target']].replace(chr(10), ' ')} | "
                     f"{r['n']:,} ({r['n_pos']:,}) | {_ci(r['echo'], r['echo_lo'], r['echo_hi'])} | "
                     f"{_ci(r['ref'], r['ref_lo'], r['ref_hi'])} |")
    tname = "tables_llm_echo.md" if SPLIT == "val" else f"tables_llm_echo_{SPLIT}.md"
    (out / tname).write_text("\n".join(L) + "\n")
    print(f"  wrote {tname}")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, nargs="+", default=[6, 24])
    ap.add_argument("--out", default=str(GRACE_ROOT / "figures"))
    ap.add_argument("--tag", default=DEFAULT_TAG, help="LLM serialization tag (default: the main prompt)")
    ap.add_argument("--echo-lookback-h", type=float, default=8760)
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap reps for CIs and paired tests")
    ap.add_argument("--skip-roc", action="store_true")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="split to report; test only after every model is frozen and scored with --eval-test")
    a = ap.parse_args(argv)
    global SPLIT
    SPLIT = a.split

    from pathlib import Path
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    llm_prefix = {l: p.format(tag=a.tag) for l, p in LLM_RUNS.items()}
    lb = f"{a.echo_lookback_h:g}"

    llm, base, tests, echo = {}, {}, [], []
    for w in a.window:
        print(f"{w}h runs found:")
        for src, specs in ((llm, llm_prefix), (base, BASELINES)):
            for label, prefix in specs.items():
                src[(w, label)] = read_metrics(prefix, w)
                print(f"  {label:<34} {', '.join(runs_for(prefix, w)) or 'NONE'}")
        for label, prefix in ECHO.items():
            print(f"  {label:<34} {', '.join(runs_for(prefix.format(lb=lb), w)) or 'NONE'}")
        preds = {l: read_preds(p, w) for l, p in llm_prefix.items()}
        tests += readout_rows(w, preds, a.n_boot) + paired_rows(w, preds, a.n_boot)
        tests += base_rows(w, preds, read_preds(REFERENCE[1], w), a.n_boot)
        echo += echo_rows(w, lb, a.n_boot)

    # Holm within each figure (all its comparisons, both windows); echo rows form fig4's family
    for f in ("fig1", "fig2", "fig3"):
        rows = [r for r in tests if r["fig"] == f]
        for r, q in zip(rows, holm([r["p"] for r in rows]) if rows else []):
            r["p_adj"] = float(q)
    e_rows = [r for r in echo if np.isfinite(r["p"])]
    for r, q in zip(e_rows, holm([r["p"] for r in e_rows]) if e_rows else []):
        r["p_adj"] = float(q)
    for r in echo:
        r.setdefault("p_adj", NAN)
    tests += [dict(fig="fig4", window=r["window"], a=r["model"], b=REFERENCE[0], target=r["target"], n=r["n"],
                   n_pos=r["n_pos"], delta=r["delta"], lo=r["d_lo"], hi=r["d_hi"], p=r["p"], p_adj=r["p_adj"])
              for r in e_rows]
    t1 = {(r["window"], r["a"], r["target"]): r["p_adj"] for r in tests if r["fig"] == "fig1"}
    t1["k"] = sum(r["fig"] == "fig1" for r in tests)
    t3 = {(r["window"], r["a"], r["target"]): r["p_adj"] for r in tests if r["fig"] == "fig3"}
    t3.update({("k", w): sum(r["fig"] == "fig3" for r in tests) for w in a.window})

    print(f"writing to {out}")
    fig1(llm, a.window, out, t1)
    fig2([r for r in tests if r["fig"] == "fig2"], a.window, out)
    fig3b([r for r in tests if r["fig"] == "fig3"], a.window, out)
    for w in a.window:
        fig3(llm, base, w, out, t3)
        fig4(echo, w, out, len(e_rows))
        if not a.skip_roc:
            fig5(llm_prefix, w, out)
    tables(llm, base, tests, echo, a.window, out)


if __name__ == "__main__":
    main()