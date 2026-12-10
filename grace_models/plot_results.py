"""Plot validation metrics of GRACE baseline runs (for slides).

Put this file at grace_models/plot_results.py and run from the repo root:
    python -m grace_models.plot_results --window 6                 # admitted-only runs (default)
    python -m grace_models.plot_results --window 6 24              # one figure per window
    python -m grace_models.plot_results --window 6 --annotate      # print the estimate above each point
    python -m grace_models.plot_results --window 6 --all-stays     # runs trained/evaluated on all stays
    python -m grace_models.plot_results --window 6 --runs labs_xgboost_admitted ecg_xgboost_admitted

Reads derived/models/<run>/<W>h/metrics.md (the table every run writes) and writes to derived/figures/:
    perf_<W>h_<cohort>.png / .pdf   AUROC (top) and AUPRC (bottom) with 95% CIs, models on the x axis
    results_<W>h_<cohort>.md        the same numbers as a table for slides
Only aggregate metrics are used, so the outputs are safe to put on slides. They stay in derived/
(git-ignored); commit this script, not the figures.
"""
from __future__ import annotations

import argparse
import math
import re

import matplotlib

matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .common import GRACE_ROOT, MODELS_DIR, TARGETS  # noqa: E402

FIG_DIR = GRACE_ROOT / "derived" / "figures"
TARGET_NAMES = {"y_ami": "AMI", "y_ahf": "AHF", "y_afib": "AFib"}
COLORS = {"y_ami": "#D55E00", "y_ahf": "#0072B2", "y_afib": "#009E73"}  # Okabe-Ito, colorblind-safe
MARKERS = {"y_ami": "o", "y_ahf": "s", "y_afib": "^"}                  # shapes too, for grayscale
OFFSETS = {"y_ami": -0.22, "y_ahf": 0.0, "y_afib": 0.22}
CHANCE_LS = (0, (4, 3))

ROW_RE = re.compile(r"^\|\s*(train|val|test)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*([\d,]+)\s*\|\s*([\d.]+)\s*\|"
                    r"\s*(.+?)\s*\|\s*(.+?)\s*\|\s*([\d.]+)\s*\|")
VAL_RE = re.compile(r"([\d.]+)(?:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\])?")

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "pdf.fonttype": 42,  # editable text in PDF
})


# ---------------------------------------------------------------- reading

def _metric(cell: str):
    m = VAL_RE.match(cell.strip())
    if not m:
        return np.nan, np.nan, np.nan
    return tuple(float(x) if x is not None else np.nan for x in m.groups())


def read_runs(window: int, all_stays: bool, runs: list[str] | None) -> pd.DataFrame:
    rows = []
    for md in sorted(MODELS_DIR.glob(f"*/{window}h/metrics.md")):
        run = md.parent.parent.name
        if runs is not None:
            if run not in runs:
                continue
        elif run.endswith("_admitted") == all_stays:
            continue
        subset = "all" if all_stays else "admitted"
        for line in md.read_text().splitlines():
            m = ROW_RE.match(line)
            if not m or m.group(1) != "val" or m.group(3) != subset or m.group(2) not in TARGETS:
                continue
            auroc, auroc_lo, auroc_hi = _metric(m.group(6))
            auprc, auprc_lo, auprc_hi = _metric(m.group(7))
            rows.append(dict(run=run, target=m.group(2), n=int(m.group(4).replace(",", "")),
                             prev=float(m.group(5)), auroc=auroc, auroc_lo=auroc_lo, auroc_hi=auroc_hi,
                             auprc=auprc, auprc_lo=auprc_lo, auprc_hi=auprc_hi,
                             brier=float(m.group(8))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- labels, order, groups

FIRST_TOKEN_NAMES = {
    "labs": ["Labs"],
    "ecg": ["ECG intervals"],
    "ecg-interp": ["ECG intervals", "+ machine read"],
    "text-cc": ["Chief complaint"],
    "text-radiology": ["Radiology report"],
    "echo-echoclip": ["Echo (EchoCLIP)"],
}
TAG_NAMES = {"tfidf": "TF-IDF", "biowordvec": "BioWordVec", "nodelta": "no trop. delta"}
SKIP_TAGS = {"xgboost", "admitted", "gbm"}


def _first(run: str) -> str:
    return run.split("_")[0]


def is_combined(run: str) -> bool:
    f = _first(run)
    return f.startswith("structured-") and ("-labs" in f or "-ecg" in f)


def label_lines(run: str) -> list[str]:
    toks = run.split("_")
    first, rest = toks[0], toks[1:]
    if first.startswith("structured-"):
        lines = ["Structured" + (" (+home meds)" if "medrecon" in first else "")]
        if "-labs" in first:
            lines.append("+ labs")
        if "-ecg-interp" in first:
            lines += ["+ ECG", "+ machine read"]
        elif "-ecg" in first:
            lines.append("+ ECG")
    else:
        lines = list(FIRST_TOKEN_NAMES.get(first, [first]))
    tags = [TAG_NAMES.get(t, t) for t in rest if t not in SKIP_TAGS and not t.startswith("log")]
    if tags:
        lines.append(f"({', '.join(tags)})")
    return lines


def pretty(run: str) -> str:
    return " ".join(label_lines(run))


def order_key(run: str):
    first = _first(run)
    if first.startswith("structured-"):
        rank = 0.0
        if "-labs" in first:
            rank = 6.0
        if "-ecg" in first:
            rank = 7.0 if "-labs" in first else 6.5
        if "-ecg-interp" in first:
            rank += 0.5
    else:
        rank = {"text-cc": 1, "text-radiology": 2, "labs": 3, "ecg": 4, "ecg-interp": 5}.get(first, 9)
    return (rank, run)


# ---------------------------------------------------------------- figure

def _ylim_auroc(df):
    lo = df["auroc_lo"].fillna(df["auroc"]).min()
    hi = df["auroc_hi"].fillna(df["auroc"]).max()
    return max(0.5, math.floor((lo - 0.02) / 0.05) * 0.05), min(1.0, math.ceil((hi + 0.02) / 0.05) * 0.05)


def _ylim_auprc(df):
    hi = df["auprc_hi"].fillna(df["auprc"]).max()
    return 0.0, min(1.0, math.ceil((hi + 0.05) / 0.1) * 0.1)


def plot(df: pd.DataFrame, window: int, cohort: str, out_stem, annotate: bool = False):
    runs = sorted(df["run"].unique(), key=order_key)
    x = np.arange(len(runs))
    n_by_run = df.groupby("run")["n"].max()
    prev = df.groupby("target")["prev"].median()
    # pad every label to the same number of lines so the "n =" row lines up across models
    max_lines = max(len(label_lines(r)) for r in runs)
    ticklabels = ["\n".join(label_lines(r) + [""] * (max_lines - len(label_lines(r))))
                  + f"\n\nn = {n_by_run[r]:,}" for r in runs]

    width = max(7.5, 1.5 * len(runs) + 2.4)
    fig, axes = plt.subplots(2, 1, figsize=(width, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})

    for ax, metric, ylabel, ylim in ((axes[0], "auroc", "AUROC", _ylim_auroc(df)),
                                     (axes[1], "auprc", "AUPRC", _ylim_auprc(df))):
        for t in TARGETS:
            d = df[df["target"] == t].set_index("run").reindex(runs)
            est = d[metric]
            lo = (est - d[f"{metric}_lo"]).fillna(0).clip(lower=0)
            hi = (d[f"{metric}_hi"] - est).fillna(0).clip(lower=0)
            xs = x + OFFSETS[t]
            ax.errorbar(xs, est, yerr=[lo, hi], fmt=MARKERS[t], ms=6.5, mfc=COLORS[t], mec="white",
                        mew=0.7, ecolor=COLORS[t], elinewidth=1.4, capsize=3, capthick=1.2, zorder=3)
            if metric == "auprc":   # random classifier's AUPRC = prevalence
                ax.axhline(prev[t], color=COLORS[t], ls=CHANCE_LS, lw=1.1, alpha=0.75, zorder=1)
            if annotate:
                top = d[f"{metric}_hi"].fillna(est)
                for xi, v, yt in zip(xs, est, top):
                    if pd.notna(v):
                        ax.annotate(f"{v:.3f}", (xi, yt), xytext=(0, 3), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=7, rotation=90, color=COLORS[t])

        ymin, ymax = ylim
        if annotate:
            ymax = min(1.0, ymax + (0.04 if metric == "auroc" else 0.08))
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="0.88", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)

    # single-modality vs combined models
    k = next((i for i, r in enumerate(runs) if is_combined(r)), None)
    if k is not None and 0 < k < len(runs):
        for ax in axes:
            ax.axvline(k - 0.5, color="0.55", ls=":", lw=1.1, zorder=0)
        tr = axes[0].get_xaxis_transform()
        axes[0].text((k - 1) / 2, 1.02, "Single modality", transform=tr, ha="center", va="bottom",
                     fontsize=9.5, color="0.35", style="italic")
        axes[0].text((k + len(runs) - 1) / 2, 1.02, "Combined (early fusion)", transform=tr, ha="center",
                     va="bottom", fontsize=9.5, color="0.35", style="italic")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ticklabels, linespacing=1.15)
    axes[1].set_xlim(-0.6, len(runs) - 0.4)

    # header: title, subtitle, legend (outside the axes)
    cohort_txt = "Admitted stays" if cohort == "admitted" else "All ED stays"
    fig.suptitle(f"Validation performance at ED arrival + {window} h", fontsize=14, weight="bold",
                 y=0.995)
    fig.text(0.5, 0.955, f"{cohort_txt}  ·  validation split  ·  XGBoost unless noted  ·  test split held out",
             ha="center", fontsize=10, color="0.35")
    handles = [Line2D([], [], marker=MARKERS[t], ls="none", ms=7, mfc=COLORS[t], mec="white", mew=0.7,
                      label=f"{TARGET_NAMES[t]} (prevalence {prev[t]:.1%})") for t in TARGETS]
    handles.append(Line2D([], [], color="0.4", ls=CHANCE_LS, lw=1.1,
                          label="Chance-level AUPRC (= prevalence)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4 if width >= 10 else 2, frameon=False, fontsize=9.5, handletextpad=0.4,
               columnspacing=1.6)

    fig.text(0.01, 0.008,
             "Points: estimate. Error bars: 95% CI (patient-clustered bootstrap). "
             "n = validation stays with that input available by the prediction time;\n"
             "each model is evaluated on the stays it covers, so rows are not evaluated on identical "
             "subsets. Dashed lines (bottom): AUPRC of a random classifier.",
             fontsize=8, color="0.35", va="bottom")

    fig_h_pt = fig.get_figheight() * 72
    label_pt = (max_lines + 2) * 9.5 * 1.25 + 12         # tick labels incl. blank line and n row
    fig.subplots_adjust(top=0.85, bottom=(label_pt + 42) / fig_h_pt,
                        left=max(0.06, 0.75 / width), right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- table

def table(df: pd.DataFrame, out_path):
    runs = sorted(df["run"].unique(), key=order_key)

    def fmt(r, m):
        if pd.isna(r[m]):
            return ""
        ci = "" if pd.isna(r[f"{m}_lo"]) else f" [{r[f'{m}_lo']:.3f}, {r[f'{m}_hi']:.3f}]"
        return f"{r[m]:.3f}{ci}"

    head = ["Model", "n (val)"] + [f"{TARGET_NAMES[t]} AUROC" for t in TARGETS] \
        + [f"{TARGET_NAMES[t]} AUPRC" for t in TARGETS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run in runs:
        d = df[df["run"] == run].set_index("target")
        cells = [pretty(run), f"{d['n'].max():,}"]
        cells += [fmt(d.loc[t], "auroc") if t in d.index else "" for t in TARGETS]
        cells += [fmt(d.loc[t], "auprc") if t in d.index else "" for t in TARGETS]
        lines.append("| " + " | ".join(cells) + " |")
    prev = df.groupby("target")["prev"].median()
    lines.append("")
    lines.append("Prevalence (val): " + ", ".join(f"{TARGET_NAMES[t]} {prev[t]:.1%}" for t in TARGETS if t in prev))
    out_path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, nargs="+", default=[6])
    ap.add_argument("--all-stays", action="store_true",
                    help="use runs trained on all stays (subset 'all') instead of admitted-only runs")
    ap.add_argument("--runs", nargs="+", help="exact run names to include (default: all matching runs)")
    ap.add_argument("--annotate", action="store_true", help="print the estimate above each point")
    args = ap.parse_args(argv)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cohort = "all" if args.all_stays else "admitted"
    for w in args.window:
        df = read_runs(w, args.all_stays, args.runs)
        if df.empty:
            print(f"{w}h: no matching runs with val metrics under {MODELS_DIR}")
            continue
        stem = FIG_DIR / f"perf_{w}h_{cohort}"
        plot(df, w, cohort, stem, annotate=args.annotate)
        table(df, FIG_DIR / f"results_{w}h_{cohort}.md")
        print(f"{w}h: {df['run'].nunique()} runs -> {stem}.png/.pdf and results_{w}h_{cohort}.md")
        for run in sorted(df["run"].unique(), key=order_key):
            print(f"   {pretty(run):<45} {run}")


if __name__ == "__main__":
    main()
