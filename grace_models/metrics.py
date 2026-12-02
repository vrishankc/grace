"""Evaluation metrics and model-comparison tests.

Ranking metrics (threshold-free): AUROC, AUPRC (average precision), Brier.
Threshold metrics: sensitivity (= recall), specificity, PPV (= precision), NPV, accuracy, balanced accuracy, F1,
    at operating points chosen by a rule (`choose_threshold`): "youden" (max sens + spec - 1), "sens90" (highest
    threshold with sensitivity >= 0.90, a rule-out point), "spec90", ... Thresholds are chosen on VAL and then
    applied unchanged to val and test, so test numbers are honest; val numbers at a val-chosen threshold are
    slightly optimistic. Accuracy is dominated by the negatives at 2-10% prevalence: read it next to
    balanced accuracy / sens / spec.
Uncertainty: percentile CIs from a patient-clustered bootstrap. Stays are clustered within patients (repeat
    visits), so the bootstrap resamples PATIENTS, not stays; resampling stays would make the CIs too narrow.
Comparing two models on the SAME stays:
    delong_test             paired AUROC test, analytic variance (DeLong 1988). With `groups` it uses
                            Obuchowski's (1997) clustered extension, so repeat visits are handled.
    paired_bootstrap_test   paired patient-clustered bootstrap of the difference in ANY metric here
                            (AUROC, AUPRC, Brier, specificity@sens90, ...).
    holm                    Holm-Bonferroni adjustment when several comparisons are made.
DeLong and the bootstrap should agree closely on delta-AUROC; DeLong is exact-variance and fast, the bootstrap
covers metrics DeLong cannot (AUPRC, Brier, threshold metrics).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_curve

# sens99 is the clinically relevant rule-out point for AMI (HEART / ESC 0-1 h pathways target ~99% sensitivity or
# NPV >= 99.5%); sens90 misses 1 in 10 events and is kept only for comparison with earlier results.
THRESHOLD_RULES = ("youden", "sens90", "sens99")
CLF_METRICS = ("sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy", "f1",
               "rule_out_frac", "missed_per_1000")
RANK_METRICS = ("auroc", "auprc", "brier")


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def _xy(y, p):
    return np.asarray(y).astype(int), np.asarray(p, dtype=float)


def auroc(y, p) -> float:
    """Mann-Whitney AUROC with midranks (identical to sklearn's roc_auc_score, ties count 1/2), but faster."""
    y, p = _xy(y, p)
    m = y.sum()
    n = len(y) - m
    if m == 0 or n == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * n))


def auprc(y, p) -> float:
    """Average precision, sum_n (R_n - R_{n-1}) P_n over distinct thresholds: identical to sklearn's
    average_precision_score (checked in tests), ~4x faster, which matters inside the bootstrap."""
    y, p = _xy(y, p)
    if not 0 < y.sum() < len(y):
        return np.nan
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]   # last index of each distinct score
    tps = np.cumsum(ys)[last]
    prec = tps / (last + 1)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def brier(y, p) -> float:
    y, p = _xy(y, p)
    return float(np.mean((p - y) ** 2)) if len(y) else np.nan


def _div(a, b):
    return float(a / b) if b else np.nan


def classification_metrics(y, p, threshold: float) -> dict[str, float]:
    """Confusion-matrix metrics with `p >= threshold` called positive (sklearn's roc_curve convention)."""
    y, p = _xy(y, p)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    ppv = _div(tp, tp + fp)
    # rule_out_frac: share of patients below the threshold (could be ruled out / spared further workup);
    # missed_per_1000: false negatives per 1000 patients seen, the number an ED director asks for.
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": _div(tn, tn + fn),
            "accuracy": _div(tp + tn, len(y)), "balanced_accuracy": (sens + spec) / 2,
            "f1": _div(2 * tp, 2 * tp + fp + fn), "rule_out_frac": _div(tn + fn, len(y)),
            "missed_per_1000": _div(1000 * fn, len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def choose_threshold(y, p, rule: str) -> float:
    """Operating point from a rule: 'youden' | 'sens<NN>' | 'spec<NN>' (NN in percent) | a number (fixed)."""
    y, p = _xy(y, p)
    try:
        return float(rule)
    except ValueError:
        pass
    if y.min() == y.max():
        return np.nan
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)   # thr decreasing; thr[0] = inf
    thr = np.minimum(thr, np.nextafter(np.inf, 0))  # finite: "call nobody positive"
    if rule == "youden":
        return float(thr[np.argmax(tpr - fpr)])
    m = re.fullmatch(r"(sens|spec)(\d+(?:\.\d+)?)", rule)
    if not m:
        raise ValueError(f"unknown threshold rule {rule!r}")
    target = float(m.group(2)) / 100
    if m.group(1) == "sens":   # highest threshold (best specificity) that still reaches the sensitivity
        return float(thr[np.argmax(tpr >= target - 1e-12)])
    ok = np.nonzero(1 - fpr >= target - 1e-12)[0]   # lowest threshold that keeps the specificity
    return float(thr[ok[-1]])


def choose_thresholds(y, p, rules=THRESHOLD_RULES) -> dict[str, float]:
    return {r: choose_threshold(y, p, r) for r in rules}


def all_metrics(y, p, thresholds: dict[str, float] | None = None) -> dict[str, float]:
    """Flat dict: auroc, auprc, brier, and '<metric>@<rule>' for each threshold rule."""
    y, p = _xy(y, p)
    out = {"auroc": auroc(y, p), "auprc": auprc(y, p), "brier": brier(y, p)}
    for rule, thr in (thresholds or {}).items():
        if thr is None or np.isnan(thr):
            continue
        cm = classification_metrics(y, p, thr)
        out.update({f"{k}@{rule}": v for k, v in cm.items()})
    return out


def point_metrics(y, p, thresholds: dict[str, float] | None = None) -> dict:
    y, p = _xy(y, p)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()) if len(y) else np.nan}
    if len(y) == 0 or y.min() == y.max():  # undefined with one class
        out.update(auroc=np.nan, auprc=np.nan, brier=np.nan)
        return out
    out.update(all_metrics(y, p, thresholds))
    out.update({f"threshold@{r}": float(t) for r, t in (thresholds or {}).items()})
    out.update(calibration(y, p))
    return out


# ---------------------------------------------------------------------------
# Calibration and clinical utility
# ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logistic_mle(X, y, offset=None, iters: int = 100) -> np.ndarray:
    """Unpenalized logistic regression by Newton-Raphson (small design: 1-2 columns)."""
    from scipy.special import expit
    beta = np.zeros(X.shape[1])
    off = 0.0 if offset is None else offset
    for _ in range(iters):
        mu = expit(X @ beta + off)
        w = mu * (1 - mu)
        H = (X * w[:, None]).T @ X + 1e-10 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration(y, p, n_bins: int = 10) -> dict[str, float]:
    """Calibration of predicted risks (Van Calster et al. 2019 hierarchy):
    cal_intercept  calibration-in-the-large: logistic intercept with logit(p) as offset (0 = ideal; >0 = risks
                   too low on average)
    cal_slope      logistic slope on logit(p) (1 = ideal; <1 = predictions too extreme / overfit)
    ece            expected calibration error over n_bins equal-frequency bins (absolute risk units)
    mean_risk      mean predicted risk (compare with prevalence)
    Zero-shot LLM probabilities are not risks: read their calibration as descriptive only."""
    y, p = _xy(y, p)
    if len(y) == 0 or y.min() == y.max():
        return {"cal_intercept": np.nan, "cal_slope": np.nan, "ece": np.nan, "mean_risk": np.nan}
    lp = _logit(p)
    a = _logistic_mle(np.ones((len(y), 1)), y, offset=lp)[0]
    b = _logistic_mle(np.column_stack([np.ones(len(y)), lp]), y)[1]
    tab = reliability_table(y, p, n_bins)
    ece = float(np.sum(tab["n"] * np.abs(tab["mean_pred"] - tab["obs_rate"])) / len(y))
    return {"cal_intercept": float(a), "cal_slope": float(b), "ece": ece, "mean_risk": float(p.mean())}


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-frequency bins of predicted risk: n, mean predicted risk, observed event rate (aggregate only)."""
    y, p = _xy(y, p)
    q = pd.qcut(pd.Series(p).rank(method="first"), q=min(n_bins, len(p)), labels=False)
    df = pd.DataFrame({"bin": q.to_numpy(), "p": p, "y": y})
    return (df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean"))
            .reset_index(drop=True))


def net_benefit(y, p, thresholds) -> pd.DataFrame:
    """Decision-curve analysis (Vickers & Elkin 2006). For each threshold probability pt: net benefit of
    acting on p >= pt, of treating everyone, and of treating no one (0). NB = TP/n - FP/n * pt / (1 - pt)."""
    y, p = _xy(y, p)
    n, prev = len(y), y.mean()
    rows = []
    for pt in np.atleast_1d(thresholds):
        pred = p >= pt
        tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
        w = pt / (1 - pt)
        rows.append({"pt": float(pt), "nb_model": float(tp / n - fp / n * w),
                     "nb_treat_all": float(prev - (1 - prev) * w), "nb_none": 0.0})
    return pd.DataFrame(rows)


def plot_calibration(curves: dict[str, tuple], path, title: str = "", n_bins: int = 10):
    """Reliability diagram, one line per label: {label: (y, p)}. Equal-frequency bins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    hi = 0.0
    for label, (y, p) in curves.items():
        t = reliability_table(y, p, n_bins)
        c = calibration(y, p, n_bins)
        ax.plot(t.mean_pred, t.obs_rate, marker="o", ms=3, lw=1.4,
                label=f"{label} (slope {c['cal_slope']:.2f}, ECE {c['ece']:.3f})")
        hi = max(hi, float(t.mean_pred.max()), float(t.obs_rate.max()))
    hi = min(1.0, hi * 1.05 + 1e-3)
    ax.plot([0, hi], [0, hi], ls="--", c="0.6", lw=1)
    ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="mean predicted risk", ylabel="observed event rate", title=title)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Patient-clustered bootstrap
# ---------------------------------------------------------------------------
class ClusterBootstrap:
    """Draws bootstrap row indices by resampling whole clusters (patients) with replacement."""

    def __init__(self, groups, n: int | None = None, seed: int = 0):
        groups = np.arange(n) if groups is None else np.asarray(groups)
        _, inv = np.unique(groups, return_inverse=True)
        self.order = np.argsort(inv, kind="stable")
        self.counts = np.bincount(inv)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        self.n_groups = len(self.counts)
        self.rng = np.random.default_rng(seed)

    def sample(self) -> np.ndarray:
        pick = self.rng.integers(0, self.n_groups, self.n_groups)
        lens = self.counts[pick]
        out_start = np.cumsum(lens) - lens
        idx = np.arange(lens.sum()) + np.repeat(self.starts[pick] - out_start, lens)
        return self.order[idx]


def _percentile_ci(vals, alpha):
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2))))


def bootstrap_ci(y, p, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05,
                 thresholds: dict[str, float] | None = None) -> dict[str, tuple]:
    """Percentile CIs from a cluster bootstrap over `groups` (subject_id), for every key of `all_metrics`.
    Thresholds stay FIXED across replicates (they were chosen on another split)."""
    y, p = _xy(y, p)
    bs = ClusterBootstrap(groups, len(y), seed)
    draws: dict[str, list] = {}
    for _ in range(n_boot):
        idx = bs.sample()
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for k, v in all_metrics(yb, p[idx], thresholds).items():
            draws.setdefault(k, []).append(v)
    return {k: _percentile_ci(v, alpha) for k, v in draws.items() if not k.split("@")[0] in ("tp", "fp", "fn", "tn")}


def paired_bootstrap_test(y, p1, p2, groups, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
                          thresholds1: dict | None = None, thresholds2: dict | None = None,
                          metrics=None) -> dict[str, dict]:
    """Paired, patient-clustered bootstrap of metric(p1) - metric(p2) on the same stays.

    Each replicate resamples patients once and scores both models on the same rows, so the correlation
    between models is kept. Returns {metric: {delta, ci, p_value}}. The two-sided p-value is the CI-inversion
    estimate 2 * min(P(d <= 0), P(d >= 0)) with a +1 correction so it is never exactly 0 (floor ~ 2/n_boot).
    Each model keeps its own fixed thresholds (`thresholds1/2`, e.g. both chosen by 'sens90' on val), so
    'specificity@sens90' compares specificity at each model's own 90%-sensitivity operating point.
    """
    y, p1, p2 = np.asarray(y).astype(int), np.asarray(p1, float), np.asarray(p2, float)
    base1, base2 = all_metrics(y, p1, thresholds1), all_metrics(y, p2, thresholds2)
    keys = [k for k in base1 if k in base2 and k.split("@")[0] not in ("tp", "fp", "fn", "tn")]
    if metrics is not None:
        keys = [k for k in keys if k in metrics]
    bs = ClusterBootstrap(groups, len(y), seed)
    diffs = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = bs.sample()
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        m1, m2 = all_metrics(yb, p1[idx], thresholds1), all_metrics(yb, p2[idx], thresholds2)
        for k in keys:
            diffs[k].append(m1[k] - m2[k])
    out = {}
    for k in keys:
        d = np.asarray(diffs[k], float)
        d = d[~np.isnan(d)]
        b = len(d)
        tail = min((d <= 0).sum(), (d >= 0).sum())
        out[k] = {"delta": float(base1[k] - base2[k]), "ci": _percentile_ci(d, alpha),
                  "p_value": float(min(1.0, 2 * (tail + 1) / (b + 1))) if b else np.nan, "n_boot": b}
    return out


# ---------------------------------------------------------------------------
# DeLong (+ Obuchowski clustered) AUROC variance and paired test
# ---------------------------------------------------------------------------
def _placements(y, p):
    """DeLong structural components. V10[k]: share of negatives scored below positive k (ties 1/2);
    V01[l]: share of positives scored above negative l. AUROC = mean(V10) = mean(V01)."""
    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    r_all = rankdata(p)
    v10 = (r_all[y == 1] - rankdata(pos)) / n
    v01 = 1 - (r_all[y == 0] - rankdata(neg)) / m
    return v10, v01


def delong_cov(y, preds, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """AUROCs of each prediction vector in `preds` (on the same stays) and their covariance matrix.

    groups=None: DeLong, DeLong & Clarke-Pearson (1988), independent stays.
    groups given: Obuchowski (1997, Biometrics 53:567) clustered estimator; placement values are summed
    within each cluster (patient) and the variance is taken across clusters. With one stay per patient it
    reduces to DeLong (up to an I/(I-1) vs. 1/(M-1) small-sample factor).
    """
    y = np.asarray(y).astype(int)
    P = np.atleast_2d(np.asarray(preds, dtype=float))
    m, n = int(y.sum()), int((1 - y).sum())
    if m == 0 or n == 0:
        raise ValueError("DeLong needs both classes")
    V10, V01 = zip(*(_placements(y, p) for p in P))
    V10, V01 = np.vstack(V10), np.vstack(V01)          # (k, m), (k, n)
    aucs = V10.mean(axis=1)
    if groups is None:
        cov = (np.atleast_2d(np.cov(V10)) / m + np.atleast_2d(np.cov(V01)) / n)
        return aucs, cov
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    I = inv.max() + 1
    if I < 2:
        raise ValueError("clustered DeLong needs >= 2 clusters")
    ip, ineg = inv[y == 1], inv[y == 0]
    m_i, n_i = np.bincount(ip, minlength=I), np.bincount(ineg, minlength=I)
    D10 = np.vstack([np.bincount(ip, weights=v, minlength=I) for v in V10]) - np.outer(aucs, m_i)
    D01 = np.vstack([np.bincount(ineg, weights=v, minlength=I) for v in V01]) - np.outer(aucs, n_i)
    c = I / (I - 1)
    S10, S01, S11 = c / m * D10 @ D10.T, c / n * D01 @ D01.T, c * D10 @ D01.T
    cov = S10 / m + S01 / n + (S11 + S11.T) / (m * n)
    return aucs, cov


def delong_ci(y, p, groups=None, alpha: float = 0.05) -> tuple[float, float]:
    """Wald CI for one AUROC from the (clustered) DeLong variance."""
    a, cov = delong_cov(y, [p], groups)
    se = float(np.sqrt(cov[0, 0]))
    z = norm.ppf(1 - alpha / 2)
    return (float(max(0.0, a[0] - z * se)), float(min(1.0, a[0] + z * se)))


def delong_test(y, p1, p2, groups=None, alpha: float = 0.05) -> dict:
    """Two-sided paired DeLong test of H0: AUROC(p1) = AUROC(p2) on the same stays.
    Pass groups=subject_id for the clustered (Obuchowski) variance; omit to treat stays as independent."""
    a, cov = delong_cov(y, [p1, p2], groups)
    delta = float(a[0] - a[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = np.sqrt(max(var, 0.0))
    if se == 0:
        z, pval = (0.0, 1.0) if delta == 0 else (np.inf, 0.0)
    else:
        z = delta / se
        pval = float(2 * norm.sf(abs(z)))
    zc = norm.ppf(1 - alpha / 2)
    return {"auroc_1": float(a[0]), "auroc_2": float(a[1]), "delta_auroc": delta, "se": float(se),
            "z": float(z), "p_value": pval, "ci": (delta - zc * se, delta + zc * se),
            "corr": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])) if cov[0, 0] * cov[1, 1] > 0 else np.nan,
            "clustered": groups is not None}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate; NaNs pass through)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    k = len(q)
    if k == 0:
        return out
    order = np.argsort(q)
    adj = np.maximum.accumulate((k - np.arange(k)) * q[order])
    res = np.empty(k)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
GRID = np.linspace(0, 1, 201)


def roc_on_grid(y, p, grid=GRID) -> np.ndarray:
    """TPR interpolated at fixed FPR values (aggregate curve, no per-stay steps; safe to save/share)."""
    fpr, tpr, _ = roc_curve(*_xy(y, p))
    return np.interp(grid, fpr, tpr)


def pr_on_grid(y, p, grid=GRID) -> np.ndarray:
    """Interpolated precision (max precision at recall >= r) at fixed recall values."""
    from sklearn.metrics import precision_recall_curve
    prec, rec, _ = precision_recall_curve(*_xy(y, p))
    prec_i = np.maximum.accumulate(prec)          # rec is decreasing -> running max = interpolated precision
    return np.interp(grid, rec[::-1], prec_i[::-1])


def plot_curves(curves: dict[str, tuple], path, kind: str = "roc", title: str = "",
                prevalence: float | None = None):
    """curves: {label: (y, p)}. Writes a PNG with one ROC (kind='roc') or PR (kind='pr') curve per label."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    for label, (y, p) in curves.items():
        if kind == "roc":
            ax.plot(GRID, roc_on_grid(y, p), lw=1.6, label=f"{label} ({auroc(y, p):.3f})")
        else:
            ax.plot(GRID, pr_on_grid(y, p), lw=1.6, label=f"{label} ({auprc(y, p):.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=1)
        ax.set(xlabel="1 - specificity (FPR)", ylabel="sensitivity (TPR)")
    else:
        if prevalence is not None:
            ax.axhline(prevalence, ls="--", c="0.6", lw=1, label=f"chance ({prevalence:.3f})")
        ax.set(xlabel="recall (sensitivity)", ylabel="precision (PPV)")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), title=title)
    ax.legend(loc="lower right" if kind == "roc" else "upper right", fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Used by the trainer / LLM evaluation
# ---------------------------------------------------------------------------
SUBSETS = ("all", "admitted")


def val_thresholds(preds: pd.DataFrame, target: str, prob_col: str, rules=THRESHOLD_RULES,
                   subset: str = "all") -> dict[str, float]:
    """Operating points chosen on the VAL split (stays with a label for this task; subset='admitted' uses
    admitted val stays only, so admitted-only results get their own operating point)."""
    d = preds[(preds.split == "val") & preds[target].notna()]
    if subset == "admitted":
        d = d[d.admitted.astype(bool)]
    if len(d) == 0 or d[target].nunique() < 2:
        return {}
    return choose_thresholds(d[target], d[prob_col], rules)


def val_thresholds_by_subset(preds: pd.DataFrame, target: str, prob_col: str,
                             rules=THRESHOLD_RULES) -> dict[str, dict[str, float]]:
    """{subset: {rule: threshold}} for SUBSETS, each chosen on its own val stays (input for evaluate)."""
    return {sub: val_thresholds(preds, target, prob_col, rules, sub) for sub in SUBSETS}


def evaluate(df: pd.DataFrame, target: str, prob_col: str, n_boot: int = 1000,
             thresholds: dict[str, float] | None = None) -> dict:
    """Metrics on all stays and on admitted-only stays (ED-coded negatives are near-trivial; see
    LABELS_SPLITS_PROGRESS.md section 7; admitted-only is the PRIMARY result). `thresholds` add threshold
    metrics: either {rule: value} (same operating point for both subsets) or {subset: {rule: value}} from
    val_thresholds_by_subset (each subset at its own val-chosen point; preferred)."""
    res = {}
    df = df[df[target].notna()]  # tasks like y_lvef_lt40 are undefined for some stays
    per_subset = bool(thresholds) and set(thresholds) <= set(SUBSETS)
    for subset, d in (("all", df), ("admitted", df[df.admitted.astype(bool)])):
        thr = (thresholds or {}).get(subset, {}) if per_subset else thresholds
        m = point_metrics(d[target], d[prob_col], thr)
        if not np.isnan(m["auroc"]):
            m["auroc_ci_delong"] = delong_ci(d[target], d[prob_col], d.subject_id.to_numpy())
            if n_boot:
                ci = bootstrap_ci(d[target], d[prob_col], d.subject_id, n_boot=n_boot, thresholds=thr)
                m.update({f"{k}_ci": v for k, v in ci.items()})
        res[subset] = m
    return res


def paired_auroc_test(y, p1, p2, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Backward-compatible wrapper: paired cluster-bootstrap delta-AUROC plus the clustered DeLong p-value."""
    b = paired_bootstrap_test(y, p1, p2, groups, n_boot=n_boot, seed=seed, metrics=["auroc"])["auroc"]
    d = delong_test(y, p1, p2, groups)
    return {"delta_auroc": b["delta"], "ci": b["ci"], "p_value": b["p_value"], "p_delong": d["p_value"]}
